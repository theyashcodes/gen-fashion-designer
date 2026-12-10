"""Fine-tune Stable Diffusion v1.5 with LoRA on the UNet attention layers, with checkpointing and resume."""
import argparse
import logging
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from diffusers import (AutoencoderKL, DDPMScheduler, DPMSolverMultistepScheduler, StableDiffusionPipeline,
                       UNet2DConditionModel)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from src.config import load_config, seed_everything
from src.data import LoraDataset
from src.paths import ensure_processed, get_paths, setup_logging


def _rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _step_dirs(ckpt_dir: Path) -> list:
    return sorted(ckpt_dir.glob("step_*"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))


def export_lora(unet, weights_dir: Path) -> Path:
    """Write weights/lora/pytorch_lora_weights.safetensors in diffusers format."""
    out_dir = Path(weights_dir) / "lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    StableDiffusionPipeline.save_lora_weights(
        out_dir, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
        safe_serialization=True)
    return out_dir / "pytorch_lora_weights.safetensors"


@torch.no_grad()
def _validate(cfg, step, components, sample_dir, device, use_amp) -> None:
    """Generate the validation prompts with seed 42 and save a 1 x N grid."""
    tokenizer, text_encoder, vae, unet, noise_scheduler = components
    unet.eval()
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                   scheduler=DPMSolverMultistepScheduler.from_config(noise_scheduler.config),
                                   safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    res = cfg["sd"]["resolution"]
    images = []
    for pid in cfg["lora"]["validation_prompt_ids"]:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            images += pipe(cfg["prompts"][pid], negative_prompt=cfg["sd"]["negative_prompt"],
                           num_inference_steps=cfg["generate"]["steps"],
                           guidance_scale=cfg["generate"]["guidance_scale"], height=res, width=res,
                           generator=torch.Generator(device).manual_seed(42)).images
    grid = Image.new("RGB", (res * len(images), res))
    for i, img in enumerate(images):
        grid.paste(img, (i * res, 0))
    grid.save(sample_dir / f"step_{step:04d}.png")
    unet.train()


def main(argv: list[str] | None = None) -> None:
    """Train the LoRA adapter from configs/config.yaml."""
    parser = argparse.ArgumentParser(description="Fine-tune SD v1.5 with LoRA")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.smoke)
    paths = get_paths(cfg["smoke"])
    setup_logging(paths, "train_lora")
    seed_everything(cfg["seed"])
    logging.info("Config:\n%s", yaml.safe_dump({"sd": cfg["sd"], "lora": cfg["lora"]}, sort_keys=False))
    lc, sd = cfg["lora"], cfg["sd"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and lc["mixed_precision"] == "fp16"
    weight_dtype = torch.float16 if use_amp else torch.float32
    out_dir = Path(paths["outputs"]) / "lora"
    ckpt_dir, sample_dir = out_dir / "checkpoints", out_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    processed = ensure_processed(paths)

    load_kw = {"variant": sd["variant"]} if sd["variant"] else {}
    tokenizer = CLIPTokenizer.from_pretrained(sd["base_model_id"], subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(sd["base_model_id"], subfolder="text_encoder",
                                                 torch_dtype=weight_dtype, **load_kw).to(device)
    vae = AutoencoderKL.from_pretrained(sd["base_model_id"], subfolder="vae", torch_dtype=weight_dtype,
                                        **load_kw).to(device)
    unet = UNet2DConditionModel.from_pretrained(sd["base_model_id"], subfolder="unet",
                                                torch_dtype=weight_dtype,
                                                **load_kw).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(sd["base_model_id"], subfolder="scheduler")
    for module in (text_encoder, vae, unet):
        module.requires_grad_(False)
    text_encoder.eval()
    vae.eval()
    unet.add_adapter(LoraConfig(r=lc["rank"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                init_lora_weights="gaussian", target_modules=list(lc["target_modules"])))
    cast_training_params(unet, dtype=torch.float32)
    if lc["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    logging.info("LoRA trainable params: %.2f M (UNet total %.1f M)",
                 sum(p.numel() for p in lora_params) / 1e6, sum(p.numel() for p in unet.parameters()) / 1e6)

    dataset = LoraDataset(processed, cfg, tokenizer)
    loader = DataLoader(dataset, batch_size=lc["train_batch_size"], shuffle=True, drop_last=True,
                        num_workers=lc["num_workers"], pin_memory=device == "cuda",
                        persistent_workers=lc["num_workers"] > 0)
    optimizer = torch.optim.AdamW(lora_params, lr=lc["learning_rate"], betas=(0.9, 0.999),
                                  weight_decay=lc["adam_weight_decay"], eps=1e-8)
    lr_scheduler = get_scheduler(lc["lr_scheduler"], optimizer=optimizer,
                                 num_warmup_steps=lc["lr_warmup_steps"],
                                 num_training_steps=lc["max_train_steps"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    global_step = 0
    dirs = _step_dirs(ckpt_dir)
    if dirs:
        set_peft_model_state_dict(unet, load_file(str(dirs[-1] / "lora.safetensors"), device=device))
        cast_training_params(unet, dtype=torch.float32)
        state = torch.load(dirs[-1] / "state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        lr_scheduler.load_state_dict(state["lr_scheduler"])
        scaler.load_state_dict(state["scaler"])
        _set_rng_state(state["rng"])
        global_step = state["step"]
        logging.info("Resumed from step %d", global_step)
    if global_step >= lc["max_train_steps"]:
        logging.info("Training already complete (%d steps); nothing to train.", global_step)
        export_lora(unet, paths["weights"])
        return

    components = (tokenizer, text_encoder, vae, unet, noise_scheduler)
    scaling = vae.config.scaling_factor
    unet.train()
    micro, losses, t_last = 0, [], time.perf_counter()
    while global_step < lc["max_train_steps"]:
        for batch in loader:
            pixels = batch["pixel_values"].to(device, dtype=weight_dtype)
            ids = batch["input_ids"].to(device)
            with torch.no_grad():
                latents = vae.encode(pixels).latent_dist.sample() * scaling
                cond = text_encoder(ids)[0]
            noise = torch.randn_like(latents)
            t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.size(0),),
                              device=device)
            noisy = noise_scheduler.add_noise(latents, noise, t)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                pred = unet(noisy, t, cond).sample
            loss = F.mse_loss(pred.float(), noise.float()) / lc["grad_accum_steps"]
            scaler.scale(loss).backward()
            losses.append(loss.item() * lc["grad_accum_steps"])
            micro += 1
            if micro % lc["grad_accum_steps"]:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, lc["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % lc["log_every_steps"] == 0:
                now = time.perf_counter()
                logging.info("step %d loss %.4f lr %.2e sec/step %.2f", global_step, float(np.mean(losses)),
                             lr_scheduler.get_last_lr()[0], (now - t_last) / lc["log_every_steps"])
                losses, t_last = [], now
            if global_step % lc["validation_every_steps"] == 0 or global_step == lc["max_train_steps"]:
                _validate(cfg, global_step, components, sample_dir, device, use_amp)
            if global_step % lc["ckpt_every_steps"] == 0 or global_step == lc["max_train_steps"]:
                step_dir = ckpt_dir / f"step_{global_step:04d}"
                step_dir.mkdir(parents=True, exist_ok=True)
                save_file(get_peft_model_state_dict(unet), str(step_dir / "lora.safetensors"))
                torch.save({"optimizer": optimizer.state_dict(), "lr_scheduler": lr_scheduler.state_dict(),
                            "scaler": scaler.state_dict(), "step": global_step, "rng": _rng_state()},
                           step_dir / "state.pt")
                for old in _step_dirs(ckpt_dir)[:-lc["keep_last_ckpts"]]:
                    shutil.rmtree(old)
                export_lora(unet, paths["weights"])
                logging.info("Checkpoint saved at step %d", global_step)
                if device == "cuda":
                    logging.info("Peak VRAM: %.2f GB", torch.cuda.max_memory_allocated() / 1e9)
            if global_step >= lc["max_train_steps"]:
                break

    out = export_lora(unet, paths["weights"])
    logging.info("Exported LoRA weights to %s", out)


if __name__ == "__main__":
    main()
