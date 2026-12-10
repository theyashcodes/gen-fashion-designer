"""Train cDCGAN-128 with hinge + matching-aware loss, DiffAugment, checkpointing and resume."""
import argparse
import logging
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.config import load_config, seed_everything
from src.data import GanDataset, load_metadata
from src.gan import Discriminator, Generator, TextEncoder, count_params, diff_augment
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


def _latest(ckpt_dir: Path) -> Path | None:
    ckpts = sorted(ckpt_dir.glob("epoch_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    return ckpts[-1] if ckpts else None


def export_generator(gen: Generator, cfg: dict, weights_dir: Path) -> Path:
    """Write weights/gan/generator.pt with state dict and architecture config."""
    out = Path(weights_dir) / "gan" / "generator.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    g = cfg["gan"]
    torch.save({"state_dict": gen.state_dict(),
                "config": {"z_dim": g["z_dim"], "text_dim": g["text_dim"], "cond_dim": g["cond_dim"]},
                "text_model_id": cfg["text_encoder"]["model_id"], "image_size": g["image_size"]}, out)
    return out


def main(argv: list[str] | None = None) -> None:
    """Train the GAN from configs/config.yaml."""
    parser = argparse.ArgumentParser(description="Train cDCGAN-128")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.smoke)
    paths = get_paths(cfg["smoke"])
    setup_logging(paths, "train_gan")
    seed_everything(cfg["seed"])
    logging.info("Config:\n%s", yaml.safe_dump(cfg["gan"], sort_keys=False))
    g = cfg["gan"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(paths["outputs"]) / "gan"
    ckpt_dir, sample_dir = out_dir / "checkpoints", out_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    processed = ensure_processed(paths)
    text_encoder = TextEncoder(cfg["text_encoder"]["model_id"], device, cfg["text_encoder"]["max_length"])
    dataset = GanDataset(processed, Path(paths["outputs"]) / "cache", cfg, text_encoder)
    loader = DataLoader(dataset, batch_size=g["batch_size"], shuffle=True, drop_last=True,
                        num_workers=g["num_workers"], pin_memory=device == "cuda",
                        persistent_workers=g["num_workers"] > 0)

    gen = Generator(g["z_dim"], g["text_dim"], g["cond_dim"]).to(device)
    disc = Discriminator(g["text_dim"]).to(device)
    logging.info("Generator params: %.2f M, discriminator params: %.2f M",
                 count_params(gen) / 1e6, count_params(disc) / 1e6)
    opt_g = torch.optim.Adam(gen.parameters(), lr=g["lr_g"], betas=tuple(g["betas"]))
    opt_d = torch.optim.Adam(disc.parameters(), lr=g["lr_d"], betas=tuple(g["betas"]))

    start_epoch = 0
    latest = _latest(ckpt_dir)
    if latest is not None:
        state = torch.load(latest, map_location=device, weights_only=False)
        gen.load_state_dict(state["G"])
        disc.load_state_dict(state["D"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        _set_rng_state(state["rng"])
        start_epoch = state["epoch"]
        logging.info("Resumed from epoch %d", start_epoch)
    if start_epoch >= g["epochs"]:
        logging.info("Training already complete (%d epochs); nothing to train.", start_epoch)
        export_generator(gen, cfg, paths["weights"])
        return

    val_caps = load_metadata(processed, "val")["caption"].tolist()
    fixed_caps = (val_caps * (16 // max(len(val_caps), 1) + 1))[:16]
    fixed_e = text_encoder.encode(fixed_caps)
    fixed_z = torch.randn(16, g["z_dim"], generator=torch.Generator().manual_seed(0)).to(device)
    policy, mw = g["diffaug_policy"], g["mismatch_weight"]

    for epoch in range(start_epoch + 1, g["epochs"] + 1):
        gen.train()
        disc.train()
        for it, (x, e) in enumerate(loader, start=1):
            x, e = x.to(device, non_blocking=True), e.to(device, non_blocking=True)
            z = torch.randn(x.size(0), g["z_dim"], device=device)
            fake = gen(z, e)
            d_real = disc(diff_augment(x, policy), e)
            d_fake = disc(diff_augment(fake.detach(), policy), e)
            d_wrong = disc(diff_augment(x, policy), e.roll(1, dims=0))
            loss_d = (F.relu(1 - d_real).mean() + mw * F.relu(1 + d_fake).mean()
                      + mw * F.relu(1 + d_wrong).mean())
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            loss_g = -disc(diff_augment(fake, policy), e).mean()
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            if it % g["log_every_iters"] == 0:
                logging.info("epoch %d iter %d L_D %.4f L_G %.4f D(real) %.3f D(fake) %.3f", epoch, it,
                             loss_d.item(), loss_g.item(), d_real.mean().item(), d_fake.mean().item())

        if epoch % g["sample_every_epochs"] == 0 or epoch == g["epochs"]:
            gen.eval()
            with torch.no_grad():
                samples = gen(fixed_z, fixed_e)
            save_image(samples, sample_dir / f"epoch_{epoch:03d}.png", nrow=4, normalize=True,
                       value_range=(-1, 1))
        if epoch % g["ckpt_every_epochs"] == 0 or epoch == g["epochs"]:
            torch.save({"G": gen.state_dict(), "D": disc.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "epoch": epoch, "rng": _rng_state()},
                       ckpt_dir / f"epoch_{epoch:03d}.pt")
            for old in sorted(ckpt_dir.glob("epoch_*.pt"))[:-g["keep_last_ckpts"]]:
                old.unlink()
            export_generator(gen, cfg, paths["weights"])
            logging.info("Checkpoint saved at epoch %d", epoch)
        if device == "cuda" and epoch == start_epoch + 1:
            logging.info("Peak VRAM: %.2f GB", torch.cuda.max_memory_allocated() / 1e9)

    out = export_generator(gen, cfg, paths["weights"])
    logging.info("Exported generator to %s", out)


if __name__ == "__main__":
    main()
