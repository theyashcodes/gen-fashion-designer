"""Evaluation: FID, KID, CLIP score, latency, VRAM, parameter counts, comparison table and grids."""
import argparse
import datetime
import gc
import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.multimodal.clip_score import CLIPScore

from src.config import load_config, seed_everything
from src.data import load_metadata
from src.gan import Discriminator, count_params
from src.generate import MODEL_ORDER, FashionGenerator
from src.paths import ensure_processed, get_paths, setup_logging

LABELS = {"gan": "GAN (cDCGAN-128)", "sd_base": "SD v1.5 base", "sd_lora": "SD v1.5 + LoRA (ours)"}
EVAL_ORDER = ["gan", "sd_base", "sd_lora"]
HEADER = ("| Model | Resolution | FID (V) | KID x 1000 (V) | CLIP score (V) | CLIP score (P) "
          "| Seconds per image (T4) | Peak VRAM (GB) | Trainable params |\n"
          "|---|---|---|---|---|---|---|---|---|\n")


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _generate_sets(gen, model, cfg, val, img_dir) -> None:
    """Generate validation (V) and fixed prompt (P) images, skipping files that already exist."""
    ev = cfg["eval"]
    jobs = [(f"val_{i}.png", cap, ev["seed"] + i) for i, cap in enumerate(val["caption"])]
    jobs += [(f"prompt_{pid}_seed_{s}.png", cfg["prompts"][pid], s)
             for pid in cfg["prompts"] for s in ev["prompt_seeds"]]
    todo = [j for j in jobs if not (img_dir / j[0]).exists()]
    logging.info("%s: %d images to generate (%d already present)", model, len(todo), len(jobs) - len(todo))
    for k in range(0, len(todo), ev["batch_size"]):
        batch = todo[k:k + ev["batch_size"]]
        images = gen.generate_batch([b[1] for b in batch], [b[2] for b in batch], model, ev["steps"],
                                    ev["guidance_scale"])
        for (name, _, _), img in zip(batch, images):
            img.save(img_dir / name)


def _latency(gen, model, cfg) -> tuple:
    """Mean and std seconds per image for prompt 1, after one warm-up call."""
    ev = cfg["eval"]
    gen.generate(cfg["prompts"][1], model=model, seed=0, n=1, steps=ev["steps"],
                 guidance=ev["guidance_scale"])
    times = [gen.generate(cfg["prompts"][1], model=model, seed=s, n=1, steps=ev["steps"],
                          guidance=ev["guidance_scale"])["seconds"] for s in range(ev["latency_runs"])]
    return float(np.mean(times)), float(np.std(times))


def _to_tensor(paths: list) -> torch.Tensor:
    return torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1)
                        for p in paths])


def _metrics(cfg, real_paths, val_caps, models, img_root, device) -> dict:
    """FID, KID and CLIP score per model from saved images."""
    ev = cfg["eval"]
    fid = FrechetInceptionDistance(feature=ev["fid_feature"], normalize=True,
                                   reset_real_features=False).to(device)
    kid = KernelInceptionDistance(feature=ev["fid_feature"], subset_size=ev["kid_subset_size"],
                                  subsets=ev["kid_subsets"], normalize=True,
                                  reset_real_features=False).to(device)
    clip = CLIPScore(model_name_or_path=ev["clip_model"]).to(device)
    chunk = 50
    for k in range(0, len(real_paths), chunk):
        x = _to_tensor(real_paths[k:k + chunk]).float().div(255).to(device)
        fid.update(x, real=True)
        kid.update(x, real=True)
    prompt_jobs = [(pid, s) for pid in cfg["prompts"] for s in ev["prompt_seeds"]]
    out = {}
    for model in models:
        fid.reset()
        kid.reset()
        fake = [img_root / model / f"val_{i}.png" for i in range(len(real_paths))]
        clip.reset()
        for k in range(0, len(fake), chunk):
            x = _to_tensor(fake[k:k + chunk])
            fid.update(x.float().div(255).to(device), real=False)
            kid.update(x.float().div(255).to(device), real=False)
            clip.update(x.to(device), val_caps[k:k + chunk])
        kid_mean, kid_std = kid.compute()
        res = {"fid": float(fid.compute()), "kid_mean": float(kid_mean) * 1000,
               "kid_std": float(kid_std) * 1000,
               "clip_val": float(clip.compute())}
        clip.reset()
        x = _to_tensor([img_root / model / f"prompt_{p}_seed_{s}.png" for p, s in prompt_jobs])
        clip.update(x.to(device), [cfg["prompts"][p] for p, _ in prompt_jobs])
        res["clip_prompts"] = float(clip.compute())
        out[model] = res
        logging.info("%s metrics: %s", model, res)
    return out


def _tile(path: Path, size: int = 256) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)


def _grid(rows: list, headers: list, row_labels: list, out_path: Path, size: int = 256) -> None:
    """rows: list of lists of image paths. Writes a labelled grid."""
    margin, top = 60, 24
    grid = Image.new("RGB", (margin + size * len(headers), top + size * len(rows)), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    for c, head in enumerate(headers):
        draw.text((margin + c * size + 4, 6), head, fill=(0, 0, 0))
    for r, (label, paths) in enumerate(zip(row_labels, rows)):
        draw.text((6, top + r * size + size // 2), label, fill=(0, 0, 0))
        for c, p in enumerate(paths):
            grid.paste(_tile(p, size), (margin + c * size, top + r * size))
    grid.save(out_path)


def _write_grids(cfg, models, img_root, val, processed, eval_dir) -> None:
    seeds = cfg["eval"]["grid_seeds"]
    headers = [f"{m} seed {s}" for m in models for s in seeds]
    for ids, name in ((range(1, 9), "grid_prompts_1-8.png"), (range(9, 16), "grid_prompts_9-15.png")):
        ids = [i for i in ids if i in cfg["prompts"]]
        rows = [[img_root / m / f"prompt_{i}_seed_{s}.png" for m in models for s in seeds] for i in ids]
        _grid(rows, headers, [f"P{i}" for i in ids], eval_dir / name)
    rng = np.random.default_rng(cfg["seed"])
    picks = sorted(rng.choice(len(val), size=min(8, len(val)), replace=False).tolist())
    rows = [[processed / "images" / val["file_name"][i]] + [img_root / m / f"val_{i}.png" for m in models]
            for i in picks]
    _grid(rows, ["real"] + list(models), [f"V{i}" for i in picks], eval_dir / "grid_val_samples.png")


def _fmt_params(n: int) -> str:
    return "0" if n == 0 else f"{n / 1e6:.1f} M"


def _write_results(cfg, rows: list, eval_dir: Path) -> None:
    lines = [HEADER]
    for r in rows:
        lines.append(f"| {LABELS[r['model']]} | {r['resolution']} | {r['fid']:.2f} | "
                     f"{r['kid_mean']:.2f} +/- {r['kid_std']:.2f} | {r['clip_val']:.2f} | "
                     f"{r['clip_prompts']:.2f} | {r['sec_per_image']:.2f} | {r['peak_vram_gb']:.2f} | "
                     f"{_fmt_params(r['trainable_params'])} |\n")
    (eval_dir / "results.md").write_text("".join(lines), encoding="utf-8")
    ev = cfg["eval"]
    meta = {"gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "date": datetime.date.today().isoformat(), "num_val_images": ev["num_val_images"],
            "seed": ev["seed"],
            "steps": ev["steps"], "guidance": ev["guidance_scale"]}
    (eval_dir / "results.json").write_text(json.dumps({"results": rows, "meta": meta}, indent=2),
                                           encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Evaluate the requested models and write results and grids to <outputs>/eval."""
    parser = argparse.ArgumentParser(description="Evaluate gan, sd_base and sd_lora")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.smoke)
    paths = get_paths(cfg["smoke"])
    setup_logging(paths, "evaluate")
    seed_everything(cfg["seed"])
    logging.info("Config:\n%s", yaml.safe_dump(cfg["eval"], sort_keys=False))
    requested = args.models or cfg["eval"]["models"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_dir = Path(paths["outputs"]) / "eval"
    img_root = eval_dir / "images"
    processed = ensure_processed(paths)
    val = load_metadata(processed, "val").head(cfg["eval"]["num_val_images"])

    info, done = {}, []
    for group in (["gan"], ["sd_base", "sd_lora"]):
        wanted = [m for m in group if m in requested]
        if not wanted:
            continue
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        gen = FashionGenerator(cfg, load_sd=group[0] != "gan", load_gan=group[0] == "gan",
                               safety_checker=False)
        for model in wanted:
            if model not in gen.available_models:
                logging.warning("Skipping %s: weights not found.", model)
                continue
            (img_root / model).mkdir(parents=True, exist_ok=True)
            _generate_sets(gen, model, cfg, val, img_root / model)
            mean_s, std_s = _latency(gen, model, cfg)
            if model == "gan":
                params = count_params(gen.gan) + count_params(Discriminator(cfg["gan"]["text_dim"]))
                res = cfg["gan"]["image_size"]
            else:
                params = (sum(p.numel() for n, p in gen.pipe.unet.named_parameters() if "lora" in n)
                          if model == "sd_lora" else 0)
                res = cfg["sd"]["resolution"]
            vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            info[model] = {"model": model, "resolution": res, "sec_per_image": mean_s, "sec_std": std_s,
                           "peak_vram_gb": vram, "trainable_params": int(params)}
            done.append(model)
            logging.info("%s latency %.3f +/- %.3f s, peak VRAM %.2f GB", model, mean_s, std_s, vram)
        del gen
        _free()

    models = [m for m in EVAL_ORDER if m in done]
    if not models:
        raise FileNotFoundError("No model weights found to evaluate. Train the models first.")
    real_paths = [processed / "images" / f for f in val["file_name"]]
    metrics = _metrics(cfg, real_paths, val["caption"].tolist(), models, img_root, device)
    rows = [{**info[m], **metrics[m]} for m in models]
    _write_results(cfg, rows, eval_dir)
    _write_grids(cfg, models, img_root, val, processed, eval_dir)
    logging.info("Wrote results and grids to %s", eval_dir)
    logging.info("\n%s", (eval_dir / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
