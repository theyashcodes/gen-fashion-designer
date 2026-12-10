"""Data pipeline: raw DeepFashion-MultiModal to processed image-caption pairs, plus datasets."""
import argparse
import hashlib
import json
import logging
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from src.config import load_config, seed_everything
from src.paths import get_paths, setup_logging

COLUMNS = ["file_name", "caption", "split", "garment", "colour"]


def pad_to_square(img: Image.Image, colour=(255, 255, 255)) -> Image.Image:
    """Pad an RGB image to a centred square of side max(w, h)."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), tuple(colour))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def srgb_to_lab(arr: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 255] with shape [..., 3] to CIELAB (D65)."""
    rgb = np.asarray(arr, dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    eps = 216 / 24389
    f = np.where(xyz > eps, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    lab_l = 116 * f[..., 1] - 16
    lab_a = 500 * (f[..., 0] - f[..., 1])
    lab_b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([lab_l, lab_a, lab_b], axis=-1)


def name_colour(rgb_pixels: np.ndarray, palette: dict) -> str:
    """Name the median colour of [N, 3] RGB pixels by nearest palette entry in Lab (delta E 1976)."""
    median_lab = np.median(srgb_to_lab(np.asarray(rgb_pixels).reshape(-1, 3)), axis=0)
    names = list(palette)
    palette_lab = srgb_to_lab(np.array([palette[n] for n in names]))
    return names[int(np.argmin(np.linalg.norm(palette_lab - median_lab, axis=1)))]


def garment_and_colour(mask: np.ndarray, image: np.ndarray, cfg: dict):
    """Return (garment_word, colour) for the largest garment region in the parsing mask, or None."""
    labels = cfg["data"]["garment_labels"]
    counts = {label: int((mask == label).sum()) for label in labels}
    best = max(counts, key=counts.get)
    if counts[best] == 0:
        return None
    return labels[best], name_colour(image[mask == best], cfg["data"]["palette"])


def clean_caption(text: str) -> str:
    """Drop non-ASCII characters and collapse whitespace."""
    return re.sub(r"\s+", " ", text.encode("ascii", "ignore").decode("ascii")).strip()


def build_caption(colour: str, garment: str, text: str) -> str:
    """Final caption: '<colour> <garment>, <cleaned description>'."""
    return f"{colour} {garment}, {clean_caption(text)}"


def assign_splits(file_names: list, val_size: int, seed: int) -> list:
    """Seeded split over sorted file names; returns 'train' or 'val' per name in sorted order."""
    rng = np.random.default_rng(seed)
    val_idx = set(rng.choice(len(file_names), size=min(val_size, len(file_names)), replace=False).tolist())
    return ["val" if i in val_idx else "train" for i in range(len(file_names))]


def _find_raw_parts(raw_dir: Path):
    """Locate image folder, mask folder and captions JSON in raw_dir (README names the masks 'parsing')."""
    image_dir = next((raw_dir / d for d in ("images", "image") if (raw_dir / d).is_dir()), None)
    mask_dir = next((raw_dir / d for d in ("segm", "parsing") if (raw_dir / d).is_dir()), None)
    captions = raw_dir / "captions.json"
    if not captions.exists():
        jsons = sorted(raw_dir.glob("*.json"))
        captions = jsons[0] if len(jsons) == 1 else None
    if image_dir is None or mask_dir is None or captions is None:
        raise FileNotFoundError(
            f"Raw data incomplete in {raw_dir}: need images/, segm/ (or parsing/) and captions.json. "
            "Run notebooks/01_prepare_data.ipynb first.")
    return image_dir, mask_dir, captions


def _index_rows(raw_dir: Path) -> list:
    """List (stem, image_path, mask_path, description) for full-body images with mask and caption."""
    image_dir, mask_dir, captions_path = _find_raw_parts(raw_dir)
    captions = json.loads(captions_path.read_text(encoding="utf-8"))
    n_images, masks = len(list(image_dir.glob("*.jpg"))), sorted(mask_dir.glob("*.png"))
    logging.info("Found %d images in %s, %d masks in %s, %d captions in %s", n_images, image_dir.name,
                 len(masks), mask_dir.name, len(captions), captions_path.name)
    if not n_images or not masks or not captions:
        raise FileNotFoundError(f"No images, masks or captions found under {raw_dir}. "
                                "Check that the zips were extracted (notebooks/01_prepare_data.ipynb).")
    rows = []
    for mask_path in masks:
        stem = mask_path.stem[:-5] if mask_path.stem.endswith("_segm") else mask_path.stem
        image_path = image_dir / f"{stem}.jpg"
        text = captions.get(f"{stem}.jpg", captions.get(stem))
        if image_path.exists() and text:
            rows.append((stem, str(image_path), str(mask_path), text))
    return rows


def _process_row(args):
    """Worker: tag, caption and resize one image. Returns a metadata dict, 'nogarment' or 'error'."""
    stem, image_path, mask_path, text, out_dir, cfg = args
    try:
        image = Image.open(image_path).convert("RGB")
        mask_img = Image.open(mask_path)
        if mask_img.size != image.size:
            mask_img = mask_img.resize(image.size, Image.NEAREST)
        mask = np.array(mask_img)
        if mask.ndim == 3:
            mask = mask[..., 0]
        tag = garment_and_colour(mask, np.array(image), cfg)
        if tag is None:
            return "nogarment"
        garment, colour = tag
        size = cfg["data"]["image_size"]
        square = pad_to_square(image, cfg["data"]["pad_colour"]).resize((size, size), Image.LANCZOS)
        square.save(Path(out_dir) / "images" / f"{stem}.jpg", quality=cfg["data"]["jpeg_quality"])
    except (OSError, ValueError):
        return "error"
    return {"file_name": f"{stem}.jpg", "caption": build_caption(colour, garment, text),
            "garment": garment, "colour": colour}


def _write_metadata(records: list, out_dir: Path, cfg: dict) -> pd.DataFrame:
    """Sort, split, write metadata.csv and stats.json."""
    df = pd.DataFrame(records).sort_values("file_name").reset_index(drop=True)
    df["split"] = assign_splits(df["file_name"].tolist(), cfg["data"]["val_size"], cfg["seed"])
    df = df[COLUMNS]
    df.to_csv(out_dir / "metadata.csv", index=False, encoding="utf-8", lineterminator="\n")
    stats = {"total": len(df), "split": df["split"].value_counts().to_dict(),
             "garment": df["garment"].value_counts().to_dict(),
             "colour": df["colour"].value_counts().to_dict()}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logging.info("Stats: %s", json.dumps(stats))
    logging.info("metadata.csv md5: %s", hashlib.md5((out_dir / "metadata.csv").read_bytes()).hexdigest())
    return df


def prepare(raw_dir: Path, processed_dir: Path, cfg: dict) -> pd.DataFrame:
    """Run DESIGN.md 3.4 steps 1 to 8."""
    rows = _index_rows(Path(raw_dir))
    logging.info("Indexed %d images with mask and caption", len(rows))
    if len(rows) < cfg["data"]["min_images_expected"]:
        raise ValueError(f"Only {len(rows)} usable raw images, expected at least "
                         f"{cfg['data']['min_images_expected']}. Check the raw download.")
    out_dir = Path(processed_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(*row, str(out_dir), cfg) for row in rows]
    records, skipped, no_garment = [], 0, 0
    with ProcessPoolExecutor() as pool:
        for result in tqdm(pool.map(_process_row, jobs, chunksize=32), total=len(jobs)):
            if result == "error":
                skipped += 1
            elif result == "nogarment":
                no_garment += 1
            else:
                records.append(result)
    logging.info("Skipped %d unreadable images, dropped %d without garment pixels", skipped, no_garment)
    if skipped > 0.02 * len(rows):
        raise RuntimeError(f"{skipped} of {len(rows)} images unreadable (over 2 percent); aborting.")
    return _write_metadata(records, out_dir, cfg)


def make_synthetic(processed_dir: Path, cfg: dict, n: int = 16) -> pd.DataFrame:
    """Write n synthetic solid-rectangle images in the processed layout (smoke tests only)."""
    out_dir = Path(processed_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    size = cfg["data"]["image_size"]
    colours = list(cfg["data"]["palette"])
    garments = list(cfg["data"]["garment_labels"].values())
    records = []
    for i in range(n):
        colour, garment = colours[i % len(colours)], garments[i % len(garments)]
        img = Image.new("RGB", (size, size), (255, 255, 255))
        img.paste(tuple(cfg["data"]["palette"][colour]), (size // 4, size // 8, 3 * size // 4, 7 * size // 8))
        name = f"synthetic_{i:03d}.jpg"
        img.save(out_dir / "images" / name, quality=cfg["data"]["jpeg_quality"])
        records.append({"file_name": name, "caption": f"{colour} {garment}, synthetic sample {i}",
                        "garment": garment, "colour": colour})
    return _write_metadata(records, out_dir, cfg)


def load_metadata(processed_dir: Path, split: str | None = None) -> pd.DataFrame:
    """Read metadata.csv, optionally filtered to one split."""
    df = pd.read_csv(Path(processed_dir) / "metadata.csv", encoding="utf-8")
    return df[df["split"] == split].reset_index(drop=True) if split else df


class GanDataset(Dataset):
    """Train images cached as uint8 [N, 3, 128, 128] with cached CLIP text embeddings."""

    def __init__(self, processed_dir: Path, cache_dir: Path, cfg: dict, text_encoder):
        meta = load_metadata(processed_dir, "train")
        size = cfg["gan"]["image_size"]
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        img_cache = cache_dir / f"gan_{size}_uint8.npy"
        emb_cache = cache_dir / "clip_b32_text.npy"
        images = np.load(img_cache) if img_cache.exists() else None
        if images is None or len(images) != len(meta):
            logging.info("Caching %d GAN images at %d px", len(meta), size)
            images = np.stack([
                np.array(Image.open(Path(processed_dir) / "images" / f).convert("RGB")
                         .resize((size, size), Image.BILINEAR)).transpose(2, 0, 1)
                for f in tqdm(meta["file_name"])])
            np.save(img_cache, images)
        embeds = np.load(emb_cache) if emb_cache.exists() else None
        if embeds is None or len(embeds) != len(meta):
            logging.info("Caching CLIP text embeddings for %d captions", len(meta))
            captions = meta["caption"].tolist()
            chunks = [text_encoder.encode(captions[i:i + 256]).cpu() for i in range(0, len(captions), 256)]
            embeds = torch.cat(chunks).numpy().astype(np.float16)
            np.save(emb_cache, embeds)
        self.images = torch.from_numpy(images)
        self.embeds = torch.from_numpy(embeds.astype(np.float32))
        self.captions = meta["caption"].tolist()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx].float() / 127.5 - 1.0
        if random.random() < 0.5:
            img = torch.flip(img, dims=[2])
        return img, self.embeds[idx]


class LoraDataset(Dataset):
    """Processed train JPEGs with flip, normalisation, caption dropout and SD tokenisation."""

    def __init__(self, processed_dir: Path, cfg: dict, tokenizer):
        self.meta = load_metadata(processed_dir, "train")
        self.dir = Path(processed_dir) / "images"
        self.res = cfg["sd"]["resolution"]
        self.tokenizer = tokenizer
        self.dropout = cfg["lora"]["caption_dropout"]
        self.hflip = cfg["lora"]["hflip_prob"]

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int) -> dict:
        row = self.meta.iloc[idx]
        img = Image.open(self.dir / row["file_name"]).convert("RGB")
        if img.size != (self.res, self.res):
            img = img.resize((self.res, self.res), Image.LANCZOS)
        if random.random() < self.hflip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        pixels = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 127.5 - 1.0
        caption = "" if random.random() < self.dropout else row["caption"]
        ids = self.tokenizer(caption, max_length=self.tokenizer.model_max_length, padding="max_length",
                             truncation=True, return_tensors="pt").input_ids[0]
        return {"pixel_values": pixels, "input_ids": ids}


def main(argv: list[str] | None = None) -> None:
    """CLI: prepare real data, or write synthetic smoke data."""
    parser = argparse.ArgumentParser(description="Prepare DeepFashion-MultiModal data")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--raw", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.smoke)
    paths = get_paths(cfg["smoke"])
    setup_logging(paths, "data")
    seed_everything(cfg["seed"])
    out = args.out or paths["processed"]
    if args.synthetic:
        df = make_synthetic(out, cfg)
    else:
        try:
            df = prepare(args.raw or paths["raw"], out, cfg)
        except (FileNotFoundError, ValueError, RuntimeError) as err:
            logging.error("%s", err)
            raise SystemExit(1) from None
    logging.info("Wrote %d rows to %s", len(df), Path(out) / "metadata.csv")


if __name__ == "__main__":
    main()
