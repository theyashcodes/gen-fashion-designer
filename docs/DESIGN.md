# Design Document: Generative Fashion Designer

This document is the complete technical specification. The developer implements exactly what is written here. Requirements come from `docs/PRD.md`, metrics from `docs/EVALUATION.md`, coding rules from `docs/rules.md`, and build order from `docs/TASKS.md`.

---

## 1. Key Decisions and Justification

| Decision | Choice | Why | Rejected alternatives |
|---|---|---|---|
| Main generator | Stable Diffusion v1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`, fp16 variant) + LoRA on UNet attention | 860 M UNet fits LoRA training in about 10 GB at 512 px with fp16 and gradient checkpointing on a T4. Mature tooling (Diffusers, PEFT). Not gated, no token needed. | SDXL (needs more than 16 GB to train at 1024 px). SD-Turbo / SDXL-Turbo (adversarially distilled; standard noise-prediction fine-tuning degrades it, and the licence is non-commercial research too). SD 2.1 (v-prediction, weaker community tooling, no gain here). Full fine-tune (does not fit VRAM). DreamBooth (meant for one subject, not a domain). |
| GAN component | cDCGAN-128: DCGAN generator conditioned on CLIP ViT-B/32 text embeddings, spectrally normalised projection discriminator, hinge loss, matching-aware loss, DiffAugment | Satisfies the synopsis; trainable from scratch in about 1.5 h; stabilisers are each a few lines and well cited. 128 px is the largest size a plain DCGAN trains reliably in that budget. | StyleGAN2 (days of training). AttnGAN / DF-GAN (complex, long training). 64 px DCGAN (too blurry to be a useful comparison). |
| Text encoder for GAN | `openai/clip-vit-base-patch32` text tower, 512-d projected embedding, L2-normalised, precomputed once | Joint image-text space gives semantically meaningful conditioning; small (63 M text params). | Sentence-transformers (not aligned with images). SD's CLIP ViT-L/14 (larger, and the eval CLIP is also ViT-L/14, which would bias the GAN's CLIP score). |
| Dataset | DeepFashion-MultiModal, 12,701 full-body images with parsing masks and captions | Only DeepFashion family member with natural-language captions. Parsing masks let us add colour and garment tags that the captions lack. | DeepFashion2 (no captions; kept as documented fallback). |
| Caption enrichment | Prepend "`<colour> <garment>, `" extracted from the parsing mask | DeepFashion-MultiModal captions describe shape, fabric and pattern but not colour; test prompts are colour-heavy. Zero training cost. | BLIP re-captioning (adds a model and about 1 h of GPU time). |
| Sampler | DPM-Solver++ (2nd order multistep), 25 steps | Quality similar to 50-step DDIM at half the latency; meets NFR-1. | DDIM 50 (2x slower), Euler a (non-deterministic feel across step counts). |
| Metrics | KID (primary distribution metric), FID (reported), CLIP score (alignment) | KID is unbiased at 500 samples; FID is expected by examiners. | IS (not meaningful for single-domain data). |
| UI | Gradio 5 Blocks | Share link on Kaggle and Colab in one line; no frontend build. | FastAPI + React (stretch option only, see section 9.4). |
| Primary compute | Kaggle (T4, 30 GPU-hours per week, 12 h sessions); Colab supported identically | More stable sessions than Colab free tier. | Paid GPUs (out of budget). |

Output format note: DeepFashion-MultiModal images show a model wearing the garment in a studio setting, so generated design concepts are full-body "worn" renders on a light background. This is stated in the report as a deliberate scope choice (it shows fit and silhouette).

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph DATA["Data pipeline (src/data.py)"]
        R[DeepFashion-MultiModal raw<br/>images, segm masks, captions.json] --> F[Filter: has mask + caption]
        F --> T[Garment + colour tagging<br/>from parsing mask]
        T --> C[Caption builder<br/>colour garment, cleaned text]
        F --> P[Pad to square white<br/>resize 512, JPEG q95]
        C --> M[metadata.csv<br/>train 12,201 / val 500]
        P --> M
    end

    subgraph TRAIN["Training (Kaggle / Colab T4)"]
        M --> G1[src/train_gan.py<br/>cDCGAN-128]
        M --> L1[src/train_lora.py<br/>SD v1.5 + LoRA r16]
        CLIPB[CLIP ViT-B/32 text encoder] --> G1
        G1 --> GW[(weights/gan/generator.pt)]
        L1 --> LW[(weights/lora/pytorch_lora_weights.safetensors)]
    end

    subgraph INFER["Inference (src/generate.py)"]
        GW --> GEN[generate prompt, model, seed, n, steps, guidance]
        LW --> GEN
        SD[SD v1.5 base from Hugging Face Hub] --> GEN
        CLIPB --> GEN
    end

    GEN --> APP[app/app.py<br/>Gradio UI, share link]
    GEN --> EV[src/evaluate.py<br/>FID, KID, CLIP score, grids]
    M --> EV
    EV --> RES[(outputs/eval/results.md, results.json, grids)]
```

Module responsibilities:

| Module | Responsibility |
|---|---|
| `src/config.py` | Load `configs/config.yaml`, deep-merge `configs/smoke.yaml` when smoke mode is on, seed everything |
| `src/paths.py` | Detect environment (kaggle, colab, local, smoke) and resolve every directory |
| `src/data.py` | Raw-to-processed pipeline, colour and garment tagging, synthetic smoke data, PyTorch datasets |
| `src/gan.py` | Text encoder wrapper, Generator, Discriminator, DiffAugment |
| `src/train_gan.py` | GAN training loop, sampling, checkpoint and resume, export |
| `src/train_lora.py` | LoRA training loop, validation images, checkpoint and resume, export |
| `src/generate.py` | Model loading and a single `generate()` API used by app and evaluation |
| `src/evaluate.py` | Metric computation, comparison table, qualitative grids, latency |
| `app/app.py` | Gradio Blocks UI |

---

## 3. Data Pipeline

### 3.1 Source and access

- Repository: `https://github.com/yumingj/DeepFashion-MultiModal`. The README lists Google Drive links for each component.
- Files used: `image.zip` (full image set, 750 x 1101 JPEG), `segm.zip` (human parsing masks, 12,701 PNG files), `textual descriptions` (`captions.json`, maps image file name to an English description).
- Not used: keypoints, densepose, label files for shape/fabric/colour attributes.
- Licence: non-commercial research only; the user agrees to the DeepFashion terms by downloading. Record this in README and app footer.
- Download: `gdown` with the Drive file IDs from the README, executed in `notebooks/01_prepare_data.ipynb`. If `gdown` hits a quota error, download manually in a browser and upload the three files as a private Kaggle dataset named `gfd-raw`.

### 3.2 Expected raw layout (after unzip)

```
<raw_dir>/
  images/<stem>.jpg            e.g. MEN-Denim-id_00000080-01_7_additional.jpg
  segm/<stem>_segm.png
  captions.json                {"<stem>.jpg": "The lady wears a short-sleeve T-shirt with ..."}
```

The developer must verify file naming and the parsing label legend against the repository README in TASKS Phase 2. If they differ, adapt `src/data.py` mapping only and note the change in the change log at the end of this file.

### 3.3 Parsing label legend (from the DeepFashion-MultiModal README)

`0 background, 1 top, 2 outer, 3 skirt, 4 dress, 5 pants, 6 leggings, 7 headwear, 8 eyeglass, 9 neckwear, 10 belt, 11 footwear, 12 bag, 13 hair, 14 face, 15 skin, 16 ring, 17 wrist wearing, 18 socks, 19 gloves, 20 necklace, 21 rompers, 22 earrings, 23 tie`

Garment classes used and their caption word:

| Label | Class | Caption word |
|---|---|---|
| 1 | top | top |
| 2 | outer | jacket |
| 3 | skirt | skirt |
| 4 | dress | dress |
| 5 | pants | pants |
| 6 | leggings | leggings |
| 21 | rompers | jumpsuit |

### 3.4 Processing steps (`python -m src.data`)

1. **Index:** list `segm/*_segm.png`; stem = name without `_segm.png`. Keep a row only if `images/<stem>.jpg` exists and `captions.json` has key `<stem>.jpg`. Sort rows by stem. Assert count is at least `data.min_images_expected` (12,000).
2. **Garment tag:** load the mask as a uint8 array (`Image.open(...)` then `np.array`; if mode is RGB, take channel 0). If mask size differs from the image size, resize the mask with NEAREST. Garment = the garment class (table above) with the largest pixel count. Drop the row if all garment counts are 0.
3. **Colour tag:** take image pixels where mask equals the garment label; convert sRGB to CIELAB with the numpy formula (D65, implemented in `src/data.py`, about 15 lines, no new dependency); take the per-channel median; pick the nearest palette colour by Euclidean distance in Lab (delta E 1976).
   Palette (RGB), defined in config:
   `black (20,20,20), white (245,245,245), grey (128,128,128), red (190,30,45), pink (235,150,180), orange (235,125,40), yellow (240,205,60), green (50,130,70), blue (45,85,185), navy (30,40,85), purple (115,60,145), brown (115,75,45), beige (215,195,160)`
4. **Caption:** `clean` = description with non-ASCII characters removed and whitespace collapsed. Final caption = `f"{colour} {garment_word}, {clean}"`, for example `blue jacket, The lady wears a long-sleeve jacket with solid color patterns...`. Truncation to 77 tokens happens at tokenisation time; the tag comes first so it always survives.
5. **Image:** open RGB, pad to a square of side `max(w, h)` with `data.pad_colour` (255,255,255) centred, resize to `data.image_size` (512) with LANCZOS, save as `<processed_dir>/images/<stem>.jpg` at quality 95.
6. **Split:** `rng = numpy.random.default_rng(42)`; choose `data.val_size` (500) indices without replacement from the sorted rows; those get `split=val`, the rest `split=train`.
7. **Write** `<processed_dir>/metadata.csv` with columns `file_name,caption,split,garment,colour`, sorted by `file_name`, UTF-8, no index.
8. **Report:** log counts per split, per garment and per colour; write `<processed_dir>/stats.json` with the same counts.

Steps 2 to 5 run in `concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count())`. Expected runtime: about 8 to 12 minutes on Kaggle CPU (4 cores). Expected output size: about 0.6 GB.

### 3.5 Train and validation split

| Split | Count | Used for |
|---|---|---|
| train | 12,201 (exact count depends on drops in step 2; logged) | GAN and LoRA training |
| val | 500 | FID, KID, CLIP score (captions as prompts, images as real reference) |

### 3.6 Model-specific loading

- **GAN:** `GanDataset` loads all train images once, resizes 512 to 128 (BILINEAR with antialias), and caches a uint8 array `[N, 3, 128, 128]` to `<outputs_dir>/cache/gan_128_uint8.npy` (about 0.6 GB). CLIP ViT-B/32 text embeddings of all train captions are cached as float16 to `<outputs_dir>/cache/clip_b32_text.npy` (`[N, 512]`). Augmentation: random horizontal flip p=0.5. Pixel range [-1, 1].
- **LoRA:** `LoraDataset` reads JPEGs from disk per item, applies random horizontal flip p=0.5, `ToTensor`, `Normalize([0.5],[0.5])`, and tokenises the caption with the SD tokenizer (`max_length=77`, padding `max_length`, truncation). With probability `lora.caption_dropout` (0.1) the caption is replaced by an empty string.

### 3.7 Synthetic smoke data

`python -m src.data --synthetic` writes 16 images (`data.image_size` from smoke config, 64 px) of a solid-colour rectangle on white, captions like `red dress, synthetic sample 3`, 12 train and 4 val rows, in the same layout as real processed data. Used only by tests and `--smoke` runs.

---

## 4. Model Architectures

### 4.1 cDCGAN-128 (`src/gan.py`)

**Text conditioning**

`TextEncoder`: `CLIPTokenizer` + `CLIPTextModelWithProjection` from `openai/clip-vit-base-patch32`, frozen, eval mode. `encode(list[str]) -> Tensor[B, 512]` returns `text_embeds` L2-normalised.

**Generator** (about 15.4 M parameters)

| Layer | Output shape |
|---|---|
| Text projection: Linear(512, 128) + LeakyReLU(0.2) gives c | 128 |
| Concat [z (128, N(0, I)), c] | 256 |
| Linear(256, 1024 x 4 x 4) + BatchNorm1d + ReLU, reshape | 1024 x 4 x 4 |
| ConvTranspose2d(1024, 512, 4, 2, 1) + BN + ReLU | 512 x 8 x 8 |
| ConvTranspose2d(512, 256, 4, 2, 1) + BN + ReLU | 256 x 16 x 16 |
| ConvTranspose2d(256, 128, 4, 2, 1) + BN + ReLU | 128 x 32 x 32 |
| ConvTranspose2d(128, 64, 4, 2, 1) + BN + ReLU | 64 x 64 x 64 |
| ConvTranspose2d(64, 32, 4, 2, 1) + BN + ReLU | 32 x 128 x 128 |
| Conv2d(32, 3, 3, 1, 1) + Tanh | 3 x 128 x 128 |

Weights initialised N(0, 0.02) for conv and linear, BN weight N(1, 0.02), bias 0 (DCGAN init).

**Discriminator** (about 11.7 M parameters, spectral norm on every Conv2d and Linear, no BatchNorm)

| Layer | Output shape |
|---|---|
| SN Conv2d(3, 64, 4, 2, 1) + LeakyReLU(0.2) | 64 x 64 x 64 |
| SN Conv2d(64, 128, 4, 2, 1) + LeakyReLU(0.2) | 128 x 32 x 32 |
| SN Conv2d(128, 256, 4, 2, 1) + LeakyReLU(0.2) | 256 x 16 x 16 |
| SN Conv2d(256, 512, 4, 2, 1) + LeakyReLU(0.2) | 512 x 8 x 8 |
| SN Conv2d(512, 1024, 4, 2, 1) + LeakyReLU(0.2) | 1024 x 4 x 4 |
| Sum over spatial dims gives h | 1024 |
| Output = SN Linear(1024, 1)(h) + sum(SN Linear(512, 1024)(e) * h) | 1 (projection discriminator) |

**DiffAugment** (`diff_augment(x, policy="color,translation")`, Zhao et al. 2020): colour = random brightness (+/-0.5), saturation (x0 to 2), contrast (x0.5 to 1.5); translation = random shift up to 1/8 of the image size with zero padding. Applied to every image fed to D (real and fake), differentiable.

**Losses** (hinge, matching-aware, per iteration, `e_wrong = e.roll(1, dims=0)`):

```
L_D = relu(1 - D(A(x), e)).mean()
      + 0.5 * relu(1 + D(A(G(z, e).detach()), e)).mean()
      + 0.5 * relu(1 + D(A(x), e_wrong)).mean()
L_G = -D(A(G(z, e)), e).mean()
```

`A` is DiffAugment. One D step then one G step per iteration.

**Hyperparameters** (all in `configs/config.yaml` under `gan:`)

| Name | Value |
|---|---|
| image_size | 128 |
| z_dim | 128 |
| text_dim / cond_dim | 512 / 128 |
| batch_size | 64 |
| epochs | 120 (about 191 iterations per epoch, about 22,900 iterations total) |
| optimiser | Adam, lr_g 1e-4, lr_d 4e-4 (TTUR), betas (0.0, 0.9) |
| mismatch_weight | 0.5 |
| precision | fp32 |
| sample_every_epochs / ckpt_every_epochs | 5 / 5 |
| keep_last_ckpts | 2 |

### 4.2 SD v1.5 + LoRA (`src/train_lora.py`)

**Frozen components** (loaded from `stable-diffusion-v1-5/stable-diffusion-v1-5`, `variant="fp16"`, `torch_dtype=torch.float16`): `CLIPTokenizer`, `CLIPTextModel` (ViT-L/14 text tower, 123 M), `AutoencoderKL` (84 M, scaling factor 0.18215), `UNet2DConditionModel` (860 M), `DDPMScheduler` (1,000 steps, epsilon prediction, scaled_linear betas).

**LoRA adapter** via `peft.LoraConfig` and `unet.add_adapter(...)`:

| Name | Value |
|---|---|
| r | 16 |
| lora_alpha | 16 |
| lora_dropout | 0.0 |
| init_lora_weights | "gaussian" |
| target_modules | ["to_q", "to_k", "to_v", "to_out.0"] (all self- and cross-attention in the UNet) |
| trainable parameters | about 3.2 M (0.37 percent of the UNet) |
| text encoder | frozen, no LoRA |

After `add_adapter`, cast only trainable (LoRA) parameters to fp32 with `diffusers.training_utils.cast_training_params(unet, dtype=torch.float32)`.

**Training objective:** for each batch, `latents = vae.encode(pixels.half()).latent_dist.sample() * 0.18215`; `noise ~ N(0, I)`; `t ~ Uniform{0..999}`; `noisy = scheduler.add_noise(latents, noise, t)`; `cond = text_encoder(input_ids)[0]`; `pred = unet(noisy, t, cond).sample`; `loss = mse(pred.float(), noise.float())`.

**Hyperparameters** (under `lora:`)

| Name | Value |
|---|---|
| resolution | 512 |
| train_batch_size | 2 |
| grad_accum_steps | 2 (effective batch 4) |
| max_train_steps | 3,000 optimiser steps (about 0.98 epoch over 12,201 images) |
| optimiser | torch.optim.AdamW, lr 1e-4, betas (0.9, 0.999), weight_decay 1e-2, eps 1e-8 |
| lr schedule | `diffusers.optimization.get_scheduler("constant_with_warmup", num_warmup_steps=100)` |
| max_grad_norm | 1.0 |
| mixed precision | fp16 autocast + `torch.cuda.amp.GradScaler` (`torch.amp.GradScaler("cuda")`) |
| gradient checkpointing | on (`unet.enable_gradient_checkpointing()`) |
| caption_dropout | 0.1 |
| hflip_prob | 0.5 |
| num_workers | 2 |
| validation_every_steps | 500 (prompts 1, 4, 6, 9 of the fixed set, seed 42, 25 steps) |
| ckpt_every_steps | 500, keep last 2 |

---

## 5. Training Plan

| Job | Notebook | GPU | Time per epoch | Total time | Peak VRAM |
|---|---|---|---|---|---|
| Data preparation | 01_prepare_data | none (CPU) | n/a | 10 min processing + download time | 0 |
| GAN | 02_train_gan | T4 | 35 to 45 s (191 it) | 120 epochs: 70 to 90 min (+5 min caching) | about 4 GB |
| LoRA | 03_train_lora | T4 | 3,050 steps: 90 to 100 min (about 1.8 s per optimiser step) | 3,000 steps: 90 to 100 min (+6 validations, about 3 min) | about 10 to 12 GB |
| Evaluation | 04_evaluate | T4 | n/a | about 50 min (2 x 500 SD images at about 2.5 s batched, GAN under 1 min, metrics 5 min, 15-prompt grids 5 min) | about 6 GB |

On a P100, expect about 1.3x the T4 time. Every job fits in a single 12-hour Kaggle session and inside the NFR-5 limit of 2.5 h (except evaluation, which is a separate job with no training).

Order: data, then GAN and LoRA (any order; on Kaggle they can run as two separate notebooks in parallel if GPU quota allows), then evaluation, then demo.

### 5.1 Checkpointing and resume (session timeout strategy)

| Item | GAN | LoRA |
|---|---|---|
| Location | `<outputs_dir>/gan/checkpoints/epoch_XXX.pt` | `<outputs_dir>/lora/checkpoints/step_XXXX/` |
| Contents | G and D state dicts, both optimiser states, epoch, RNG states (python, numpy, torch, cuda) | `lora.safetensors` (PEFT state dict of the UNet), `state.pt` (optimiser, lr scheduler, grad scaler, global step, RNG states) |
| Frequency | every 5 epochs and at the end | every 500 steps and at the end |
| Retention | last 2 | last 2 |
| Resume | automatic on start: load the highest-numbered checkpoint if present, log `Resumed from epoch N` | automatic: load highest step, `set_peft_model_state_dict`, log `Resumed from step N`; the dataloader skips nothing (data order after resume differs, accepted) |
| Export | `<weights_dir>/gan/generator.pt` = `{"state_dict": G.state_dict(), "config": gan config dict}` at every checkpoint and at the end | `<weights_dir>/lora/pytorch_lora_weights.safetensors` via `StableDiffusionPipeline.save_lora_weights(dir, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))` at every checkpoint and at the end |
| Samples | `<outputs_dir>/gan/samples/epoch_XXX.png` (4 x 4 grid, fixed z, 16 fixed val captions) | `<outputs_dir>/lora/samples/step_XXXX.png` (1 x 4 grid) |

Persistence per platform:
- **Kaggle:** set notebook option "Persistence: Files only" so `/kaggle/working` survives a restart; at the end click "Save Version" (Save and Run All or Quick Save) so outputs become a notebook output; then create a private dataset `gfd-weights` from `weights/` for the demo notebook.
- **Colab:** the work root is on Google Drive (`/content/drive/MyDrive/gfd`), so checkpoints survive disconnects automatically.

---

## 6. Inference Pipeline (`src/generate.py`)

Public API:

```python
class FashionGenerator:
    def __init__(self, cfg: dict, load_sd: bool = True, load_gan: bool = True, safety_checker: bool | None = None): ...
    available_models: list[str]            # subset of ["sd_lora", "sd_base", "gan"] whose weights loaded
    def generate(self, prompt: str, model: str = "sd_lora", seed: int = 42, n: int = 1,
                 steps: int = 25, guidance: float = 7.5) -> dict:
        # returns {"images": list[PIL.Image], "seeds": list[int], "seconds": float,
        #          "truncated": bool, "nsfw_hidden": int}
```

Behaviour:
1. Device: `cuda` if available else `cpu`. dtype fp16 on cuda, fp32 on cpu.
2. **SD:** `StableDiffusionPipeline.from_pretrained(sd.base_model_id, variant, torch_dtype)`; scheduler replaced by `DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")`; if LoRA file exists, `pipe.load_lora_weights(<weights_dir>/lora, weight_name="pytorch_lora_weights.safetensors")`. If `safety_checker` is False, pass `safety_checker=None, requires_safety_checker=False`. `pipe.set_progress_bar_config(disable=True)`.
3. `sd_lora` calls `pipe.enable_lora()`, `sd_base` calls `pipe.disable_lora()` before generating. One pipeline instance serves both.
4. Seeds: if `seed == -1`, `seed = secrets.randbelow(2**31 - 1)`. Seeds used are `[seed + i for i in range(n)]`; SD uses a list of `torch.Generator(device).manual_seed(s)`.
5. SD call: `pipe(prompt=[prompt]*n, negative_prompt=[neg]*n, num_inference_steps=steps, guidance_scale=guidance, height=512, width=512, generator=gens)`. `nsfw_hidden` = count of True in `nsfw_content_detected` (if present).
6. **GAN:** load `generator.pt`, build `Generator(**config)`, eval mode; text embedding from `TextEncoder`; `z` for each image drawn on CPU with `torch.Generator().manual_seed(s)` (device-independent), moved to device. Output 128 x 128 mapped from [-1, 1] to uint8. For display (`generate()` default), upscale to 512 with BICUBIC; `generate_raw_gan()` returns 128 px images for evaluation.
7. `truncated` = token count of the prompt with the SD tokenizer (or CLIP B/32 tokenizer for GAN) is greater than 77.
8. Timing with `time.perf_counter()` around generation, with `torch.cuda.synchronize()` when on cuda.
9. Errors: `torch.cuda.OutOfMemoryError` is caught in `generate`, cache emptied, and re-raised as `RuntimeError("GPU out of memory, try fewer images")`.

Negative prompt (config `sd.negative_prompt`): `lowres, blurry, deformed, bad anatomy, extra limbs, extra fingers, watermark, text, logo, cropped`.

---

## 7. Evaluation Pipeline (`src/evaluate.py`)

Specified fully in `docs/EVALUATION.md`. CLI: `python -m src.evaluate [--smoke] [--models gan sd_base sd_lora]`. Outputs in `<outputs_dir>/eval/`.

---

## 8. Configuration (`configs/config.yaml`, canonical content)

```yaml
seed: 42

data:
  image_size: 512
  pad_colour: [255, 255, 255]
  val_size: 500
  jpeg_quality: 95
  min_images_expected: 12000
  garment_labels: {1: top, 2: jacket, 3: skirt, 4: dress, 5: pants, 6: leggings, 21: jumpsuit}
  palette:
    black: [20, 20, 20]
    white: [245, 245, 245]
    grey: [128, 128, 128]
    red: [190, 30, 45]
    pink: [235, 150, 180]
    orange: [235, 125, 40]
    yellow: [240, 205, 60]
    green: [50, 130, 70]
    blue: [45, 85, 185]
    navy: [30, 40, 85]
    purple: [115, 60, 145]
    brown: [115, 75, 45]
    beige: [215, 195, 160]

text_encoder:
  model_id: openai/clip-vit-base-patch32
  max_length: 77

gan:
  image_size: 128
  z_dim: 128
  text_dim: 512
  cond_dim: 128
  batch_size: 64
  epochs: 120
  lr_g: 0.0001
  lr_d: 0.0004
  betas: [0.0, 0.9]
  mismatch_weight: 0.5
  diffaug_policy: "color,translation"
  sample_every_epochs: 5
  ckpt_every_epochs: 5
  keep_last_ckpts: 2
  log_every_iters: 50
  num_workers: 2

sd:
  base_model_id: stable-diffusion-v1-5/stable-diffusion-v1-5
  variant: fp16
  resolution: 512
  negative_prompt: "lowres, blurry, deformed, bad anatomy, extra limbs, extra fingers, watermark, text, logo, cropped"

lora:
  rank: 16
  alpha: 16
  dropout: 0.0
  target_modules: [to_q, to_k, to_v, to_out.0]
  train_batch_size: 2
  grad_accum_steps: 2
  max_train_steps: 3000
  learning_rate: 0.0001
  lr_scheduler: constant_with_warmup
  lr_warmup_steps: 100
  adam_weight_decay: 0.01
  max_grad_norm: 1.0
  caption_dropout: 0.1
  hflip_prob: 0.5
  gradient_checkpointing: true
  mixed_precision: fp16
  validation_every_steps: 500
  validation_prompt_ids: [1, 4, 6, 9]
  ckpt_every_steps: 500
  keep_last_ckpts: 2
  log_every_steps: 25
  num_workers: 2

generate:
  default_model: sd_lora
  steps: 25
  guidance_scale: 7.5
  max_images: 4
  safety_checker: true

eval:
  models: [gan, sd_base, sd_lora]
  num_val_images: 500
  batch_size: 4
  steps: 25
  guidance_scale: 7.5
  seed: 42
  kid_subset_size: 100
  kid_subsets: 50
  fid_feature: 2048
  clip_model: openai/clip-vit-large-patch14
  prompt_seeds: [0, 1, 2, 3]
  grid_seeds: [0, 1]
  latency_runs: 10

prompts:
  1: "a red floral sleeveless summer dress with a V-neck"
  2: "a black long-sleeve turtleneck sweater with ribbed knit"
  3: "a white short-sleeve cotton t-shirt with a crew neck"
  4: "a navy denim jacket with long sleeves and metal buttons"
  5: "a yellow striped short-sleeve shirt with a round neckline"
  6: "a pink pleated midi skirt with a high waist"
  7: "a green plaid long-sleeve flannel shirt"
  8: "a beige trench coat with a belted waist and long sleeves"
  9: "a purple satin off-shoulder evening gown"
  10: "a grey hoodie with long sleeves and a front pocket"
  11: "a blue and white checked sleeveless blouse with a square neckline"
  12: "black slim-fit trousers with a white tank top"
  13: "an orange graphic print crop top with short sleeves"
  14: "a brown leather jacket over a white t-shirt and blue jeans"
  15: "a white lace long-sleeve maxi dress with a high neck"
```

`configs/smoke.yaml` (deep-merged over the above when `--smoke` is passed or `GFD_SMOKE=1`):

```yaml
smoke: true
data: {image_size: 64, val_size: 4, min_images_expected: 1}
gan: {batch_size: 4, epochs: 2, sample_every_epochs: 1, ckpt_every_epochs: 1, log_every_iters: 1, num_workers: 0}
sd: {base_model_id: hf-internal-testing/tiny-stable-diffusion-torch, variant: null, resolution: 64}
lora: {rank: 4, alpha: 4, train_batch_size: 1, grad_accum_steps: 1, max_train_steps: 2, lr_warmup_steps: 0,
       mixed_precision: "no", gradient_checkpointing: false, validation_every_steps: 2, ckpt_every_steps: 1,
       log_every_steps: 1, num_workers: 0}
generate: {steps: 2, safety_checker: false}
eval: {num_val_images: 4, batch_size: 2, steps: 2, kid_subset_size: 2, kid_subsets: 2,
       clip_model: openai/clip-vit-base-patch32, prompt_seeds: [0], grid_seeds: [0], latency_runs: 1}
```

`src/config.py` exposes `load_config(smoke: bool = False) -> dict` (plain nested dict) and `seed_everything(seed: int)` (python `random`, numpy, torch, torch.cuda, `torch.backends.cudnn.benchmark = False`). Prompts are read as `cfg["prompts"][i]` with integer keys.

---

## 9. User Interface

### 9.1 Text wireframe

```
+------------------------------------------------------------------------------+
|  Generative Fashion Designer                                                 |
|  Text-to-clothing design concepts with Diffusion (LoRA) and GAN              |
+-------------------------------------+----------------------------------------+
| Prompt                              |  Gallery (2 columns, 512 x 512 tiles)  |
| [ a red floral sleeveless summer  ] |  +-----------+  +-----------+          |
| [ dress with a V-neck             ] |  |  image 1  |  |  image 2  |          |
|                                     |  +-----------+  +-----------+          |
| Model  (o) Diffusion (LoRA)         |  +-----------+  +-----------+          |
|        ( ) Diffusion (Base)         |  |  image 3  |  |  image 4  |          |
|        ( ) GAN (cDCGAN-128)         |  +-----------+  +-----------+          |
|                                     |                                        |
| Number of images  [----o----] 4     |  Info: Model: sd_lora, seeds: 42-45,   |
| Seed              [ 42        ]     |        time: 14.8 s                    |
| (-1 means random)                   |                                        |
| > Advanced (diffusion only)         |                                        |
|   Steps           [---o-----] 25    |                                        |
|   Guidance scale  [----o----] 7.5   |                                        |
|                                     |                                        |
| [        Generate        ]          |                                        |
|                                     |                                        |
| Examples: (5 clickable prompts: fixed prompts 1, 4, 7, 9, 14)               |
+------------------------------------------------------------------------------+
| Footer: Trained on DeepFashion-MultiModal (non-commercial research use).     |
| GLA University, JOVAC project. Mentor: Mr. Shivanshu Upadhyay.               |
+------------------------------------------------------------------------------+
```

### 9.2 Behaviour

- `gr.Blocks(title="Generative Fashion Designer")`, `gr.Row` with two `gr.Column`s (scale 1 and 2).
- Components: `gr.Textbox(lines=3)`, `gr.Radio` (choices limited to `available_models`, labels from the PRD model table), `gr.Slider(1, 4, step=1, value=2)`, `gr.Number(value=42, precision=0)`, `gr.Accordion("Advanced", open=False)` with steps `gr.Slider(10, 50, step=1, value=25)` and guidance `gr.Slider(1.0, 12.0, step=0.5, value=7.5)`, `gr.Button(variant="primary")`, `gr.Gallery(columns=2, height=640, format="png")`, `gr.Markdown` info line, `gr.Examples`.
- The Advanced accordion is hidden (`visible=False`) when GAN is selected (`radio.change`).
- Validation per FR-1; errors raised as `gr.Error(message)`.
- `demo.queue(max_size=8)`; one generation at a time (default concurrency 1) to protect VRAM.
- Launch: `python app/app.py [--smoke] [--share] [--port 7860]`. `--share` defaults to True on Kaggle and Colab, False locally. `server_name` is `0.0.0.0` on Kaggle and Colab, `127.0.0.1` locally.
- `app/app.py` exposes `build_ui(gen: FashionGenerator) -> gr.Blocks` so tests can build the UI without launching.

### 9.3 Local run requirements

NVIDIA GPU with at least 6 GB VRAM for diffusion. Without a GPU, the app starts, GAN works (under 1 s per image), and diffusion runs on CPU in fp32 (about 1 to 3 min per image, warning shown in the info line).

### 9.4 Stretch option (not in the main build)

FastAPI backend exposing `POST /generate` that calls `FashionGenerator.generate` and a React (Vite) frontend. Only attempted after all TASKS phases are done; not required for the viva.

---

## 10. Folder Structure

```
D:/college/JOVAC/                       repository root (repo name: gen-fashion-designer)
|-- README.md                           overview, setup (Kaggle, Colab, local), training, demo, results
|-- requirements.txt                    pinned version ranges (section 11)
|-- .gitignore                          excludes data/, weights/, outputs/, .smoke/, caches, *.ckpt, *.pt, *.safetensors, *.zip
|-- configs/
|   |-- config.yaml                     single source of every hyperparameter, path-independent
|   `-- smoke.yaml                      tiny overrides for CPU smoke runs and tests
|-- docs/
|   |-- PROPOSAL.md                     academic proposal
|   |-- PRD.md                          requirements, FR-x and NFR-x
|   |-- DESIGN.md                       this file
|   |-- rules.md                        coding rules for the developer
|   |-- TASKS.md                        ordered build checklist
|   |-- EVALUATION.md                   metrics, prompts, result table template
|   `-- VIVA_PREP.md                    viva Q and A, slide outline
|-- src/
|   |-- __init__.py                     empty, makes src a package (run modules with python -m src.x)
|   |-- config.py                       load_config, seed_everything
|   |-- paths.py                        get_env, get_paths (all directories), ensure_processed
|   |-- data.py                         prepare pipeline (CLI), colour and garment tagging, synthetic data, GanDataset, LoraDataset
|   |-- gan.py                          TextEncoder, Generator, Discriminator, diff_augment
|   |-- train_gan.py                    GAN training CLI with checkpoint, resume, samples, export
|   |-- train_lora.py                   LoRA training CLI with checkpoint, resume, validation, export
|   |-- generate.py                     FashionGenerator (load models, generate, generate_raw_gan)
|   `-- evaluate.py                     evaluation CLI: FID, KID, CLIP score, latency, grids, results.md/json
|-- app/
|   `-- app.py                          Gradio UI: build_ui and launch CLI
|-- notebooks/
|   |-- 01_prepare_data.ipynb           download dataset, run src.data, package processed data
|   |-- 02_train_gan.ipynb              run src.train_gan, show sample grids
|   |-- 03_train_lora.ipynb             run src.train_lora, show validation grids
|   |-- 04_evaluate.ipynb               run src.evaluate, display results table and grids
|   `-- 05_demo.ipynb                   launch app with public share link
|-- tests/
|   `-- test_smoke.py                   CPU end-to-end smoke test plus unit checks
|-- data/                               (git-ignored) raw/ and processed/ for local runs
|-- weights/                            (git-ignored) gan/generator.pt, lora/pytorch_lora_weights.safetensors
`-- outputs/                            (git-ignored) checkpoints, samples, cache, logs, eval
```

### 10.1 Paths (`src/paths.py`)

`get_env()` returns `"kaggle"` if env var `KAGGLE_KERNEL_RUN_TYPE` is set, `"colab"` if env var `COLAB_RELEASE_TAG` is set or `google.colab` is importable, else `"local"`. `get_paths(smoke=False)` returns a dict of `pathlib.Path`:

| Key | kaggle | colab | local | smoke (any env) |
|---|---|---|---|---|
| repo | parent of `src/` | same | same | same |
| work | `/kaggle/working` | `/content/drive/MyDrive/gfd` | repo | `repo/.smoke` |
| raw | `/kaggle/input/gfd-raw` if exists, else `/tmp/gfd_raw` | `/content/gfd_raw` | `repo/data/raw` | unused |
| processed | `/kaggle/input/gfd-processed` if exists, else `work/data/processed` | `/content/gfd_processed` | `repo/data/processed` | `work/data/processed` |
| weights (write) | `work/weights` | `work/weights` | `repo/weights` | `work/weights` |
| weights (read) | `work/weights` if the file exists, else `/kaggle/input/gfd-weights` | `work/weights` | `repo/weights` | `work/weights` |
| outputs | `work/outputs` | `work/outputs` | `repo/outputs` | `work/outputs` |

Env var `GFD_ROOT` overrides `work`. `ensure_processed(paths)`: on Colab, if `processed/metadata.csv` is missing and `work/processed.zip` exists, unzip it to `/content/gfd_processed`; if still missing anywhere, raise `FileNotFoundError` with the message "Processed data not found at <path>. Run notebooks/01_prepare_data.ipynb first." Weight lookup is done per file (`gan/generator.pt`, `lora/pytorch_lora_weights.safetensors`).

### 10.2 Notebooks (thin wrappers, no logic)

Every notebook starts with the same setup cell:

```python
REPO_URL = "https://github.com/VenuGopal811/gen-fashion-designer.git"
import os, sys, subprocess
if not os.path.exists("gen-fashion-designer"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)
os.chdir("gen-fashion-designer")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
```

Colab notebooks add `from google.colab import drive; drive.mount("/content/drive")` before cloning.

| Notebook | Cells after setup |
|---|---|
| 01_prepare_data | gdown the three Drive files into `raw` (IDs as variables `IMAGE_ZIP_ID`, `SEGM_ZIP_ID`, `CAPTIONS_ID` filled from the dataset README); unzip; `!python -m src.data`; print `stats.json`; show 8 sample images with captions; on Colab zip `processed` to `work/processed.zip` |
| 02_train_gan | `!python -m src.train_gan`; display latest `outputs/gan/samples/*.png` |
| 03_train_lora | `!python -m src.train_lora`; display `outputs/lora/samples/*.png` |
| 04_evaluate | `!python -m src.evaluate`; render `outputs/eval/results.md`; display grids |
| 05_demo | `!python app/app.py --share` |

---

## 11. Tech Stack (`requirements.txt`)

| Package | Version range | Note |
|---|---|---|
| Python | 3.11 (3.10 accepted) | Kaggle and Colab images ship 3.10 or 3.11 |
| torch, torchvision | 2.x (preinstalled) | Not listed in requirements.txt for Kaggle and Colab; local install from pytorch.org with CUDA 12.1 wheels |
| diffusers | >=0.30,<1.0 | `load_lora_weights`, `enable_lora`, `cast_training_params` |
| transformers | >=4.44,<5 | CLIP models |
| peft | >=0.12,<1.0 | LoRA config and state dict helpers |
| accelerate | >=0.33,<2.0 | low CPU memory model loading for diffusers |
| safetensors | >=0.4,<1.0 | weight files |
| torchmetrics[image] | >=1.4,<2.0 | FID, KID, CLIPScore (pulls torch-fidelity and scipy) |
| gradio | >=5.0,<6.0 | UI |
| pyyaml | >=6.0,<7.0 | config |
| pillow | >=10,<12 | images |
| numpy | >=1.26,<3 | arrays |
| pandas | >=2.0,<3.0 | metadata.csv |
| gdown | >=5.0,<6.0 | dataset download |
| tqdm | >=4.66,<5 | progress bars |
| pytest | >=8.0,<9.0 | smoke tests |

`requirements.txt` content (exact):

```
diffusers>=0.30,<1.0
transformers>=4.44,<5
peft>=0.12,<1.0
accelerate>=0.33,<2.0
safetensors>=0.4,<1.0
torchmetrics[image]>=1.4,<2.0
gradio>=5.0,<6.0
pyyaml>=6.0,<7.0
pillow>=10,<12
numpy>=1.26,<3
pandas>=2.0,<3.0
gdown>=5.0,<6.0
tqdm>=4.66,<5
pytest>=8.0,<9.0
```

---

## 12. Logging

Each CLI uses `logging.basicConfig(level=INFO, format="%(asctime)s %(levelname)s %(message)s")` with handlers for stdout and `<outputs_dir>/logs/<script_name>.log`. GAN logs `epoch, iter, L_D, L_G, D(real), D(fake)` every 50 iterations; LoRA logs `step, loss (mean over last 25), lr, seconds per step` every 25 steps.

## 13. Change Log

| Date | Change | Reason |
|---|---|---|
| 2026-12-08 | Initial design | Planning session |
| 2026-12-08 | Local build env: Python 3.11.15, torch 2.15 CPU, diffusers 0.39, transformers 4.57, peft 0.22, gradio 5.50, torchmetrics 1.9 (all inside requirements.txt ranges) | Record of tested versions |
| 2026-12-08 | A2.1 verified the dataset README: parsing label legend matches 3.3; masks ship as the "parsing" download; Drive IDs filled in notebook 01; the README "color" labels are patterns (floral, striped), confirming captions lack colour words | README checked |
| 2026-12-08 | `src/data.py` accepts mask folder `segm/` or `parsing/`, image folder `images/` or `image/`, mask names `<stem>_segm.png` or `<stem>.png`, and `captions.json` or the single `.json` in the raw dir | README does not state archive folder or file names |
| 2026-12-08 | Measured params: GAN generator 15.49 M + discriminator 11.67 M = 27.2 M (docs said 27.1 M, corrected in EVALUATION.md and README.md); LoRA r16 on SD v1.5 UNet 3.19 M (0.37 percent) | Measured, not estimated |
| 2026-12-08 | Added helpers not named in section 2: `paths.setup_logging`, `data.load_metadata`, `data.assign_splits`, `gan.count_params`, `FashionGenerator.generate_batch` (multi-prompt batches so eval uses `eval.batch_size`), `generate(display=...)` flag | Needed by logging (section 12) and evaluation batching |
| 2026-12-08 | Added `tests/conftest.py` (puts repo root on `sys.path`) | pytest must import `src` and `app` |
| 2026-12-08 | App Steps slider minimum is `min(10, generate.steps)`; app also rejects prompts over 300 characters and seeds outside 0 to 2,147,483,647 with `gr.Error` | Smoke steps (2) were rejected by a fixed minimum of 10; FR-1 and FR-4 limits |
| 2026-12-08 | TASKS A10.1 and A10.2 use Python one-line checks instead of grep | grep is locale-broken on Windows |
| 2026-12-08 | Notebooks written as raw nbformat 4 JSON; one notebook per stage serves Kaggle and Colab (setup cell mounts Drive only on Colab); `.gitignore` also excludes `.venv/` and `.gradio/` | nbformat not installed; avoid duplicate notebooks |
| 2026-12-08 | `FashionGenerator` loads SD with the fp16 variant files and casts to float32 on CPU; an `OSError` while loading SD or the GAN text encoder disables those models with a warning instead of crashing, and the app exits with a clear message only if no model loads | Offline use with `HF_HUB_OFFLINE=1` and the cached fp16 download; app must start with whatever models remain |
| 2026-12-08 | Added public `src.generate.load_gan(path, device)`, used by `FashionGenerator` | FR-10 acceptance names `src.generate.load_gan()` |
| 2026-12-08 | `src.data` logs found image, mask and caption counts and exits with a logged error (no traceback) when raw data is missing or incomplete | Fail fast on a bad download in notebook 01 |
| 2026-12-08 | Repo set to `VenuGopal811/gen-fashion-designer` in all notebooks (URL and clone folder), README and this file | Final GitHub repo name |
| 2026-12-09 | SD loads with `local_files_only=True` when `HF_HUB_OFFLINE=1` | Use only the cached fp16 files offline, never attempt a download |
| 2026-12-09 | README team section filled with the three members and roll numbers | Placeholder replaced |
