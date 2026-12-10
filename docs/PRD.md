# Product Requirements Document: Generative Fashion Designer

Version 1.0. Source of truth for what the system must do. Technical details live in `docs/DESIGN.md`; metrics live in `docs/EVALUATION.md`.

## 1. Product Summary

A web tool that turns a text description of a garment into 1 to 4 original design concept images, using either a diffusion model (SD v1.5 + LoRA, default) or a GAN baseline (cDCGAN-128). Trained and served on free GPUs.

Model names used everywhere in this project:

| Short name | UI label | Description |
|---|---|---|
| `sd_lora` | Diffusion (LoRA) | Stable Diffusion v1.5 with fashion LoRA, 512 x 512 |
| `sd_base` | Diffusion (Base) | Stable Diffusion v1.5 without LoRA, 512 x 512, reference only |
| `gan` | GAN (cDCGAN-128) | Text-conditional DCGAN, 128 x 128 output, upscaled to 512 for display |

## 2. Users and Personas

| Persona | Description | Goal |
|---|---|---|
| P1: Fashion design student (Aisha, 21) | Sketches collections for coursework | Get many visual variants of a brief quickly |
| P2: Small boutique owner (Raghav, 34) | Plans seasonal stock, no design staff | See rough concepts before talking to a tailor |
| P3: Evaluator / viva examiner | Faculty assessing the project | Compare GAN vs diffusion live, check reproducibility |
| P4: Developer (team member) | Trains and runs the models | Retrain and run the demo on Kaggle, Colab or local with no code edits |

## 3. User Stories

- US-1 (P1): As a design student, I type "a yellow striped short-sleeve shirt" and get 4 different concepts so I can pick a direction.
- US-2 (P1): As a design student, I fix the seed so I can regenerate the exact same image later for my portfolio.
- US-3 (P2): As a boutique owner, I click an example prompt and see results without learning prompt syntax.
- US-4 (P3): As an examiner, I switch between Diffusion (LoRA), Diffusion (Base) and GAN with the same prompt and seed to compare outputs.
- US-5 (P3): As an examiner, I read a table with FID, KID and CLIP score for all three models.
- US-6 (P4): As a developer, I run one notebook on Kaggle and get a public demo link.
- US-7 (P4): As a developer, I resume training after a Kaggle or Colab session ends without losing more than 500 steps (LoRA) or 5 epochs (GAN).

## 4. Functional Requirements

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-1 | The system shall accept a text prompt of 3 to 300 characters. | Empty or under-3-character prompt shows the message "Please enter a garment description (at least 3 characters)." and generates nothing. Prompts over 77 CLIP tokens are truncated silently and the info line says "Prompt truncated to 77 tokens". |
| FR-2 | The system shall generate images with the model selected from `sd_lora`, `sd_base`, `gan`. | Each option produces images; `sd_lora` is the default. If LoRA weights are missing, the `sd_lora` option is hidden and a warning is shown in the info line. If GAN weights are missing, the `gan` option is hidden. |
| FR-3 | The user shall choose the number of images, 1 to 4. | Gallery shows exactly N images. |
| FR-4 | The user shall set a seed (integer 0 to 2,147,483,647) or -1 for random. | Image i uses seed `seed + i`. Info line shows the actual seeds used. Same prompt, model, seed and settings give pixel-identical output on the same GPU type. |
| FR-5 | The user shall set inference steps (10 to 50, default 25) and guidance scale (1.0 to 12.0, default 7.5) for diffusion models. | Sliders are visible only when a diffusion model is selected. |
| FR-6 | The system shall display results in a gallery and allow download of each image as PNG. | Gradio gallery download works for each image. |
| FR-7 | The system shall show generation time and seeds used. | Info line format: "Model: sd_lora, seeds: 42-45, time: 14.8 s". |
| FR-8 | The UI shall offer 5 clickable example prompts from the fixed prompt set in `docs/EVALUATION.md`. | Clicking fills the prompt box. |
| FR-9 | The data pipeline shall convert raw DeepFashion-MultiModal into `data/processed/` with `images/` and `metadata.csv`. | `metadata.csv` has columns `file_name,caption,split,garment,colour`; 500 rows with split `val`; every image is 512 x 512 RGB JPEG. |
| FR-10 | The GAN training script shall train cDCGAN-128 from config and export `weights/gan/generator.pt`. | File loads with `src.generate.load_gan()` and produces a 128 x 128 image. |
| FR-11 | The LoRA training script shall fine-tune SD v1.5 and export `weights/lora/pytorch_lora_weights.safetensors`. | File loads with `pipe.load_lora_weights()` without error. |
| FR-12 | Both training scripts shall checkpoint periodically and resume automatically. | Killing training and rerunning the same command continues from the last checkpoint (log line "Resumed from step N" or "Resumed from epoch N"). |
| FR-13 | The evaluation script shall compute FID, KID and CLIP score for all available models and write `outputs/eval/results.md` and `outputs/eval/results.json`. | Files exist and match the table template in `docs/EVALUATION.md`. |
| FR-14 | The evaluation script shall produce qualitative grids for the 15 fixed prompts. | `outputs/eval/grid_prompts_1-8.png` and `outputs/eval/grid_prompts_9-15.png` exist. |
| FR-15 | The app shall run on Kaggle and Colab with a public share link and locally on `http://127.0.0.1:7860`. | Share URL printed in notebook output; local URL reachable. |
| FR-16 | Environment (Kaggle, Colab, local) shall be detected automatically for all paths. | No code edits needed when moving between environments. |

## 5. Non-Functional Requirements

| ID | Requirement | Acceptance criteria |
|---|---|---|
| NFR-1 | Latency, diffusion: 512 x 512, 25 DPM-Solver++ steps, guidance 7.5, fp16 on T4. | At most 6 s per image (measured mean over 10 images after 1 warm-up). |
| NFR-2 | Latency, GAN on T4. | At most 0.1 s per image. On CPU at most 1 s per image. |
| NFR-3 | VRAM, inference. | Peak at most 8 GB with both models and safety checker loaded (`torch.cuda.max_memory_allocated`). |
| NFR-4 | VRAM, training. | LoRA training peak at most 14 GB; GAN training peak at most 6 GB. |
| NFR-5 | Training time per job on free GPU. | Each training job finishes in at most 2.5 h on a T4 (fits one Kaggle or Colab session). |
| NFR-6 | Reproducibility. | Global seed 42 in `configs/config.yaml`; data split, GAN init, LoRA init and eval sampling are seeded; rerunning `prepare` gives an identical `metadata.csv` (same MD5). |
| NFR-7 | Portability. | Runs on Python 3.11 (Kaggle and Colab default 3.10 or 3.11 also supported). |
| NFR-8 | Storage. | Processed dataset at most 1 GB; LoRA weights at most 20 MB; GAN generator at most 80 MB. |
| NFR-9 | Robustness. | Out-of-memory during generation is caught; UI shows "GPU out of memory, try fewer images" and the app keeps running. |
| NFR-10 | Responsible use. | Safety checker enabled in the app for `sd_lora` and `sd_base`; licence notice (non-commercial) shown in the app footer. |
| NFR-11 | Code quality. | All CPU smoke tests in `tests/test_smoke.py` pass with `pytest -q`. |

## 6. Success Metrics

| Metric | Target |
|---|---|
| FID (sd_lora) on 500 val images | Lower than sd_base and gan |
| KID x 1000 (sd_lora) | Lower than sd_base and gan |
| CLIP score (sd_lora), 15 fixed prompts | At least 0.95 x sd_base CLIP score (domain adaptation must not destroy prompt following) |
| Diffusion latency on T4 | At most 6 s per image |
| Demo availability | Public link works end to end during the viva |
| Smoke tests | 100 percent pass |

## 7. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Google Drive download quota errors for the dataset | Data step blocked | Retry `gdown` after some hours; otherwise download manually in a browser and upload to Kaggle as a private dataset `gfd-raw`. |
| Dataset captions lack colour words | Colour prompts poorly followed | Colour tag extracted from parsing masks and prepended to every caption (DESIGN.md section 3.4). |
| Kaggle or Colab session timeout | Lost training progress | Checkpoint every 500 steps (LoRA) and every 5 epochs (GAN); automatic resume. |
| GAN mode collapse or instability | Weak baseline | Spectral norm, hinge loss, TTUR learning rates, DiffAugment; monitor sample grids every 5 epochs. |
| LoRA overfitting erases general knowledge | Poor prompt following | Rank 16, 3,000 steps only, 10 percent caption dropout, CLIP score guard (success metric above). |
| Library version breakage on Kaggle or Colab images | Install failures | Version ranges in `requirements.txt`; do not reinstall torch; rules.md fallback procedure. |
| FID unstable with 500 samples | Misleading numbers | Report KID (unbiased) with standard deviation as the primary distribution metric. |
| Dataset bias (mostly women's apparel, studio poses, limited ethnic diversity) | Biased outputs | Documented in limitations and viva; not claimed as general-purpose. |
| Gradio share link blocked or expired (72 h) | Demo fails | Relaunch notebook cell; local run as backup; pre-generated grids in slides. |
| P100 assigned instead of T4 | Slower fp16 | Same code works; expect about 1.3x longer; still within 2.5 h per job. |
