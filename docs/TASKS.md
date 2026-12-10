# Build Tasks

Ordered checklist. Part A is done by the developer in ONE run, on a local machine with CPU only (a GPU is optional). Part B is done by the team on Kaggle or Colab using the notebooks from Part A. Tick a box (`[x]`) when its check passes. Follow `docs/rules.md` at all times; specifications are in `docs/DESIGN.md`.

Smoke mode (`--smoke`) uses `configs/smoke.yaml`, synthetic data and `hf-internal-testing/tiny-stable-diffusion-torch`, writes only under `.smoke/`, and runs on CPU in a few minutes.

---

## Part A: Code build (developer, one run)

### Phase 0: Environment and scaffold

- [x] A0.1 Run `git init` in the repo root; create branch `main`.
- [x] A0.2 Create folders `configs/ src/ app/ notebooks/ tests/` exactly as DESIGN.md section 10.
- [x] A0.3 Write `.gitignore` per rules.md 7.1.
- [x] A0.4 Write `requirements.txt` with the exact content in DESIGN.md section 11.
- [x] A0.5 Create a virtual environment with Python 3.11 (`python -m venv .venv`), install CPU torch and torchvision (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`) if no torch is present, then `pip install -r requirements.txt`. Add `.venv/` to `.gitignore`.
- [x] A0.6 Write `src/__init__.py` (empty).

**Definition of done:** `python -c "import diffusers, transformers, peft, torchmetrics, gradio, yaml; print('ok')"` prints `ok`; `git status` shows no data, weights or venv files.

### Phase 1: Config and paths

- [x] A1.1 Write `configs/config.yaml` with the exact content of DESIGN.md section 8.
- [x] A1.2 Write `configs/smoke.yaml` with the exact content of DESIGN.md section 8.
- [x] A1.3 Write `src/config.py`: `load_config(smoke)` (deep merge, integer prompt keys), `seed_everything(seed)`.
- [x] A1.4 Write `src/paths.py`: `get_env()`, `get_paths(smoke)`, `ensure_processed(paths)` per DESIGN.md 10.1, plus `find_weight(paths, relpath) -> Path | None` for read-side weight lookup.

**Definition of done:** `python -c "from src.config import load_config; c=load_config(True); assert c['smoke'] and c['gan']['image_size']==128 and c['prompts'][1].startswith('a red')"` passes; `python -c "from src.paths import get_env, get_paths; print(get_env(), get_paths(True)['work'])"` prints `local` and a path ending in `.smoke`.

### Phase 2: Data pipeline

- [x] A2.1 Read the DeepFashion-MultiModal README (`https://github.com/yumingj/DeepFashion-MultiModal`). Confirm: segm file naming `<stem>_segm.png`, captions file name and format, parsing label legend in DESIGN.md 3.3, and the Google Drive file IDs for `image.zip`, `segm.zip` and the captions file. Record any difference in the DESIGN.md change log and adapt only `src/data.py`. If the page cannot be reached, keep DESIGN.md values and leave the Drive IDs as clearly named variables in notebook 01.
- [x] A2.2 In `src/data.py` write: `pad_to_square(img, colour)`, `srgb_to_lab(arr)`, `name_colour(rgb_pixels, palette) -> str`, `garment_and_colour(mask, image, cfg) -> (garment_word, colour) | None`, `clean_caption(text)`, `build_caption(colour, garment, text)`.
- [x] A2.3 Write `prepare(raw_dir, processed_dir, cfg)` implementing DESIGN.md 3.4 steps 1 to 8 with `ProcessPoolExecutor`.
- [x] A2.4 Write `make_synthetic(processed_dir, cfg, n=16)` per DESIGN.md 3.7.
- [x] A2.5 Write `GanDataset` (cached uint8 128 px tensor + cached CLIP embeddings, hflip) and `LoraDataset` (JPEG load, hflip, normalise, tokenise, caption dropout) per DESIGN.md 3.6. `GanDataset` takes the `TextEncoder` as an argument to build the embedding cache.
- [x] A2.6 CLI `python -m src.data [--smoke] [--synthetic] [--raw DIR] [--out DIR]`. `--synthetic` implies writing synthetic data to the processed dir.

**Definition of done:** `python -m src.data --smoke --synthetic` creates `.smoke/data/processed/metadata.csv` with 16 rows (4 `val`) and 16 JPEGs of 64 x 64; `name_colour` maps pure (200,30,40) pixels to `red` and (250,250,250) to `white` (asserted in tests).

### Phase 3: GAN

- [x] A3.1 In `src/gan.py` write `TextEncoder`, `Generator`, `Discriminator`, `diff_augment` exactly as DESIGN.md 4.1, plus `weights_init`.
- [x] A3.2 Write `src/train_gan.py`: config + seed, datasets and loader (`drop_last=True`, shuffle), optimisers, hinge + matching-aware losses, logging, samples every N epochs, checkpoint + resume + retention, export `generator.pt` per DESIGN.md 5.1.

**Definition of done:** `python -m src.train_gan --smoke` completes 2 epochs and writes `.smoke/weights/gan/generator.pt`, `.smoke/outputs/gan/samples/epoch_002.png`; running it again logs `Resumed from epoch 2` and exits with nothing to train. Generator parameter count logged is about 15.4 M.

### Phase 4: LoRA

- [x] A4.1 Write `src/train_lora.py` per DESIGN.md 4.2 and 5.1: load frozen components, add LoRA adapter, cast trainable params to fp32, AdamW, scheduler, autocast + GradScaler when `mixed_precision == "fp16"` and cuda is available (plain fp32 otherwise), gradient accumulation, gradient clipping, validation images, checkpoint + resume + retention, export `pytorch_lora_weights.safetensors`.
- [x] A4.2 Log trainable parameter count and peak VRAM (on cuda).

**Definition of done:** `python -m src.train_lora --smoke` completes 2 steps on CPU and writes `.smoke/weights/lora/pytorch_lora_weights.safetensors` and `.smoke/outputs/lora/samples/step_0002.png`; rerun logs `Resumed from step 2`. If the tiny test model fails at 64 px, set smoke `sd.resolution` to 32 and `data.image_size` stays 64 (record in change log).

### Phase 5: Generation

- [x] A5.1 Write `src/generate.py` with `FashionGenerator` per DESIGN.md section 6 (`generate`, `generate_raw_gan`, `available_models`, OOM handling, seed -1, truncation flag, nsfw count).

**Definition of done:** in smoke mode, `FashionGenerator(cfg).generate("a red dress", model=m, seed=7, n=2)` returns 2 images for each of `gan`, `sd_base`, `sd_lora`; calling twice with the same seed gives identical pixel arrays; returned seeds are `[7, 8]`.

### Phase 6: Evaluation

- [x] A6.1 Write `src/evaluate.py` per `docs/EVALUATION.md`: image generation with skip-if-exists, FID, KID, CLIP score (V and P), latency and peak VRAM, trainable params, `results.md`, `results.json`, three grid images. Free GPU memory between models.
- [x] A6.2 Accept `--models` to evaluate a subset; models whose weights are missing are skipped with a warning and omitted from the table.

**Definition of done:** `python -m src.evaluate --smoke` writes `.smoke/outputs/eval/results.md` (3 model rows, header identical to the EVALUATION.md template), `results.json`, `grid_prompts_1-8.png`, `grid_prompts_9-15.png`, `grid_val_samples.png`. NaN metric values are acceptable in smoke mode only.

### Phase 7: App

- [x] A7.1 Write `app/app.py` per DESIGN.md section 9: `build_ui(gen)`, input validation (FR-1), model radio from `available_models`, advanced accordion visibility, info line format (FR-7), examples (prompts 1, 4, 7, 9, 14), footer, `gr.Error` handling, queue, CLI flags `--smoke --share --port`. Insert the repo root into `sys.path` at the top so `python app/app.py` works.

**Definition of done:** `python app/app.py --smoke` serves on `http://127.0.0.1:7860`; generating "a red dress" with each model shows images and an info line; a 2-character prompt shows the FR-1 error; Ctrl+C stops it.

### Phase 8: Tests

- [x] A8.1 Write `tests/test_smoke.py` with: `test_colour_naming`, `test_pad_to_square`, `test_paths_local_and_kaggle` (monkeypatch `KAGGLE_KERNEL_RUN_TYPE`), `test_config_merge`, and one ordered end-to-end test `test_pipeline_smoke` that runs `data.main(["--smoke","--synthetic"])`, `train_gan.main(["--smoke"])`, `train_lora.main(["--smoke"])`, the Phase 5 generation checks, `evaluate.main(["--smoke"])`, and `build_ui(gen)` (no launch). The test deletes `.smoke/` at the start.

**Definition of done:** `pytest -q` passes on CPU.

### Phase 9: Notebooks

- [x] A9.1 Create the five notebooks per DESIGN.md 10.2 using `nbformat` (not a new dependency: it ships with Jupyter; if absent, write the `.ipynb` JSON directly). Each has a first Markdown cell with title, platform settings (Kaggle: GPU T4 x2, Internet On, Persistence Files only; Colab: T4 runtime) and expected runtime. Outputs cleared.
- [x] A9.2 Notebook 01 fills the Drive file IDs found in A2.1 and includes the manual fallback instructions (upload to Kaggle dataset `gfd-raw`).
- [x] A9.3 Notebook 05 includes a Markdown cell explaining how to attach the `gfd-weights` Kaggle dataset.

**Definition of done:** `python -c "import json,glob; [json.load(open(p)) for p in glob.glob('notebooks/*.ipynb')]; print('ok')"` prints `ok`; no notebook cell contains `def ` or `class `.

### Phase 10: Final checks and commit

- [x] A10.1 The dash check command in rules.md 2.7 prints nothing.
- [x] A10.2 `grep -rn "TODO\|TBD" src app` prints nothing.
- [x] A10.3 Update README.md only where implementation details changed; append change-log lines to DESIGN.md if any.
- [x] A10.4 `pytest -q` passes again; `git add -A`; confirm `git status` lists no `.smoke/`, `data/`, `weights/`, `outputs/`; commit "Build Generative Fashion Designer pipeline, models, eval and app".

**Definition of done:** clean working tree, one commit, tests green. Report to the user: what was built, test result, and Part B steps.

---

## Part B: GPU runs (team, Kaggle or Colab)

### Phase B1: Publish code

- [ ] B1.1 Push the repo to GitHub (public or with a Kaggle-accessible token-free URL); set `REPO_URL` in all five notebooks.

**Definition of done:** `git clone` of `REPO_URL` works from a Kaggle notebook.

### Phase B2: Data

- [ ] B2.1 Run `01_prepare_data.ipynb` (Kaggle CPU session or Colab).
- [ ] B2.2 Kaggle: Save Version, then create private dataset `gfd-processed` from `data/processed`. Colab: confirm `MyDrive/gfd/processed.zip` exists.

**Definition of done:** `stats.json` shows at least 12,000 rows, 500 `val`; 8 sample images show captions starting with a colour and garment word.

### Phase B3: Train GAN

- [ ] B3.1 Run `02_train_gan.ipynb` on T4 with `gfd-processed` attached (about 1.5 h). If the session stops, rerun; it resumes.

**Definition of done:** `weights/gan/generator.pt` exists; `samples/epoch_120.png` shows recognisable full-body garment shapes with varied colours (not 16 near-identical images, which would indicate mode collapse).

### Phase B4: Train LoRA

- [ ] B4.1 Run `03_train_lora.ipynb` on T4 (about 1.6 h).

**Definition of done:** `weights/lora/pytorch_lora_weights.safetensors` exists (about 13 MB); `samples/step_3000.png` shows studio-style full-body fashion images matching prompts 1, 4, 6, 9; logged loss is finite.

### Phase B5: Publish weights

- [ ] B5.1 Kaggle: create private dataset `gfd-weights` containing `gan/generator.pt` and `lora/pytorch_lora_weights.safetensors`. Also download both files to local `weights/` for the local demo.

**Definition of done:** both files load in notebook 05 (`available_models` lists all three).

### Phase B6: Evaluate

- [ ] B6.1 Run `04_evaluate.ipynb` on T4 with `gfd-processed` and `gfd-weights` attached (about 55 min).
- [ ] B6.2 Copy `results.md` into README.md Results section and slide 8; copy grids into `docs/` only as small JPEG previews if needed for the report (under 500 KB each).
- [ ] B6.3 Fill the manual attribute checklist (EVALUATION.md section 6) in the report.

**Definition of done:** results table complete with 3 rows; latency of `sd_lora` at most 6 s per image.

### Phase B7: Demo

- [ ] B7.1 Run `05_demo.ipynb`; open the share link on a phone and a laptop; try all three models with prompt 1 and seed 42.
- [ ] B7.2 Run locally: `python app/app.py` with weights in `weights/`.
- [ ] B7.3 Save 3 screenshots for slides.

**Definition of done:** public link and local app both generate images; screenshots saved.
