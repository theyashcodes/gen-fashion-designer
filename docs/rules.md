# Project Rules for the Developer

These rules are mandatory. When a rule conflicts with a habit or a default, the rule wins. When `docs/DESIGN.md` and these rules conflict, these rules win and the conflict is recorded in the DESIGN.md change log.

## 1. Scope discipline

1. Build exactly what `docs/DESIGN.md` specifies, in the order of `docs/TASKS.md`. Tick each checkbox in TASKS.md as it is completed.
2. Do NOT build: authentication, user accounts, databases, payment, Docker, CI pipelines, cloud deployment infrastructure, REST APIs (the FastAPI + React option is a stretch item only after every phase is done), image or sketch inputs, ControlNet, try-on, extra models beyond `gan`, `sd_base`, `sd_lora`.
3. Do not add features, CLI flags, config keys or files that are not in DESIGN.md. If one is truly required, add it, and record it in the DESIGN.md change log with one line of reason.
4. Do not create extra documentation files. Update the existing ones.

## 2. Language, versions, style

1. Python 3.11 (code must also run on 3.10: no `match` statements, no 3.11-only stdlib features).
2. Dependencies only from `requirements.txt` plus preinstalled torch and torchvision. Never add a dependency for something achievable in under 30 lines.
3. Style: PEP 8, 4-space indent, line length 110, type hints on public functions, f-strings, `pathlib.Path` for all paths.
4. Docstrings: one line per public function or class. Comments only for the "why".
5. Names: modules and functions `snake_case`, classes `PascalCase`, constants `UPPER_SNAKE`.
6. Every CLI module has `def main(argv: list[str] | None = None) -> None` using `argparse`, and `if __name__ == "__main__": main()`. Tests call `main([...])` directly.
7. **No em dashes or en dashes anywhere**: not in code, comments, docstrings, log messages, UI text, notebooks, generated Markdown or commit messages. Use a colon, comma, parentheses or a plain hyphen instead. Check before finishing with `python -c "import pathlib; [print(p) for p in pathlib.Path('.').rglob('*') if p.is_file() and '.venv' not in p.parts and '.git' not in p.parts and p.suffix in {'.py','.md','.yaml','.ipynb','.txt'} and any(c in p.read_text(encoding='utf-8') for c in '\u2014\u2013')]"` (must print nothing).
8. ASCII only in source files and UI strings.

## 3. Notebook versus src split

1. All logic lives in `src/` and `app/`. Notebooks only: clone the repo, install requirements, call `python -m src.<module>` or `python app/app.py`, and display images or tables.
2. A notebook cell must never contain a function definition, a training loop or model code.
3. Notebooks are committed with outputs cleared.

## 4. Configuration

1. Every hyperparameter, model id, prompt, size and count lives in `configs/config.yaml`. Smoke overrides live only in `configs/smoke.yaml`.
2. Code reads values from the config dict; no magic numbers in `src/` except mathematical constants (for example the Lab conversion matrix and the VAE scaling factor read from `vae.config.scaling_factor`).
3. The 15 evaluation prompts exist only in `configs/config.yaml` under `prompts:`. Code, app examples and validation prompts reference them by id.

## 5. Paths and environments

1. No hardcoded absolute paths outside `src/paths.py`. Every module gets directories from `get_paths(smoke)`.
2. Environment detection (kaggle, colab, local) follows DESIGN.md section 10.1 exactly. `GFD_ROOT` overrides the work root.
3. The same command must work unchanged on Kaggle, Colab and local.

## 6. Reproducibility

1. Call `seed_everything(cfg["seed"])` at the start of every CLI.
2. The data split uses `numpy.random.default_rng(42)` on rows sorted by file name.
3. Generation seeds follow `seed + i` for image i. GAN latent vectors are drawn on CPU generators.
4. Checkpoints store and restore RNG states.
5. Log the resolved config (as YAML) at the start of every training and evaluation run to `<outputs>/logs/`.

## 7. Weights, data and git

1. Never commit datasets, processed images, weights, checkpoints, caches or outputs. `.gitignore` must exclude: `data/`, `weights/`, `outputs/`, `.smoke/`, `*.pt`, `*.ckpt`, `*.safetensors`, `*.npy`, `*.zip`, `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`, `.env`.
2. Never put tokens or credentials in code, notebooks or config. SD v1.5 from `stable-diffusion-v1-5/stable-diffusion-v1-5` needs no token.
3. Commit messages: imperative mood, under 72 characters for the subject.

## 8. Error handling

1. Fail fast with a clear message at trust boundaries: missing raw files, missing processed data, missing weights, wrong image counts. Use exceptions with messages that say what to run next (for example "Run notebooks/01_prepare_data.ipynb first.").
2. Do not wrap code in broad `try/except Exception: pass`. Catch only specific exceptions you can handle (`torch.cuda.OutOfMemoryError` in generation, `FileNotFoundError` for optional weights).
3. In the app, every user-facing error is a `gr.Error` with a plain sentence; the app must keep running.
4. Missing optional weights are not errors: the model is removed from `available_models` and a warning is logged.
5. Corrupt or unreadable images in data preparation: skip the row, count it, log the total skipped at the end. Abort if more than 2 percent are skipped.

## 9. Compute budget

1. Every training job must fit in at most 14 GB VRAM and at most 2.5 h on a T4. Do not raise batch size, resolution, rank or steps above DESIGN.md values.
2. Do not reinstall torch on Kaggle or Colab.
3. Use fp16 for SD on GPU; fp32 on CPU. GAN trains in fp32.
4. Free GPU memory between models in evaluation (`del`, `gc.collect()`, `torch.cuda.empty_cache()`).

## 10. Testing and verification

1. `pytest -q` must pass on CPU before the build is declared done. Smoke runs use `--smoke` and never touch real data or real weights directories.
2. A phase in TASKS.md is done only when its "definition of done" checks pass.
3. If a library API named in DESIGN.md does not exist in the installed version, use the nearest equivalent in that library, keep behaviour identical, and record it in the DESIGN.md change log.
4. If installing a pinned range fails, relax only the upper bound of that package, retest, and record it in the change log.

## 11. Things the developer must not do

1. Do not run full training or full evaluation locally; those run on Kaggle or Colab GPUs by the team using the notebooks.
2. Do not download the full dataset locally unless the user asks.
3. Do not change model choices, metrics or prompts.
4. Do not leave TODO, TBD or placeholder code in `src/` or `app/`. The only allowed placeholders are `REPO_URL` and the three Drive file IDs in notebooks if they cannot be read from the dataset README, and team member names in README.md.
