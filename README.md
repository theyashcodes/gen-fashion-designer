# Generative Fashion Designer

Generate original clothing design concepts from text, for example "a red floral sleeveless summer dress with a V-neck", using a diffusion model (Stable Diffusion v1.5 + LoRA) and a GAN baseline (cDCGAN-128), both trained on DeepFashion-MultiModal with free GPUs.

B.Tech (CSE, AI and ML) project under the JOVAC program, GLA University, Mathura.

## Overview

| Model | Name in app | Resolution | Role |
|---|---|---|---|
| `sd_lora` | Diffusion (LoRA) | 512 x 512 | Main model: SD v1.5 fine-tuned with LoRA (rank 16) |
| `sd_base` | Diffusion (Base) | 512 x 512 | Reference: SD v1.5 without LoRA |
| `gan` | GAN (cDCGAN-128) | 128 x 128 | Baseline: text-conditional DCGAN on CLIP embeddings |

Pipeline: DeepFashion-MultiModal (12,701 full-body images with parsing masks and captions) is padded and resized to 512 px; a colour and garment tag extracted from the parsing mask is prepended to every caption; 500 images are held out for evaluation. Metrics: FID, KID, CLIP score, latency. Demo: Gradio web app with public share link.

Documentation: [Proposal](docs/PROPOSAL.md), [PRD](docs/PRD.md), [Design](docs/DESIGN.md), [Evaluation](docs/EVALUATION.md), [Tasks](docs/TASKS.md), [Viva prep](docs/VIVA_PREP.md).

## Dataset and licence

DeepFashion-MultiModal: https://github.com/yumingj/DeepFashion-MultiModal. Download `image.zip`, `segm.zip` and the captions file from the Google Drive links in its README. The dataset is for non-commercial research use only and inherits the DeepFashion agreement; generated images from this project are for research and education only.

## Setup

### Kaggle (recommended)

1. Push this repo to GitHub as `VenuGopal811/gen-fashion-designer` (public, so Kaggle can clone it without a token). The notebooks already point there.
2. Import a notebook into Kaggle. Settings: Accelerator "GPU T4 x2", Internet "On", Persistence "Files only".
3. Run `01_prepare_data.ipynb`, then Save Version and create a private dataset `gfd-processed` from `data/processed`.
4. Attach `gfd-processed` to the training, evaluation and demo notebooks.

### Google Colab

1. Open a notebook from `notebooks/` in Colab, Runtime > Change runtime type > T4 GPU.
2. The first cell mounts Google Drive; everything is stored in `MyDrive/gfd`, so checkpoints survive disconnects.
3. Run `01_prepare_data.ipynb` once; later notebooks unzip `MyDrive/gfd/processed.zip` automatically.

### Local

Requires Python 3.11 and, for diffusion, an NVIDIA GPU with at least 6 GB VRAM (GAN works on CPU).

```bash
git clone https://github.com/VenuGopal811/gen-fashion-designer.git gen-fashion-designer
cd gen-fashion-designer
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pytest -q                         # CPU smoke test of the whole pipeline
```

Place trained weights at `weights/gan/generator.pt` and `weights/lora/pytorch_lora_weights.safetensors`.

## Training

| Step | Command | Notebook | Time on T4 |
|---|---|---|---|
| Prepare data | `python -m src.data` | `01_prepare_data.ipynb` | about 10 min + download |
| Train GAN | `python -m src.train_gan` | `02_train_gan.ipynb` | about 80 min |
| Train LoRA | `python -m src.train_lora` | `03_train_lora.ipynb` | about 95 min |
| Evaluate | `python -m src.evaluate` | `04_evaluate.ipynb` | about 55 min |

All hyperparameters are in `configs/config.yaml`. Training checkpoints every 5 epochs (GAN) or 500 steps (LoRA) and resumes automatically if rerun after a session timeout. Add `--smoke` to any command for a tiny CPU run on synthetic data.

## Running the demo

- Kaggle or Colab: run `05_demo.ipynb` (attach `gfd-weights` on Kaggle). A public `gradio.live` link is printed.
- Local: `python app/app.py` then open http://127.0.0.1:7860.

Controls: prompt, model (Diffusion LoRA, Diffusion Base, GAN), number of images (1 to 4), seed (-1 for random), steps and guidance (diffusion only).

## Results

To be filled from `outputs/eval/results.md` after Phase B6.

| Model | Resolution | FID (V) | KID x 1000 (V) | CLIP score (V) | CLIP score (P) | Seconds per image (T4) | Peak VRAM (GB) | Trainable params |
|---|---|---|---|---|---|---|---|---|
| GAN (cDCGAN-128) | 128 | | | | | | | 27.2 M |
| SD v1.5 base | 512 | | | | | | | 0 |
| SD v1.5 + LoRA (ours) | 512 | | | | | | | 3.2 M |

Qualitative grids: `outputs/eval/grid_prompts_1-8.png`, `outputs/eval/grid_prompts_9-15.png`.

## Project structure

```
configs/     config.yaml (all settings), smoke.yaml (CPU test overrides)
docs/        proposal, PRD, design, rules, tasks, evaluation, viva prep
src/         data, gan, train_gan, train_lora, generate, evaluate, config, paths
app/         Gradio app
notebooks/   01 to 05, thin wrappers for Kaggle and Colab
tests/       CPU smoke tests
```

## Team and credits

- Team:
  - Venugopal (2415500512)
  - Vikram Singh (2415500513)
  - Yash Gupta (2415500519)

- Mentor: Mr. Shivanshu Upadhyay
- Institution: GLA University, Mathura (JOVAC program)

Built on Stable Diffusion v1.5 (CreativeML OpenRAIL-M licence), CLIP (OpenAI), Hugging Face Diffusers, Transformers and PEFT, and the DeepFashion-MultiModal dataset (Jiang et al., Text2Human, SIGGRAPH 2022).
