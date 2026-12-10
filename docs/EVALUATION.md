# Evaluation Plan

All numbers are produced by `python -m src.evaluate` (notebook `04_evaluate.ipynb`) on a single T4. Settings are read from `configs/config.yaml` under `eval:`.

## 1. Models compared

| Name | Description | Native resolution |
|---|---|---|
| `gan` | cDCGAN-128 trained from scratch | 128 x 128 |
| `sd_base` | Stable Diffusion v1.5, no LoRA (zero-shot reference) | 512 x 512 |
| `sd_lora` | Stable Diffusion v1.5 + fashion LoRA (ours) | 512 x 512 |

Generation settings for diffusion: DPM-Solver++, 25 steps, guidance 7.5, negative prompt from config, safety checker OFF during evaluation (prevents black images from distorting metrics). GAN: raw 128 px output (no upscaling before metrics).

## 2. Evaluation sets

| Set | Size | Content |
|---|---|---|
| Validation set (V) | 500 | All `split=val` rows of `metadata.csv`. Captions are prompts; images are the real reference distribution. |
| Fixed prompt set (P) | 15 prompts x 4 seeds (0, 1, 2, 3) = 60 images per model | Section 5 below |

For set V, image i of model m uses prompt = caption i and seed = `eval.seed + i` (42 + i).

## 3. Metrics

### 3.1 FID (Frechet Inception Distance), lower is better

- Implementation: `torchmetrics.image.fid.FrechetInceptionDistance(feature=2048, normalize=True)`.
- Real: 500 validation images. Fake: 500 generated images per model (set V).
- Preprocessing: all images converted to float in [0, 1], RGB; torchmetrics resizes to 299 x 299 internally. Real images are fed at 512 px; GAN images at 128 px (noted as a limitation: upsampling blur penalises the GAN).
- Meaning: distance between Gaussian fits of Inception-v3 pool features of real and generated images. Lower means the generated distribution is closer to real fashion photos in quality and diversity.
- Caveat: FID is biased upward at small N; with 500 samples it is used for relative comparison only, never compared to published numbers.

### 3.2 KID (Kernel Inception Distance), lower is better, primary distribution metric

- Implementation: `torchmetrics.image.kid.KernelInceptionDistance(feature=2048, subset_size=100, subsets=50, normalize=True)`.
- Same real and fake sets as FID.
- Reported as mean x 1000 and standard deviation x 1000.
- Why: KID is an unbiased MMD estimate with a polynomial kernel, reliable at 500 samples.

### 3.3 CLIP score, higher is better (text-image alignment)

- Implementation: `torchmetrics.multimodal.clip_score.CLIPScore(model_name_or_path="openai/clip-vit-large-patch14")`.
- Formula: `100 * max(cos(E_img, E_txt), 0)`, averaged over images.
- Computed on set V (500 pairs, caption vs generated image) and on set P (60 pairs per model, prompt vs image).
- Prompts longer than 77 tokens are truncated by the CLIP processor.
- Caveat: SD v1.5 uses the CLIP ViT-L/14 text encoder, the same family as the evaluator, which may favour SD models slightly. The GAN uses CLIP ViT-B/32, a different model, to avoid conditioning directly on the evaluator.

### 3.4 Latency, lower is better

- Per model: 1 warm-up call, then `eval.latency_runs` (10) calls generating 1 image for prompt 1 with seeds 0 to 9; report mean and standard deviation in seconds per image; `torch.cuda.synchronize()` before stopping the timer.
- Record peak VRAM with `torch.cuda.max_memory_allocated()` after resetting stats per model.

### 3.5 Trainable parameters

- `gan`: generator + discriminator parameter count (generator count reported separately).
- `sd_base`: 0.
- `sd_lora`: count of `requires_grad` LoRA parameters.

## 4. Comparison Table Template

`outputs/eval/results.md` is written with exactly this layout (values formatted to 2 decimals, KID to 2 decimals after x 1000):

```markdown
| Model | Resolution | FID (V) | KID x 1000 (V) | CLIP score (V) | CLIP score (P) | Seconds per image (T4) | Peak VRAM (GB) | Trainable params |
|---|---|---|---|---|---|---|---|---|
| GAN (cDCGAN-128) | 128 | 00.00 | 00.00 +/- 0.00 | 00.00 | 00.00 | 0.00 | 0.00 | 27.2 M |
| SD v1.5 base | 512 | 00.00 | 00.00 +/- 0.00 | 00.00 | 00.00 | 0.00 | 0.00 | 0 |
| SD v1.5 + LoRA (ours) | 512 | 00.00 | 00.00 +/- 0.00 | 00.00 | 00.00 | 0.00 | 0.00 | 3.2 M |
```

`outputs/eval/results.json` holds the same values with keys: `model, resolution, fid, kid_mean, kid_std, clip_val, clip_prompts, sec_per_image, peak_vram_gb, trainable_params`, plus `meta: {gpu_name, date, num_val_images, seed, steps, guidance}`.

The final table is copied into `README.md` (Results section) and slide 8.

## 5. Fixed Qualitative Prompt Set (15 prompts)

| ID | Prompt | Garment | Colour | Pattern / material | Sleeves | Neckline |
|---|---|---|---|---|---|---|
| 1 | a red floral sleeveless summer dress with a V-neck | dress | red | floral | sleeveless | V-neck |
| 2 | a black long-sleeve turtleneck sweater with ribbed knit | sweater | black | ribbed knit | long | turtleneck |
| 3 | a white short-sleeve cotton t-shirt with a crew neck | t-shirt | white | plain cotton | short | crew |
| 4 | a navy denim jacket with long sleeves and metal buttons | jacket | navy | denim | long | collar |
| 5 | a yellow striped short-sleeve shirt with a round neckline | shirt | yellow | striped | short | round |
| 6 | a pink pleated midi skirt with a high waist | skirt | pink | pleated | n/a | n/a |
| 7 | a green plaid long-sleeve flannel shirt | shirt | green | plaid | long | collar |
| 8 | a beige trench coat with a belted waist and long sleeves | coat | beige | gabardine | long | lapel |
| 9 | a purple satin off-shoulder evening gown | gown | purple | satin | off-shoulder | off-shoulder |
| 10 | a grey hoodie with long sleeves and a front pocket | hoodie | grey | plain | long | hood |
| 11 | a blue and white checked sleeveless blouse with a square neckline | blouse | blue, white | checked | sleeveless | square |
| 12 | black slim-fit trousers with a white tank top | trousers + top | black, white | plain | sleeveless | scoop |
| 13 | an orange graphic print crop top with short sleeves | crop top | orange | graphic print | short | round |
| 14 | a brown leather jacket over a white t-shirt and blue jeans | jacket + t-shirt + jeans | brown, white, blue | leather, denim | long | collar |
| 15 | a white lace long-sleeve maxi dress with a high neck | dress | white | lace | long | high neck |

Coverage: 12 garment types, 11 colours, 9 patterns or materials, 4 sleeve types (sleeveless, short, long, off-shoulder), 8 neckline types. These prompts are stored in `configs/config.yaml` under `prompts:`; prompts 1, 4, 7, 9, 14 are the app examples; prompts 1, 4, 6, 9 are LoRA validation prompts.

## 6. Qualitative Grids

- `outputs/eval/grid_prompts_1-8.png` and `outputs/eval/grid_prompts_9-15.png`: rows = prompts, columns = [gan seed 0, gan seed 1, sd_base seed 0, sd_base seed 1, sd_lora seed 0, sd_lora seed 1]; each tile 256 x 256 (GAN upscaled with BICUBIC for the grid only); prompt id written in the left margin with PIL default font; column headers at the top.
- `outputs/eval/grid_val_samples.png`: 8 random validation captions (seeded), columns = [real, gan, sd_base, sd_lora].
- Manual checklist (filled by the team in the report, not by code): for each of the 15 prompts mark Y/N for sd_lora on: correct garment type, correct colour, correct sleeves, correct neckline, correct pattern. Report the percentage per attribute.

## 7. Expected Outcomes (hypotheses for the report)

1. `sd_lora` has the lowest FID and KID on V, because it is adapted to the DeepFashion image distribution (pose, background, framing).
2. `sd_base` has CLIP score on P close to `sd_lora`; `sd_lora` must stay at or above 0.95 x `sd_base` (PRD success metric).
3. `gan` has the highest FID and KID and the lowest CLIP score, but is about 50x faster per image.

If a hypothesis fails, the result is reported as is, with an explanation; numbers are never adjusted.

## 8. Runtime Budget (T4)

| Step | Time |
|---|---|
| GAN, 500 + 60 images | under 1 min |
| sd_base, 500 + 60 images, batch 4 | about 22 min |
| sd_lora, 500 + 60 images, batch 4 | about 22 min |
| FID, KID, CLIP score | about 5 min |
| Grids and latency | about 5 min |
| Total | about 55 min |

Generated images are saved to `outputs/eval/images/<model>/val_<i>.png` and `prompt_<id>_seed_<s>.png`, and the script skips any image that already exists, so an interrupted evaluation resumes where it stopped.
