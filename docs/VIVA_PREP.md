# Viva Preparation

Short, accurate answers. Numbers match `docs/DESIGN.md` and `docs/EVALUATION.md`. Replace result placeholders (FID, KID, CLIP values) with the numbers from `outputs/eval/results.md` before the viva.

## Part 1: 30 Likely Questions

### Problem and approach

**Q1. What does your project do?**
It turns a text description of a garment into original design concept images. We implement a text-conditional GAN (cDCGAN-128) and fine-tune Stable Diffusion v1.5 with LoRA, compare them with FID, KID and CLIP score, and serve both in a Gradio web app.

**Q2. Why both a GAN and a diffusion model?**
The synopsis commits to both, and comparing them on the same data and prompts is the main experiment. The GAN is fast and simple but limited in quality and diversity; diffusion is slower but far higher quality. The comparison makes the trade-off measurable.

**Q3. Why not train a diffusion model from scratch?**
Stable Diffusion v1.5 was trained on billions of image-text pairs over hundreds of thousands of GPU-hours. We have about 30 free GPU-hours per week. Adapting a pretrained model with LoRA reuses that knowledge and specialises it to fashion in about 1.5 hours.

**Q4. Why Stable Diffusion v1.5 and not SDXL or SD-Turbo?**
SD v1.5 is the largest model whose LoRA training fits a 16 GB T4 at 512 px (about 10 to 12 GB with fp16 and gradient checkpointing). SDXL needs more memory at 1024 px. SD-Turbo is adversarially distilled for 1 to 4 step sampling, and ordinary noise-prediction fine-tuning breaks that property.

### GANs

**Q5. How does a GAN work?**
A generator G maps random noise (here plus a text embedding) to an image; a discriminator D tries to tell real images from generated ones. They play a minimax game: G improves until D cannot separate real from fake. At equilibrium the generated distribution matches the data distribution.

**Q6. What is a conditional GAN, and how is text injected in yours?**
A cGAN gives both G and D extra information, here the text. Our G concatenates a 128-d noise vector with a 128-d projection of the 512-d CLIP ViT-B/32 text embedding. Our D uses a projection discriminator: the score is a linear term plus the inner product of the image features with an embedding of the text, so it judges both realism and text match.

**Q7. What is the matching-aware loss?**
From Reed et al. 2016: besides real-with-correct-text (real) and fake-with-text (fake), D also sees real images paired with the wrong caption and must call them fake. This forces D, and so G, to care about text alignment, not only realism.

**Q8. What is mode collapse and how did you reduce it?**
Mode collapse is when G produces only a few kinds of outputs that fool D, ignoring the rest of the data. We use spectral normalisation in D (bounds its Lipschitz constant, smoother gradients), hinge loss, the two time-scale update rule (D learning rate 4e-4, G 1e-4), and DiffAugment so D does not overfit our 12k images. We monitor 16-sample grids every 5 epochs for repeated outputs.

**Q9. What is DiffAugment and why is it needed?**
Differentiable augmentation (colour and translation) applied to both real and fake images before D. With small datasets D memorises the training set and its feedback to G becomes useless. Because the augmentation is differentiable, gradients still flow back to G, and G does not learn to generate augmented images.

**Q10. Why is the GAN only 128 x 128?**
A plain DCGAN becomes unstable and slow above 128 px, and higher resolution needs progressive or style-based architectures that take days to train. 128 px trains in about 80 minutes on a T4, which fits our budget and is enough for a fair baseline.

### Diffusion

**Q11. How does a diffusion model work?**
The forward process gradually adds Gaussian noise to an image over 1,000 steps until it is pure noise. A neural network (UNet) learns the reverse: given a noisy image, the step t and the text, predict the noise that was added. Generation starts from random noise and removes predicted noise step by step.

**Q12. What is a latent diffusion model?**
Instead of denoising 512 x 512 x 3 pixels, Stable Diffusion denoises a 64 x 64 x 4 latent produced by a variational autoencoder (8x downsampling per side, about 48x fewer values). This makes training and sampling far cheaper; the VAE decoder turns the final latent back into an image.

**Q13. What is the latent space?**
A compressed representation learned by a model. In SD it is the VAE's 64 x 64 x 4 tensor. In the GAN it is the 128-d noise vector z; moving through z changes the generated image smoothly. Nearby points give similar images, which is why fixing the seed (and so z) reproduces an image.

**Q14. What is the training loss for the diffusion model?**
Mean squared error between the true noise and the UNet's predicted noise at a random timestep (epsilon prediction), from DDPM. It is a simple regression loss, which is why diffusion training is much more stable than GAN training.

**Q15. What is classifier-free guidance?**
During training we drop the caption 10 percent of the time, so the model learns both conditional and unconditional noise prediction. At sampling, the prediction is `uncond + s * (cond - uncond)` with guidance scale s = 7.5. Higher s follows the prompt more strongly but reduces diversity and can oversaturate.

**Q16. What sampler do you use and why 25 steps?**
DPM-Solver++ (2nd order multistep), a fast ODE solver for diffusion. It reaches quality similar to 50-step DDIM in 25 steps, giving about 4 seconds per 512 px image on a T4.

**Q17. What is the negative prompt?**
A text whose direction is subtracted during guidance (it replaces the empty unconditional prompt). Ours ("lowres, blurry, deformed, bad anatomy, ...") pushes images away from common artefacts.

### LoRA

**Q18. What is LoRA and why use it?**
Low-Rank Adaptation freezes the pretrained weights W and learns an update `delta W = B A`, where A and B have rank r = 16. We add it to the query, key, value and output projections of every UNet attention layer. Only about 3.2 M parameters (0.37 percent of the UNet) are trained, which fits in T4 memory, trains fast, and produces a 13 MB file.

**Q19. What do rank and alpha control?**
Rank r sets the capacity of the update (higher r, more expressive, more memory, more overfitting risk). Alpha scales the update by alpha / r; with alpha = r = 16 the scale is 1. We chose 16 as a middle ground between rank 4 (too weak for a whole domain) and 64 (overfits 12k images).

**Q20. Does LoRA make the model forget general knowledge?**
It can if trained too long. We limit training to 3,000 steps (about one epoch), use caption dropout, and check that CLIP score on our 15 prompts stays at least 95 percent of the base model's score. We can also disable LoRA at inference to compare live, which the app does with "Diffusion (Base)".

### Data

**Q21. Which dataset and why?**
DeepFashion-MultiModal: 44k fashion images, of which 12,701 full-body images have human parsing masks, all with text descriptions. It is the only DeepFashion variant with natural-language captions, which text-to-image training needs. DeepFashion2 has no captions and is our documented fallback.

**Q22. How did you preprocess the data?**
Kept the 12,701 images with masks and captions, padded each to a white square and resized to 512 px, and split 500 for validation with seed 42. Since captions lack colour words, we find the largest garment region in the parsing mask, take its median colour in CIELAB space, map it to the nearest of 13 named colours, and prepend "colour garment," to the caption.

**Q23. What biases does the dataset have?**
Mostly women's apparel, studio lighting, white backgrounds, standing poses, young slim models, and limited skin-tone and body-type diversity. The model inherits these: it renders designs on similar models and may handle menswear, plus-size or non-Western garments (saree, kurta) poorly. We state this as a limitation and do not claim general use.

### Evaluation

**Q24. What does FID measure?**
Frechet Inception Distance fits Gaussians to Inception-v3 features of real and generated images and computes the distance between them (means and covariances). Lower means generated images are closer to real ones in quality and diversity. It needs many samples; with 500 it is biased, so we use it for relative comparison only.

**Q25. Why KID as well?**
Kernel Inception Distance uses the same features but an unbiased MMD estimator, so it is reliable with small samples like our 500. We report the mean and standard deviation over 50 subsets of 100.

**Q26. What is CLIP score?**
Cosine similarity between CLIP embeddings of the prompt and the generated image, times 100. It measures text-image alignment. Caveat: SD uses a CLIP text encoder, so CLIP score may slightly favour SD; we report it alongside human checks of garment, colour, sleeves, neckline and pattern.

**Q27. What were your results?**
(Fill from results.md.) Expected pattern: SD + LoRA has the lowest FID and KID, SD base and SD + LoRA have similar CLIP scores, and the GAN has the worst quality but is about 50x faster.

### Limitations and future scope

**Q28. What are the main limitations?**
Outputs are worn full-body renders, not technical flats or patterns; 512 px resolution; text-only control (no sketch or pose); dataset bias; small evaluation sample; non-commercial licence; GAN limited to 128 px; occasional anatomy artefacts on hands and faces.

**Q29. What is the future scope?**
SDXL or newer base models with more compute; ControlNet for sketch or pose input; flat garment generation from product datasets; inpainting to edit one part (sleeves, neckline); a larger human preference study; multilingual prompts (Hindi); a FastAPI + React product UI.

**Q30. Are generated designs original, and who owns them?**
They are new samples from the learned distribution, not retrieved images, though diffusion models can occasionally reproduce training patterns. The dataset licence is non-commercial, so outputs are for research and education only. Ownership of AI-generated designs is legally unsettled; designers should treat them as inspiration, not final products.

---

## Part 2: 10-Slide Presentation Outline

| # | Title | Content | Visual |
|---|---|---|---|
| 1 | Generative Fashion Designer | Project title, team names and roll numbers, mentor Mr. Shivanshu Upadhyay, GLA University, JOVAC | Hero image: 4 sd_lora outputs for prompt 1 |
| 2 | Problem and Motivation | Ideation is slow and manual; goal: brief to visual concepts in seconds; constraint: free GPUs only | Before/after: text brief to 4 images |
| 3 | Objectives and Scope | 5 objectives (PROPOSAL section 4); in scope vs out of scope in two columns | Two-column list |
| 4 | Dataset and Pipeline | DeepFashion-MultiModal, 12,701 images, 12,201 / 500 split; colour + garment tagging from parsing masks; caption example | Pipeline diagram + one example mask, colour tag and caption |
| 5 | System Architecture | Mermaid architecture from DESIGN.md section 2; Kaggle/Colab/local | Architecture diagram |
| 6 | GAN: cDCGAN-128 | Generator and projection discriminator, hinge + matching-aware loss, spectral norm, DiffAugment, 120 epochs, about 80 min | Block diagram + epoch 5 / 60 / 120 sample grids |
| 7 | Diffusion: SD v1.5 + LoRA | Latent diffusion recap, LoRA r16 on attention, 3.2 M trainable params, 3,000 steps, fp16, classifier-free guidance, DPM-Solver++ 25 steps | LoRA diagram (W + BA) + validation grids at step 500 and 3000 |
| 8 | Results | Comparison table (FID, KID, CLIP V and P, latency, VRAM, params) | Table + bar chart of KID and CLIP score |
| 9 | Qualitative Comparison and Demo | 15-prompt grid excerpt (rows: prompts 1, 6, 9, 14; columns: GAN, base, LoRA); app screenshot; live demo link | Grid + screenshot |
| 10 | Conclusion, Limitations, Future Work | Diffusion + LoRA wins on quality and alignment; GAN wins on speed; limitations (Q28); future (Q29); references | Three-column summary |

Presentation tips: keep the live demo to 2 minutes using prompt 1 with seed 42 across all three models; have the grid images ready on slide 9 in case the share link fails.
