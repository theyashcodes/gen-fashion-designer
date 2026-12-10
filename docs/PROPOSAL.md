# Project Proposal: Generative Fashion Designer

**Program:** JOVAC, B.Tech (CSE, AI and ML)
**Institution:** GLA University, Mathura
**Mentor:** Mr. Shivanshu Upadhyay
**Project title:** Generative Fashion Designer: Text-to-Clothing Design Generation using GANs and Diffusion Models

---

## 1. Abstract

This project builds an AI system that converts a short natural-language description of a garment, for example "a red floral sleeveless summer dress with a V-neck", into original clothing design concept images. Two families of generative models are implemented and compared on the same data: (a) a text-conditional Generative Adversarial Network (cDCGAN-128) trained from scratch, and (b) Stable Diffusion v1.5 adapted to the fashion domain with Low-Rank Adaptation (SD-LoRA). Both models are trained on image and caption pairs from the DeepFashion-MultiModal dataset, entirely on free cloud GPUs (Kaggle and Google Colab, NVIDIA T4 or P100). The system is evaluated with Frechet Inception Distance (FID), Kernel Inception Distance (KID) and CLIP score, and is demonstrated through a Gradio web interface.

## 2. Problem Statement

Fashion design ideation is slow and manual. A designer converts a verbal brief ("summer collection, floral, sleeveless, V-neck") into sketches or mood boards, and each iteration can take hours. Existing general-purpose image generators are not specialised for garments and often produce inconsistent clothing structure. There is a need for a lightweight, domain-adapted system that turns a text brief into multiple visual design concepts in seconds, and that can be trained and run on freely available compute.

## 3. Motivation

1. **Ideation speed:** Generating several visual variants of a brief in seconds lets designers explore more options before committing to samples.
2. **Lower cost of exploration:** Physical sampling and manual illustration are expensive; generated concepts filter ideas early.
3. **Academic value:** The project contrasts the two dominant generative paradigms (adversarial and diffusion) on one dataset and one task, which gives a controlled, explainable comparison.
4. **Accessibility:** By constraining all training to free GPUs, the work shows that domain adaptation of large generative models is feasible for students.

## 4. Objectives

1. Build a reproducible data pipeline that converts DeepFashion-MultiModal into 12,201 training and 500 validation image-caption pairs at 512 x 512, with automatically added colour and garment tags.
2. Train a text-conditional GAN (cDCGAN-128) that generates 128 x 128 garment images from CLIP text embeddings.
3. Fine-tune Stable Diffusion v1.5 with LoRA (rank 16) to generate 512 x 512 garment images that follow fashion-specific prompts.
4. Quantitatively compare three systems (cDCGAN-128, SD v1.5 base, SD v1.5 + LoRA) using FID, KID and CLIP score, plus a fixed qualitative prompt set of 15 prompts.
5. Deliver a web demo (Gradio) where a user enters a prompt, chooses a model, seed and number of images, and views results in a gallery, runnable on Kaggle, Colab (public share link) and locally.

## 5. Scope

**In scope**

- Text-only input (English prompts up to 77 CLIP tokens).
- Two generators: cDCGAN-128 and SD v1.5 + LoRA; SD v1.5 base used as a reference.
- Training and inference on a single free GPU (T4 16 GB or P100 16 GB).
- Offline evaluation with FID, KID, CLIP score and qualitative grids.
- Gradio web demo with public share link.

**Out of scope**

- Image, sketch or pose inputs (no image-to-image, no ControlNet).
- Virtual try-on, 3D garments, sewing patterns or technical flats.
- User accounts, authentication, databases, payment, or production deployment infrastructure.
- Commercial use of generated images (dataset licence is non-commercial).
- Training a diffusion model from scratch.

## 6. Methodology Summary

1. **Data:** Download DeepFashion-MultiModal (images, human parsing masks, textual descriptions). Keep only the 12,701 full-body images that have parsing masks. Pad each image to a square with a white background, resize to 512 x 512, and build a caption of the form "`<colour> <garment>, <cleaned description>`" where colour and garment are extracted automatically from the parsing mask. Split 500 images (seed 42) for validation.
2. **GAN baseline:** A conditional DCGAN generator (z of 128 dims plus a 128-dim projection of a 512-dim CLIP ViT-B/32 text embedding) produces 128 x 128 images. A spectrally normalised projection discriminator with hinge loss, matching-aware mismatched-text loss and Differentiable Augmentation is trained for 120 epochs.
3. **Diffusion model:** Stable Diffusion v1.5 is frozen and LoRA adapters (rank 16, alpha 16) are inserted into the UNet attention projections. Training uses the standard noise-prediction (epsilon) MSE objective in fp16 mixed precision for 3,000 optimiser steps at effective batch size 4, with 10 percent caption dropout to preserve classifier-free guidance.
4. **Evaluation:** FID and KID on 500 validation captions (one image per caption per model), CLIP score on the same set and on the 15 fixed prompts, generation latency on T4, and qualitative grids.
5. **Demo:** A Gradio Blocks app loads both models and exposes prompt, model choice, seed, number of images, steps and guidance.

## 7. Dataset

| Item | Detail |
|---|---|
| Primary | DeepFashion-MultiModal (Jiang et al., 2022, released with Text2Human) |
| Content used | 12,701 full-body images (750 x 1101), human parsing masks, textual descriptions |
| Access | GitHub repository `yumingj/DeepFashion-MultiModal`; files hosted on Google Drive links listed in its README |
| Licence | Non-commercial research use only; images inherit the DeepFashion agreement (Liu et al., 2016) |
| Fallback | DeepFashion2 (Ge et al., 2019), access by request form; captions built from category label and extracted colour |

## 8. Tools and Technologies

Python 3.11, PyTorch 2.x, Hugging Face Diffusers 0.3x, Transformers 4.x, PEFT 0.x, TorchMetrics 1.x (FID, KID, CLIP score), Gradio 5.x, PyYAML, Pillow, NumPy, Kaggle Notebooks and Google Colab (NVIDIA T4 or P100), Git and GitHub.

## 9. Expected Outcomes

1. A domain-adapted SD v1.5 + LoRA model (about 3.2 M trainable parameters, about 13 MB of adapter weights) that produces 512 x 512 garment concepts in about 4 seconds per image on a T4.
2. A cDCGAN-128 baseline (approximately 15 M generator parameters) trained from scratch.
3. A comparison table showing that SD + LoRA achieves lower FID and KID than the GAN and SD base on the fashion validation set, with comparable or better CLIP score.
4. A working web demo with a public share link, plus a report, slides and viva preparation material.

## 10. Timeline (10 working days)

| Day | Activity | Deliverable |
|---|---|---|
| 1 | Planning documents, repository scaffold | docs/, repo skeleton |
| 2 | Code build (data, GAN, LoRA, generation, evaluation, app) with CPU smoke tests | src/, app/, tests/ passing |
| 3 | Dataset download and preprocessing | data/processed (12,701 pairs) |
| 4 | GAN training (about 1.5 h) | weights/gan/generator.pt |
| 5 | LoRA training (about 1.5 h) | weights/lora/pytorch_lora_weights.safetensors |
| 6 | Evaluation run | outputs/eval/results.md, grids |
| 7 | Demo on Kaggle and locally | Public share link, screenshots |
| 8 | Report writing | Final report |
| 9 | Slides and viva preparation | 10-slide deck |
| 10 | Buffer, rehearsal | Presentation |

## 11. References

1. I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, Y. Bengio. "Generative Adversarial Nets." NeurIPS, 2014.
2. M. Mirza, S. Osindero. "Conditional Generative Adversarial Nets." arXiv:1411.1784, 2014.
3. A. Radford, L. Metz, S. Chintala. "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks." ICLR, 2016 (arXiv:1511.06434).
4. S. Reed, Z. Akata, X. Yan, L. Logeswaran, B. Schiele, H. Lee. "Generative Adversarial Text to Image Synthesis." ICML, 2016.
5. T. Miyato, T. Kataoka, M. Koyama, Y. Yoshida. "Spectral Normalization for Generative Adversarial Networks." ICLR, 2018.
6. T. Miyato, M. Koyama. "cGANs with Projection Discriminator." ICLR, 2018.
7. S. Zhao, Z. Liu, J. Lin, J.-Y. Zhu, S. Han. "Differentiable Augmentation for Data-Efficient GAN Training." NeurIPS, 2020.
8. J. Ho, A. Jain, P. Abbeel. "Denoising Diffusion Probabilistic Models." NeurIPS, 2020.
9. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. "High-Resolution Image Synthesis with Latent Diffusion Models." CVPR, 2022.
10. J. Ho, T. Salimans. "Classifier-Free Diffusion Guidance." arXiv:2207.12598, 2022.
11. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR, 2022.
12. A. Radford, J. W. Kim, C. Hallacy, et al. "Learning Transferable Visual Models From Natural Language Supervision (CLIP)." ICML, 2021.
13. Z. Liu, P. Luo, S. Qiu, X. Wang, X. Tang. "DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations." CVPR, 2016.
14. Y. Ge, R. Zhang, X. Wang, X. Tang, P. Luo. "DeepFashion2: A Versatile Benchmark for Detection, Pose Estimation, Segmentation and Re-Identification of Clothing Images." CVPR, 2019.
15. Y. Jiang, S. Yang, H. Qiu, W. Wu, C. C. Loy, Z. Liu. "Text2Human: Text-Driven Controllable Human Image Generation." ACM Transactions on Graphics (SIGGRAPH), 2022.
16. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium." NeurIPS, 2017.
17. M. Binkowski, D. J. Sutherland, M. Arbel, A. Gretton. "Demystifying MMD GANs." ICLR, 2018.
18. J. Hessel, A. Holtzman, M. Forbes, R. Le Bras, Y. Choi. "CLIPScore: A Reference-free Evaluation Metric for Image Captioning." EMNLP, 2021.
19. C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, J. Zhu. "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models." arXiv:2211.01095, 2022.
