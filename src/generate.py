"""Model loading and a single generate() API shared by the app and evaluation."""
import io
import json
import logging
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

from src.paths import find_weight, get_paths

MODEL_ORDER = ["sd_lora", "sd_base", "gan"]
LORA_FILE = "pytorch_lora_weights.safetensors"


def load_gan(path, device: str = "cpu"):
    """Load weights/gan/generator.pt as an eval-mode Generator; text_model_id is attached to it."""
    import torch
    from src.gan import Generator

    ckpt = torch.load(path, map_location=device, weights_only=False)
    gen = Generator(**ckpt["config"]).to(device).eval()
    gen.load_state_dict(ckpt["state_dict"])
    gen.text_model_id = ckpt["text_model_id"]
    return gen


class FashionGenerator:
    """Holds the SD pipeline (with optional LoRA) and the GAN, and generates images from prompts."""

    def __init__(self, cfg: dict, load_sd: bool = True, load_gan: bool = True,
                 safety_checker: bool | None = None):
        self.cfg = cfg
        self.paths = get_paths(cfg["smoke"])
        self.pipe = None
        self.gan = None
        self.text_encoder = None
        self.lora_loaded = False
        self.remote_url = os.environ.get("GFD_INFERENCE_URL", "").strip()
        if self.remote_url:
            self.device = "remote"
            self.dtype = None
            logging.info("Using remote inference URL: %s", self.remote_url)
            return
        import torch

        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32
            torch.set_num_threads(max(1, os.cpu_count() or 4))
        safety = cfg["generate"]["safety_checker"] if safety_checker is None else safety_checker
        if load_sd:
            try:
                self._load_sd(safety)
            except OSError as err:  # network error, missing cache or offline without files
                self.pipe, self.lora_loaded = None, False
                logging.warning("Stable Diffusion could not be loaded (%s); sd_base and sd_lora disabled.",
                                err)
        if load_gan:
            try:
                self._load_gan()
            except OSError as err:  # CLIP text encoder not downloadable or not cached
                self.gan = None
                logging.warning("GAN could not be loaded (%s); gan disabled.", err)

    def _load_sd(self, safety: bool) -> None:
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        sd = self.cfg["sd"]
        # Load the fp16 files when the variant is fp16 so the cached download is reused, then cast on CPU.
        kwargs = {"torch_dtype": torch.float16 if sd["variant"] == "fp16" else self.dtype}
        if sd["variant"]:
            kwargs["variant"] = sd["variant"]
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            kwargs["local_files_only"] = True
        if not safety:
            kwargs.update(safety_checker=None, requires_safety_checker=False)
        pipe = StableDiffusionPipeline.from_pretrained(sd["base_model_id"], **kwargs)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,
                                                                 algorithm_type="dpmsolver++",
                                                                 use_karras_sigmas=True)
        lora_path = find_weight(self.paths, f"lora/{LORA_FILE}")
        if lora_path is not None:
            pipe.load_lora_weights(str(lora_path.parent), weight_name=LORA_FILE)
            self.lora_loaded = True
            logging.info("Loaded LoRA weights from %s", lora_path)
        else:
            logging.warning("LoRA weights not found; sd_lora disabled.")
        pipe.set_progress_bar_config(disable=True)
        pipe = pipe.to(self.device, self.dtype)
        if self.device == "mps":
            pipe.enable_attention_slicing()
            pipe.vae.enable_slicing()
            pipe.vae.to(dtype=torch.float32)
        self.pipe = pipe

    def _load_gan(self) -> None:
        from src.gan import TextEncoder

        gan_path = find_weight(self.paths, "gan/generator.pt")
        if gan_path is None:
            logging.warning("GAN weights not found; gan disabled.")
            return
        self.gan = load_gan(gan_path, self.device)
        self.text_encoder = TextEncoder(self.gan.text_model_id, self.device,
                                        self.cfg["text_encoder"]["max_length"])
        logging.info("Loaded GAN generator from %s", gan_path)

    @property
    def available_models(self) -> list:
        """Models that can generate with the weights that were found."""
        if self.remote_url:
            return ["sd_base"]
        ok = {"sd_lora": self.pipe is not None and self.lora_loaded, "sd_base": self.pipe is not None,
              "gan": self.gan is not None}
        return [m for m in MODEL_ORDER if ok[m]]

    def _token_count(self, prompt: str, model: str) -> int:
        if self.remote_url:
            return len((prompt or "").split())
        tokenizer = self.text_encoder.tokenizer if model == "gan" else self.pipe.tokenizer
        return len(tokenizer(prompt).input_ids)

    def _aihorde_generate(self, prompt: str, n: int, steps: int, guidance: float,
                          resolution: int | None) -> list:
        res = int(resolution or self.cfg["sd"]["resolution"])
        res = max(256, min(512, (res // 64) * 64))
        api_key = os.environ.get("AI_HORDE_API_KEY", "0000000000").strip() or "0000000000"
        headers = {
            "apikey": api_key,
            "Content-Type": "application/json",
            "Client-Agent": "GenerativeFashionDesigner:1.0",
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        }
        payload = {
            "prompt": f"{prompt} ### {self.cfg['sd']['negative_prompt']}",
            "params": {
                "sampler_name": "k_euler",
                "cfg_scale": float(guidance),
                "width": res,
                "height": res,
                "steps": min(25, max(8, int(steps))),
                "n": int(n),
            },
            "nsfw": False,
            "censor_nsfw": True,
        }
        req = urllib.request.Request(
            "https://aihorde.net/api/v2/generate/async",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                job_id = json.loads(resp.read().decode("utf-8"))["id"]
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "ignore")[:200]
            raise RuntimeError(f"AI Horde submit failed (HTTP {err.code}): {detail or err.reason}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"AI Horde submit failed: {err}") from err

        status_url = f"https://aihorde.net/api/v2/generate/status/{job_id}"
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            time.sleep(3)
            sreq = urllib.request.Request(status_url, headers=headers)
            with urllib.request.urlopen(sreq, timeout=20) as sresp:
                status = json.loads(sresp.read().decode("utf-8"))
            if status.get("faulted"):
                raise RuntimeError("AI Horde worker faulted; please try again.")
            if status.get("done") or status.get("finished"):
                images = []
                for g in status.get("generations", []):
                    img_ref = g.get("img", "")
                    if img_ref.startswith("http"):
                        with urllib.request.urlopen(img_ref, timeout=30) as iresp:
                            images.append(Image.open(io.BytesIO(iresp.read())).convert("RGB"))
                    elif img_ref:
                        import base64
                        images.append(Image.open(io.BytesIO(base64.b64decode(img_ref))).convert("RGB"))
                if images:
                    return images
                raise RuntimeError("AI Horde returned no images.")
        raise RuntimeError("AI Horde timed out waiting for a free GPU worker; please retry.")

    def _pollinations_generate(self, prompt: str, n: int, resolution: int | None) -> list:
        res = int(resolution or self.cfg["sd"]["resolution"])
        q = urllib.parse.quote(prompt, safe="")
        images = []
        for _ in range(n):
            seed = secrets.randbelow(999999)
            url = (f"https://gen.pollinations.ai/image/{q}"
                   f"?model=flux&width={res}&height={res}&seed={seed}&nologo=true")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    images.append(Image.open(io.BytesIO(resp.read())).convert("RGB"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "ignore")[:200]
                raise RuntimeError(f"Pollinations failed (HTTP {err.code}): {detail or err.reason}") from err
            except urllib.error.URLError as err:
                raise RuntimeError(f"Pollinations failed: {err}") from err
        return images

    def _remote_generate(self, prompt: str, n: int, steps: int, guidance: float, resolution: int | None) -> list:
        mode = self.remote_url.lower()
        if mode == "aihorde" or "aihorde.net" in mode:
            return self._aihorde_generate(prompt, n, steps, guidance, resolution)
        if mode == "pollinations" or "pollinations.ai" in mode:
            try:
                return self._pollinations_generate(prompt, n, resolution)
            except RuntimeError as err:
                logging.warning("Pollinations failed (%s); falling back to AI Horde.", err)
                return self._aihorde_generate(prompt, n, steps, guidance, resolution)

        token = os.environ.get("HF_TOKEN", "").strip()
        if "huggingface.co" in self.remote_url or not self.remote_url.startswith("http"):
            from huggingface_hub import InferenceClient

            model_id = self.remote_url
            if "/models/" in model_id:
                model_id = model_id.split("/models/", 1)[1].strip("/")
            client = InferenceClient(provider="auto", api_key=token or None)
            images = []
            for _ in range(n):
                try:
                    images.append(client.text_to_image(prompt, model=model_id).convert("RGB"))
                except Exception as hf_err:
                    logging.warning("HF Inference failed (%s); falling back to AI Horde.", hf_err)
                    return self._aihorde_generate(prompt, n, steps, guidance, resolution)
            return images

        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        res = int(resolution or self.cfg["sd"]["resolution"])
        is_flux = "flux" in self.remote_url.lower()
        params = ({"num_inference_steps": min(4, int(steps))} if is_flux else {
            "negative_prompt": self.cfg["sd"]["negative_prompt"],
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance),
            "width": res,
            "height": res,
        })
        images = []
        for _ in range(n):
            payloads = [
                {"inputs": prompt, "parameters": params},
                {"inputs": prompt},
            ]
            last_err = None
            for payload in payloads:
                req = urllib.request.Request(
                    self.remote_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        images.append(Image.open(io.BytesIO(resp.read())).convert("RGB"))
                        last_err = None
                        break
                except urllib.error.HTTPError as err:
                    detail = err.read().decode("utf-8", "ignore")[:200]
                    last_err = RuntimeError(f"Remote inference failed (HTTP {err.code}): {detail or err.reason}")
                    if err.code != 400:
                        break
                except urllib.error.URLError as err:
                    last_err = RuntimeError(f"Remote inference failed: {err}")
                    break
            if last_err is not None:
                raise last_err
        return images

    def _sync(self) -> None:
        if self.device in ("cuda", "mps"):
            import torch
            if self.device == "cuda":
                torch.cuda.synchronize()
            else:
                torch.mps.synchronize()

    def generate_raw_gan(self, prompts: list, seeds: list) -> list:
        """GAN images at native 128 px, one prompt per seed; z drawn on CPU per seed for portability."""
        import torch

        with torch.no_grad():
            z = torch.stack([torch.randn(self.gan.z_dim, generator=torch.Generator().manual_seed(s))
                             for s in seeds])
            e = self.text_encoder.encode(prompts)
            out = self.gan(z.to(self.device), e).clamp(-1, 1)
            arr = ((out + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a) for a in arr]

    def _sd(self, prompts: list, seeds: list, steps: int, guidance: float, use_lora: bool,
            resolution: int | None = None):
        import torch

        if use_lora:
            self.pipe.enable_lora()
        elif self.lora_loaded:
            self.pipe.disable_lora()
        res = int(resolution or self.cfg["sd"]["resolution"])
        gens = [torch.Generator(self.device).manual_seed(s) for s in seeds]
        call_kw = {
            "prompt": list(prompts),
            "negative_prompt": [self.cfg["sd"]["negative_prompt"]] * len(prompts),
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "height": res,
            "width": res,
            "generator": gens,
        }
        with torch.no_grad():
            if self.pipe.vae.dtype != self.dtype:
                latents = self.pipe(**call_kw, output_type="latent").images.to(dtype=self.pipe.vae.dtype)
                image = self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
                return self.pipe.image_processor.postprocess(image, output_type="pil"), 0
            out = self.pipe(**call_kw)
        flags = getattr(out, "nsfw_content_detected", None) or []
        return out.images, int(sum(bool(f) for f in flags))

    def generate_batch(self, prompts: list, seeds: list, model: str, steps: int, guidance: float) -> list:
        """Native-resolution images, one per (prompt, seed) pair; used by evaluation."""
        if model == "gan":
            return self.generate_raw_gan(prompts, seeds)
        return self._sd(prompts, seeds, steps, guidance, model == "sd_lora")[0]

    def generate(self, prompt: str, model: str = "sd_lora", seed: int = 42, n: int = 1, steps: int = 25,
                 guidance: float = 7.5, display: bool = True, resolution: int | None = None) -> dict:
        """Generate n images; image i uses seed + i. GAN output is upscaled to 512 when display is True."""
        if model not in self.available_models:
            raise ValueError(f"Model '{model}' is not available. Available: {self.available_models}")
        if seed == -1:
            seed = secrets.randbelow(2**31 - 1)
        seeds = [int(seed) + i for i in range(int(n))]
        truncated = self._token_count(prompt, model) > 77
        nsfw = 0
        try:
            self._sync()
            start = time.perf_counter()
            if self.remote_url:
                images = self._remote_generate(prompt, len(seeds), int(steps), float(guidance), resolution)
            elif model == "gan":
                images = self.generate_raw_gan([prompt] * len(seeds), seeds)
                if display:
                    images = [im.resize((512, 512), Image.BICUBIC) for im in images]
            else:
                images, nsfw = self._sd([prompt] * len(seeds), seeds, int(steps), float(guidance),
                                        model == "sd_lora", resolution=resolution)
            self._sync()
            seconds = time.perf_counter() - start
            if self.device == "mps":
                import torch
                torch.mps.empty_cache()
        except RuntimeError as err:
            if self.device == "cuda":
                import torch
                torch.cuda.empty_cache()
                raise RuntimeError("GPU out of memory, try fewer images") from err
            if self.device == "mps":
                import torch
                torch.mps.empty_cache()
                if "out of memory" in str(err).lower():
                    raise RuntimeError("MPS out of memory, try lower resolution (256px) or fewer images") from err
            raise
        return {"images": images, "seeds": seeds, "seconds": seconds, "truncated": truncated,
                "nsfw_hidden": nsfw}
