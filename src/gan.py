"""cDCGAN-128: CLIP text encoder wrapper, generator, projection discriminator and DiffAugment."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from transformers import CLIPTextModelWithProjection, CLIPTokenizer


class TextEncoder:
    """Frozen CLIP text tower returning L2-normalised projected embeddings."""

    def __init__(self, model_id: str, device: str = "cpu", max_length: int = 77):
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_id).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.max_length = max_length

    def token_count(self, prompt: str) -> int:
        """Number of tokens including start and end tokens, without truncation."""
        return len(self.tokenizer(prompt).input_ids)

    @torch.no_grad()
    def encode(self, prompts: list) -> torch.Tensor:
        """Encode prompts to [B, text_dim] unit vectors."""
        tokens = self.tokenizer(list(prompts), padding="max_length", truncation=True,
                                max_length=self.max_length, return_tensors="pt").to(self.device)
        return F.normalize(self.model(**tokens).text_embeds, dim=-1)


def weights_init(module: nn.Module) -> None:
    """DCGAN init: N(0, 0.02) for conv and linear, N(1, 0.02) for batch norm weights."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def _up(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU(True))


class Generator(nn.Module):
    """Text-conditional DCGAN generator: (z, text embedding) to a 3 x 128 x 128 image in [-1, 1]."""

    def __init__(self, z_dim: int = 128, text_dim: int = 512, cond_dim: int = 128):
        super().__init__()
        self.z_dim = z_dim
        self.text_proj = nn.Sequential(nn.Linear(text_dim, cond_dim), nn.LeakyReLU(0.2, True))
        self.fc = nn.Sequential(nn.Linear(z_dim + cond_dim, 1024 * 4 * 4), nn.BatchNorm1d(1024 * 4 * 4),
                                nn.ReLU(True))
        self.net = nn.Sequential(_up(1024, 512), _up(512, 256), _up(256, 128), _up(128, 64), _up(64, 32),
                                 nn.Conv2d(32, 3, 3, 1, 1), nn.Tanh())
        self.apply(weights_init)

    def forward(self, z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.fc(torch.cat([z, self.text_proj(e)], dim=1)).view(-1, 1024, 4, 4)
        return self.net(h)


class Discriminator(nn.Module):
    """Spectrally normalised projection discriminator conditioned on the text embedding."""

    def __init__(self, text_dim: int = 512):
        super().__init__()
        chans = [3, 64, 128, 256, 512, 1024]
        layers = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            layers += [spectral_norm(nn.Conv2d(cin, cout, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        self.features = nn.Sequential(*layers)
        self.out = spectral_norm(nn.Linear(1024, 1))
        self.embed = spectral_norm(nn.Linear(text_dim, 1024))
        self.apply(weights_init)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.features(x).sum(dim=[2, 3])
        return (self.out(h) + (self.embed(e) * h).sum(dim=1, keepdim=True)).squeeze(1)


def _brightness(x):
    return x + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5)


def _saturation(x):
    mean = x.mean(dim=1, keepdim=True)
    return (x - mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) * 2) + mean


def _contrast(x):
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) + 0.5) + mean


def _translation(x, ratio: float = 0.125):
    b, _, h, w = x.shape
    sx, sy = int(h * ratio + 0.5), int(w * ratio + 0.5)
    tx = torch.randint(-sx, sx + 1, size=[b, 1, 1], device=x.device)
    ty = torch.randint(-sy, sy + 1, size=[b, 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
    gx = torch.clamp(gx + tx + 1, 0, h + 1)
    gy = torch.clamp(gy + ty + 1, 0, w + 1)
    padded = F.pad(x, [1, 1, 1, 1])
    return padded.permute(0, 2, 3, 1).contiguous()[gb, gx, gy].permute(0, 3, 1, 2)


_POLICIES = {"color": [_brightness, _saturation, _contrast], "translation": [_translation]}


def diff_augment(x: torch.Tensor, policy: str = "color,translation") -> torch.Tensor:
    """Differentiable augmentation (Zhao et al. 2020) applied to every image shown to D."""
    for name in filter(None, policy.split(",")):
        for fn in _POLICIES[name.strip()]:
            x = fn(x)
    return x.contiguous()


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    """Parameter count of a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
