"""
Rough, differentiable stand-ins for the photo dials (Texture / Clarity / Dehaze) and for film
grain, which the app doesn't have. They run on the look's display-referred output, so they only
show the direction and rough size of each dial: the app's own dials (photoFinish: pyramids on log
brightness, Dehaze − as a bloom of the highlights' colour) differ in detail. Grain is a proposal.
"""
import torch
import torch.nn.functional as F

import look


def _blur(x, sigma):
    """Separable Gaussian on [H, W, C]."""
    if sigma <= 0.3:
        return x
    r = int(3 * sigma + 0.5)
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) / sigma) ** 2 / 2)
    k = k / k.sum()
    y = x.permute(2, 0, 1)[None]
    c = y.shape[1]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return y[0].permute(1, 2, 0)


_noise = {}


def _grain_field(h, w, device, dtype):
    key = (h, w, device, dtype)
    if key not in _noise:
        g = torch.Generator().manual_seed(7)
        n = torch.randn(h, w, 1, generator=g, dtype=torch.float32).to(device, dtype)
        n = _blur(n, 0.6)
        _noise[key] = n / n.std()
    return _noise[key]


def apply(srgb, d):
    """srgb [H, W, 3] 0..1 after the look; d: texture / clarity / dehaze (−100..100), grain (0..100)."""
    h, w, _ = srgb.shape
    scale = max(h, w) / 1000          # the app's dials are sized for ~1000 px wide previews and up
    x = srgb
    t = lambda k: d.get(k, 0) / 100 if not torch.is_tensor(d.get(k, 0)) else d[k] / 100
    luma = look.luma(x)[..., None]
    tex, cla, dh, gr = t("texture"), t("clarity"), t("dehaze"), t("grain")
    if torch.is_tensor(tex) or tex:
        x = x + tex * 0.8 * (luma - _blur(luma, 1.5 * scale))
    if torch.is_tensor(cla) or cla:
        mid = 1 - (2 * luma - 1) ** 2
        x = x + cla * 0.7 * mid * (luma - _blur(luma, 25 * scale))
    if torch.is_tensor(dh) or dh:
        pos, neg = torch.relu(torch.as_tensor(dh)), torch.relu(-torch.as_tensor(dh))
        dark = _blur(x.amin(-1, keepdim=True), 8 * scale)
        x = (x - 0.25 * pos * dark) / (1 - 0.25 * pos * dark.clamp(max=0.8))
        bright = torch.relu(x - 0.55) / 0.45
        glow = _blur(bright, 20 * scale) * 0.6 + _blur(bright, 6 * scale) * 0.4
        x = x * (1 - 0.12 * neg) + neg * (0.55 * glow + 0.06)
    if torch.is_tensor(gr) or gr:
        x = x + gr * 0.07 * _grain_field(h, w, x.device, x.dtype) * (0.4 + 0.6 * (1 - (2 * luma - 1) ** 2))
    return x.clamp(0, 1)
