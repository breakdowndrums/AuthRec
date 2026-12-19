"""
Reference image → look parameters, by optimising the app's own look (look.py, differentiable)
until what it makes matches the reference. No ML model: gradient descent on ~40 numbers.

Two cases:
- `fit_paired`: the reference is the user's own frame graded elsewhere (same pixels): match the
  pixels in Lab. Says how much of a grade the parameters can express at all.
- `fit_style`: the reference is any other picture: match colour statistics (tone quantiles,
  colour cast per tonal band, chroma spread, per-hue-band chroma and lightness) of the user's
  frame under the look to the reference's. Optionally relative to a prior (what neutral photos
  look like on average), so a sunset's orange isn't all taken for the grade.
"""
import math

import torch

import colour
import look

SCALAR_RANGES = {k: look.RANGES[k] for k in
                 ("exposure", "contrast", "highlights", "shadows", "fade", "temperature", "tint", "saturation", "vibrance")}
NEUTRAL = look.full({})


class Params(torch.nn.Module):
    """Unconstrained variables → a look within the editor's ranges. Split tones are 2-D vectors
    (length = amount, angle = hue), so hue has no seam and zero amount is reachable smoothly."""

    def __init__(self, init=None, mix=True, freeze=()):
        super().__init__()
        p = look.full(init or {})
        self.mix = mix
        self.freeze = set(freeze)
        self.s = torch.nn.ParameterDict()
        for k, (lo, hi) in SCALAR_RANGES.items():
            u = (min(max(p[k], lo + 1e-3), hi - 1e-3) - lo) / (hi - lo)
            self.s[k] = torch.nn.Parameter(torch.tensor(math.log(u / (1 - u))))
        def vec(amount, hue):
            a = max(amount, 0.02)
            return torch.nn.Parameter(torch.tensor([a * math.cos(math.radians(hue)), a * math.sin(math.radians(hue))]))
        self.shadow = vec(p["shadowTint"], p["shadowHue"])
        self.high = vec(p["highlightTint"], p["highlightHue"])
        self.mixHue = torch.nn.Parameter(torch.atanh(torch.tensor(p["mixHue"]) / 30.5))
        self.mixSat = torch.nn.Parameter(torch.atanh(torch.tensor(p["mixSat"]).clamp(-0.99, 0.99)))
        self.mixLum = torch.nn.Parameter(torch.atanh(torch.tensor(p["mixLum"]).clamp(-0.99, 0.99)))

    def look(self):
        out = {}
        for k, (lo, hi) in SCALAR_RANGES.items():
            out[k] = torch.tensor(float(NEUTRAL[k])) if k in self.freeze else lo + (hi - lo) * torch.sigmoid(self.s[k])
        for name, v in (("shadow", self.shadow), ("highlight", self.high)):
            out[name + "Tint"] = torch.linalg.vector_norm(v).clamp(max=1)
            out[name + "Hue"] = torch.remainder(torch.rad2deg(torch.atan2(v[1], v[0])), 360)
        z = torch.zeros(8)
        out["mixHue"] = 30 * torch.tanh(self.mixHue) if self.mix else z
        out["mixSat"] = torch.tanh(self.mixSat) if self.mix else z
        out["mixLum"] = torch.tanh(self.mixLum) if self.mix else z
        out["mono"] = False
        return out

    def plain(self, mono):
        p = {k: (v.detach().tolist() if torch.is_tensor(v) and v.dim() else float(v.detach() if torch.is_tensor(v) else v))
             for k, v in self.look().items() if k != "mono"}
        p["mono"] = mono
        return look.clamp_params(p)


def regulariser(p, mix_weight=1.0):
    """Prefer the plainest look that does the job (and an editable one: small mixer values)."""
    r = 0.0
    for k, (lo, hi) in SCALAR_RANGES.items():
        r = r + ((p[k] - NEUTRAL[k]) / (hi - lo)) ** 2
    r = r + 0.5 * (p["shadowTint"] ** 2 + p["highlightTint"] ** 2)
    r = r + mix_weight * ((p["mixHue"] / 30) ** 2 + p["mixSat"] ** 2 + p["mixLum"] ** 2).sum() / 4
    return r


def _optimise(loss_fn, init=None, steps=300, lr=0.05, mix=True, reg=0.02, freeze=()):
    best = None
    for mono in (False, True):
        m = Params(init, mix=mix, freeze=freeze)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        for i in range(steps):
            p = m.look()
            loss = loss_fn(p, mono) + reg * regulariser(p)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = m.look()
            final = float(loss_fn(p, mono) + reg * regulariser(p))
        if best is None or final < best[0]:
            best = (final, m.plain(mono))
    return best[1], best[0]


# ---------- paired: same frame ----------

def fit_paired(base_lin, ref_srgb, steps=400, **kw):
    """`base_lin`: the frame, scene-linear [H, W, 3]; `ref_srgb`: the same frame graded, 0..1."""
    target = colour.lab(ref_srgb)
    def loss(p, mono):
        return (colour.lab(look.render(base_lin, p, mono=mono)) - target).pow(2).sum(-1).add(1e-6).sqrt().mean()
    return _optimise(loss, steps=steps, reg=kw.pop("reg", 0.01), **kw)


# ---------- unpaired: style statistics ----------

QUANTS = torch.tensor([0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
HUE_CENTRES = torch.arange(8) * 45.0


def stats(srgb):
    """Colour statistics of an image (any size), as a dict of tensors; differentiable."""
    L = colour.lab(srgb).reshape(-1, 3)
    l, a, b = L[:, 0], L[:, 1], L[:, 2]
    chroma = torch.hypot(a, b) + 1e-6
    out = {"Lq": torch.quantile(l, QUANTS.to(l)), "Cq": torch.quantile(chroma, QUANTS[1:-1].to(l))}
    # Colour cast per tonal band (soft bands over L*).
    bands = torch.stack([torch.sigmoid((35 - l) / 6), torch.sigmoid((l - 35) / 6) * torch.sigmoid((70 - l) / 6),
                         torch.sigmoid((l - 70) / 6)])
    w = bands / (bands.sum(1, keepdim=True) + 1e-6)
    out["cast"] = torch.stack([w @ a, w @ b], 1)          # [3 bands, a/b]
    out["bandMass"] = bands.mean(1)
    # Per hue sector (soft): mean chroma and lightness of the colourful pixels.
    hue = torch.rad2deg(torch.atan2(b, a))
    d = torch.remainder(hue[None] - HUE_CENTRES.to(l)[:, None] + 180, 360) - 180
    hw = torch.exp(-(d / 30) ** 2) * torch.sigmoid((chroma - 8) / 3)[None]
    mass = hw.sum(1) + 1e-6
    out["hueC"] = (hw @ chroma) / mass
    out["hueL"] = (hw @ l) / mass
    out["hueMass"] = hw.mean(1)
    return out


def style_distance(s, t, weights=None):
    """How far apart two images' styles are (Lab units, roughly)."""
    w = dict(Lq=1.0, Cq=0.7, cast=1.5, hue=0.5)
    w.update(weights or {})
    d = w["Lq"] * (s["Lq"] - t["Lq"]).abs().mean()
    d = d + w["Cq"] * (s["Cq"] - t["Cq"]).abs().mean()
    d = d + w["cast"] * ((s["cast"] - t["cast"]).norm(dim=1) * torch.sqrt(s["bandMass"] * t["bandMass"]).clamp(min=0.02)).sum() \
        / torch.sqrt(s["bandMass"] * t["bandMass"]).clamp(min=0.02).sum()
    hm = torch.sqrt(s["hueMass"] * t["hueMass"])
    d = d + w["hue"] * (hm * ((s["hueC"] - t["hueC"]).abs() + 0.5 * (s["hueL"] - t["hueL"]).abs())).sum() / (hm.sum() + 1e-6)
    return d


def shift(s, base, prior, k):
    """Stats `s` moved by k × (base − prior): the reference as it would look on the base's scene."""
    out = dict(s)
    for key in ("Lq", "Cq", "cast"):
        out[key] = s[key] + k * (base[key] - prior[key])
    return out


def fit_style(base_lin, ref_srgb, prior=None, relative=0.0, steps=300, **kw):
    """`relative` 0: match the reference's statistics as they are; 1: match its difference from
    `prior` (the average neutral photo's stats) as a difference from the base's own neutral."""
    target = stats(ref_srgb)
    if prior is not None and relative:
        target = shift(target, stats(look.render(base_lin, NEUTRAL)), prior, relative)
    target = {k: v.detach() for k, v in target.items()}
    def loss(p, mono):
        return style_distance(stats(look.render(base_lin, p, mono=mono)), target)
    return _optimise(loss, steps=steps, reg=kw.pop("reg", 0.3), mix=kw.pop("mix", False), **kw)


def mean_stats(frames_lin):
    """The prior: average stats of neutral renders."""
    ss = [stats(look.render(f, NEUTRAL)) for f in frames_lin]
    return {k: torch.stack([s[k] for s in ss]).mean(0) for k in ss[0]}
