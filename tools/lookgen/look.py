"""
The app's look maths (`com.authrec.color.Looks.render`) in torch, so a look can be rendered on the
Mac and fitted by gradient descent. Same order and constants as the Kotlin; `check_kotlin.py`
compares it with the real class through tools/lookpreview (max error 1 code value of 255).

A look is a dict of the `LookParams` fields (JSON names), as in `*.look.json`. Renders take
scene-linear Rec.709 (0.18 = middle grey), shape [..., 3], and return display sRGB 0..1.

Not here (they're the view's, not the look's): eDR, the dials (see `dials.py` for a rough
stand-in), the LUT strength.
"""
import json
import math

import torch

MIX_CENTRES = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0]
MIX_NAMES = ["Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"]

SCALARS = ["exposure", "contrast", "highlights", "shadows", "fade", "temperature", "tint",
           "saturation", "vibrance", "shadowHue", "shadowTint", "highlightHue", "highlightTint"]
DEFAULTS = dict(exposure=0.0, contrast=0.0, highlights=0.0, shadows=0.0, fade=0.0, temperature=0.0,
                tint=0.0, saturation=1.0, vibrance=0.0, shadowHue=210.0, shadowTint=0.0,
                highlightHue=40.0, highlightTint=0.0, mono=False,
                mixHue=[0.0] * 8, mixSat=[0.0] * 8, mixLum=[0.0] * 8)
# The look editor's slider ranges (LookEditorActivity).
RANGES = dict(exposure=(-2, 2), contrast=(-1, 1), highlights=(-1, 1), shadows=(-1, 1), fade=(0, 1),
              temperature=(-1, 1), tint=(-1, 1), saturation=(0, 2), vibrance=(-1, 1),
              shadowHue=(0, 360), shadowTint=(0, 1), highlightHue=(0, 360), highlightTint=(0, 1),
              mixHue=(-30, 30), mixSat=(-1, 1), mixLum=(-1, 1))


def full(p):
    """Every field present (defaults for the missing), lists of 8."""
    q = dict(DEFAULTS)
    q.update({k: v for k, v in p.items() if k in DEFAULTS})
    for k in ("mixHue", "mixSat", "mixLum"):
        q[k] = list(q[k]) + [0.0] * (8 - len(q[k]))
    return q


def clamp_params(p):
    """Into the editor's ranges (hues wrapped)."""
    q = full(p)
    for k, (lo, hi) in RANGES.items():
        if k in ("shadowHue", "highlightHue"):
            q[k] = float(q[k]) % 360
        elif isinstance(q[k], list):
            q[k] = [float(min(hi, max(lo, v))) for v in q[k]]
        else:
            q[k] = float(min(hi, max(lo, q[k])))
    q["mono"] = bool(q["mono"])
    return q


def load(path):
    """A `.look.json` or `.authrec.json` → params dict."""
    j = json.load(open(path))
    if "look" in j and isinstance(j["look"], dict):
        j = j["look"]
    return full(j["params"])


def _t(v, like):
    return v if torch.is_tensor(v) else torch.tensor(v, dtype=like.dtype, device=like.device)


def luma(c):
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def filmic(x):
    v = (x * 0.6).clamp(min=0)
    return ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0, 1)


def srgb_encode(x):
    # The pow's gradient at 0 is infinite: keep it away from 0 on the branch that isn't taken.
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def srgb_decode(v):
    return torch.where(v <= 0.04045, v / 12.92, ((v.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)


def hue_offset(hue, like):
    """Fully saturated colour at `hue` (degrees) minus its luma; the same as Kotlin's six sectors."""
    h = torch.remainder(_t(hue, like), 360.0) / 60.0
    c = torch.stack([((h - 3).abs() - 1).clamp(0, 1),
                     (2 - (h - 2).abs()).clamp(0, 1),
                     (2 - (h - 4).abs()).clamp(0, 1)])
    return c - luma(c)


def _band(values, hue):
    """Linear blend between the two band centres around `hue` (degrees), wrapping at 360."""
    centres = torch.tensor(MIX_CENTRES + [360.0], dtype=hue.dtype, device=hue.device)
    vals = torch.cat([values, values[:1]])
    j = (torch.searchsorted(centres, hue.contiguous(), right=True) - 1).clamp(0, 7)
    f = (hue - centres[j]) / (centres[j + 1] - centres[j])
    return vals[j] * (1 - f) + vals[j + 1] * f


def _mix(rgb, p):
    chroma = rgb.amax(-1) - rgb.amin(-1)
    hue = torch.remainder(torch.rad2deg(torch.atan2(math.sqrt(3.0) * (rgb[..., 1] - rgb[..., 2]),
                                                    2 * rgb[..., 0] - rgb[..., 1] - rgb[..., 2])) + 360, 360)
    angle = torch.deg2rad(_band(_t(p["mixHue"], rgb), hue))
    sat = 1 + _band(_t(p["mixSat"], rgb), hue)
    lum = _band(_t(p["mixLum"], rgb), hue)
    l0 = luma(rgb)
    grey = rgb.mean(-1, keepdim=True)
    c = rgb - grey
    s3 = 1 / math.sqrt(3.0)
    kxc = torch.stack([s3 * (c[..., 2] - c[..., 1]), s3 * (c[..., 0] - c[..., 2]), s3 * (c[..., 1] - c[..., 0])], -1)
    out = grey + sat[..., None] * (c * torch.cos(angle)[..., None] + kxc * torch.sin(angle)[..., None])
    dl = luma(out) - l0
    gain = 2.0 ** (lum * 0.6 * smoothstep(0.0, 0.25, chroma))
    out = (out - dl[..., None]) * gain[..., None]
    return torch.where((chroma < 1e-4)[..., None], rgb, out)


def render(lin, p, mono=None):
    """Scene-linear Rec.709 [..., 3] → display sRGB 0..1, as `Looks.render`. Params may be tensors."""
    p = p if all(k in p for k in DEFAULTS) else full(p)
    mono = p["mono"] if mono is None else mono
    T = lambda k: _t(p[k], lin)
    gain = 2.0 ** T("exposure")
    temp, tint = T("temperature"), T("tint")
    x = lin * gain * torch.stack([1 + 0.3 * temp, 1 - 0.25 * tint, 1 - 0.3 * temp])

    y = srgb_encode(filmic(x))
    c = T("contrast")
    y = torch.where(c >= 0, y + (y * y * (3 - 2 * y) - y) * c, 0.5 + (y - 0.5) * (1 + c))
    h = T("highlights")
    y = y + h * 0.3 * smoothstep(0.45, 1.0, y) * torch.where(h > 0, 1 - y, y)
    s = T("shadows")
    y = y + s * 0.3 * (1 - smoothstep(0.0, 0.55, y)) * torch.where(s > 0, 1 - y, y)
    rgb = y.clamp(0, 1)

    tone_luma = luma(rgb)[..., None]
    if mono:
        rgb = tone_luma.expand_as(rgb)
    else:
        sat = (rgb.amax(-1) - rgb.amin(-1)).clamp(0, 1)[..., None]
        amount = T("saturation") * (1 + T("vibrance") * (1 - sat))
        rgb = tone_luma + (rgb - tone_luma) * amount
        rgb = _mix(rgb, p)

    l = luma(rgb)[..., None]
    shadow_w = 1 - smoothstep(0.0, 0.55, l)
    high_w = smoothstep(0.45, 1.0, l)
    rgb = rgb + T("shadowTint") * 0.15 * shadow_w * hue_offset(p["shadowHue"], lin) \
              + T("highlightTint") * 0.15 * high_w * hue_offset(p["highlightHue"], lin)
    f = T("fade")
    return (0.1 * f + rgb * (1 - 0.15 * f)).clamp(0, 1)


def to_json(p, name="Generated"):
    """`*.look.json` text the app loads (Look.load)."""
    q = clamp_params(p)
    params = {k: round(q[k], 4) for k in SCALARS}
    params["mono"] = q["mono"]
    for k in ("mixHue", "mixSat", "mixLum"):
        params[k] = [round(v, 4) for v in q[k]]
    return json.dumps({"name": name, "params": params}, indent=2)
