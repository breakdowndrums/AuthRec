"""
Test frames as the look sees them: scene-linear Rec.709. There are no log clips on the Mac, so
display images (sRGB) are turned back into scene light by undoing the plain look (sRGB encode of
the filmic curve): the Rec.709 look then shows each frame exactly as its source file.

Sources (outside the repo, see README): the owner's sample frames from feedback/samples and a
few Kodak test images (Kodak Lossless True Color Image Suite, released for unrestricted use).
"""
import os

import numpy as np
import torch
from PIL import Image

import look

ML = os.path.expanduser("~/Desktop/Android-Projects/AuthRec-ml")
SAMPLES = os.path.expanduser("~/Desktop/Android-Projects/AuthRec/feedback/samples")

# name → (file, crop box as fractions or None)
SOURCES = {
    "keyboard": (SAMPLES + "/2026-10-07-authrec-vs-blackmagic/authrec-1.jpg", None),
    "mic": (SAMPLES + "/2026-10-07-authrec-vs-blackmagic/authrec-2.jpg", None),
    "window": (SAMPLES + "/2026-10-05/x14-2.6x-4k30-tele.jpg", None),
    "garden": (SAMPLES + "/2026-10-06-balance-off-vs-on.jpg", (0.0, 0.08, 0.5, 1.0)),
    "bedroom": (SAMPLES + "/2026-10-05/x14-1x-logc3-tealmaxx-4k-noisy.jpg", None),
    "portrait": (ML + "/kodak/kodim04.png", None),
    "bikes": (ML + "/kodak/kodim05.png", None),
    "stream": (ML + "/kodak/kodim13.png", None),
    "facepaint": (ML + "/kodak/kodim15.png", None),
    "woman": (ML + "/kodak/kodim18.png", None),
    "lighthouse": (ML + "/kodak/kodim21.png", None),
    "parrots": (ML + "/kodak/kodim23.png", None),
}


def filmic_inverse(f):
    """x with filmic(x) = f (0 ≤ f < 1): the positive root of the ACES fit's quadratic in v = 0.6x."""
    f = np.clip(f, 0, 0.995)
    a = 2.43 * f - 2.51
    b = 0.59 * f - 0.03
    c = 0.14 * f
    v = (-b - np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return np.maximum(v, 0) / 0.6


def srgb_to_linear_scene(rgb8):
    s = rgb8.astype(np.float64) / 255
    d = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    return filmic_inverse(d)


def load_display(path, crop=None, size=384):
    im = Image.open(path).convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    im.thumbnail((size, size), Image.LANCZOS)
    return np.asarray(im)


def frame(name, size=384):
    """Scene-linear float32 [H, W, 3] (cached)."""
    cache = f"{ML}/frames/{name}_{size}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    path, crop = SOURCES[name]
    lin = srgb_to_linear_scene(load_display(path, crop, size)).astype(np.float32)
    np.save(cache, lin)
    return lin


def frame_t(name, size=384, device="cpu"):
    return torch.from_numpy(frame(name, size)).to(device)


def chart():
    """The look preview's chart: 32 colour patches, a grey ramp −7..+5 stops, a skin ramp (scene-linear)."""
    patches = [(115,82,68),(194,150,130),(98,122,157),(87,108,67),(133,128,177),(103,189,170),
               (214,126,44),(80,91,166),(193,90,99),(94,60,108),(157,188,64),(224,163,46),
               (56,61,150),(70,148,73),(175,54,60),(231,199,31),(187,86,149),(8,133,161),
               (243,243,242),(200,200,200),(160,160,160),(122,122,121),(85,85,85),(52,52,52),
               (110,160,225),(60,110,200),(45,90,40),(120,150,70),(225,180,150),(150,100,75),(255,60,160),(255,140,40)]
    cell, cols, ramp = 24, 8, 18
    rows = len(patches) // cols
    w, h = cols * cell, rows * cell + 2 * ramp
    out = np.zeros((h, w, 3))
    for i, p in enumerate(patches):
        y, x = divmod(i, cols)
        out[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell] = look.srgb_decode(torch.tensor(p, dtype=torch.float64) / 255).numpy()
    xs = np.arange(w) / (w - 1)
    out[rows * cell:rows * cell + ramp] = (0.18 * 2 ** (-7 + 12 * xs))[None, :, None]
    v = 0.18 * 2 ** (-5 + 9 * xs)
    out[rows * cell + ramp:] = np.stack([v * 1.55, v * 0.95, v * 0.68], -1)[None]
    return out.astype(np.float32)


if __name__ == "__main__":
    for n in SOURCES:
        f = frame(n)
        back = look.render(torch.from_numpy(f).double(), {}).numpy()
        src = load_display(*SOURCES[n]) / 255
        print(f"{n:10s} {f.shape}  plain look vs source: mean |Δ| {np.abs(back - src).mean() * 255:.2f} of 255")
