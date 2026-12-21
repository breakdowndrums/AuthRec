#!/usr/bin/env python3
"""Reference scenes for the look editor and Make a look: log frames to judge a look on when what
the camera sees is no use (a dark room). Two are painted here in scene light by code (real range:
lights well over white, shadows many stops down), two are CC0 photographs (photos/SOURCES.md)
turned back into scene light.

    python3 -m venv venv && ./venv/bin/pip install numpy pillow
    ./venv/bin/python tools/refframes/make.py app/src/main/assets/frames [--preview out/]

Writes `<n>-<name>.webp`, Apple Log (Rec.2020), 960x540; the app turns them into the log it is
working in (`ReferenceFrames.load`). The file name is the label ("2-skin-tones" → "Skin tones").
`--preview` also writes each as the plain Rec.709 look shows it. A frame of a real Log clip
works the same way: 960x540, Apple Log, dropped into that folder.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 960, 540
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
X, Y = xx / W, yy / H  # 0..1, y down


def blur(a, r):
    if a.ndim == 3:
        return np.stack([blur(a[..., c], r) for c in range(3)], -1)
    # Three box blurs: near enough a Gaussian of radius r (Pillow's own won't take float images).
    k = max(1, int(round(r * 0.6)))
    out = a.astype(np.float32)
    for _ in range(3):
        for axis in (0, 1):
            pad = [(k + 1, k) if ax == axis else (0, 0) for ax in (0, 1)]
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis, dtype=np.float64)
            n = out.shape[axis]
            hi = np.take(c, np.arange(2 * k + 1, 2 * k + 1 + n), axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            out = ((hi - lo) / (2 * k + 1)).astype(np.float32)
    return out


def noise(seed, cell, octaves=4):
    """Smooth noise 0..1: random grids scaled up, summed over octaves."""
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W), np.float32)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        gw, gh = max(2, int(W / cell) + 2), max(2, int(H / cell) + 2)
        g = Image.fromarray(rng.random((gh, gw), np.float32), "F").resize((W, H), Image.BICUBIC)
        out += amp * np.asarray(g, np.float32)
        total += amp
        amp *= 0.5
        cell /= 2
    return np.clip(out / total, 0, 1)


def rgb(r, g, b):
    return np.array([r, g, b], np.float32)


def mix(a, b, t):
    t = np.clip(t, 0, 1)
    if t.ndim == 2:
        t = t[..., None]
    return a * (1 - t) + b * t


def step(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def disc(cx, cy, r, soft=0.004):
    """1 inside a circle (in units of the frame's height), soft edge."""
    d = np.hypot((X - cx) * W / H, Y - cy)
    return 1 - step(r - soft, r + soft, d)


def ellipse(cx, cy, rx, ry, soft=0.02):
    d = np.hypot((X - cx) * W / H / rx, (Y - cy) / ry)
    return 1 - step(1 - soft, 1 + soft, d)


def box(x0, y0, x1, y1, soft=0.002):
    return step(x0 - soft, x0 + soft, X) * (1 - step(x1 - soft, x1 + soft, X)) * step(y0 - soft, y0 + soft, Y) * (1 - step(y1 - soft, y1 + soft, Y))


def paint(img, mask, colour):
    return mix(img, np.broadcast_to(colour, img.shape) if np.ndim(colour) == 1 else colour, mask)


def grain(img, seed, amount=0.02):
    """Sensor-like noise: a little, relative to the light, with a floor."""
    rng = np.random.default_rng(seed)
    return img + rng.normal(0, 1, img.shape).astype(np.float32) * (amount * np.sqrt(np.maximum(img, 0) * 0.18) + 0.0006)


# ---- Scenes: scene-linear Rec.709, 0.18 = middle grey ----

def daylight():
    """A summer field: blue sky with clouds, far hills, trees, grass, a yellow crop."""
    horizon = 0.56
    up = np.clip((horizon - Y) / horizon, 0, 1)
    img = mix(rgb(0.78, 0.86, 1.0), rgb(0.16, 0.30, 0.72), up ** 0.7) * 1.1
    cl = step(0.52, 0.72, noise(3, 260, 5) * (0.55 + 0.9 * up))
    shade = 0.55 + 0.45 * step(0.3, 0.8, noise(4, 90, 3))
    img = paint(img, cl * 0.92, rgb(1.9, 1.88, 1.85) * shade[..., None])
    sun = np.exp(-(((X - 0.82) * W / H) ** 2 + (Y - 0.1) ** 2) / 0.02)
    img += sun[..., None] * rgb(1.6, 1.4, 1.0)
    # Far hills, hazy blue-green.
    ridge = horizon - 0.07 * noise(5, 300, 3)[0][None, :] - 0.02
    img = paint(img, step(-0.004, 0.004, Y - ridge), rgb(0.16, 0.24, 0.30))
    # Ground: grass with the light across it, cloud shadows.
    n = noise(6, 60, 5)
    ground = step(-0.003, 0.003, Y - horizon)
    grass = mix(rgb(0.05, 0.12, 0.025), rgb(0.16, 0.30, 0.06), n) * (0.6 + 0.8 * step(0.35, 0.7, noise(7, 320, 2)))[..., None]
    img = paint(img, ground, grass)
    # The crop: a yellow band running away.
    band = ground * step(0.60, 0.63, Y) * (1 - step(0.74, 0.80, Y + 0.05 * (X - 0.5)))
    img = paint(img, band, mix(rgb(0.50, 0.42, 0.03), rgb(0.85, 0.70, 0.05), noise(8, 14, 3)))
    # Trees on the horizon and one near, with their own dark.
    leaves = noise(9, 10, 4)
    for cx, cy, r in [(0.12, 0.50, 0.075), (0.21, 0.52, 0.055), (0.30, 0.535, 0.035), (0.68, 0.53, 0.04), (0.93, 0.44, 0.15)]:
        m = disc(cx, cy, r * (0.85 + 0.3 * noise(int(cx * 100), 40, 3)), 0.01)
        lit = step(0.0, 1.0, (cx - X) * 2 + (cy - Y) * 3 + 0.5)
        tree = mix(rgb(0.012, 0.03, 0.01), rgb(0.07, 0.15, 0.03), leaves * (0.3 + 0.7 * lit))
        img = paint(img, m, tree)
        img = paint(img, box(cx - 0.006, cy + r * 0.6, cx + 0.006, cy + r * 1.25), rgb(0.03, 0.02, 0.012))
    # A dirt track in the foreground.
    track = ground * (1 - step(0.02, 0.05, np.abs(X - 0.45 - (Y - 1) * 0.35) / (Y - horizon + 0.05) * 0.2))
    img = paint(img, track * 0.9, rgb(0.30, 0.22, 0.13) * (0.7 + 0.5 * n)[..., None])
    return grain(img, 11)


def skin():
    """Three figures with light, medium and deep skin by a window light, greens out of focus behind."""
    n = noise(21, 200, 3)
    bg = mix(rgb(0.03, 0.06, 0.025), rgb(0.20, 0.30, 0.08), n)
    rng = np.random.default_rng(22)
    spots = np.zeros((H, W, 3), np.float32)
    for _ in range(46):
        c = rgb(*rng.choice([(0.9, 1.1, 0.4), (1.3, 1.0, 0.5), (0.5, 0.9, 0.5), (1.5, 1.4, 1.1)]))
        spots += disc(rng.random(), rng.random() * 0.8, 0.02 + 0.04 * rng.random(), 0.006)[..., None] * c * (0.15 + 0.5 * rng.random())
    img = blur(bg + spots, 5)
    key = np.array([-0.55, -0.5, 0.67], np.float32)  # from the upper left, towards the viewer
    key /= np.linalg.norm(key)

    def ball(cx, cy, rx, ry):
        """Mask and lighting (key + sky fill) of an ellipsoid."""
        nx = (X - cx) * W / H / rx
        ny = (Y - cy) / ry
        r2 = nx * nx + ny * ny
        nz = np.sqrt(np.clip(1 - r2, 0, 1))
        lam = np.clip(nx * key[0] + ny * key[1] + nz * key[2], 0, 1)
        return 1 - step(0.96, 1.02, np.sqrt(r2)), lam, nz

    figures = [(0.19, rgb(0.62, 0.41, 0.31), rgb(0.30, 0.17, 0.06), rgb(0.75, 0.76, 0.78)),   # light skin, fair hair, white shirt
               (0.50, rgb(0.42, 0.24, 0.15), rgb(0.015, 0.012, 0.01), rgb(0.07, 0.13, 0.30)),  # medium, black hair, blue shirt
               (0.81, rgb(0.17, 0.085, 0.05), rgb(0.01, 0.008, 0.007), rgb(0.55, 0.10, 0.07))]  # deep, red shirt
    for cx, tone, hair, shirt in figures:
        def lit(colour, lam, nz, shine=0.0):
            light = rgb(1.45, 1.35, 1.2) * lam[..., None] + rgb(0.10, 0.13, 0.17)
            # Skin lets light through at the edge of the shadow: a little red there.
            edge = (step(0.0, 0.25, lam) * (1 - step(0.25, 0.6, lam)))[..., None] * rgb(0.10, 0.02, 0.0) * shine
            spec = (np.clip(lam, 0, 1) ** 40)[..., None] * 0.35 * shine
            return colour * light + colour * edge + spec
        m, lam, nz = ball(cx, 1.04, 0.24, 0.38)   # shoulders
        img = paint(img, m, lit(shirt, lam, nz))
        m, lam, nz = ball(cx, 0.60, 0.05, 0.10)   # neck
        img = paint(img, m, lit(tone * 0.9, lam * 0.6, nz, 1.0))
        m, lam, nz = ball(cx, 0.385, 0.115, 0.165)  # hair behind the head
        img = paint(img, m, lit(hair, lam, nz))
        m, lam, nz = ball(cx, 0.43, 0.095, 0.15)  # head
        img = paint(img, m, lit(tone, lam, nz, 1.0))
        cheeks = ellipse(cx - 0.035, 0.47, 0.03, 0.03, 0.9) + ellipse(cx + 0.04, 0.47, 0.03, 0.03, 0.9)
        img = img * (1 - 0.10 * (m * cheeks)[..., None] * rgb(0.0, 1.0, 0.9))
        lips = ellipse(cx, 0.525, 0.03, 0.012, 0.5) * m
        img = img * (1 - 0.35 * lips[..., None] * rgb(0.1, 1.0, 0.8))
        for ex in (-0.036, 0.036):
            img = paint(img, ellipse(cx + ex, 0.415, 0.014, 0.008, 0.4) * m, rgb(0.02, 0.015, 0.012))
    return grain(img, 23)


def night():
    """A street after rain: dark house fronts, lit windows, signs, sodium lamps, the wet road."""
    img = mix(rgb(0.012, 0.016, 0.035), rgb(0.002, 0.003, 0.008), Y * 1.8)
    road = 0.62
    rng = np.random.default_rng(31)
    x = 0.0
    while x < 1:
        w = 0.08 + 0.1 * rng.random()
        top = 0.08 + 0.28 * rng.random()
        img = paint(img, box(x, top, x + w, road), rgb(0.006, 0.007, 0.010) * (0.6 + 0.8 * rng.random()))
        for wy in np.arange(top + 0.03, road - 0.10, 0.055):
            for wx in np.arange(x + 0.012, x + w - 0.02, 0.028):
                if rng.random() < 0.3:
                    c = rgb(*rng.choice([(1.6, 1.0, 0.45), (1.2, 0.95, 0.6), (0.5, 0.75, 1.3), (1.9, 1.5, 1.0)]))
                    img = paint(img, box(wx, wy, wx + 0.016, wy + 0.032, 0.001), c * (0.25 + 1.2 * rng.random()))
        x += w + 0.004
    glow = np.zeros((H, W, 3), np.float32)
    # Signs: far brighter than white, so they clip unless the look brings them in.
    for x0, y0, x1, y1, c in [(0.07, 0.40, 0.19, 0.435, (9.0, 0.5, 3.5)), (0.33, 0.46, 0.36, 0.60, (0.4, 6.0, 8.0)),
                              (0.60, 0.42, 0.74, 0.45, (8.0, 1.2, 0.3)), (0.84, 0.47, 0.93, 0.50, (0.8, 7.0, 1.5))]:
        glow = paint(glow, box(x0, y0, x1, y1, 0.002), rgb(*c))
    # Lamps down the street, and two cars' lights.
    for lx, ly, r in [(0.25, 0.30, 0.012), (0.52, 0.36, 0.008), (0.71, 0.40, 0.006), (0.80, 0.42, 0.004)]:
        glow = paint(glow, disc(lx, ly, r), rgb(14.0, 7.0, 1.2))
        img = paint(img, box(lx - 0.002, ly, lx + 0.002, road), rgb(0.01, 0.01, 0.012))
    for cx in (0.455, 0.475):
        glow = paint(glow, disc(cx, 0.60, 0.006), rgb(12.0, 12.0, 11.0))
    for cx in (0.565, 0.58):
        glow = paint(glow, disc(cx, 0.605, 0.004), rgb(6.0, 0.15, 0.1))
    lights = glow + blur(glow, 6) * 0.5 + blur(glow, 30) * 0.22
    img = img + lights
    # The wet road: what is above it, mirrored, drawn out downwards and broken by the surface.
    above = np.ascontiguousarray(img[: int(road * H)][::-1])
    refl = np.zeros_like(img)
    rows = H - int(road * H)
    above = above.astype(np.float32)
    mirror = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(above[..., c]), "F").resize((W, rows), Image.BILINEAR), np.float32) for c in range(3)], -1)
    mirror = blur(mirror, 3)
    streak = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(mirror[..., c]), "F").resize((W, max(1, rows // 6)), Image.BILINEAR).resize((W, rows), Image.BICUBIC), np.float32) for c in range(3)], -1)
    ripple = (0.35 + 0.65 * noise(33, 26, 3))[int(road * H):]
    refl[int(road * H):] = (0.35 * mirror + 0.4 * streak) * ripple[..., None]
    asphalt = rgb(0.006, 0.007, 0.009) * (0.5 + noise(34, 8, 3))[..., None]
    img = paint(img, step(road - 0.004, road + 0.004, Y), asphalt + refl)
    return grain(img, 35, 0.03)


def interior():
    """A room in the evening: a lamp's warm light, cold daylight left in the window, dark corners."""
    wall = rgb(0.42, 0.36, 0.30)
    lamp = (0.70, 0.40)
    d2 = ((X - lamp[0]) * W / H) ** 2 + (Y - lamp[1]) ** 2
    warm = (0.9 / (0.05 + d2 * 9))[..., None] * rgb(1.0, 0.56, 0.22)
    win = box(0.07, 0.10, 0.33, 0.60)
    cold = (np.exp(-(((X - 0.2) * W / H) ** 2 * 1.2 + (Y - 0.45) ** 2 * 2.5)) * 0.10)[..., None] * rgb(0.55, 0.75, 1.0)
    img = wall * (warm * 0.30 + cold + 0.02) * (0.85 + 0.3 * noise(41, 400, 2))[..., None]
    # The window: dusk sky, a house and a tree against it, the frame.
    sky = mix(rgb(0.50, 0.42, 0.50), rgb(0.12, 0.20, 0.50), 1 - (Y - 0.10) / 0.5) * 1.5
    out = paint(sky, step(0.47, 0.475, Y + 0.03 * np.sin(X * 40)), rgb(0.015, 0.02, 0.02))
    out = paint(out, disc(0.26, 0.40, 0.09 * (0.8 + 0.4 * noise(42, 30, 3)), 0.01), rgb(0.01, 0.018, 0.012))
    img = paint(img, win, out)
    for x0, y0, x1, y1 in [(0.06, 0.09, 0.34, 0.105), (0.06, 0.595, 0.34, 0.615), (0.06, 0.09, 0.075, 0.61), (0.325, 0.09, 0.34, 0.61), (0.195, 0.10, 0.205, 0.60)]:
        img = paint(img, box(x0, y0, x1, y1), rgb(0.30, 0.29, 0.27) * (warm * 0.2 + cold * 2 + 0.01))
    light = warm * 0.30 + cold + 0.02
    # Floor, a wooden table, a sofa, a picture, books, a plant.
    grain_n = noise(43, 6, 2)
    floor = step(0.775, 0.78, Y)
    img = paint(img, floor, rgb(0.22, 0.13, 0.07) * light * (0.75 + 0.5 * np.broadcast_to(noise(44, 30, 2)[:, :1], (H, W)))[..., None] * 0.9)
    sofa = np.clip(box(0.36, 0.60, 0.62, 0.80, 0.006) + box(0.345, 0.64, 0.375, 0.80, 0.006) + box(0.605, 0.64, 0.635, 0.80, 0.006), 0, 1)
    img = paint(img, sofa, rgb(0.07, 0.22, 0.24) * light * (0.8 + 0.4 * grain_n)[..., None])
    img = paint(img, box(0.37, 0.69, 0.61, 0.70, 0.003), rgb(0.02, 0.07, 0.08) * light)
    img = paint(img, box(0.43, 0.62, 0.52, 0.70, 0.01), rgb(0.60, 0.16, 0.10) * light)       # a cushion
    img = paint(img, box(0.64, 0.66, 0.90, 0.685), rgb(0.33, 0.19, 0.09) * light * 1.2)      # table top
    for lx in (0.655, 0.875):
        img = paint(img, box(lx, 0.685, lx + 0.012, 0.86), rgb(0.20, 0.11, 0.05) * light)
    img = paint(img, box(0.42, 0.18, 0.58, 0.40), rgb(0.5, 0.48, 0.42) * light)               # a picture
    art = mix(rgb(0.10, 0.25, 0.45), rgb(0.75, 0.45, 0.15), step(0.24, 0.34, Y + 0.05 * np.sin(X * 60)))
    img = paint(img, box(0.435, 0.20, 0.565, 0.38), art * light)
    for i, c in enumerate([(0.55, 0.08, 0.06), (0.08, 0.20, 0.45), (0.60, 0.50, 0.10), (0.10, 0.35, 0.15), (0.45, 0.42, 0.38), (0.30, 0.07, 0.30)]):
        img = paint(img, box(0.79 + i * 0.016, 0.585 + 0.012 * (i % 3), 0.803 + i * 0.016, 0.66, 0.001), rgb(*c) * light)
    pot = box(0.925, 0.70, 0.975, 0.80, 0.004)
    img = paint(img, pot, rgb(0.50, 0.22, 0.12) * light)
    for a, b, r in [(0.95, 0.60, 0.05), (0.925, 0.64, 0.035), (0.975, 0.65, 0.03)]:
        img = paint(img, disc(a, b, r * (0.7 + 0.6 * noise(45, 12, 3)), 0.006), mix(rgb(0.02, 0.07, 0.02), rgb(0.08, 0.22, 0.05), noise(46, 9, 3)) * light * 1.3)
    # The lamp: stand, and the shade, lit from inside and well over white.
    img = paint(img, box(0.698, 0.44, 0.702, 0.66), rgb(0.02, 0.02, 0.02))
    shade = box(0.655, 0.34, 0.745, 0.445, 0.004) * step(0.0, 0.01, (X - 0.655) + (Y - 0.34) * 0.25) * step(0.0, 0.01, (0.745 - X) + (Y - 0.34) * 0.25)
    img = paint(img, shade, rgb(5.0, 3.2, 1.3) * (0.6 + 0.6 * np.exp(-((Y - 0.42) ** 2) / 0.002))[..., None])
    img += blur(shade[..., None] * rgb(5.0, 3.0, 1.2), 28) * 0.18
    return grain(img, 47, 0.025)


def chart():
    """Not a scene: a grey ramp across 13 stops, a step wedge, skin tones and colours at two strengths."""
    img = np.full((H, W, 3), 0.18, np.float32)
    ramp = 0.18 * 2.0 ** (-8 + 13 * (X - 0.04) / 0.92)
    img = paint(img, box(0.04, 0.06, 0.96, 0.20), np.repeat(ramp[..., None], 3, -1))
    for i in range(14):                       # steps: one stop each, −8 … +5
        v = 0.18 * 2.0 ** (i - 8)
        x0 = 0.04 + 0.92 * i / 14
        img = paint(img, box(x0 + 0.003, 0.23, x0 + 0.92 / 14 - 0.003, 0.35), rgb(v, v, v))
    skins = [(0.70, 0.50, 0.40), (0.60, 0.40, 0.30), (0.48, 0.29, 0.19), (0.36, 0.20, 0.12), (0.24, 0.125, 0.075), (0.13, 0.065, 0.04)]
    for i, c in enumerate(skins):
        for j, ev in enumerate((0.0, -2.0)):  # each in the light and two stops under
            x0 = 0.04 + 0.92 * (i * 2 + j) / 12
            img = paint(img, box(x0 + 0.003, 0.38, x0 + 0.92 / 12 - 0.003, 0.52), rgb(*c) * 2.0 ** ev)
    hues = [(1, 0, 0), (1, 0.5, 0), (1, 1, 0), (0.5, 1, 0), (0, 1, 0), (0, 1, 0.6), (0, 1, 1), (0, 0.5, 1), (0, 0, 1), (0.5, 0, 1), (1, 0, 1), (1, 0, 0.5)]
    for i, c in enumerate(hues):
        x0 = 0.04 + 0.92 * i / 12
        full = rgb(*c) * 0.42 + 0.02
        soft = full * 0.45 + 0.18 * 0.55 * 1.6
        img = paint(img, box(x0 + 0.003, 0.55, x0 + 0.92 / 12 - 0.003, 0.69), full)
        img = paint(img, box(x0 + 0.003, 0.70, x0 + 0.92 / 12 - 0.003, 0.80), soft)
    # Hue sweep running from dark to bright: where a look bends colours.
    h = (X - 0.04) / 0.92 * 6
    sweep = np.stack([np.clip(np.abs(h - 3) - 1, 0, 1), np.clip(2 - np.abs(h - 2), 0, 1), np.clip(2 - np.abs(h - 4), 0, 1)], -1)
    level = 0.18 * 2.0 ** (-4 + 6.5 * (Y - 0.83) / 0.11)
    img = paint(img, box(0.04, 0.83, 0.96, 0.94), sweep * level[..., None])
    return img


def photo(*parts):
    """Photographs (photos/, see SOURCES.md there) as scene light: the sRGB picture with the plain
    look undone, so the app's Rec.709 look shows it exactly as the file. Each part is a file name
    and the box cut from it (left, top, right, bottom in its pixels); the parts stand side by side,
    sharing the frame's width equally."""
    def scene():
        im = Image.new("RGB", (W, H))
        w = W // len(parts)
        for i, (name, box) in enumerate(parts):
            part = Image.open(Path(__file__).parent / "photos" / name).convert("RGB")
            im.paste(part.crop(box).resize((w, H), Image.LANCZOS), (i * w, 0))
        f = np.clip(np.asarray(im, np.float32) / 255, 0, 1)
        f = np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4)   # sRGB decode: what the filmic curve put out
        f = np.clip(f, 0, 0.985)
        a, b, c = 2.43 * f - 2.51, 0.59 * f - 0.03, 0.14 * f                   # the ACES fit's quadratic in v = 0.6 x
        v = (-b - np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
        return v / 0.6
    return scene


# In the app: two photographs and two painted scenes (owner, 2026-12-21). The other painted ones
# (daylight, skin, interior) stay here for `--all`.
SCENES = [("1-daylight", photo(("medicine-bow.jpg", (0, 100, 1920, 1180)))),
          # Two people, two skins, a grey shutter and a white shirt beside dark leaves and a black dress
          # (owner, 2026-12-21, of the first portrait: "very orange-yellow heavy, even on the skintones").
          ("2-portrait", photo(("sitting-and-smiling.jpg", (533, 100, 1386, 1060)), ("brunette-woman-portrait.jpg", (491, 40, 1469, 1140)))),
          ("3-night-street", night), ("4-chart", chart)]
PAINTED = [("5-painted-daylight", daylight), ("6-painted-skin-tones", skin), ("7-painted-interior", interior)]

# ---- Encoding ----

TO_2020 = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]], np.float32)
AL_R0, AL_RT, AL_C, AL_B, AL_G, AL_D = -0.05641088, 0.01, 47.28711236, 0.00964052, 0.08550479, 0.69336945


def apple_log(x):
    return np.where(x >= AL_RT, AL_G * np.log2(np.maximum(x, AL_RT) + AL_B) + AL_D,
                    np.where(x >= AL_R0, AL_C * (x - AL_R0) ** 2, 0.0))


def plain_rec709(lin):
    """As the app's Rec.709 look shows it (Looks.render with nothing set)."""
    v = np.maximum(lin * 0.6, 0)
    f = np.clip((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0, 1)
    return np.where(f <= 0.0031308, 12.92 * f, 1.055 * f ** (1 / 2.4) - 0.055)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    preview = Path(sys.argv[sys.argv.index("--preview") + 1]) if "--preview" in sys.argv else None
    rng = np.random.default_rng(1)
    for name, scene in SCENES + (PAINTED if "--all" in sys.argv else []):
        lin = np.maximum(scene().astype(np.float32), 0)
        code = np.clip(apple_log(lin @ TO_2020.T), 0, 1)
        # (Dithered to 8 bits: the log curve spends few codes on the darks.)
        img8 = np.clip(code * 255 + rng.random(code.shape) - 0.5, 0, 255).round().astype(np.uint8)
        f = out / f"{name}.webp"
        Image.fromarray(img8).save(f, "WEBP", quality=94, method=6)
        print(f"{f}  {f.stat().st_size // 1024} KB")
        if preview:
            preview.mkdir(parents=True, exist_ok=True)
            Image.fromarray((plain_rec709(lin) * 255).round().astype(np.uint8)).save(preview / f"{name}.jpg", quality=90)


if __name__ == "__main__":
    main()
