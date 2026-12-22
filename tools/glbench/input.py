#!/usr/bin/env python3
"""The bench's fixed input: input.py <out dir> <look.cube> [raw.bin meta.json]

Without a RAW: a synthetic 4096x3072 Bayer frame (14 bit, noise as at ISO 1600, a lens's shading) with
what the pipeline's corner cases need: gradients over 10 stops, 1/f texture, thin lines and edges at all
angles, a zone plate, saturated patches, clipped lights (white and coloured) and hot / dead pixels.
With one: a frame `cmd=refshot` saved. Writes raw.bin, shading.bin, lut.bin and uniforms.json.
Colour NR takes a second frame, raw2.bin (second_frame; check.py makes it when it's missing).
"""
import json, os, shutil, sys
import numpy as np

W, H = 4096, 3072

def rgb_to_xyz(p):
    rx, ry, gx, gy, bx, by, wx, wy = p
    xyz = lambda x, y: np.array([x / y, 1.0, (1 - x - y) / y])
    m = np.stack([xyz(rx, ry), xyz(gx, gy), xyz(bx, by)], 1)
    return m * (np.linalg.inv(m) @ xyz(wx, wy))[None, :]

REC709 = (0.640, 0.330, 0.300, 0.600, 0.150, 0.060, 0.3127, 0.3290)
S_GAMUT3_CINE = (0.766, 0.275, 0.225, 0.800, 0.089, -0.087, 0.3127, 0.3290)

def shading_map(cols=17, rows=13):
    """Gains as a lens has them: 1 in the middle, 2.4-2.8 in the corners, each colour its own."""
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float32)
    r2 = ((x / (cols - 1) - 0.5) ** 2 * 16 + (y / (rows - 1) - 0.5) ** 2 * 9) / 6.25
    return np.stack([1 + k * r2 + 0.35 * k * r2 ** 2 for k in (1.36, 1.28, 1.28, 1.30)], -1).astype(np.float32)

def upsample(m, w, h):
    rows, cols = m.shape[:2]
    ys = np.clip((np.arange(h) + 0.5) / h * rows - 0.5, 0, rows - 1)
    xs = np.clip((np.arange(w) + 0.5) / w * cols - 0.5, 0, cols - 1)
    y0 = np.minimum(ys.astype(int), rows - 2); x0 = np.minimum(xs.astype(int), cols - 2)
    fy = (ys - y0)[:, None, None].astype(np.float32); fx = (xs - x0)[None, :, None].astype(np.float32)
    return m[y0][:, x0] * (1 - fy) * (1 - fx) + m[y0][:, x0 + 1] * (1 - fy) * fx + m[y0 + 1][:, x0] * fy * (1 - fx) + m[y0 + 1][:, x0 + 1] * fy * fx

def scene(rng):
    """Linear RGB (white-balanced, 1 = where the sensor clips at neutral)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    # Ten stops left to right, a hue that turns top to bottom.
    base = 2.0 ** (-9.5 + 10.0 * x / W)
    hue = y / H * 2 * np.pi
    img = np.stack([base * (1 + 0.25 * np.cos(hue - k)) for k in (0.0, 2.09, 4.19)], -1).astype(np.float32)
    # 1/f texture, the kind foliage and fabric have.
    tex = np.zeros((H, W), np.float32)
    for o in range(1, 9):
        n = 1 << o
        g = rng.standard_normal((H // n + 2, W // n + 2)).astype(np.float32)
        g = np.repeat(np.repeat(g, n, 0), n, 1)[:H, :W]
        if n > 2:
            k = n // 2
            for ax in (0, 1):
                c = np.cumsum(np.concatenate([np.zeros_like(np.take(g, [0], ax)), g], ax), ax)
                a = np.arange(g.shape[ax])
                g = (np.take(c, np.minimum(a + k, g.shape[ax]), ax) - np.take(c, np.maximum(a - k, 0), ax)) / (2 * k)
        tex += g * 0.12 * (n / 16) ** 0.35
    img *= np.exp2(tex * (y > H * 0.35) * (y < H * 0.8))[..., None]
    # A zone plate and a fan of thin lines.
    cx, cy, r = 700, 700, 520
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    m = d2 < r * r
    img[m] = (0.18 * (1 + 0.95 * np.cos(np.pi * d2[m] / (2 * r))))[:, None]
    m = (x > 1400) & (x < 2400) & (y > 200) & (y < 1000)
    ang = np.arctan2(y - 1000, x - 1900)
    dist = np.abs(np.sin(ang * 60)) * np.hypot(x - 1900, y - 1000) / 60
    img[m] = np.where(dist[m] < 0.8, 0.02, 0.4)[:, None] * np.array([1.0, 0.95, 0.85], np.float32)
    # Saturated patches with hard edges, dark to bright.
    cols = [(1, .02, .02), (.02, 1, .02), (.02, .02, 1), (1, 1, .02), (.02, 1, 1), (1, .02, 1), (1, .4, .05), (.3, .05, 1)]
    for i, c in enumerate(cols):
        for j, lv in enumerate((0.01, 0.08, 0.5)):
            img[180 + j * 260:400 + j * 260, 2500 + i * 190:2660 + i * 190] = np.array(c, np.float32) * lv
    # Lights: clipped, white and coloured, small and large.
    for i in range(140):
        lx, ly = rng.integers(60, W - 60), rng.integers(int(H * 0.78), H - 40)
        rr = float(rng.choice([2, 4, 9, 22, 45]))
        x0, x1, y0, y1 = max(0, int(lx - 3 * rr)), int(lx + 3 * rr) + 1, max(0, int(ly - 3 * rr)), int(ly + 3 * rr) + 1
        c = np.array(rng.choice(np.array([(1, 1, 1), (1, .1, .5), (.1, .2, 1), (1, .5, .1)])), np.float32) * 6.0
        s = np.exp(-((x[y0:y1, x0:x1] - lx) ** 2 + (y[y0:y1, x0:x1] - ly) ** 2) / (0.6 * rr * rr))
        img[y0:y1, x0:x1] += s[..., None] * c
    return img

def second_frame(folder):
    """raw2.bin: what the camera might see next. Other noise all over, the middle third moved 6 pixels to the side,
    the right quarter brighter by 10 %, and squares of the left quarter in another colour."""
    u = json.load(open(f"{folder}/uniforms.json"))
    raw = np.fromfile(f"{folder}/raw.bin", "<u2").reshape(H, W)
    b = np.empty((H, W), np.float32)
    for i in range(4): b[i // 2::2, i % 2::2] = u["uBlack"][i]
    v = (raw - b) / (u["uWhite"] - b)
    v[H // 3:2 * H // 3] = np.roll(v[H // 3:2 * H // 3], 6, 1)
    v[:, 3 * W // 4:] *= 1.1
    y, x = np.mgrid[0:H, 0:W]
    swap = (x < W // 4) & ((x // 96 + y // 96) % 3 == 0) & ((y & 1) != (x & 1))    # two of a quad's four sites
    v[swap] *= 0.6
    s, o = 2000 * 6.6e-7, 2000 ** 2 * 1.2e-12
    v += np.random.default_rng(2).standard_normal((H, W)).astype(np.float32) * np.sqrt(np.maximum(v, 0) * s + o)
    np.clip(np.round(v * (u["uWhite"] - b) + b), 0, u["uWhite"]).astype("<u2").tofile(f"{folder}/raw2.bin")

def narrower(folder, w):
    """The same input with only its left [w] columns, in a folder of its own: its path."""
    out = f"{folder}/{w}"
    os.makedirs(out, exist_ok=True)
    for name in ("raw.bin", "raw2.bin"):
        np.fromfile(f"{folder}/{name}", "<u2").reshape(H, W)[:, :w].tofile(f"{out}/{name}")
    for name in ("shading.bin", "lut.bin"): shutil.copy(f"{folder}/{name}", out)
    u = json.load(open(f"{folder}/uniforms.json"))
    json.dump({**u, "w": w}, open(f"{out}/uniforms.json", "w"), indent=1)
    return out

def main():
    out, cube = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(1222)
    if len(sys.argv) > 4:
        raw = np.fromfile(sys.argv[3], "<u2")
        meta = json.load(open(sys.argv[4]))
        assert raw.size == W * H, raw.size
        shade = np.array(meta["shading"], np.float32).reshape(meta["shadingRows"], meta["shadingCols"], 4)
        black, white, wb, ccm = meta["black"], meta["white"], meta["wbGains"], np.array(meta["ccm"]).reshape(3, 3)
        red = meta["redOffset"]
        gain = 2.0
    else:
        shade = shading_map()
        black, white, wb = [1027.0, 1028.0, 1026.0, 1026.0], 16383.0, [2.6, 1.0, 1.0, 1.45]
        ccm = np.array([1.5625, -0.578125, 0.0234375, -0.1015625, 1.3359375, -0.234375, 0.03125, -0.6015625, 1.5703125]).reshape(3, 3)
        red, gain = [0, 0], 2.0
        img = scene(rng)
        g = upsample(shade, W, H)
        # What each site saw: the scene over the gains prep gives it back.
        v = np.empty((H, W), np.float32)
        for (sy, sx, ch, gi) in ((0, 0, 0, 0), (0, 1, 1, 1), (1, 0, 1, 2), (1, 1, 2, 3)):
            v[sy::2, sx::2] = img[sy::2, sx::2, ch] / (g[sy::2, sx::2, gi] * wb[gi])
        s, o = 1600 * 6.6e-7, 1600 ** 2 * 1.2e-12
        v = v + rng.standard_normal((H, W)).astype(np.float32) * np.sqrt(np.maximum(v, 0) * s + o)
        hot = rng.integers(0, W * H, 3000)
        v.flat[hot] = np.where(np.arange(3000) % 3 == 0, 0.0, 0.2 + 0.8 * rng.random(3000))
        b = np.empty((H, W), np.float32)
        for i in range(4): b[i // 2::2, i % 2::2] = black[i]
        raw = np.clip(np.round(v * (white - b) + b), 0, white).astype("<u2")
    raw.astype("<u2").tofile(f"{out}/raw.bin")
    shade.astype("<f4").tofile(f"{out}/shading.bin")
    vals = []
    size = 0
    for line in open(cube):
        t = line.split()
        if t and t[0] == "LUT_3D_SIZE": size = int(t[1])
        elif len(t) == 3 and t[0][0] in "-.0123456789": vals.append([float(a) for a in t])
    lut = np.ones((size ** 3, 4), "<f4")
    lut[:, :3] = np.array(vals, "<f4")
    lut.tofile(f"{out}/lut.bin")
    to_target = np.linalg.inv(rgb_to_xyz(S_GAMUT3_CINE)) @ rgb_to_xyz(REC709) @ ccm
    json.dump({
        "w": W, "h": H, "shadingRows": shade.shape[0], "shadingCols": shade.shape[1], "lutSize": size,
        "uBlack": list(map(float, black)), "uWhite": float(white),
        # The owner's warmth of -63 on top (roughly).
        "uWb": [wb[0] * 0.86, wb[1], wb[2], wb[3] * 1.13], "uRedOffset": red,
        "uCamToTarget": to_target.T.flatten().tolist(), "uExposure": gain,
    }, open(f"{out}/uniforms.json", "w"), indent=1)
    print("raw", raw.min(), raw.max(), "clipped %.2f %%" % (100 * (raw >= white).mean()), "lut", size)

if __name__ == "__main__": main()
