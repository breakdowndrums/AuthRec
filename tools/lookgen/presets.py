"""Known looks: the app's built-ins (Looks.presets, copied from Look.kt) and the bundled files."""
import glob
import os

import numpy as np
import torch

import look

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BUILT_IN = {
    "Warm Portrait": dict(contrast=-0.15, highlights=-0.35, shadows=0.15, fade=0.2, temperature=0.12, saturation=0.92,
                          vibrance=0.15, shadowHue=170, shadowTint=0.15, highlightHue=40, highlightTint=0.25),
    "Slide": dict(contrast=0.35, highlights=-0.15, shadows=-0.2, temperature=-0.08, saturation=1.2, vibrance=0.25,
                  shadowHue=225, shadowTint=0.25),
    "Tungsten Night": dict(contrast=0.15, temperature=-0.25, saturation=1.1, shadowHue=200, shadowTint=0.2,
                           highlightHue=15, highlightTint=0.2),
    "Teal & Orange": dict(contrast=0.2, saturation=1.05, shadowHue=190, shadowTint=0.45, highlightHue=30, highlightTint=0.35),
    "Bleach Bypass": dict(contrast=0.5, highlights=0.1, saturation=0.45),
    "Faded Matte": dict(contrast=-0.25, fade=0.45, saturation=0.85, shadowHue=210, shadowTint=0.1, highlightHue=45,
                        highlightTint=0.15),
    "Mono 400": dict(contrast=0.35, shadows=-0.1, fade=0.05, mono=True),
    "Autobahn": dict(exposure=-0.1, contrast=0.15, highlights=-0.3, shadows=-0.05, fade=0.42, temperature=0.02, tint=-0.05,
                     saturation=1, vibrance=-0.45, shadowHue=212, shadowTint=0.3, highlightHue=52, highlightTint=0.3,
                     mixHue=[0, 2, -3, 4, 0, 0, 0, 0], mixSat=[0, 0, 0.35, -0.55, -0.3, -0.15, -0.15, -0.15],
                     mixLum=[0, 0.05, 0.08, -0.2, 0, -0.05, 0, 0]),
}


def all_looks():
    out = {k: look.full(v) for k, v in BUILT_IN.items()}
    for f in sorted(glob.glob(REPO + "/app/src/main/assets/*/*.json")):
        name = os.path.basename(f).split(".")[0].replace("_", "&")
        out[name] = look.load(f)
    return out


# ---------- a real .cube (what the parameters may not express) ----------

def _rgb_to_xyz(prim, white=(0.3127, 0.3290)):
    xy = np.array(prim + [white])
    XYZ = np.array([[x / y, 1, (1 - x - y) / y] for x, y in xy])
    m = XYZ[:3].T
    s = np.linalg.solve(m, XYZ[3])
    return m * s


REC709 = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]
AWG3 = [(0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020)]


def logc3_encode(x):
    cut, a, b, c, d, e, f = 0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
    return np.where(x > cut, c * np.log10(a * np.maximum(x, cut) + b) + d, e * x + f)


def read_cube(path):
    size, vals = 0, []
    for line in open(path):
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        if p[0] == "LUT_3D_SIZE":
            size = int(p[1])
        elif p[0][0].isdigit() or p[0][0] in "-.":
            vals.append([float(v) for v in p[:3]])
    return np.array(vals).reshape(size, size, size, 3)  # [b][g][r]


def apply_cube_logc3(lin709, cube):
    """Scene-linear Rec.709 → AWG3 LogC3 → the LUT (trilinear) → display."""
    m = np.linalg.solve(_rgb_to_xyz(AWG3), _rgb_to_xyz(REC709))
    c = logc3_encode(np.asarray(lin709, np.float64) @ m.T).clip(0, 1)
    n = cube.shape[0] - 1
    t = torch.from_numpy(cube).permute(3, 0, 1, 2)[None].float()  # N C D(b) H(g) W(r)
    g = torch.from_numpy(c * 2 - 1).float().reshape(1, 1, 1, -1, 3)  # x=r, y=g, z=b
    out = torch.nn.functional.grid_sample(t, g, mode="bilinear", align_corners=True)
    return out.reshape(3, -1).T.reshape(c.shape).clamp(0, 1)
