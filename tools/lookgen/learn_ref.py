"""
Reference image → look with a small learned model (an MLP over colour statistics, ~0.4 M
parameters, would run in Kotlin on the phone without any ML runtime).

Why: matching one reference's statistics can't tell the scene's own colours from the grade
(fit.py's style fit did worse than no look at all on the known-answer test). A model trained on
many photos under random looks learns what ungraded photos tend to look like.

Training: Unsplash Lite photos (~4000, 320 px; outside the repo, see README) taken as ungraded
scenes; random plausible looks (`sample_look`, *not* the app's presets: those are the test);
loss = how far the predicted look renders from the true one (Lab, ≈ΔE76) on the photo itself,
two other photos and the colour chart, so the look has to transfer. A batched copy of the
look maths (`render_batch`) checked against look.render.

  learn_ref.py train      (≈10–20 min on the M4 Pro CPU)
  learn_ref.py eval       (known-answer test, the same protocol as eval_image.py)
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import colour
import fit
import frames
import look

torch.set_num_threads(8)
ML = frames.ML
SIZE = 64
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "results", "ref_model.pt")
SC = list(fit.SCALAR_RANGES)            # 9 bounded scalars
OUT = len(SC) + 4 + 24 + 1              # + split-tone vectors, mixer, mono logit


# ---------- data ----------

def load_photos(n=None):
    cache = f"{ML}/data/unsplash_{SIZE}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    out = []
    for f in sorted(glob.glob(f"{ML}/data/unsplash/*.jpg"))[:n]:
        try:
            im = Image.open(f).convert("RGB")
        except Exception:
            continue
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE), Image.LANCZOS)
        out.append(frames.srgb_to_linear_scene(np.asarray(im)).astype(np.float32))
    arr = np.stack(out)
    np.save(cache, arr)
    return arr


def sample_look(rng):
    """Plausible random looks: a few sliders moved by realistic amounts."""
    p = look.full({})
    sig = dict(exposure=0.25, contrast=0.3, highlights=0.3, shadows=0.3, temperature=0.2, tint=0.1, vibrance=0.25)
    for k, s in sig.items():
        if rng.random() < 0.5:
            p[k] = float(np.clip(rng.normal(0, s), *look.RANGES[k]))
    if rng.random() < 0.5:
        p["saturation"] = float(np.clip(1 + rng.normal(0, 0.3), 0, 2))
    if rng.random() < 0.35:
        p["fade"] = float(rng.uniform(0, 0.5))
    for k in ("shadow", "highlight"):
        if rng.random() < 0.5:
            p[k + "Tint"] = float(rng.uniform(0.05, 0.5))
            p[k + "Hue"] = float(rng.uniform(0, 360))
    if rng.random() < 0.3:
        for i in rng.choice(8, rng.integers(1, 4), replace=False):
            p["mixHue"][i] = float(np.clip(rng.normal(0, 8), -30, 30))
            p["mixSat"][i] = float(np.clip(rng.normal(0, 0.3), -1, 1))
            p["mixLum"][i] = float(np.clip(rng.normal(0, 0.1), -1, 1))
    p["mono"] = bool(rng.random() < 0.1)
    return p


def stack_looks(ps):
    """List of look dicts → dict of tensors [B] / [B, 8] (+ 'monoW' [B])."""
    out = {k: torch.tensor([float(p[k]) for p in ps]) for k in look.SCALARS}
    for k in ("mixHue", "mixSat", "mixLum"):
        out[k] = torch.tensor([p[k] for p in ps], dtype=torch.float32)
    out["monoW"] = torch.tensor([float(p["mono"]) for p in ps])
    return out


# ---------- batched look maths (same as look.render) ----------

def _hue_offset_b(hue):
    h = torch.remainder(hue, 360.0) / 60.0
    c = torch.stack([((h - 3).abs() - 1).clamp(0, 1), (2 - (h - 2).abs()).clamp(0, 1), (2 - (h - 4).abs()).clamp(0, 1)], -1)
    return c - look.luma(c)[..., None]


def _band_b(values, hue):
    """values [B, 8], hue [B, H, W] → [B, H, W]."""
    centres = torch.tensor(look.MIX_CENTRES + [360.0])
    vals = torch.cat([values, values[:, :1]], 1)
    j = (torch.bucketize(hue, centres, right=True) - 1).clamp(0, 7)
    f = (hue - centres[j]) / (centres[j + 1] - centres[j])
    B = values.shape[0]
    flat = j.reshape(B, -1)
    v0 = torch.gather(vals, 1, flat).reshape(j.shape)
    v1 = torch.gather(vals, 1, flat + 1).reshape(j.shape)
    return v0 * (1 - f) + v1 * f


def render_batch(lin, P):
    """lin [B, H, W, 3], P from stack_looks / Head (tensors [B] etc.) → sRGB [B, H, W, 3]."""
    e = lambda k: P[k][:, None, None, None]
    x = lin * (2.0 ** e("exposure")) * torch.stack([1 + 0.3 * P["temperature"], 1 - 0.25 * P["tint"],
                                                    1 - 0.3 * P["temperature"]], -1)[:, None, None, :]
    y = look.srgb_encode(look.filmic(x))
    c = e("contrast")
    y = torch.where(c >= 0, y + (y * y * (3 - 2 * y) - y) * c, 0.5 + (y - 0.5) * (1 + c))
    h = e("highlights")
    y = y + h * 0.3 * look.smoothstep(0.45, 1.0, y) * torch.where(h > 0, 1 - y, y)
    s = e("shadows")
    y = y + s * 0.3 * (1 - look.smoothstep(0.0, 0.55, y)) * torch.where(s > 0, 1 - y, y)
    rgb = y.clamp(0, 1)
    tl = look.luma(rgb)[..., None]
    sat = (rgb.amax(-1) - rgb.amin(-1)).clamp(0, 1)[..., None]
    col = tl + (rgb - tl) * (e("saturation") * (1 + e("vibrance") * (1 - sat)))
    # mixer
    chroma = col.amax(-1) - col.amin(-1)
    hue = torch.remainder(torch.rad2deg(torch.atan2(math.sqrt(3.0) * (col[..., 1] - col[..., 2]),
                                                    2 * col[..., 0] - col[..., 1] - col[..., 2])) + 360, 360)
    ang = torch.deg2rad(_band_b(P["mixHue"], hue))[..., None]
    msat = 1 + _band_b(P["mixSat"], hue)[..., None]
    mlum = _band_b(P["mixLum"], hue)
    l0 = look.luma(col)
    grey = col.mean(-1, keepdim=True)
    cc = col - grey
    s3 = 1 / math.sqrt(3.0)
    kxc = torch.stack([s3 * (cc[..., 2] - cc[..., 1]), s3 * (cc[..., 0] - cc[..., 2]), s3 * (cc[..., 1] - cc[..., 0])], -1)
    mixed = grey + msat * (cc * torch.cos(ang) + kxc * torch.sin(ang))
    dl = look.luma(mixed) - l0
    mixed = (mixed - dl[..., None]) * (2.0 ** (mlum * 0.6 * look.smoothstep(0.0, 0.25, chroma)))[..., None]
    col = torch.where((chroma < 1e-4)[..., None], col, mixed)
    w = e("monoW")
    rgb = w * tl.expand_as(rgb) + (1 - w) * col
    l = look.luma(rgb)[..., None]
    rgb = rgb + e("shadowTint") * 0.15 * (1 - look.smoothstep(0.0, 0.55, l)) * _hue_offset_b(P["shadowHue"])[:, None, None, :] \
              + e("highlightTint") * 0.15 * look.smoothstep(0.45, 1.0, l) * _hue_offset_b(P["highlightHue"])[:, None, None, :]
    f = e("fade")
    return (0.1 * f + rgb * (1 - 0.15 * f)).clamp(0, 1)


# ---------- features ----------

def features(srgb):
    """sRGB [B, H, W, 3] → [B, 269] colour statistics (no gradient needed)."""
    B = srgb.shape[0]
    lab = colour.lab(srgb).reshape(B, -1, 3)
    L, a, b = lab.unbind(-1)
    C = torch.hypot(a, b)
    feats = []
    hist = lambda v, lo, hi, n: F.one_hot(((v - lo) / (hi - lo) * n).long().clamp(0, n - 1), n).float().mean(1)
    feats.append(hist(L, 0, 100, 24))
    feats.append(torch.quantile(L, torch.tensor([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]), dim=1).T / 100)
    feats.append(torch.quantile(C, torch.tensor([0.25, 0.5, 0.75, 0.9, 0.98]), dim=1).T / 50)
    for lo, hi in ((0, 35), (35, 70), (70, 101)):
        m = ((L >= lo) & (L < hi)).float()
        n = m.sum(1) + 1
        ma, mb = (m * a).sum(1) / n, (m * b).sum(1) / n
        feats.append(torch.stack([ma / 20, mb / 20, (m * C).sum(1) / n / 30,
                                  ((m * (a - ma[:, None]) ** 2).sum(1) / n).sqrt() / 20,
                                  ((m * (b - mb[:, None]) ** 2).sum(1) / n).sqrt() / 20, m.mean(1)], 1))
        ia = ((a + 60) / 120 * 8).long().clamp(0, 7)
        ib = ((b + 60) / 120 * 8).long().clamp(0, 7)
        h2 = F.one_hot(ia * 8 + ib, 64).float() * m[..., None]
        feats.append(h2.sum(1) / n[:, None])
    hue = torch.rad2deg(torch.atan2(b, a))
    sec = (torch.remainder(hue + 22.5, 360) / 45).long().clamp(0, 7)
    col = (C > 8).float()
    oh = F.one_hot(sec, 8).float() * col[..., None]
    n = oh.sum(1) + 1
    feats += [oh.mean(1), (oh * C[..., None]).sum(1) / n / 50, (oh * L[..., None]).sum(1) / n / 100]
    return torch.cat(feats, 1)


# ---------- model ----------

class Head(torch.nn.Module):
    def __init__(self, nin):
        super().__init__()
        self.register_buffer("mu", torch.zeros(nin))
        self.register_buffer("sd", torch.ones(nin))
        self.net = torch.nn.Sequential(torch.nn.Linear(nin, 512), torch.nn.GELU(), torch.nn.Linear(512, 512),
                                       torch.nn.GELU(), torch.nn.Linear(512, OUT))
        with torch.no_grad():  # start at the neutral look
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
            for i, k in enumerate(SC):
                lo, hi = fit.SCALAR_RANGES[k]
                u = min(max((look.DEFAULTS[k] - lo) / (hi - lo), 0.01), 0.99)  # fade starts at its range end
                self.net[-1].bias[i] = math.log(u / (1 - u))
            self.net[-1].bias[-1] = -3

    def forward(self, f):
        z = self.net((f - self.mu) / self.sd)
        P = {}
        for i, k in enumerate(SC):
            lo, hi = fit.SCALAR_RANGES[k]
            P[k] = lo + (hi - lo) * torch.sigmoid(z[:, i])
        n = len(SC)
        for j, k in enumerate(("shadow", "highlight")):
            v = z[:, n + 2 * j:n + 2 * j + 2] * 0.5
            P[k + "Tint"] = torch.linalg.vector_norm(v, dim=1).clamp(max=1)
            P[k + "Hue"] = torch.remainder(torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])), 360)
        m = z[:, n + 4:n + 28]
        P["mixHue"], P["mixSat"], P["mixLum"] = 30 * torch.tanh(m[:, :8]), torch.tanh(m[:, 8:16]), torch.tanh(m[:, 16:])
        P["monoLogit"] = z[:, -1]
        P["monoW"] = torch.sigmoid(z[:, -1])
        return P


def to_params(P, i=0):
    p = {k: float(P[k][i]) for k in look.SCALARS}
    for k in ("mixHue", "mixSat", "mixLum"):
        p[k] = P[k][i].tolist()
    p["mono"] = bool(P["monoW"][i] > 0.5)
    return look.clamp_params(p)


def predict(model, ref_srgb):
    """A reference picture (sRGB [H, W, 3], any size) → look params."""
    x = F.interpolate(ref_srgb.permute(2, 0, 1)[None], size=(SIZE, SIZE), mode="bilinear", antialias=True).permute(0, 2, 3, 1)
    with torch.no_grad():
        return to_params(model(features(x.clamp(0, 1))))


def load_model():
    s = torch.load(MODEL)
    m = Head(s["nin"])
    m.load_state_dict(s["state"])
    return m.eval()


# ---------- train ----------

def train(epochs=40, batch=48, seed=0):
    photos = torch.from_numpy(load_photos())
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(photos))
    val, tr = idx[:300], idx[300:]
    chart = torch.from_numpy(frames.chart())
    chart = F.interpolate(chart.permute(2, 0, 1)[None], size=(SIZE, SIZE)).permute(0, 2, 3, 1)[0]
    print(f"{len(tr)} train, {len(val)} val photos", flush=True)
    # Feature normalisation from a sample
    with torch.no_grad():
        smp = [sample_look(rng) for _ in range(512)]
        f0 = features(render_batch(photos[tr[:512]], stack_looks(smp)))
    model = Head(f0.shape[1])
    model.mu.copy_(f0.mean(0))
    model.sd.copy_(f0.std(0) + 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * (len(tr) // batch))
    vlooks = [sample_look(np.random.default_rng(1000 + i)) for i in range(len(val))]
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for s in range(len(tr) // batch):
            ids = perm[s * batch:(s + 1) * batch]
            truth = stack_looks([sample_look(rng) for _ in ids])
            scene = photos[ids]
            with torch.no_grad():
                ref = render_batch(scene, truth)
                feat = features(ref)
            P = model(feat)
            # judged on the photo itself, two other photos and the chart
            others = photos[rng.choice(tr, (2, len(ids)))]
            loss = 0
            for sc in (scene, others[0], others[1], chart.expand(len(ids), -1, -1, -1)):
                with torch.no_grad():
                    tl = colour.lab(render_batch(sc, truth))
                loss = loss + (colour.lab(render_batch(sc, P)) - tl).pow(2).sum(-1).add(1e-4).sqrt().mean()
            loss = loss / 4 + 0.5 * F.binary_cross_entropy_with_logits(P["monoLogit"], truth["monoW"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        model.eval()
        with torch.no_grad():
            vt = stack_looks(vlooks)
            vs = photos[val]
            vp = model(features(render_batch(vs, vt)))
            vp["monoW"] = (vp["monoW"] > 0.5).float()
            vde = float(colour.de2000(colour.lab(render_batch(vs, vp)), colour.lab(render_batch(vs, vt))).mean())
            n0 = stack_looks([look.full({})] * len(val))
            nde = float(colour.de2000(colour.lab(render_batch(vs, n0)), colour.lab(render_batch(vs, vt))).mean())
        print(f"epoch {ep + 1:2d} train {tot / (len(tr) // batch):.2f}  val ΔE00 {vde:.2f} (no look {nde:.2f})  {time.time() - t0:.0f} s", flush=True)
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        torch.save(dict(nin=f0.shape[1], state=model.state_dict()), MODEL)


def check_batch():
    """render_batch == look.render."""
    rng = np.random.default_rng(3)
    ps = [sample_look(rng) for _ in range(6)]
    lin = torch.from_numpy(np.stack([frames.frame("window", 64)[:48, :48]] * 6))
    a = render_batch(lin, stack_looks(ps))
    b = torch.stack([look.render(lin[i], p) for i, p in enumerate(ps)])
    print("render_batch vs look.render: max |Δ|", float((a - b).abs().max()) * 255, "of 255")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check_batch()
    elif sys.argv[1] == "train":
        train(epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 40)
