"""
Text → look by CLIP guidance: render the user's frames through the look (+ dial stand-ins),
and move the ~45 numbers so the change the look makes points the same way in CLIP space as the
change from "a photo" to "a photo, <prompt>" (the directional loss of StyleGAN-NADA / CLIPstyler,
which drifts less than maximising plain similarity). Optionally starts from, and stays near, an
LLM's answer (`init`, `anchor`).

Models (OpenCLIP, downloaded into AuthRec-ml/hf): the guide ViT-B-32 laion2b_s34b_b79k (MIT; its
image encoder would fit a phone), the judge ViT-B-16-SigLIP2-256 (Apache-2.0, other training
data, so a look that merely fools the guide doesn't score with the judge).
"""
import math
import os

os.environ.setdefault("HF_HOME", os.path.expanduser("~/Desktop/Android-Projects/AuthRec-ml/hf"))
import open_clip
import torch
import torch.nn.functional as F

import dials
import fit
import look

# CPU: on MPS a step took 4.5 s against 0.26 s here (the look and dials are many small ops).
DEV = os.environ.get("LOOKGEN_DEVICE", "cpu")
torch.set_num_threads(8)
TEMPLATES = ["a photo, {}.", "a {} photo.", "a film still, {}.", "{}"]
NEUTRAL_T = ["a photo.", "a normal photo.", "a film still.", "a picture."]
DIAL_KEYS = ("texture", "clarity", "dehaze", "grain")


class Clip:
    def __init__(self, arch, pretrained):
        self.model, _, pre = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=DEV)
        self.model.eval().requires_grad_(False)
        self.tok = open_clip.get_tokenizer(arch)
        norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
        self.mean = torch.tensor(norm.mean, device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(norm.std, device=DEV).view(1, 3, 1, 1)
        self.size = self.model.visual.image_size
        self.size = self.size[0] if isinstance(self.size, (tuple, list)) else self.size

    def text(self, texts):
        with torch.no_grad():
            e = self.model.encode_text(self.tok(texts).to(DEV)).float()
        return F.normalize(e, dim=-1)

    def text_dir(self, prompt):
        """Mean over templates of (prompt − neutral), normalised."""
        e = self.text([t.format(prompt) for t in TEMPLATES]).mean(0)
        e0 = self.text(NEUTRAL_T).mean(0)
        return F.normalize(e - e0, dim=-1), F.normalize(e, dim=-1)

    def image(self, imgs):
        """imgs: [N, H, W, 3] 0..1 (any size) → normalised embeddings."""
        x = imgs.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return F.normalize(self.model.encode_image((x - self.mean) / self.std).float(), dim=-1)


_models = {}


def guide():
    if "guide" not in _models:
        _models["guide"] = Clip("ViT-B-32", "laion2b_s34b_b79k")
    return _models["guide"]


def judge():
    if "judge" not in _models:
        _models["judge"] = Clip("ViT-B-16-SigLIP2-256", "webli")
    return _models["judge"]


def square(f, size=224):
    """Centre square crop of a frame [H, W, 3], resized to size × size (in linear light)."""
    h, w, _ = f.shape
    s = min(h, w)
    f = f[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return F.interpolate(f.permute(2, 0, 1)[None], size=(size, size), mode="bilinear", antialias=True)[0].permute(1, 2, 0)


class DialParams(torch.nn.Module):
    def __init__(self, init=None):
        super().__init__()
        init = init or {}
        self.v = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.tensor(
            math.atanh(max(-0.95, min(0.95, init.get(k, 0) / 100))) if k != "grain"
            else math.log(max(init.get(k, 0), 2) / 100 / (1 - max(init.get(k, 0), 2) / 100))))
            for k in DIAL_KEYS})

    def dials(self):
        return {k: 100 * (torch.sigmoid(v) if k == "grain" else torch.tanh(v)) for k, v in self.v.items()}


def render_all(frames, p, d, mono):
    return torch.stack([dials.apply(look.render(f, p, mono=mono), d) for f in frames])


def directional(clip, frames, p, d, mono, tdir, base):
    e = clip.image(render_all(frames, p, d, mono))
    return F.cosine_similarity(F.normalize(e - base, dim=-1), tdir[None], dim=-1).mean()


def optimise(prompt, frames, init=None, init_dials=None, anchor=0.0, steps=120, lr=0.05, reg=0.05, monos=(False, True)):
    """frames: list of scene-linear [S, S, 3] (on DEV). Returns (look params, dials, score)."""
    clip = guide()
    tdir, _ = clip.text_dir(prompt)
    with torch.no_grad():
        base = clip.image(torch.stack([look.render(f, look.full({})) for f in frames]))
    anchor_look = look.full(init or {})
    best = None
    for mono in monos:
        m = fit.Params(init).to(DEV)
        dm = DialParams(init_dials).to(DEV)
        opt = torch.optim.Adam(list(m.parameters()) + list(dm.parameters()), lr=lr)
        for _ in range(steps):
            p, d = m.look(), dm.dials()
            loss = 1 - directional(clip, frames, p, d, mono, tdir, base)
            loss = loss + reg * fit.regulariser(p) + 0.1 * reg * sum((v / 100) ** 2 for v in d.values())
            if anchor:
                loss = loss + anchor * sum(((p[k] - anchor_look[k]) / (hi - lo)) ** 2 for k, (lo, hi) in fit.SCALAR_RANGES.items())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p, d = m.look(), dm.dials()
            score = float(directional(clip, frames, p, d, mono, tdir, base))
        if best is None or score > best[2]:
            best = (m.plain(mono), {k: int(round(float(v))) for k, v in d.items()}, score)
    return best


def judge_score(prompt, frames, p, d):
    """The judge's directional similarity and plain similarity, mean over frames."""
    j = judge()
    tdir, temb = j.text_dir(prompt)
    with torch.no_grad():
        base = j.image(torch.stack([look.render(f, look.full({})) for f in frames]))
        e = j.image(render_all(frames, p, d, p["mono"]))
        return (float(F.cosine_similarity(F.normalize(e - base, dim=-1), tdir[None], dim=-1).mean()),
                float((e @ temb).mean()))
