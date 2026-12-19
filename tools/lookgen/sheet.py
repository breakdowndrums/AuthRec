"""
Contact sheets from the evaluation results, for judging by eye.
  sheet.py <out dir>
text.jpg     a row per prompt: each method's look (+ dial and grain stand-ins) on two frames none
             of them optimised on, with the checklist result.
image.jpg    a row per known-answer case: the reference, the true look on the user's frame, then
             each method's look on that frame, with ΔE00 on unseen scenes.
owner.jpg    the owner's three pictures as references: the learned model's and the style fit's
             look on the user's frames, with the numbers.
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import dials
import fit
import frames
import learn_ref
import look

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FONT = "/System/Library/Fonts/Helvetica.ttc"
font = lambda s: ImageFont.truetype(FONT, s)
BG = (24, 24, 24)
FG = (230, 230, 230)


def img(t, w):
    a = (t.detach().clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(a)
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def fit_in(im, w, h):
    im = im.copy()
    im.thumbnail((w, h), Image.LANCZOS)
    c = Image.new("RGB", (w, h), BG)
    c.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return c


def text_sheet(out):
    data = json.load(open(os.path.join(RES, "text_eval.json")))
    present = {m for r in data["rows"] for m in r["results"]}
    methods = [m for m in ("llm-gemma4", "llm-4b", "llm-2b", "llm-2b-v2", "clip", "llm+clip") if m in present]
    shown = [frames.frame_t("window"), frames.frame_t("portrait")]
    W, H = 170, 128
    cell = 2 * W + 6
    label_w = 250
    rows = data["rows"]
    sheet = Image.new("RGB", (label_w + (len(methods) + 1) * (cell + 10), 40 + len(rows) * (H + 30)), BG)
    d = ImageDraw.Draw(sheet)
    for i, m in enumerate(["no look"] + methods):
        d.text((label_w + i * (cell + 10), 10), m, fill=FG, font=font(18))
    for r, row in enumerate(rows):
        y = 40 + r * (H + 30)
        d.multiline_text((8, y + 4), wrap(row["prompt"], 30), fill=FG, font=font(15))
        d.text((8, y + H - 12), "checks: " + ", ".join(row["checks"]), fill=(150, 150, 150), font=font(11))
        for i, m in enumerate([None] + methods):
            x = label_w + i * (cell + 10)
            if m is not None and m not in row["results"]:
                continue
            res = row["results"][m] if m else None
            p = res["params"] if res else look.full({})
            dd = res["dials"] if res else {}
            for k, f in enumerate(shown):
                with torch.no_grad():
                    sheet.paste(fit_in(img(dials.apply(look.render(f, p), dd), W), W, H), (x + k * (W + 6), y))
            if res:
                fails = [c for c, v in res["checks"].items() if not v]
                s = f"{sum(res['checks'].values())}/{len(res['checks'])}" + (f"  missing: {', '.join(fails)}" if fails else "")
                s += f"   g{dd.get('grain', 0)} t{dd.get('texture', 0)} c{dd.get('clarity', 0)} d{dd.get('dehaze', 0)}"
                d.text((x, y + H + 2), s, fill=(120, 220, 120) if not fails else (230, 180, 90), font=font(12))
    sheet.save(os.path.join(out, "text.jpg"), quality=90)


def image_sheet(out):
    data = json.load(open(os.path.join(RES, "image_eval.json")))
    methods = [m for m in ("neutral", "stats", "stats-rel1-reg30", "learned", "paired") if m in data["rows"][0]["de"]]
    W, H = 200, 150
    cols = ["reference", "truth on user frame"] + methods
    sheet = Image.new("RGB", (160 + len(cols) * (W + 8), 40 + len(data["rows"]) * (H + 24)), BG)
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(cols):
        d.text((160 + i * (W + 8), 10), c, fill=FG, font=font(16))
    for r, row in enumerate(data["rows"]):
        y = 40 + r * (H + 24)
        truth = look.full(row["truth"]) if "truth" in row else None
        d.multiline_text((8, y + 4), f"{row['look']}\nref: {row['ref']}\nuser: {row['base']}", fill=FG, font=font(14))
        ref = frames.frame_t(row["ref"])
        base = frames.frame_t(row["base"])
        with torch.no_grad():
            tiles = [look.render(ref, truth), look.render(base, truth)]
            for m in methods:
                tiles.append(look.render(ref if m == "paired" else base, row["params"][m]))
        for i, t in enumerate(tiles):
            sheet.paste(fit_in(img(t, W), W, H), (160 + i * (W + 8), y))
            if i >= 2:
                d.text((160 + i * (W + 8), y + H + 2), f"ΔE00 {row['de'][methods[i - 2]]:.1f} unseen"
                       + ("  (on the ref scene)" if methods[i - 2] == "paired" else ""), fill=(200, 200, 200), font=font(12))
    sheet.save(os.path.join(out, "image.jpg"), quality=90)


def owner_sheet(out):
    model = learn_ref.load_model()
    refs = sorted(os.listdir(frames.ML + "/refs-owner"))
    users = ["window", "garden", "portrait"]
    W, H = 220, 165
    sheet = Image.new("RGB", (8 + (1 + 2 * len(users)) * (W + 8), 50 + len(refs) * (H + 70)), BG)
    d = ImageDraw.Draw(sheet)
    d.text((8, 10), "reference", fill=FG, font=font(16))
    for i, u in enumerate(users):
        d.text((8 + (1 + 2 * i) * (W + 8), 10), f"learned on {u}", fill=FG, font=font(16))
        d.text((8 + (2 + 2 * i) * (W + 8), 10), f"style fit on {u}", fill=FG, font=font(16))
    results = {}
    for r, name in enumerate(refs):
        y = 50 + r * (H + 70)
        im = Image.open(os.path.join(frames.ML, "refs-owner", name)).convert("RGB")
        sheet.paste(fit_in(im, W, H), (8, y))
        ref = torch.from_numpy(np.asarray(im.resize((256, round(256 * im.height / im.width)))) / 255).float()
        p = learn_ref.predict(model, ref)
        results[name] = {"learned": p}
        for i, u in enumerate(users):
            f = frames.frame_t(u)
            small = frames.frame_t(u, 96)
            ps, _ = fit.fit_style(small, ref, steps=200)
            results[name][f"style:{u}"] = ps
            with torch.no_grad():
                sheet.paste(fit_in(img(look.render(f, p), W), W, H), (8 + (1 + 2 * i) * (W + 8), y))
                sheet.paste(fit_in(img(look.render(f, ps), W), W, H), (8 + (2 + 2 * i) * (W + 8), y))
        d.multiline_text((8 + W + 8, y + H + 4), "learned: " + describe(p), fill=(200, 200, 200), font=font(12))
    sheet.save(os.path.join(out, "owner.jpg"), quality=90)
    json.dump(results, open(os.path.join(RES, "owner_refs.json"), "w"), indent=1)


def describe(p):
    keys = [k for k in look.SCALARS if abs(p[k] - look.DEFAULTS[k]) > 0.02 and not k.endswith("Hue")]
    s = ", ".join(f"{k} {p[k]:+.2f}" for k in keys)
    for t in ("shadow", "highlight"):
        if p[t + "Tint"] > 0.02:
            s = s.replace(f"{t}Tint {p[t + 'Tint']:+.2f}", f"{t} {p[t + 'Tint']:.2f}@{p[t + 'Hue']:.0f}°")
    return wrap(("mono, " if p["mono"] else "") + s, 150)


def wrap(s, n):
    out, line = [], ""
    for w in s.split(" "):
        if len(line) + len(w) > n:
            out.append(line)
            line = ""
        line += w + " "
    return "\n".join(out + [line])


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for f in sys.argv[2:] or ["text", "image", "owner"]:
        globals()[f + "_sheet"](out)
        print("wrote", os.path.join(out, f + ".jpg"))
