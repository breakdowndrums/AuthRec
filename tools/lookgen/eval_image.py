"""
Known-answer test of reference image → look. Each known look is applied to a reference scene; the
fit sees only that picture and the user's frame (another scene), and its look is then judged on
scenes it never saw (+ the colour chart): mean CIEDE2000 against the true look there.

  eval_image.py [--quick] [--out results/image_eval.json]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import colour
import fit
import frames
import look
import learn_ref
import presets

torch.set_num_threads(8)
SMALL = 96          # fitting size
JUDGE = 160         # judging size

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "image_eval.json"))
args = ap.parse_args()

looks = presets.all_looks()
scenes = list(frames.SOURCES)
bases = ["window", "mic", "garden"]                 # the user's own frames
refs = ["portrait", "bikes", "stream", "lighthouse", "parrots", "facepaint", "woman", "keyboard", "bedroom"]
small = {n: torch.from_numpy(frames.frame(n, SMALL)).float() for n in scenes}
judge = {n: torch.from_numpy(frames.frame(n, JUDGE)).float() for n in scenes}
chart = torch.from_numpy(frames.chart()).float()


def judge_de(p, truth, skip):
    """Mean ΔE00 of look p vs the true look over unseen scenes and the chart."""
    des = []
    for n in scenes:
        if n in skip:
            continue
        des.append(colour.de2000(colour.lab(look.render(judge[n], p)), colour.lab(look.render(judge[n], truth))).mean())
    des.append(colour.de2000(colour.lab(look.render(chart, p)), colour.lab(look.render(chart, truth))).mean())
    return float(torch.stack(des).mean())


# Style fits: as is, and relative to the average neutral photo (the best of a sweep of
# regularisation 0.3…30 and relative 0…1 on half the cases; all were worse than no look).
methods = {
    "neutral": None,
    "stats": dict(relative=0.0),
    "stats-rel1-reg30": dict(relative=1.0, reg=30, freeze=("exposure",)),
    "learned": "learned",
}
model = learn_ref.load_model() if os.path.exists(learn_ref.MODEL) else None
if model is None:
    del methods["learned"]
names = list(looks)[:4] if args.quick else list(looks)
rows = []
t0 = time.time()
for i, name in enumerate(names):
    truth = looks[name]
    for j in range(2):
        ref_scene = refs[(2 * i + j) % len(refs)]
        base = bases[(i + j) % len(bases)]
        ref_img = look.render(small[ref_scene], truth).detach()
        prior = fit.mean_stats([small[n] for n in scenes if n not in (ref_scene, base)])
        row = dict(look=name, truth=truth, ref=ref_scene, base=base, de={}, params={})
        for m, kw in methods.items():
            with torch.no_grad() if kw is None else torch.enable_grad():
                if kw is None:
                    p = look.full({})
                elif kw == "learned":
                    p = learn_ref.predict(model, look.render(judge[ref_scene], truth))
                else:
                    p, _ = fit.fit_style(small[base], ref_img, prior=prior, **kw)
            with torch.no_grad():
                row["de"][m] = judge_de(p, truth, (ref_scene, base))
            row["params"][m] = p
        # Paired: the reference scene itself as the user's frame (upper bound for this family).
        p, _ = fit.fit_paired(small[ref_scene], ref_img)
        with torch.no_grad():
            row["de"]["paired"] = judge_de(p, truth, (ref_scene,))
        row["params"]["paired"] = p
        rows.append(row)
        print(f"{name:16s} ref {ref_scene:10s} base {base:7s} " +
              " ".join(f"{m} {v:5.2f}" for m, v in row["de"].items()), f"({time.time() - t0:.0f} s)", flush=True)

summary = {m: float(np.mean([r["de"][m] for r in rows])) for m in rows[0]["de"]}

# What the parameters can't express: a real .cube (tealmaxx, fed LogC3/AWG3 as its sample was),
# fitted on the very frame (paired); ΔE on that frame and on unseen ones.
cube = presets.read_cube(presets.REPO + "/app/src/main/assets/luts/tealmaxx.cube")
lut = {}
for base in ("window", "portrait", "garden"):
    ref_img = presets.apply_cube_logc3(small[base].numpy(), cube)
    p, _ = fit.fit_paired(small[base], ref_img, steps=500)
    with torch.no_grad():
        own = float(colour.de2000(colour.lab(look.render(small[base], p)), colour.lab(ref_img)).mean())
        unseen = float(np.mean([colour.de2000(colour.lab(look.render(judge[n], p)),
                                              colour.lab(presets.apply_cube_logc3(judge[n].numpy(), cube))).mean()
                                for n in scenes if n != base]))
        none = float(np.mean([colour.de2000(colour.lab(look.render(judge[n], look.full({}))),
                                            colour.lab(presets.apply_cube_logc3(judge[n].numpy(), cube))).mean() for n in scenes]))
    lut[base] = dict(params=p, de_own=own, de_unseen=unseen, de_no_look=none)
    print(f"tealmaxx.cube fitted on {base}: ΔE00 {own:.2f} on it, {unseen:.2f} on unseen frames (no look {none:.2f})", flush=True)
summary["tealmaxx"] = lut
print("mean ΔE00:", json.dumps(summary, indent=1))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(dict(summary=summary, rows=rows), open(args.out, "w"), indent=1)
