"""
Text → look evaluation. 20 prompts, each with a checklist written before any results were seen
(PROMPTS below), measured on renders of frames no method optimised on; plus the judge CLIP's
directional score (SigLIP2, another model than the guide).

Methods: llm-2b, llm-4b (Qwen3.5 Q4 GGUF through LM Studio), llm-gemma4 (Gemma 4 E2B GGUF), *-v2 (the prompt with text_llm.RULES_V2), clip (CLIP guidance from neutral),
llm+clip (CLIP guidance starting from, and held near, the 2B's answer).

  lms server start; eval_text.py [--methods llm-2b,clip] [--out results/text_eval.json]
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

import clip_guide as cg
import colour
import dials
import frames
import look
import text_llm

PROMPTS = [
    ("grungy, grainy, black and white that is dreamy", ["mono", "grain", "gritty", "dreamy"]),
    ("warm golden hour, soft and nostalgic", ["warm", "soft"]),
    ("cold blue winter morning, muted", ["cool", "desat"]),
    ("teal and orange blockbuster", ["teal_shadows", "warm_highlights", "hicon"]),
    ("faded 70s film with washed-out blacks", ["faded"]),
    ("punchy high-contrast black and white with deep blacks", ["mono", "hicon", "deepblacks"]),
    ("pastel, airy, light and soft", ["bright", "locon"]),
    ("moody dark forest, desaturated greens", ["dark", "desat"]),
    ("neon cyberpunk night, magenta and cyan", ["vivid"]),
    ("gritty bleach bypass war film", ["desat", "hicon", "gritty"]),
    ("vivid slide film with rich reds and deep blues", ["vivid", "hicon"]),
    ("sepia toned old photograph", ["sepia", "faded"]),
    ("clean natural look, just a little brighter", ["bright", "subtle"]),
    ("dreamy summer haze with glowing highlights", ["dreamy", "warm", "locon"]),
    ("horror film with a sickly green tint and crushed shadows", ["green", "deepblacks"]),
    ("cinematic night: cool shadows, warm streetlights", ["teal_shadows", "warm_highlights"]),
    ("vintage instant photo, cyan shadows, creamy highlights", ["teal_shadows", "warm_highlights", "faded"]),
    ("matte editorial fashion, low saturation, lifted blacks", ["faded", "desat"]),
    ("dusty desert heat, orange cast", ["warm", "orange"]),
    ("cold clinical hospital, flat and greenish", ["green", "locon"]),
]

LLMS = {"llm-2b": "qwen/qwen3.5-2b", "llm-4b": "qwen/qwen3.5-4b", "llm-9b": "qwen/qwen3.5-9b",
        "llm-gemma4": "google/gemma-4-e2b",
        # MLX 4-bit, 16 GB: a quality reference only, a few prompts at a time (it has frozen this Mac
        # on long runs); unloaded after the run.
        "llm-27b": "qwen/qwen3.8-27b"}
GUIDE_FRAMES = ["window", "mic", "garden"]
JUDGE_FRAMES = ["portrait", "stream", "bikes", "lighthouse", "keyboard", "bedroom"]


def measure(p, d, judge_frames):
    """Effects of a look (+ dials) on the judge frames, relative to no look."""
    m = {k: [] for k in ("C", "C0", "da", "db", "L1", "L1_0", "Lsd", "Lsd0", "dL", "de", "shadow_da", "shadow_db", "high_db")}
    with torch.no_grad():
        for f in judge_frames:
            a = colour.lab(dials.apply(look.render(f, p), d)).reshape(-1, 3)
            b = colour.lab(look.render(f, look.full({}))).reshape(-1, 3)
            m["C"].append(float(torch.hypot(a[:, 1], a[:, 2]).mean()))
            m["C0"].append(float(torch.hypot(b[:, 1], b[:, 2]).mean()))
            m["da"].append(float((a[:, 1] - b[:, 1]).mean()))
            m["db"].append(float((a[:, 2] - b[:, 2]).mean()))
            m["L1"].append(float(torch.quantile(a[:, 0], 0.01)))
            m["L1_0"].append(float(torch.quantile(b[:, 0], 0.01)))
            m["Lsd"].append(float(a[:, 0].std()))
            m["Lsd0"].append(float(b[:, 0].std()))
            m["dL"].append(float((a[:, 0] - b[:, 0]).mean()))
            m["de"].append(float(colour.de2000(a, b).mean()))
            sh, hi = b[:, 0] < 35, b[:, 0] > 65
            m["shadow_da"].append(float((a[sh, 1] - b[sh, 1]).mean()) if sh.any() else 0.0)
            m["shadow_db"].append(float((a[sh, 2] - b[sh, 2]).mean()) if sh.any() else 0.0)
            m["high_db"].append(float((a[hi, 2] - b[hi, 2]).mean()) if hi.any() else 0.0)
    return {k: float(np.mean(v)) for k, v in m.items()}


def check(name, m, p, d):
    sat = m["C"] / max(m["C0"], 1e-6)
    con = m["Lsd"] / max(m["Lsd0"], 1e-6)
    return {
        "mono": m["C"] < 2.5,
        "warm": m["db"] > 2,
        "cool": m["db"] < -2,
        "orange": m["db"] > 2 and m["da"] > 0.5,
        "green": m["da"] < -1.5,
        "faded": m["L1"] > 8,
        "deepblacks": m["L1"] < 3,
        "hicon": con > 1.08,
        "locon": con < 0.95,
        "soft": (con < 0.97 or d.get("clarity", 0) <= -10 or d.get("dehaze", 0) <= -10) and d.get("dehaze", 0) <= 10,
        "desat": sat < 0.8,
        "vivid": sat > 1.12,
        "bright": m["dL"] > 2,
        "dark": m["dL"] < -2,
        "subtle": m["de"] < 6,
        "grain": d.get("grain", 0) >= 25,
        "gritty": d.get("texture", 0) >= 20 or d.get("clarity", 0) >= 20,
        "dreamy": d.get("dehaze", 0) <= -15,  # Clarity alone passed until 2026-12-21, beside a Dehaze of +50
        "sepia": sat < 0.5 and m["db"] > 3,
        "teal_shadows": m["shadow_da"] < -1 and m["shadow_db"] < -1,
        "warm_highlights": m["high_db"] > 2,
    }[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="llm-2b,llm-4b,clip,llm+clip")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "text_eval.json"))
    ap.add_argument("--only", type=int, default=0, help="first N prompts")
    ap.add_argument("--pick", default="", help="prompt numbers, e.g. 0,11,15")
    a = ap.parse_args()
    methods = a.methods.split(",")
    guide = [cg.square(frames.frame_t(n)) for n in GUIDE_FRAMES]
    judge = [cg.square(frames.frame_t(n)) for n in JUDGE_FRAMES]
    prompts = PROMPTS[:a.only] if a.only else PROMPTS
    if a.pick:
        prompts = [PROMPTS[int(i)] for i in a.pick.split(",")]
    old = json.load(open(a.out)) if os.path.exists(a.out) else {}
    rows = {r["prompt"]: r for r in old.get("rows", [])}
    lms = os.path.expanduser("~/.lmstudio/bin/lms")
    loaded = None
    for prompt, checks in prompts:
        row = rows.setdefault(prompt, dict(prompt=prompt, checks=checks, results={}))
        row["checks"] = checks
        for m in methods:
            t = time.time()
            if m.startswith("llm"):
                key = m.removesuffix("-v2")
                model = LLMS[key] if key in LLMS else LLMS["llm-2b"]
                if m == "llm+clip" and "llm-2b" in row["results"]:
                    o = row["results"]["llm-2b"]["raw"]
                else:
                    if loaded != model:
                        subprocess.run([lms, "unload", "--all"], capture_output=True)
                        subprocess.run([lms, "load", model, "-y"], capture_output=True)
                        loaded = model
                    o = text_llm.ask(prompt, model, version=2 if m.endswith("-v2") else 1)
                p, d = text_llm.to_look(o)
                raw = o
                if m == "llm+clip":
                    p, d, _ = cg.optimise(prompt, guide, init=p, init_dials=d, anchor=1.0, steps=80, monos=(p["mono"],))
            elif m == "clip":
                p, d, _ = cg.optimise(prompt, guide, steps=80)
                raw = None
            secs = time.time() - t
            meas = measure(p, d, judge)
            res = {c: bool(check(c, meas, p, d)) for c in checks}
            jdir, jsim = cg.judge_score(prompt, judge, p, d)
            row["results"][m] = dict(params=p, dials=d, raw=raw, seconds=secs, measures=meas, checks=res,
                                     passed=sum(res.values()) / len(res), judge_dir=jdir, judge_sim=jsim)
            print(f"{prompt[:40]:40s} {m:9s} pass {sum(res.values())}/{len(res)} judge {jdir:+.3f} {secs:5.1f} s "
                  f"{[c for c, v in res.items() if not v]}", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(dict(rows=list(rows.values())), open(a.out, "w"), indent=1)
    subprocess.run([lms, "unload", "--all"], capture_output=True)
    # Summary
    allm = sorted({m for r in rows.values() for m in r["results"]})
    summary = {}
    for m in allm:
        rs = [r["results"][m] for r in rows.values() if m in r["results"]]
        summary[m] = dict(n=len(rs), checks_passed=float(np.mean([x["passed"] for x in rs])),
                          judge_dir=float(np.mean([x["judge_dir"] for x in rs])),
                          seconds=float(np.mean([x["seconds"] for x in rs])))
    print(json.dumps(summary, indent=1))
    json.dump(dict(summary=summary, rows=list(rows.values())), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
