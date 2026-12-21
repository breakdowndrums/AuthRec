"""
Stricter text → look eval for the phone's exact setup (lookgen_cli: Q4_0 GGUF, llama.cpp on the
CPU, our grammar), over several seeds. Written after the owner's "dreamy, bloomy, film-like, 16mm,
ektachrome" gave Dehaze +50 and eval_text's `dreamy` check would have passed it on Clarity alone.

Checks and prompts were written before any changed prompt was tried. Three sets:
  base  eval_text's 20 prompts, `dreamy` and `soft` tightened, `nothazy` added where haze is wrong
  dev   bloom, haze, clear air, film formats and stocks: may be looked at while changing the prompt
  held  other words for the same things: only scored, never tuned on

    eval_words.py <cli> <model.gguf> <prompt.json> [--sets base,dev] [--seeds 1,2,3] [--temp 0.2]
                  [--jobs 4] [--threads 2] [--out run.json]

Each seed is a CLI process (`--jobs` at once; ~3 GB of memory each).
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict

import clip_guide as cg
import eval_text as et
import frames
import text_llm

EXTRA = {"teal and orange blockbuster": ["nothazy"],
         "punchy high-contrast black and white with deep blacks": ["nothazy"],
         "gritty bleach bypass war film": ["nothazy"],
         "vivid slide film with rich reds and deep blues": ["nothazy"],
         "clean natural look, just a little brighter": ["nothazy"]}
BASE = [(p, c + EXTRA.get(p, [])) for p, c in et.PROMPTS]

DEV = [
    ("Dreamy, bloomy, film-like, 16mm, ektachrome", ["hazy", "grain", "colour"]),  # the owner's
    ("bloom around the lights", ["hazy"]),
    ("soft glow, ethereal portrait", ["hazy"]),
    ("red halation around the highlights", ["hazy", "red_glow"]),
    ("misty morning in the mountains", ["hazy", "locon"]),
    ("hazy summer afternoon", ["hazy", "warm"]),
    ("crisp clear mountain air", ["clear"]),
    ("punchy and clear, deep blue sky", ["clear", "hicon"]),
    ("cut through the haze, more depth", ["clear"]),
    ("clean and sharp, no glow", ["nothazy"]),
    ("8mm home movie", ["grain", "notclear", "colour", "faded"]),
    ("16mm documentary", ["grain", "notclear"]),
    ("35mm film still", ["grain_some", "notclear", "colour"]),
    ("Ektachrome", ["colour", "notwarm", "sat_kept", "nothazy"]),
    ("Kodachrome", ["colour", "rich", "p_contrast", "nothazy"]),
    ("Kodak Portra 400", ["colour", "gentle", "notcool"]),
    ("CineStill 800T", ["colour", "hazy", "cool", "red_glow"]),
    ("Fuji Velvia 50", ["colour", "vivid", "p_contrast", "nothazy"]),
    ("Tri-X 400", ["mono", "p_contrast", "grain"]),
]

HELD = [
    ("glowy and blooming like a memory", ["hazy"]),
    ("black pro-mist filter at night", ["hazy"]),
    ("foggy harbour, quiet and grey", ["hazy", "desat"]),
    ("heavenly light, everything glows", ["hazy", "bright"]),
    ("halation like old cinema film, city at night", ["hazy", "grain_some"]),
    ("dreamy black and white with a soft bloom", ["hazy", "mono"]),
    ("clear air after the rain, crisp", ["clear"]),
    ("remove the fog and make it pop", ["clear"]),
    ("sharp clinical product photo, no haze at all", ["nothazy"]),
    ("super 8 beach holiday, warm", ["grain", "notclear", "warm"]),
    ("grainy 16mm music video", ["grain", "notclear"]),
    ("shot on Ektachrome slide film, clean blues", ["colour", "notwarm", "sat_kept", "nothazy"]),
    ("Kodachrome postcard from the 60s", ["colour", "rich"]),
    ("wedding on Portra, soft skin tones", ["colour", "gentle", "notcool"]),
    ("gas station at night on CineStill 800T", ["colour", "hazy", "cool", "red_glow"]),
    ("Velvia landscape", ["colour", "vivid", "nothazy"]),
    ("street photo on pushed Tri-X", ["mono", "p_contrast", "grain"]),
]
SETS = dict(base=BASE, dev=DEV, held=HELD)
SIGN = {"hazy", "clear", "nothazy", "notclear"}  # the haze direction


def check(name, m, p, d):
    dz, red = d["dehaze"], lambda h: h <= 40 or h >= 330
    own = {
        "hazy": dz <= -15,
        "clear": dz >= 10,
        "nothazy": dz >= -10,
        "notclear": dz <= 10,
        "colour": not p["mono"],
        "grain_some": d["grain"] >= 15,
        "p_contrast": p["contrast"] >= 0.1,
        "notwarm": m["db"] < 1,
        "notcool": m["db"] > -1,
        "sat_kept": p["saturation"] >= 1,
        "rich": p["saturation"] >= 1.05 or p["vibrance"] >= 0.15 or p["mixSat"][0] >= 0.1,
        "gentle": p["contrast"] <= 0.1 and p["saturation"] <= 1.1,
        "red_glow": (p["highlightTint"] >= 0.05 and red(p["highlightHue"])) or p["mixSat"][0] >= 0.1,
    }
    if name in own:
        return own[name]
    return et.check(name, m, p, d)


def split(prompt_json, d):
    j = json.load(open(prompt_json))
    for k, f in (("prefix", "prefix.txt"), ("suffix", "suffix.txt"), ("grammar", "look.gbnf")):
        open(os.path.join(d, f), "w").write(j[k])


def run(a, d, seed, prompts):
    env = dict(os.environ, LOOKGEN_SEED=str(seed), LOOKGEN_TEMP=str(a.temp), LOOKGEN_STATE=os.path.join(d, "prompt.state"))
    r = subprocess.run([a.cli, a.model, d, str(a.threads), "0"] + prompts, capture_output=True, text=True, env=env)
    out = r.stdout.splitlines()
    res = {p: json.loads(out[i + 1]) for i, p in enumerate(out[:-1]) if p in prompts and out[i + 1].startswith("  {")}
    assert len(res) == len(prompts), (seed, r.stderr[-300:], set(prompts) - set(res))
    return seed, out[0], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cli"); ap.add_argument("model"); ap.add_argument("prompt")
    ap.add_argument("--sets", default="base,dev"); ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=""); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    sets = a.sets.split(",")
    rows = [(s, p, c) for s in sets for p, c in SETS[s]]
    prompts = [p for _, p, _ in rows]
    seeds = [int(s) for s in a.seeds.split(",")]
    t = time.time()
    with tempfile.TemporaryDirectory() as d:
        split(a.prompt, d)
        jobs = []  # each seed's prompts in parts of about 8, so --jobs stays busy
        for s in seeds:
            k = -(-len(prompts) // 8)
            jobs += [(s, prompts[i::k]) for i in range(k)]
        run(a, d, seeds[0], prompts[:1])  # writes prompt.state for the others
        answers = defaultdict(dict)
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            for f in [ex.submit(run, a, d, s, ps) for s, ps in jobs]:
                s, head, res = f.result()
                for p, o in res.items():
                    answers[p][s] = o
    gen = time.time() - t
    judge = [cg.square(frames.frame_t(n)) for n in et.JUDGE_FRAMES]
    tally = defaultdict(lambda: [0, 0])
    allpass = defaultdict(list)
    report = []
    cache = {}
    for st, prompt, checks in rows:
        fails, dzs = defaultdict(int), []
        for s in seeds:
            o = answers[prompt][s]
            p, dl = text_llm.to_look(o)
            key = json.dumps(o)
            if key not in cache:
                cache[key] = et.measure(p, dl, judge)
            ok = {c: bool(check(c, cache[key], p, dl)) for c in checks}
            for c, v in ok.items():
                for g in (st, "all") + ((st + " haze sign", "all haze sign") if c in SIGN or c == "dreamy" else ()):
                    tally[g][0] += v; tally[g][1] += 1
                fails[c] += not v
            allpass[st].append(all(ok.values()))
            dzs.append(dl["dehaze"])
        report.append(dict(set=st, prompt=prompt, checks=checks, dehaze=dzs, fails={k: v for k, v in fails.items() if v},
                           distinct=len({json.dumps(answers[prompt][s]) for s in seeds}),
                           answers={str(s): answers[prompt][s] for s in seeds}))
        if not a.quiet:
            f = " ".join(f"{k}:{v}/{len(seeds)}" for k, v in report[-1]["fails"].items())
            print(f"{st:4s} {prompt[:52]:52s} dehaze {str(dzs):28s} {('FAILS ' + f) if f else ''}")
    summary = {k: dict(passed=v[0], of=v[1], rate=v[0] / v[1]) for k, v in tally.items()}
    for k, v in summary.items():
        print(f"{k:18s} {v['passed']}/{v['of']} = {v['rate'] * 100:.1f} %")
    for k, v in allpass.items():
        print(f"{k:18s} whole answers right: {sum(v)}/{len(v)} = {100 * sum(v) / len(v):.1f} %")
    print(f"different answers over {len(seeds)} seeds: {sum(r['distinct'] for r in report) / len(report):.2f} on average; "
          f"answers {gen:.0f} s, scoring {time.time() - t - gen:.0f} s")
    if a.out:
        json.dump(dict(prompt_file=a.prompt, seeds=seeds, temp=a.temp, summary=summary, rows=report), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
