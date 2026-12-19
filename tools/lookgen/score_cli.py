"""Scores lookgen_cli (cpp/lookgen, the phone's text → look code built for the Mac or run over
adb) on eval_text's 20 prompts with the same checks, so the phone's setup (Q4_0 GGUF, llama.cpp,
our grammar, forced keys) can be compared with the LM Studio runs.

    score_cli.py <cli> <model.gguf> <prompt dir> --fast 0|1 [--threads 6] [--adb] [--name llm-phone]

--adb runs `adb shell <cli> …` (paths on the phone). Adds the rows to results/text_eval.json under --name.
"""
import argparse, json, os, shlex, subprocess, sys
import numpy as np
import frames, text_llm, clip_guide as cg, eval_text as et


def run(a, prompts):
    args = [a.cli, a.model, a.dir, str(a.threads), str(a.fast)] + prompts
    cmd = ["adb", "shell", " ".join(shlex.quote(x) for x in args)] if a.adb else args
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()
    print(out[0])
    res = {}
    for i, line in enumerate(out):
        if line in prompts and i + 2 < len(out):
            stat = out[i + 2].strip()
            res[line] = (out[i + 1].strip(), stat, float(stat.split(" ms%")[0].split()[-2]) if False else stat)
    return out[0], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cli"); ap.add_argument("model"); ap.add_argument("dir")
    ap.add_argument("--fast", type=int, default=1); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--adb", action="store_true"); ap.add_argument("--name", default="llm-cli")
    ap.add_argument("--only", type=int, default=0)
    a = ap.parse_args()
    prompts = [p for p, _ in et.PROMPTS][: a.only or None]
    head, res = run(a, prompts)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "text_eval.json")
    data = json.load(open(path))
    rows = {r["prompt"]: r for r in data["rows"]}
    judge = [cg.square(frames.frame_t(n)) for n in et.JUDGE_FRAMES]
    passed, secs = [], []
    for prompt in prompts:
        if prompt not in res:
            print("missing:", prompt); continue
        js, stat, _ = res[prompt]
        o = json.loads(js)
        p, d = text_llm.to_look(o)
        meas = et.measure(p, d, judge)
        row = rows[prompt]
        chk = {c: bool(et.check(c, meas, p, d)) for c in row["checks"]}
        ms = int(stat.split(", ")[-1].split(" ms")[0]) + int(stat.split(" tok ")[1].split(" ms")[0])
        jdir, jsim = cg.judge_score(prompt, judge, p, d)
        row["results"][a.name] = dict(params=p, dials=d, raw=o, seconds=ms / 1000, measures=meas, checks=chk,
                                      passed=sum(chk.values()) / len(chk), judge_dir=jdir, judge_sim=jsim, stat=stat)
        passed.append(sum(chk.values()) / len(chk)); secs.append(ms / 1000)
        print(f"{prompt[:40]:40s} {sum(chk.values())}/{len(chk)} {ms / 1000:5.1f} s  {[c for c, v in chk.items() if not v]}")
    print(f"{a.name}: checks {np.mean(passed) * 100:.1f} %, {np.mean(secs):.2f} s a look ({head})")
    data.setdefault("summary", {})[a.name] = dict(n=len(passed), checks_passed=float(np.mean(passed)),
        judge_dir=float(np.mean([rows[p]["results"][a.name]["judge_dir"] for p in prompts if a.name in rows[p]["results"]])),
        seconds=float(np.mean(secs)))
    json.dump(data, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
