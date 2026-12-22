"""check.py <input dir> <out dir> [cost]: the short way through the GPU (QuadShaders, QuadPath) against the long one,
on a fixed input: the picture each hands the encoder, compared in 10-bit codes for every log curve, every Bayer
order and Dehaze both ways, without colour NR and with both kinds of it (three frames each way, the last compared), and
2K clips without; with "cost" what each costs. Run it after touching either's shaders. About two minutes.
Once more at 4080 pixels (the X14's 0.6x and 2.6x): a position divided by 4096 is exact and by 4080 isn't, which
put the short way's reads one of the filter's steps beside their pixel there and nowhere else.
The two outermost pixels are left out, ten with colour NR (which spreads them): the long way's demosaic reads the
wrong colours beyond the edge."""
import os, sys
import bench
from bench import Job, run

data, out = sys.argv[1], sys.argv[2]
cases = [("Apple Log", 0, (0, 0), -0.66, 4096), ("S-Log3", 1, (0, 0), -0.66, 4096), ("LogC3", 2, (0, 0), 0.5, 4096),
         ("red at 1,0", 1, (1, 0), 0.5, 4096), ("red at 0,1", 1, (0, 1), -0.66, 4096), ("red at 1,1", 1, (1, 1), 0.0, 4096),
         ("4080 pixels wide", 1, (0, 0), -0.66, 4080)]
if not os.path.exists(f"{data}/raw2.bin"):
    from input import second_frame
    second_frame(data)
if "cost" in sys.argv:
    j = Job(data)
    j.superpixel_ways()
    j.duel(["long dials", "short dials", "long baked", "short baked", "long log", "short log"], turns=16, batch=2)
    j.duel([f"{way} 2K {kind}" for kind in ("dials", "baked", "log") for way in ("long", "quads", "short")], turns=16, batch=4)
    run(j, "cost", out, timeout=90)
    sys.exit()
bad = 0
for name, curve, red, haze, bench.W in cases:
    folder = data
    if bench.W != 4096:
        from input import narrower
        folder = narrower(data, bench.W)
    for nr in ("", "2K", "Quality", "Fast"):
        j = Job(folder, dials=(0.30, 0.10, haze), curve=curve, red=red)
        if nr == "2K": j.superpixel_ways()
        elif nr: j.nr_ways(fast=nr == "Fast")
        for kind in ("log", "baked", "dials"):
            way = ("" if not nr else "2K " if nr == "2K" else "nr ") + kind
            j.cmp(f"long {way} exact", f"short {way} exact", edge=0 if nr == "2K" else 10 if nr else 2, **({"tex": "enc2"} if nr == "2K" else {}))
        any_look = name == "S-Log3" and not nr
        if any_look: j.cmp("short dials exact", "short dials exact, any look", edge=2)
        lines = [l for l in run(j, "check", out, timeout=60, quiet=True) if l.startswith(("CMP", "PROGRAM", "PASS", "GL", "TIMED", "FAILED"))]
        print(f"{name}, Dehaze {haze:+.2f}" + (", 2K" if nr == "2K" else f", {nr} colour NR" if nr else ""))
        for l in lines: print("   " + l)
        bad += sum(1 for l in lines if l.startswith("CMP") and "mean" in l) != (4 if any_look else 3)
print("some comparisons did not run" if bad else "all comparisons ran")
