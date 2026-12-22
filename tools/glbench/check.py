"""check.py <input dir> <out dir> [cost]: the short way through the GPU (QuadShaders, QuadPath) against the long one,
on a fixed input: the picture each hands the encoder, compared in 10-bit codes for every log curve, every Bayer
order and Dehaze both ways, without colour NR and with both kinds of it (three frames each way, the last compared);
with "cost" what each costs. Run it after touching either's shaders. About two minutes.
The two outermost pixels are left out, ten with colour NR (which spreads them): the long way's demosaic reads the
wrong colours beyond the edge."""
import os, sys
from bench import Job, run

data, out = sys.argv[1], sys.argv[2]
cases = [("Apple Log", 0, (0, 0), -0.66), ("S-Log3", 1, (0, 0), -0.66), ("LogC3", 2, (0, 0), 0.5),
         ("red at 1,0", 1, (1, 0), 0.5), ("red at 0,1", 1, (0, 1), -0.66), ("red at 1,1", 1, (1, 1), 0.0)]
if not os.path.exists(f"{data}/raw2.bin"):
    from input import second_frame
    second_frame(data)
if "cost" in sys.argv:
    j = Job(data)
    j.duel(["long dials", "short dials", "long baked", "short baked", "long log", "short log"], turns=16, batch=2)
    run(j, "cost", out, timeout=60)
    sys.exit()
bad = 0
for name, curve, red, haze in cases:
    for nr in ("", "Quality", "Fast"):
        j = Job(data, dials=(0.30, 0.10, haze), curve=curve, red=red)
        if nr: j.nr_ways(fast=nr == "Fast")
        for kind in ("log", "baked", "dials"):
            way = ("nr " if nr else "") + kind
            j.cmp(f"long {way} exact", f"short {way} exact", edge=10 if nr else 2)
        any_look = not nr and curve == 1 and red == (0, 0)
        if any_look: j.cmp("short dials exact", "short dials exact, any look", edge=2)
        lines = [l for l in run(j, "check", out, timeout=60, quiet=True) if l.startswith(("CMP", "PROGRAM", "PASS", "GL", "TIMED", "FAILED"))]
        print(f"{name}, Dehaze {haze:+.2f}" + (f", {nr} colour NR" if nr else ""))
        for l in lines: print("   " + l)
        bad += sum(1 for l in lines if l.startswith("CMP") and "mean" in l) != (4 if any_look else 3)
print("some comparisons did not run" if bad else "all comparisons ran")
