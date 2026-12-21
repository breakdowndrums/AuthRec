"""check.py <input dir> <out dir> [cost]: the short way through the GPU (QuadShaders, QuadPath) against the long one,
on a fixed input: the picture each hands the encoder, compared in 10-bit codes for every log curve, every Bayer
order and Dehaze both ways; with "cost" what each costs. Run it after touching either's shaders. About a minute.
The two outermost pixels are left out: the long way's demosaic reads the wrong colours beyond the edge."""
import sys
from bench import Job, run

data, out = sys.argv[1], sys.argv[2]
cases = [("Apple Log", 0, (0, 0), -0.66), ("S-Log3", 1, (0, 0), -0.66), ("LogC3", 2, (0, 0), 0.5),
         ("red at 1,0", 1, (1, 0), 0.5), ("red at 0,1", 1, (0, 1), -0.66), ("red at 1,1", 1, (1, 1), 0.0)]
if "cost" in sys.argv:
    j = Job(data)
    j.duel(["long dials", "short dials", "long baked", "short baked", "long log", "short log"], turns=16, batch=2)
    run(j, "cost", out, timeout=60)
    sys.exit()
bad = 0
for name, curve, red, haze in cases:
    j = Job(data, dials=(0.30, 0.10, haze), curve=curve, red=red)
    for kind in ("log", "baked", "dials"): j.cmp(f"long {kind} exact", f"short {kind} exact", edge=2)
    if curve == 1 and red == (0, 0): j.cmp("short dials exact", "short dials exact, any look", edge=2)
    lines = [l for l in run(j, "check", out, timeout=60, quiet=True) if l.startswith(("CMP", "PROGRAM", "PASS", "GL", "TIMED"))]
    print(f"{name}, Dehaze {haze:+.2f}")
    for l in lines: print("   " + l)
    bad += sum(1 for l in lines if l.startswith("CMP") and "mean" in l) != (4 if curve == 1 and red == (0, 0) else 3)
print("some comparisons did not run" if bad else "all comparisons ran")
