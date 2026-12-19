"""
Compares look.py with the app's Looks.render (compiled Kotlin, via RenderCheck.java) on random
scene-linear colours, for the bundled looks and random looks.
  check_kotlin.py [classes dir]   (default: the main checkout's debug build; ./gradlew compileDebugKotlin there first)
"""
import glob, os, random, subprocess, sys, tempfile
import numpy as np, torch
import look

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
# A worktree has no build of its own: the main checkout's (same Look.kt) does.
MAIN = os.path.dirname(subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True).stdout.strip())
JAVA = os.environ.get("JAVA_HOME", "/Applications/Android Studio.app/Contents/jbr/Contents/Home") + "/bin/java"
classes = sys.argv[1] if len(sys.argv) > 1 else MAIN + "/app/build/intermediates/built_in_kotlinc/debug/compileDebugKotlin/classes"
stdlib = sorted(glob.glob(os.path.expanduser("~/.gradle/caches/modules-2/**/kotlin-stdlib-2*.jar"), recursive=True))[-1]


def kotlin(p, lin, tmp):
    with open(tmp + "/p.txt", "w") as f:
        for k, v in look.full(p).items():
            f.write(f"{k}={','.join(map(str, v)) if isinstance(v, list) else str(v).lower()}\n")
    lin.astype("<f8").tofile(tmp + "/in.f64")
    subprocess.run([JAVA, "-cp", f"{classes}:{stdlib}", HERE + "/RenderCheck.java", tmp + "/p.txt", tmp + "/in.f64", tmp + "/out.f64"], check=True)
    return np.fromfile(tmp + "/out.f64", "<f8").reshape(-1, 3)


def random_look(rng):
    p = {k: rng.uniform(*look.RANGES[k]) for k in look.SCALARS}
    p["mono"] = rng.random() < 0.15
    for k in ("mixHue", "mixSat", "mixLum"):
        p[k] = [rng.uniform(*look.RANGES[k]) if rng.random() < 0.5 else 0.0 for _ in range(8)]
    return p


rng = random.Random(1)
lin = np.exp(np.random.default_rng(1).uniform(np.log(0.002), np.log(8), (4000, 3)))
lin[:200] = lin[:200, :1]  # some greys
looks = [(os.path.basename(f), look.load(f)) for f in sorted(glob.glob(REPO + "/app/src/main/assets/*/*.json"))]
looks += [("random%d" % i, random_look(rng)) for i in range(12)]
worst = 0
with tempfile.TemporaryDirectory() as tmp:
    for name, p in looks:
        ref = kotlin(p, lin, tmp)
        ours = look.render(torch.tensor(lin, dtype=torch.float64), p).numpy()
        err = np.abs(ref.clip(0, 1) - ours).max() * 255
        worst = max(worst, err)
        print(f"{name:32s} max |Δ| = {err:.4f} of 255")
print("worst", worst)
