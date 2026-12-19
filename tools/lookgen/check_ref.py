"""Compares the app's RefModel (Kotlin, via RefCheck.java) with learn_ref on the pictures
export_android.py saved in results/ref_check.json: features, raw outputs and the final look.
  check_ref.py [classes dir]   (default: this checkout's debug build; ./gradlew compileDebugKotlin first)
"""
import glob, json, os, subprocess, sys, tempfile
import numpy as np, torch
import learn_ref

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
JAVA = os.environ.get("JAVA_HOME", "/Applications/Android Studio.app/Contents/jbr/Contents/Home") + "/bin/java"
classes = sys.argv[1] if len(sys.argv) > 1 else REPO + "/app/build/intermediates/built_in_kotlinc/debug/compileDebugKotlin/classes"
stdlib = sorted(glob.glob(os.path.expanduser("~/.gradle/caches/modules-2/**/kotlin-stdlib-2*.jar"), recursive=True))[-1]
cases = json.load(open(os.path.join(HERE, "results", "ref_check.json")))
with tempfile.TemporaryDirectory() as tmp:
    np.array([c["srgb"] for c in cases], "<f4").tofile(tmp + "/in.f32")
    subprocess.run([JAVA, "-cp", f"{classes}:{stdlib}", HERE + "/RefCheck.java",
                    REPO + "/app/src/main/assets/lookgen/ref_model.bin", tmp + "/in.f32", tmp + "/out.f32"], check=True)
    out = np.fromfile(tmp + "/out.f32", "<f4").reshape(len(cases), -1)
fk, zk = out[:, :272], out[:, 272:]
if os.environ.get("DEBUG"):
    d = np.abs(fk - np.array([c["features"] for c in cases])).max(0); print([(i, round(float(d[i]), 4)) for i in np.argsort(-d)[:12]])
ft = np.array([c["features"] for c in cases]); zt = np.array([c["z"] for c in cases])
print(f"features max |Δ| {np.abs(fk - ft).max():.2e}   outputs max |Δ| {np.abs(zk - zt).max():.2e}")
worst = 0.0
for c, z in zip(cases, zk):  # through the same output mapping as torch
    p = c["params"]
    q = learn_ref.Head.__new__(learn_ref.Head)
    sc = learn_ref.SC
    import fit
    for i, k in enumerate(sc):
        lo, hi = fit.SCALAR_RANGES[k]
        worst = max(worst, abs(lo + (hi - lo) / (1 + np.exp(-z[i])) - p[k]))
print(f"scalar params max |Δ| {worst:.2e}; mono agrees: {all((z[-1] > 0) == c['params']['mono'] for c, z in zip(cases, zk))}")
