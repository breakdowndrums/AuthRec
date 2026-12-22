"""Jobs for the bench app and their results: see README.md. Import it, add passes and chains, run()."""
import array, hashlib, json, os, subprocess, threading, time

ADB = [os.path.expanduser("~/Library/Android/sdk/platform-tools/adb"), "-s", os.environ.get("SERIAL", "29df42fd")]
HERE = os.path.dirname(os.path.abspath(__file__))
REMOTE = "/sdcard/Android/data/com.authrec/files/glbench"
W, H = 4096, 3072
NR_ALPHA = 0.7                  # Renderer's TNR_NORMAL
FLIPPED = [0, H - 1, 1, -1]     # the encoder's surface has the picture's bottom row first

def adb(*a, **k):
    return subprocess.run(ADB + list(a), capture_output=True, text=True, **k).stdout

def groups(n, size=16): return (n + size - 1) // size

class Job:
    def __init__(self, data, dials=(0.30, 0.10, -0.66), curve=1, red=(0, 0)):
        """[data]: input.py's directory. [dials]: Texture, Clarity, Dehaze. [curve]: LogProfile.shaderId. [red]: where
        the shaders take red to be (the input's is at 0, 0: elsewhere the colours are wrong, the same in both ways)."""
        self.data, self.curve, self.red = data, curve, red
        self.u = u = json.load(open(f"{data}/uniforms.json"))
        self.textures, self.buffers, self.programs, self.passes, self.chains, self.run_list = {}, {}, {}, {}, {}, []
        self.dials = dials
        t = self.tex
        t("raw", "R16UI", W, H, data="raw.bin")
        t("shading", "RGBA16F", u["shadingCols"], u["shadingRows"], linear=True, data="shading.bin", upload="RGBA16F")
        t("lut", "RGBA16F", u["lutSize"], u["lutSize"], d=u["lutSize"], data="lut.bin")
        t("linear", "R32F", W, H)
        t("nohist", "RGBA16F", 1, 1, linear=True)
        t("view", "RGBA16F", W, H, linear=True)
        t("log", "RGBA16F", W, H, linear=True)
        t("fin", "RGBA16F", W, H, linear=True)
        t("enc", "RGB10_A2", W, H)
        t("half", "RGBA16F", W // 2, H // 2, linear=True)
        t("screen", "RGB10_A2", 1600, 1200)
        self.levels = []
        lw, lh = (W + 1) // 2, (H + 1) // 2
        for k in range(6):
            self.levels.append((lw, lh))
            t(f"b{k}", "RGBA16F", lw, lh, linear=True)
            t(f"g{k}", "RGBA16F", lw, lh, linear=True)
            lw, lh = max(1, (lw + 1) // 2), max(1, (lh + 1) // 2)
        t("coarse", "RGBA16F", *self.levels[1], linear=True)
        t("coarseGlow", "RGBA16F", *self.levels[1], linear=True)
        self.buffers["motion"] = 16
        # ---- the app's own passes, as Renderer runs them at 4K, clean 1 ----
        self.programs.update({
            "prep": {"cs": "@prep"}, "prepFix": {"cs": "@prepFixDefects"}, "develop": {"cs": "@develop"},
            "viewFromLog": {"cs": "@viewFromLog"}, "finishDown": {"cs": "@finishDown"}, "finishUp": {"cs": "@finishUp"},
            "photoFinish": {"cs": "@photoFinish"}, "display": {"vs": "@displayVertex", "fs": "@displayFragment"},
        })
        pre = {**{k: u[k] for k in ("uBlack", "uWhite", "uWb")}, "uRedOffset": list(red)}
        g = groups
        self.pass_("prep", "prep", tex={0: "raw", 1: "shading"}, img={0: ("linear", "R32F")}, u=pre, groups=[g(W), g(H)])
        self.pass_("prepFix", "prepFix", tex={0: "raw", 1: "shading"}, img={0: ("linear", "R32F")}, u=pre, groups=[g(W // 2), g(H // 2)])
        self.look = {"uUseLut": 1, "uLutConvert": 0, "uTone": 0, "uLutSize": u["lutSize"], "uLutStrength": 1.0, "uSaturation": 1.0, "uVibrance": 0.14}
        self.colour = {"uRedOffset": list(red), "uCamToTarget": u["uCamToTarget"], "uExposure": u["uExposure"], "uCurve": curve}
        for name, log, view in (("developBaked", 0, 1), ("developLog", 1, 0)):
            self.pass_(name, "develop", tex={0: "linear", 1: "lut", 2: "nohist", 3: "nohist"},
                       img={0: ("view", "RGBA16F"), 1: ("log", "RGBA16F"), 2: ("nohist", "RGBA16F")}, ssbo={0: "motion"},
                       u={**self.look, **self.colour, "uWriteLog": log, "uWriteView": view, "uTnr": 0, "uTnrOnLog": 0}, groups=[g(W), g(H)])
        for k in range(6):
            self.pass_(f"down{k}", "finishDown", tex={0: "view" if k == 0 else f"b{k-1}", 1: "view" if k == 0 else f"g{k-1}"},
                       img={0: (f"b{k}", "RGBA16F"), 1: (f"g{k}", "RGBA16F")}, u={"uLevel": k}, groups=[g(self.levels[k][0]), g(self.levels[k][1])])
        self.pass_("up", "finishUp", tex={0: "b3", 1: "b5", 2: "g1", 3: "g2", 4: "g3", 5: "g4", 6: "g5"},
                   img={0: ("coarse", "RGBA16F"), 1: ("coarseGlow", "RGBA16F")}, u={"uGlow": 1 if dials[2] < 0 else 0}, groups=[g(self.levels[1][0]), g(self.levels[1][1])])
        self.pass_("finish", "photoFinish", tex={0: "view", 1: "b0", 2: "b1", 3: "coarse", 4: "coarseGlow"}, img={0: ("fin", "RGBA16F")},
                   u={"uB0Self": 0, "uTexture": dials[0], "uClarity": dials[1], "uDehaze": dials[2]}, groups=[g(W), g(H)])
        for name, src in (("encDials", "fin"), ("encBaked", "view"), ("encLog", "log")):
            self.pass_(name, "display", tex={0: src}, target="enc", u={"uImage": 0, "uRotation": 0, "uCrop": [0, 0, 1, 1]})
        self.pass_("viewLog", "viewFromLog", tex={0: "log", 1: "lut"}, img={0: ("half", "RGBA16F")}, u={**self.look, "uCurve": curve}, groups=[g(W // 2), g(H // 2)])
        for name, src in (("screenDials", "fin"), ("screenBaked", "view"), ("screenLog", "half")):
            self.pass_(name, "display", tex={0: src}, target="screen", u={"uImage": 0, "uRotation": 0, "uCrop": [0, 0, 1, 1]})
        self.dialPasses = [f"down{k}" for k in range(6)] + ["up", "finish"]
        # The long way: as the app runs it, and up to an exact copy of what it records (its own draw blends in a
        # 1/256 of the next row), which is what the short way is held against.
        self.programs["copy"] = {"vs": "@QuadShaders.vertex", "fs": "@QuadShaders.copy"}
        for name, src in (("copyDials", "fin"), ("copyBaked", "view"), ("copyLog", "log")):
            self.pass_(name, "copy", tex={0: src}, target="enc", u={"uMap": FLIPPED})
        self.chain("long dials", ["prepFix", "developBaked"] + self.dialPasses + ["encDials", "screenDials"])
        self.chain("long baked", ["prepFix", "developBaked", "encBaked", "screenBaked"])
        self.chain("long log", ["prepFix", "developLog", "encLog", "viewLog", "screenLog"])
        self.chain("long dials exact", ["prepFix", "developBaked"] + self.dialPasses + ["copyDials"])
        self.chain("long baked exact", ["prepFix", "developBaked", "copyBaked"])
        self.chain("long log exact", ["prepFix", "developLog", "copyLog"])
        self.short_way()

    def short_way(self):
        """QuadPath's passes, named q...: prep, develop straight into the encoder's image, or with the dials between."""
        u, g, q = self.u, groups, "@QuadShaders."
        shade = array.array("f", open(f"{self.data}/shading.bin", "rb").read())
        most = [max(shade[c::4]) for c in range(4)]
        # Black by colour (R, G on red's row, G on blue's, B), where the long way takes it by 2x2 position.
        black = [u["uBlack"][((self.red[1] + (c >> 1)) & 1) * 2 + ((self.red[0] + c) & 1)] for c in range(4)]
        top = min(most[c] * u["uWb"][c] for c in range(4))
        low = max(black[c] / (u["uWhite"] - black[c]) * most[c] * u["uWb"][c] for c in range(4))
        scale = 1 / (top + low)
        t = self.tex
        self.textures["rawCamera"] = {**self.textures["raw"], "camera": True}   # not copied: RawBuffers
        t("quads", "RGBA16", W // 2, H // 2, linear=True)
        t("viewA", "RGBA32UI", W // 2, H // 2)
        t("viewB", "RGBA16F", W // 2, H // 2)
        for k in range(6): t(f"l{k}", "RGBA16F", *self.levels[k], linear=True)
        t("surround", "RGBA16F", *self.levels[1], linear=True)
        t("small", "RGB10_A2", 1600, 1200, linear=True)
        for name in ("prep", "prepPlain", "developLog", "developView", "finish", "viewfinder"):
            self.programs["q_" + name] = {"vs": q + "vertex", "fs": q + name, "red": list(self.red)}
        for name, src in (("developForDials", f"developForDials({self.curve},true)"), ("developForDialsAny", "developForDials"), ("down", "down"), ("up", "up")):
            self.programs["q_" + name] = {"cs": q + src, "red": list(self.red)}
        for name in ("prep", "prepPlain"):
            self.pass_("q" + name[0].upper() + name[1:], "q_" + name, tex={0: "rawCamera", 2: "shading"}, target="quads",
                       u={"uBlack": black, "uWhite": u["uWhite"], "uWb": u["uWb"], "uPack": [scale, low * scale]})
        m, gain = u["uCamToTarget"], u["uExposure"]     # column by column
        colour = {"uCamToTarget": [v * gain / scale for v in m], "uCamOffset": [-low * gain * (m[r] + m[r + 3] + m[r + 6]) for r in range(3)], "uCurve": self.curve}
        self.pass_("qLog", "q_developLog", tex={0: "quads"}, target="enc", u={**colour, "uMap": FLIPPED})
        self.pass_("qView", "q_developView", tex={0: "quads", 1: "lut"}, target="enc", u={**self.look, **colour, "uMap": FLIPPED})
        haze = {"uDehaze": self.dials[2]}
        for name in ("developForDials", "developForDialsAny"):
            self.pass_("q" + name[0].upper() + name[1:], "q_" + name, tex={0: "quads", 1: "lut"},
                       img={0: ("viewA", "RGBA32UI"), 1: ("viewB", "RGBA16F"), 2: ("l0", "RGBA16F")}, u={**self.look, **colour, **haze}, groups=[g(W // 2, 8), g(H // 2, 8)])
        for k in range(1, 6):
            self.pass_(f"qDown{k}", "q_down", tex={0: f"l{k-1}"}, img={0: (f"l{k}", "RGBA16F")}, groups=[g(self.levels[k][0]), g(self.levels[k][1])])
        self.pass_("qUp", "q_up", tex={k - 1: f"l{k}" for k in range(1, 6)}, img={0: ("surround", "RGBA16F")}, u=haze, groups=[g(self.levels[1][0]), g(self.levels[1][1])])
        pyramid = {5: "l0", 6: "l1", 7: "surround"}
        knobs = {"uTexture": self.dials[0], "uClarity": self.dials[1], **haze}
        self.pass_("qFinish", "q_finish", tex={0: "viewA", 4: "viewB", **pyramid}, target="enc", u={**knobs, "uMap": FLIPPED})
        for name, on in (("qViewfinder", 0), ("qViewfinderDials", 1)):
            self.pass_(name, "q_viewfinder", tex={0: "quads", 1: "lut", **(pyramid if on else {})}, target="small",
                       u={**self.look, **colour, **(knobs if on else {}), "uDials": on, "uSize": [1600, 1200]})
        self.pass_("qScreen", "display", tex={0: "small"}, target="screen", u={"uImage": 0, "uRotation": 0, "uCrop": [0, 0, 1, 1]})
        self.pyramid = [f"qDown{k}" for k in range(1, 6)] + ["qUp"]
        for exact, tail in ((" exact", False), ("", True)):
            end = ["qViewfinder", "qScreen"] if tail else []
            self.chain("short log" + exact, ["qPrep", "qLog"] + end)
            self.chain("short baked" + exact, ["qPrep", "qView"] + end)
            self.chain("short dials" + exact, ["qPrep", "qDevelopForDials"] + self.pyramid + ["qFinish"] + (["qViewfinderDials", "qScreen"] if tail else []))
        self.chain("short dials exact, any look", ["qPrep", "qDevelopForDialsAny"] + self.pyramid + ["qFinish"])
        self.unpack = [1 / scale, -low]
        self.quad_colour = colour

    def superpixel_ways(self):
        """2K clips without colour NR: "long 2K log", "short 2K log" (and " exact"), and so for "baked" and "dials", each up to the
        encoder's image and the screen's; "quads 2K ...", the way they go with colour NR (the short way's first pass, then the long way's)."""
        u, g, t = self.u, groups, self.tex
        w, h = W // 2, H // 2
        for name in ("spView", "spLog", "spFin"): t(name, "RGBA16F", w, h, linear=True)
        for name in ("enc2", "whole"): t(name, "RGB10_A2", w, h, linear=True)
        sizes = self.levels[1:] + [tuple((s + 1) // 2 for s in self.levels[5])]
        for k in range(6):
            for x in "bg": t(f"sp_{x}{k}", "RGBA16F", *sizes[k], linear=True)
        for name in ("spCoarse", "spCoarseGlow"): t(name, "RGBA16F", *sizes[0], linear=True)
        off, half = {"uTnr": 0, "uTnrOnLog": 0}, [g(w), g(h)]
        self.programs.update({"superpixel": {"cs": "@developSuperpixel"}, "superpixelQuads": {"cs": "@developQuads(true)"}})
        for name, log in (("Baked", 0), ("Log", 1)):
            for prog, src, more in (("superpixel", "linear", {}), ("superpixelQuads", "quads", {"uUnpack": self.unpack})):
                self.pass_(prog + name, prog, tex={0: src, 1: "lut", 2: "nohist", 3: "nohist"}, img={0: ("spView", "RGBA16F"), 1: ("spLog", "RGBA16F"), 2: ("nohist", "RGBA16F")},
                           ssbo={0: "motion"}, u={**self.look, **self.colour, "uWriteLog": log, "uWriteView": 1, **off, **more}, groups=half)
        for k in range(6):
            self.pass_(f"spDown{k}", "finishDown", tex={0: "spView" if k == 0 else f"sp_b{k-1}", 1: "spView" if k == 0 else f"sp_g{k-1}"},
                       img={0: (f"sp_b{k}", "RGBA16F"), 1: (f"sp_g{k}", "RGBA16F")}, u={"uLevel": k}, groups=[g(sizes[k][0]), g(sizes[k][1])])
        # The levels as blurred as the full size's 1, 3 and 5: one lower here (Renderer's finishLevel).
        self.pass_("spUp", "finishUp", tex={0: "sp_b2", 1: "sp_b4", 2: "sp_g0", 3: "sp_g1", 4: "sp_g2", 5: "sp_g3", 6: "sp_g4"},
                   img={0: ("spCoarse", "RGBA16F"), 1: ("spCoarseGlow", "RGBA16F")}, u={"uGlow": 1 if self.dials[2] < 0 else 0}, groups=[g(sizes[0][0]), g(sizes[0][1])])
        knobs = {"uTexture": self.dials[0], "uClarity": self.dials[1], "uDehaze": self.dials[2]}
        self.pass_("spFinish", "photoFinish", tex={0: "spView", 1: "sp_b0", 2: "sp_b0", 3: "spCoarse", 4: "spCoarseGlow"}, img={0: ("spFin", "RGBA16F")}, u={"uB0Self": 1, **knobs}, groups=half)
        dials = [f"spDown{k}" for k in range(6)] + ["spUp", "spFinish"]
        whole, flipped = {"uImage": 0, "uRotation": 0, "uCrop": [0, 0, 1, 1]}, [0, h - 1, 1, -1]
        for name, src, shown in (("Dials", "spFin", "spFin"), ("Baked", "spView", "spView"), ("Log", "spLog", "spView"), ("Whole", "whole", "whole")):
            self.pass_("spEnc" + name, "display", tex={0: src}, target="enc2", u=whole)
            self.pass_("spScreen" + name, "display", tex={0: shown}, target="screen", u=whole)
            self.pass_("spCopy" + name, "copy", tex={0: src}, target="enc2", u={"uMap": flipped})
        for way, prep, dev in (("long", "prepFix", "superpixel"), ("quads", "qPrep", "superpixelQuads")):
            for name, passes in (("Log", []), ("Baked", []), ("Dials", dials)):
                first = [prep, dev + ("Log" if name == "Log" else "Baked")] + passes
                self.chain(f"{way} 2K {name.lower()}", first + ["spEnc" + name, "spScreen" + name])
                self.chain(f"{way} 2K {name.lower()} exact", first + ["spCopy" + name])
        # ---- QuadPath.superpixel and superpixelDials ----
        q = "@QuadShaders."
        for name in ("superpixelLog", "superpixelView", "superpixelFinish", "superpixelLook"):
            self.programs["q_" + name] = {"vs": q + "vertex", "fs": q + name, "red": list(self.red)}
        self.programs["q_superpixelLevel"] = {"cs": q + "superpixelLevel"}
        raw = {k: v for k, v in self.passes["qPrep"]["u"].items() if k != "uPack"}
        colour = {"uCamToTarget": [v * u["uExposure"] for v in u["uCamToTarget"]], "uCamOffset": [0, 0, 0], "uCurve": self.curve}
        self.pass_("qSpLog", "q_superpixelLog", tex={0: "rawCamera", 2: "shading"}, target="whole", u={**raw, **colour})
        for name, target in (("qSpView", "whole"), ("qSpHalf", "spView")):
            self.pass_(name, "q_superpixelView", tex={0: "rawCamera", 1: "lut", 2: "shading"}, target=target, u={**raw, **colour, **self.look})
        self.pass_("qSpLevel", "q_superpixelLevel", tex={0: "spView"}, img={0: ("l1", "RGBA16F")}, u={"uDehaze": self.dials[2]}, groups=[g(sizes[0][0]), g(sizes[0][1])])
        self.pass_("qSpFinish", "q_superpixelFinish", tex={0: "spView", 6: "l1", 7: "surround"}, target="whole", u={**knobs, "uMap": [0, 0, 1, 1]})
        self.pass_("qSpLook", "q_superpixelLook", tex={0: "whole", 1: "lut"}, target="small", u={**self.look, "uCurve": self.curve, "uSize": [1600, 1200]})
        for name, passes, screen in (("log", ["qSpLog"], ["qSpLook", "qScreen"]), ("baked", ["qSpView"], ["spScreenWhole"]),
                                     ("dials", ["qSpHalf", "qSpLevel"] + self.pyramid[1:] + ["qSpFinish"], ["spScreenWhole"])):
            self.chain(f"short 2K {name}", passes + ["spCopyWhole"] + screen)
            self.chain(f"short 2K {name} exact", passes + ["spCopyWhole"])

    def nr_ways(self, fast=False, frames=("raw", "raw2", "raw"), noise=(1.3e-3, 4.8e-6)):
        """Colour NR both ways, as Renderer runs it: the chains "long nr log exact", "short nr log exact", and so for
        "baked" and "dials": [frames] one after the other from fresh histories, and the last one's picture. The input
        needs raw2.bin (input.py's second_frame). [noise]: the sensor's, about ISO 2000."""
        u, g, q, t = self.u, groups, "@QuadShaders.", self.tex
        t("raw2", "R16UI", W, H, data="raw2.bin")
        t("blocks", "RGBA16F", W // 4, H // 4)
        t("keep", "RGBA16F", W // 4, H // 4, linear=True)
        for k in range(2):
            t(f"m8{k}", "RGBA16F", W // 4, H // 4)
            t(f"m16{k}", "RGBA16F", W // 4, H // 4)
            t(f"h{k}", "RGBA16F", W if fast else W // 2, H if fast else H // 2, linear=True)
        self.programs.update({
            "zero": {"cs": f"{HERE}/zero.comp"}, "coarse": {"cs": "@coarseColour"}, "change": {"cs": "@colourChange"},
            "developNr": {"cs": "@developFast" if fast else "@develop"}, "q_blocks": {"cs": q + "blocks", "red": list(self.red)},
            "q_unpacked": {"vs": q + "vertex", "fs": q + "unpacked", "red": list(self.red)},
        })
        yes = {True: "true", False: "false"}
        for name, on_log, dials in (("log", True, False), ("baked", False, False), ("dials", False, True)):
            self.programs["q_nr_" + name] = {"cs": f"{q}developNr({self.curve},true,{yes[fast]},{yes[on_log]},{yes[dials]})", "red": list(self.red)}
        self.pass_("coarse", "coarse", tex={0: "linear"}, img={0: ("blocks", "RGBA16F")}, u={"uRedOffset": list(self.red)}, groups=[g(W // 4), g(H // 4)])
        self.pass_("qBlocks", "q_blocks", tex={0: "quads"}, img={0: ("blocks", "RGBA16F")}, u={"uUnpack": self.unpack}, groups=[g(W // 4), g(H // 4)])
        self.pass_("qUnpacked", "q_unpacked", tex={0: "viewA", 4: "viewB"}, target="enc", u={"uMap": FLIPPED})
        gain = 1.8      # Renderer's NR_GAIN
        ways = {}
        for f, raw in enumerate(frames):
            slot, hr, hw = f & 1, f"h{1 - (f & 1)}", f"h{f & 1}"
            nr = {"uTnr": 1 if f else 2, "uTnrAlpha": NR_ALPHA, "uNoise": [noise[0] * gain, noise[1] * gain * gain], "uSlot": slot, "uWindows": float(W // 4 * (H // 4))}
            self.pass_(f"zero{f}", "zero", ssbo={0: "motion"}, u={"uSlot": slot}, groups=[1, 1])
            self.pass_(f"change{f}", "change", tex={0: "blocks", 1: "shading", 2: f"m8{1 - slot}", 3: f"m16{1 - slot}"},
                       img={0: (f"m8{slot}", "RGBA16F"), 1: (f"m16{slot}", "RGBA16F"), 2: ("keep", "RGBA16F")}, ssbo={0: "motion"},
                       u={"uWb": u["uWb"], "uNoiseRaw": list(noise), "uFresh": 0 if f else 1, "uSlot": slot, "uRawSize": [W, H]}, groups=[g(W // 4), g(H // 4)])
            pre = {**{k: u[k] for k in ("uBlack", "uWhite", "uWb")}, "uRedOffset": list(self.red)}
            self.pass_(f"prepFix{f}", "prepFix", tex={0: raw, 1: "shading"}, img={0: ("linear", "R32F")}, u=pre, groups=[g(W // 2), g(H // 2)])
            self.passes[f"qPrep{f}"] = {**self.passes["qPrep"], "tex": {"0": raw, "2": "shading"}}
            for name, on_log, dials in (("log", 1, False), ("baked", 0, False), ("dials", 0, True)):
                self.pass_(f"nr {name}{f}", "developNr", tex={0: "linear", 1: "lut", 2: hr, 3: "keep"},
                           img={0: ("view", "RGBA16F"), 1: ("log", "RGBA16F"), 2: (hw, "RGBA16F")}, ssbo={0: "motion"},
                           u={**self.look, **self.colour, **nr, "uStill": 0, "uTnrOnLog": on_log, "uWriteLog": on_log, "uWriteView": 1 - on_log}, groups=[g(W), g(H)])
                img = {0: ("viewA", "RGBA32UI"), 1: ("viewB", "RGBA16F"), 2: (hw, "RGBA16F"), **({3: ("l0", "RGBA16F")} if dials else {})}
                self.pass_(f"qNr {name}{f}", "q_nr_" + name, tex={0: "quads", 1: "lut", 2: hr, 3: "keep"}, img=img, ssbo={0: "motion"},
                           u={**self.look, **self.quad_colour, **nr, "uUnpack": self.unpack, "uDehaze": self.dials[2]}, groups=[g(W // 2, 8), g(H // 2, 8)])
                ways.setdefault("long nr " + name, []).extend([f"zero{f}", f"prepFix{f}", "coarse", f"change{f}", f"nr {name}{f}"])
                ways.setdefault("short nr " + name, []).extend([f"zero{f}", f"qPrep{f}", "qBlocks", f"change{f}", f"qNr {name}{f}"])
        ends = {"long nr log": ["copyLog"], "long nr baked": ["copyBaked"], "long nr dials": self.dialPasses + ["copyDials"],
                "short nr log": ["qUnpacked"], "short nr baked": ["qUnpacked"], "short nr dials": self.pyramid + ["qFinish"]}
        for name, passes in ways.items(): self.chain(name + " exact", passes + ends[name])

    def tex(self, name, fmt, w, h, **k):
        k.pop("upload", None)
        self.textures[name] = {"fmt": fmt, "w": w, "h": h, **k}

    def pass_(self, name, prog, tex=None, img=None, ssbo=None, u=None, groups=None, target=None, **k):
        p = {"prog": prog, "tex": {str(a): b for a, b in (tex or {}).items()}, "u": u or {}, **k}
        if img: p["img"] = {str(a): list(b) for a, b in img.items()}
        if ssbo: p["ssbo"] = {str(a): b for a, b in ssbo.items()}
        if groups: p["groups"] = groups
        if target: p["target"] = target
        self.passes[name] = p

    def chain(self, name, passes): self.chains[name] = passes
    def time(self, chains, fps=0, frames=60, rounds=3, **k): self.run_list.append({"do": "time", "chains": chains, "fps": fps, "frames": frames, "rounds": rounds, **k})
    def duel(self, chains, turns=40, batch=4): self.run_list.append({"do": "duel", "chains": chains, "turns": turns, "batch": batch})
    def cmp(self, a, b, tex="enc", tex_b=None, **k): self.run_list.append({"do": "cmp", "a": a, "b": b, "tex": tex, "tex_b": tex_b or tex, **k})
    def dump(self, chain, tex, file): self.run_list.append({"do": "dump", "chain": chain, "tex": tex, "file": file})
    def info(self): self.run_list.append({"do": "info"})

    def json(self):
        """Only what the run list's chains use, so an unused variant can't fail or cost memory."""
        used = [c for r in self.run_list for c in (r.get("chains") or [r[k] for k in ("a", "b", "chain") if k in r])]
        chains = {c: self.chains[c] for c in dict.fromkeys(used)}
        passes = {p: self.passes[p] for c in chains.values() for p in c}
        programs = {p["prog"]: self.programs[p["prog"]] for p in passes.values()}
        names = set()
        for p in passes.values():
            names |= set(p["tex"].values()) | {i[0] for i in p.get("img", {}).values()}
            t = p.get("target")
            names |= set(t if isinstance(t, list) else [t] if t else [])
        for r in self.run_list: names |= {r[k] for k in ("tex", "tex_b") if k in r}
        return {"textures": {n: self.textures[n] for n in names}, "buffers": self.buffers, "programs": programs, "passes": passes, "chains": chains, "run": self.run_list}

def temperature():
    for line in adb("shell", "dumpsys", "battery").splitlines():
        if "temperature" in line: return int(line.split(":")[1]) / 10

def shader(path):
    """[path] with its #include "file" lines filled in (beside it)."""
    out = []
    for line in open(path):
        out.append(shader(os.path.join(os.path.dirname(path), line.split('"')[1])) if line.startswith("#include") else line)
    return "".join(out)

_pushed = {}
def push(path, name):
    key = (os.path.getmtime(path), os.path.getsize(path))
    if _pushed.get(name) == key: return
    subprocess.run(ADB + ["push", path, f"{REMOTE}/{name}"], capture_output=True, check=True)
    _pushed[name] = key

def run(job, name, out, timeout=600, quiet=False):
    """Pushes [job] with its files, runs it, returns its lines; gpubusy sampled beside it (busy % per timed stretch)."""
    os.makedirs(out, exist_ok=True)
    j = job.json()
    for t in j["textures"].values():
        if "data" in t:
            with open(f"{job.data}/{t['data']}", "rb") as f: want = hashlib.sha1(f.read()).hexdigest()
            if want not in adb("shell", f"sha1sum {REMOTE}/{t['data']} 2>/dev/null"): push(f"{job.data}/{t['data']}", t["data"])
    for p in j["programs"].values():
        for k in ("cs", "vs", "fs"):
            if k in p and not p[k].startswith("@"):     # a shader file of your own
                text, p[k] = shader(p[k]), os.path.basename(p[k])
                open(f"{out}/{p[k]}", "w").write(text)
                push(f"{out}/{p[k]}", p[k])
    local = f"{out}/{name}.json"
    json.dump(j, open(local, "w"), indent=1)
    push(local, f"{name}.json")
    adb("shell", f"rm -f {REMOTE}/{name}.out.txt")
    busy, work = [], []
    stop = threading.Event()
    sampler = subprocess.Popen(ADB + ["shell", "u=$(dumpsys package com.authrec | grep -m1 -oE 'appId=[0-9]+' | cut -d= -f2); while true; do echo \"$(cut -d' ' -f1 /proc/uptime) $(cat /sys/class/kgsl/kgsl-3d0/gpubusy)\"; echo \"W $(cut -d' ' -f1 /proc/uptime) $(dumpsys gpu --gpuwork | grep \" $u \" | sed 's/.*] *//' | cut -d' ' -f3)\"; sleep 0.2; done"], stdout=subprocess.PIPE, text=True)
    def read():
        for line in sampler.stdout:
            f = line.split()
            if len(f) == 3 and f[0] == "W": work.append((float(f[1]), int(f[2])))
            elif len(f) == 3: busy.append((float(f[0]), int(f[1]), int(f[2])))
            if stop.is_set(): break
    threading.Thread(target=read, daemon=True).start()
    t0 = temperature()
    adb("shell", "am", "start", "-n", "com.authrec/.bench.GlBenchActivity", "--es", "job", f"{name}.json", "--el", "t", str(time.time_ns()))
    text, end = "", time.time() + timeout
    while time.time() < end:
        time.sleep(1.0)
        text = adb("shell", f"cat {REMOTE}/{name}.out.txt 2>/dev/null")
        if "\nDONE" in text or text.startswith("DONE"): break
    else: text += "\nTIMED OUT\n"
    stop.set(); sampler.terminate()
    t1 = temperature()
    open(f"{out}/{name}.txt", "w").write(text + f"\ntemperature {t0} -> {t1}\n")
    with open(f"{out}/{name}.busy.txt", "w") as f: f.writelines("%.2f %d %d\n" % b for b in busy)
    lines = text.splitlines()
    # Busy % of each stretch: samples between its start and stop (the first second left out).
    spans, open_ = {}, {}
    for l in lines:
        w = l.split()
        if l.startswith("start "): open_[(w[1], w[3])] = float(w[5])
        if l.startswith("stop "): spans.setdefault(w[1], []).append((open_[(w[1], w[3])], float(w[5])))
    shown = [l for l in lines if not l.startswith(("start ", "stop "))]
    for c, s in spans.items():
        v = [100 * b / t for (u, b, t) in busy if t and any(a + 1.0 <= u <= z for a, z in s)]
        # Our own GPU time per second: between the first and last reading inside each stretch.
        w = [[x for x in work if a + 0.3 <= x[0] <= z] for a, z in s]
        g = sum(x[-1][1] - x[0][1] for x in w if len(x) > 1) / 1e9
        d = sum(x[-1][0] - x[0][0] for x in w if len(x) > 1)
        if v or d: shown.append("BUSY %-24s %5.1f %% (%d samples), ours %5.1f %% of %.1f s" % (c, sum(v) / max(len(v), 1), len(v), 100 * g / max(d, 1e-9), d))
    shown.append(f"temperature {t0} -> {t1}")
    if not quiet: print("\n".join(shown))
    return shown
