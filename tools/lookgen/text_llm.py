"""
Text → look with a small LLM under a JSON schema (grammar-constrained decoding), through LM
Studio's local OpenAI-compatible server (llama.cpp or MLX underneath). On the phone the same
GGUF and the same schema would run in llama.cpp (GBNF from the schema).

  lms server start && lms load qwen/qwen3.5-2b
  text_llm.py "grungy, grainy, black and white that is dreamy"
"""
import json
import sys
import time
import urllib.request

import look

URL = "http://localhost:1234/v1/chat/completions"
BANDS = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]


def num(lo, hi):
    return {"type": "number", "minimum": lo, "maximum": hi}


# Fixed key order; mixer as at most 3 sparse entries (24 numbers would cost decode time and
# small models fill them with noise). `grain` is not in the app yet: a proposal.
# `haze` is the app's Dehaze with the sign turned (to_look, Llm.parse): asked for "dehaze" with
# "- adds haze and glow", the model wrote + for bloom and mist in nearly every answer.
SCHEMA = {
    "type": "object",
    "properties": {
        "mono": {"type": "boolean"},
        "exposure": num(-1, 1), "contrast": num(-1, 1), "highlights": num(-1, 1), "shadows": num(-1, 1),
        "fade": num(0, 1), "temperature": num(-1, 1), "tint": num(-1, 1), "saturation": num(0, 2),
        "vibrance": num(-1, 1),
        "shadowHue": num(0, 360), "shadowTint": num(0, 1), "highlightHue": num(0, 360), "highlightTint": num(0, 1),
        "mixer": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"band": {"enum": BANDS}, "hue": num(-30, 30), "sat": num(-1, 1), "lum": num(-1, 1)},
            "required": ["band", "hue", "sat", "lum"], "additionalProperties": False}},
        "texture": {"type": "integer", "minimum": -100, "maximum": 100},
        "clarity": {"type": "integer", "minimum": -100, "maximum": 100},
        "haze": {"type": "integer", "minimum": -100, "maximum": 100},
        "grain": {"type": "integer", "minimum": 0, "maximum": 100},
    },
    "required": ["mono", "exposure", "contrast", "highlights", "shadows", "fade", "temperature", "tint", "saturation",
                 "vibrance", "shadowHue", "shadowTint", "highlightHue", "highlightTint", "mixer", "texture", "clarity",
                 "haze", "grain"],
    "additionalProperties": False,
}

SYSTEM = """You set the colour grade of a camera app from a short description. Answer with JSON only.

Parameters (0 = unchanged unless said otherwise; most looks move 4-8 of them; keep values moderate, typical magnitudes are 0.1-0.5):
- mono: true for black and white / monochrome / sepia (sepia = mono plus warm split toning).
- exposure (-1..1 stops): overall brightness. Small: 0.1-0.3 for "bright/airy", -0.1..-0.4 for "dark/moody".
- contrast (-1..1): + punchy/hard/gritty, - soft/flat/dreamy/hazy.
- highlights (-1..1): - rolls highlights off softly (soft, filmic, dreamy), + brighter whites.
- shadows (-1..1): + opens shadows up (airy, soft), - deepens them (crushed, moody, deep blacks).
- fade (0..1): lifts the blacks and dulls the whites like a faded print/matte/vintage (0.15-0.45). 0 for deep blacks.
- temperature (-1..1): + warm/golden/orange, - cool/blue/cold. 0.2-0.35 when warm, golden, summer, sunset or cold is asked for.
- tint (-1..1): + magenta, - green.
- saturation (0..2, 1 = unchanged): 0.3-0.7 muted/desaturated/bleached, 1.15-1.4 vivid/rich.
- vibrance (-1..1): like saturation but mostly for muted colours.
- shadowHue/shadowTint, highlightHue/highlightTint: split toning, hue in degrees (0 red, 30 orange, 45 amber, 60 yellow, 120 green, 180 cyan, 200 teal, 220 blue, 270 purple, 300 magenta) and amount 0..1 (0.15-0.5). Teal/orange = shadows ~190 with highlights ~35. Sepia = shadows ~30 and highlights ~45.
- mixer: up to 3 colour bands to change: hue shift in degrees (-30..30; + turns red towards yellow, yellow towards green, green towards aqua...), sat (-1..1), lum (-1..1). Empty if not needed.
- texture, clarity (-100..100): fine detail and local contrast. + gritty/crisp/grungy/sharp, - soft/smooth/dreamy.
- haze (-100..100): + adds haze, mist and a bloom/glow around the lights (dreamy, bloomy, glowing, halation, foggy: 25 to 60); - takes haze away (crisp, clear air, deep, punchy: -15 to -40). Words like dreamy, glow or bloom always mean 30 or more, also beside gritty or black and white. 0 when the words say nothing about it.
- grain (0..100): film grain. 20-40 subtle, 50-80 strong (grainy, gritty, grungy, analogue).

Film formats and stocks, only when named (the other words still count):
- 8mm / super 8: grain 60, fade 0.35, texture -20. 16mm: grain 45. 35mm: grain 25. A format alone has haze 0.
- Kodachrome: rich warm reds, contrast 0.25, saturation 1.15. Velvia: very vivid, saturation 1.4, contrast 0.3. Ektachrome: clean, slightly cool, temperature -0.1, saturation 1.1.
- Portra: soft, natural, slightly warm, contrast -0.1, saturation 0.9. CineStill 800T: cool, temperature -0.3, red glow around lights: haze 35, highlightHue 10, highlightTint 0.2. Tri-X / HP5: mono, contrast 0.3, grain 50."""

EXAMPLES = [
    ("classic black and white film, punchy",
     dict(mono=True, exposure=0, contrast=0.35, highlights=0, shadows=-0.1, fade=0.05, temperature=0, tint=0, saturation=1,
          vibrance=0, shadowHue=210, shadowTint=0, highlightHue=40, highlightTint=0, mixer=[], texture=20, clarity=15,
          haze=0, grain=30)),
    ("soft faded matte print with a gentle cool shadow",
     dict(mono=False, exposure=0, contrast=-0.25, highlights=0, shadows=0, fade=0.45, temperature=0, tint=0,
          saturation=0.85, vibrance=0, shadowHue=210, shadowTint=0.1, highlightHue=45, highlightTint=0.15, mixer=[],
          texture=0, clarity=-10, haze=0, grain=0)),
    ("pushed slide film from a spacecraft cabin: hard contrast, greenish-cyan blacks, muted colour, rough",
     dict(mono=False, exposure=-0.1, contrast=0.45, highlights=0.05, shadows=-0.1, fade=0.2, temperature=-0.1, tint=-0.12,
          saturation=0.82, vibrance=-0.1, shadowHue=185, shadowTint=0.4, highlightHue=50, highlightTint=0.12,
          mixer=[dict(band="green", hue=0, sat=-0.3, lum=0), dict(band="blue", hue=-8, sat=-0.2, lum=0)],
          texture=45, clarity=25, haze=0, grain=35)),
    ("tungsten-balanced night film: cool balance, teal shadows, stronger reds, a soft glow",
     dict(mono=False, exposure=0, contrast=0.25, highlights=0.15, shadows=0, fade=0, temperature=-0.3, tint=0,
          saturation=1.05, vibrance=0.15, shadowHue=190, shadowTint=0.3, highlightHue=20, highlightTint=0.1,
          mixer=[dict(band="red", hue=0, sat=0.15, lum=0), dict(band="green", hue=8, sat=-0.15, lum=0)],
          texture=30, clarity=10, haze=40, grain=20)),
]


# v2 (after v1's eval, so its score is a little optimistic): generic rules for the 2B's misses
# (black and white for warm prompts, plain grey for sepia, no haze for "dreamy"), and the
# black-and-white example last instead of first.
RULES_V2 = """

Rules:
- mono is ONLY for black and white / monochrome / greyscale / sepia. Warm, golden, orange, desert, sunset and similar are colour looks (mono false, temperature > 0).
- sepia = mono true AND shadowHue 30, shadowTint 0.35 AND highlightHue 45, highlightTint 0.35 (mono alone is plain grey).
- dreamy / hazy / glowing / soft = haze 20..60 and clarity negative. Never a negative haze for those.
- cool / cold / blue = temperature < 0; warm = temperature > 0. Teal shadows = shadowHue 180-200; warm highlights = highlightHue 30-50."""


def messages(prompt, version=1):
    m = [{"role": "system", "content": SYSTEM + (RULES_V2 if version >= 2 else "")}]
    examples = EXAMPLES if version < 2 else EXAMPLES[1:] + EXAMPLES[:1]
    for q, a in examples:
        m += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a)}]
    return m + [{"role": "user", "content": prompt}]


def ask(prompt, model, temperature=0.2, seed=None, version=1):
    # No thinking: the 4B otherwise spends 600 tokens reasoning first (too slow for a phone anyway).
    body = {"model": model, "messages": messages(prompt, version), "temperature": temperature, "max_tokens": 600,
            "reasoning_effort": "none",
            "response_format": {"type": "json_schema", "json_schema": {"name": "look", "strict": True, "schema": SCHEMA}}}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=600))
    out = json.loads(r["choices"][0]["message"]["content"])
    out["_seconds"] = time.time() - t
    out["_tokens"] = r.get("usage", {})
    return out


def to_look(o):
    """LLM output → (look params, dials dict)."""
    p = {k: o[k] for k in look.SCALARS if k in o}
    p["mono"] = o.get("mono", False)
    for k in ("mixHue", "mixSat", "mixLum"):
        p[k] = [0.0] * 8
    for e in o.get("mixer", []):
        i = BANDS.index(e["band"])
        p["mixHue"][i], p["mixSat"][i], p["mixLum"][i] = e["hue"], e["sat"], e["lum"]
    dials = {k: o.get(k, 0) for k in ("texture", "clarity", "dehaze", "grain")}
    if "haze" in o:  # the model's word (+ = haze and glow); the app's dial is Dehaze
        dials["dehaze"] = -o["haze"]
    return look.clamp_params(p), dials


if __name__ == "__main__":
    model = sys.argv[2] if len(sys.argv) > 2 else "qwen/qwen3.5-2b"
    o = ask(sys.argv[1], model, version=2)
    print(json.dumps(o, indent=1))
