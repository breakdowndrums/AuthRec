"""Writes what the phone prototype needs into app/src/main/assets/lookgen/:

- prompt.json: Gemma 4's chat prompt for text → look, rendered here with the model's own Jinja
  template (llama.cpp's built-in chat formats don't know Gemma 4). `prefix` is everything up to
  the user's words (system prompt + examples, the same as the desk eval's `messages()`), computed
  once when the model loads; `suffix` wraps the words. Also the GBNF grammar (the desk eval's JSON
  schema, written out in the exact layout of the examples), its keys in order (for the optional
  forced-key fast path) and the model file to download.
- ref_model.bin: the reference-picture MLP (learn_ref.Head), float32 little-endian:
  mu[272] sd[272] W1[512×272] b1[512] W2[512×512] b2[512] W3[38×512] b3[38] (row-major, [out][in]).
- ref_check.json: features and outputs for a few pictures, for the Kotlin parity check.

    export_android.py [--template chat_template.jinja] [--prompt-only]

--prompt-only: only prompt.json's prompt, grammar and keys (the model file and the MLP as they are).
"""
import argparse
import json
import os
import struct
import urllib.request

import jinja2
import numpy as np
import torch

import learn_ref
import text_llm

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "..", "app", "src", "main", "assets", "lookgen")
TEMPLATE_URL = "https://huggingface.co/google/gemma-4-E2B-it/resolve/main/chat_template.jinja"
MODEL_REPO = "ggml-org/gemma-4-E2B-it-GGUF"
MODEL_FILE = "gemma-4-E2B-it-Q4_0.gguf"

NUM = '"-"? [0-9]{1,3} ("." [0-9]{1,3})?'


def grammar():
    """The schema as GBNF, in json.dumps layout (", " and ": "), as the examples show it."""
    s = text_llm.SCHEMA["properties"]
    parts = []
    for i, k in enumerate(text_llm.SCHEMA["required"]):
        t = s[k]
        rule = ("bool" if t.get("type") == "boolean" else "mixer" if k == "mixer"
                else "int" if t.get("type") == "integer" else "num")
        parts.append(f'"{", " if i else ""}\\"{k}\\": " {rule}')
    bands = " | ".join(f'"\\"{b}\\""' for b in text_llm.BANDS)
    return "\n".join([
        'root ::= "{" ' + " ".join(parts) + ' "}"',
        'mixer ::= "[]" | "[" entry (", " entry){0,2} "]"',
        'entry ::= "{\\"band\\": " band ", \\"hue\\": " num ", \\"sat\\": " num ", \\"lum\\": " num "}"',
        f"band ::= {bands}",
        f"num ::= {NUM}",
        'int ::= "-"? [0-9]{1,3}',
        'bool ::= "true" | "false"',
    ]) + "\n"


def prompt_parts(template):
    env = jinja2.Environment()
    env.filters["tojson"] = lambda x, **k: json.dumps(x)
    tm = env.from_string(template)
    render = lambda p: tm.render(messages=text_llm.messages(p), add_generation_prompt=True, bos_token="<bos>",
                                 enable_thinking=False)
    a, b = render("\x01"), render("\x02")
    i = a.index("\x01")
    assert a[:i] == b[:i] and a[i + 1:] == b[i + 1:]
    return a[:i], "{prompt}" + a[i + 1:]


def model_info():
    tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL_REPO}/tree/main"))
    f = next(f for f in tree if f["path"] == MODEL_FILE)
    return dict(name="Gemma 4 E2B (instruction-tuned), Q4_0 GGUF", licence="Apache-2.0", repo=MODEL_REPO,
                url=f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}", file=MODEL_FILE,
                size=f["size"], sha256=f["lfs"]["oid"])


def export_mlp(path):
    m = learn_ref.load_model()
    lin = [m.net[0], m.net[2], m.net[4]]
    assert [l.weight.shape for l in lin] == [(512, 272), (512, 512), (learn_ref.OUT, 512)]
    arrays = [m.mu, m.sd] + [t for l in lin for t in (l.weight, l.bias)]
    with open(path, "wb") as f:
        for a in arrays:
            f.write(a.detach().float().contiguous().numpy().astype("<f4").tobytes())
    return m


def check_cases(m, n=6):
    """Random 64×64 sRGB pictures from the training cache → features and raw outputs."""
    photos = learn_ref.load_photos()
    rng = np.random.default_rng(7)
    out = []
    for i in rng.choice(len(photos), n, replace=False):
        x = torch.from_numpy(photos[i][None]).float()
        f = learn_ref.features(x)
        with torch.no_grad():
            z = m.net((f - m.mu) / m.sd)
            params = learn_ref.to_params(m(f))
        out.append(dict(srgb=x[0].reshape(-1).tolist(), features=f[0].tolist(), z=z[0].tolist(), params=params))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="")
    ap.add_argument("--prompt-only", action="store_true")
    a = ap.parse_args()
    template = open(a.template).read() if a.template else urllib.request.urlopen(TEMPLATE_URL).read().decode()
    os.makedirs(ASSETS, exist_ok=True)
    prefix, suffix = prompt_parts(template)
    path = os.path.join(ASSETS, "prompt.json")
    model = json.load(open(path))["model"] if a.prompt_only else model_info()
    json.dump(dict(model=model, prefix=prefix, suffix=suffix, grammar=grammar(), bands=text_llm.BANDS,
                   keys=text_llm.SCHEMA["required"], entryKeys=["band", "hue", "sat", "lum"]),
              open(path, "w"), indent=1)
    if a.prompt_only:
        print("prefix", len(prefix), "chars")
        return
    m = export_mlp(os.path.join(ASSETS, "ref_model.bin"))
    json.dump(check_cases(m), open(os.path.join(HERE, "results", "ref_check.json"), "w"))
    print("prefix", len(prefix), "chars; grammar:\n" + grammar())
    print("ref_model.bin", os.path.getsize(os.path.join(ASSETS, "ref_model.bin")), "bytes")


if __name__ == "__main__":
    main()
