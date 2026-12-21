# lookgen: text or a reference picture → an AuthRec look (desk prototype)

Research prototype for "describe a look, or show one, and the app makes it" (feedback item 110).
The output is always the app's own look parameters (`LookParams`, a `*.look.json`), plus the
photo dials and a proposed grain amount, so the result is editable in the look editor and
sharable as a preset. Design, comparison and results: **DESIGN.md**.

| File | What |
|---|---|
| `look.py` | `Looks.render` in torch (differentiable). `check_kotlin.py` + `RenderCheck.java` compare it with the compiled Kotlin: identical (max 0.00002 of 255) |
| `frames.py` | test frames as scene-linear Rec.709 (display images with the plain look undone) + the look preview's colour chart |
| `colour.py` | Lab, CIEDE2000 |
| `dials.py` | rough stand-ins for Texture / Clarity / Dehaze and a *proposed* grain, for judging text results |
| `fit.py` | reference → look by optimisation: `fit_paired` (same frame graded elsewhere), `fit_style` (any picture: colour statistics) |
| `learn_ref.py` | reference → look with a small learned model (MLP over colour statistics), trained on photos × random looks |
| `text_llm.py` | text → look with a small LLM under a JSON schema (LM Studio's local server) |
| `clip_guide.py` | text → look by CLIP guidance (directional loss), optionally from the LLM's answer |
| `eval_image.py`, `eval_text.py` | the evaluations; results in `results/` |
| `sheet.py` | contact sheets |
| `export_android.py` | writes the phone prototype's assets: Gemma 4 prompt + grammar (`prompt.json`) and the picture model's weights (`ref_model.bin`) |
| `check_ref.py` + `RefCheck.java` | compare the app's `RefModel.kt` with torch (looks agree to 0.0003) |
| `score_cli.py` | scores `cpp/lookgen/lookgen_cli` (the phone's text → look code, built for the Mac or run over adb) with the desk checks |
| `eval_words.py` | the same code on 56 prompts over several seeds, with the haze direction, film formats and stocks (DESIGN section 6) |

## Setup (outside the repo: `~/Desktop/Android-Projects/AuthRec-ml/`)

```bash
cd ~/Desktop/Android-Projects/AuthRec-ml
python3 -m venv venv && ./venv/bin/pip install numpy pillow torch torchvision open_clip_torch scipy transformers sentencepiece pyarrow
# test pictures: Kodak suite (kodim04/05/13/15/18/21/23) into kodak/, from r0k.us/graphics/kodak
# training photos: Unsplash Lite (HF 1aurent/unsplash-lite, metadata shard 0), first 4000 at 320 px into data/unsplash/
# LLMs (LM Studio): lms get qwen/qwen3.5-2b --gguf -y; lms get qwen/qwen3.5-4b --gguf -y; lms get google/gemma-4-e2b --gguf -y
# CLIP weights land in AuthRec-ml/hf on first use (HF_HOME)
```

What is where and how big (2026-12-19): venv 1.2 GB; `hf/` 2.0 GB (OpenCLIP ViT-B-32
laion2b_s34b_b79k, MIT; ViT-B-16-SigLIP2-256 webli, Apache-2.0); LM Studio's
`~/.lmstudio/models/lmstudio-community/` Qwen3.5-2B Q4_K_M 1.94 GB, Qwen3.5-4B 3.38 GB, Qwen3.5-9B
6.55 GB and Gemma 4 E2B 4.41 GB (each with its vision projector; the text weights alone are 1.27 /
2.71 / 5.63 / 3.43 GB; Apache-2.0); `data/` 476 MB (Unsplash Lite metadata shard 187 MB, 4000 photos 110 MB, caches; Unsplash
licence, commercial use allowed); `kodak/` 5 MB (released for unrestricted use).

## Run

```bash
PY=~/Desktop/Android-Projects/AuthRec-ml/venv/bin/python
$PY check_kotlin.py                       # look.py == the app's Kotlin
$PY learn_ref.py train 40                 # ≈23 min CPU → results/ref_model.pt (git-ignored; a copy in AuthRec-ml/)
$PY eval_image.py                         # known-answer reference test → results/image_eval.json
lms server start                          # LM Studio
$PY eval_text.py                          # 20 prompts × 4 methods → results/text_eval.json (≈40 min)
$PY sheet.py <out dir>                    # text.jpg, image.jpg, owner.jpg
$PY text_llm.py "grungy, grainy, black and white that is dreamy"
```
