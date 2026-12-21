# A look from words or from a picture: design note and desk results (2026-12-19)

Owner's ask: a model that runs on the phone and makes a look: from text ("grungy, grainy, black and
white that is dreamy") or from a reference picture (recreate its look as closely as the app's
parameters allow). Load time of 30 s–2 min is fine; DSP / NPU / GPU, whichever is best.

**Short answer.** Split it in two; neither half needs the NPU.
- **Text → look:** a small instruction model writing the look as JSON under a grammar. The best
  candidate is **Gemma 4 E2B** (Apache-2.0): 89 % of the checks on the 20-prompt set, 2.2 s on the
  Mac. **Qwen3.5-2B** (Apache-2.0, half the download) reached 80 % with a tuned prompt. CLIP
  guidance was worse by checklist and by eye (42 %, oversaturates), so it's out.
- **Picture → look:** no big model at all. There are two cases, and the UI can blend them:
  - **"Its grade"** (a look that transfers to every scene): a small MLP over colour statistics
    (0.4 M parameters, 1.7 MB, plain Kotlin). It was trained here on 3700 photos × random looks.
    On the known-answer test it cuts the error vs no look by 31 % (ΔE00 4.0 vs 5.8) and wins in
    20 of 26 cases.
  - **"Match this picture"** (repaint the user's current frame in the picture's palette): an
    optimiser over the look parameters on the user's frame. It's what a lights-lit reference like
    the owner's blue tree needs, but the result is scene-specific.
  - **When the reference is the user's own frame graded elsewhere** (Lightroom, another app), a
    direct fit recovers the look almost exactly (ΔE00 0.25). It even reproduces a real
    third-party .cube to ΔE00 1–1.7 on that frame.
- **Parameters:** the parameter set is enough for colour. Two things are missing:
  - **Grain**, which "grainy" asks for: a dial is needed (item 97 asked for one too).
  - Per-channel curves, the part of a real LUT the fit couldn't reach on other frames.

## 1. Approaches and what they cost on the Xiaomi 14 (SM8650, 12 GB)

Web figures: see Sources at the end. Phone numbers are other SM8650 phones' measurements, not
ours (the phone wasn't used).

| | A. LLM → JSON (grammar) | B. CLIP-guided optimisation | C. Fit to a reference (no/tiny ML) |
|---|---|---|---|
| Input | text (a VLM variant could also read a picture, roughly) | text | picture |
| Model | Gemma 4 E2B or Qwen3.5-2B/4B, Q4 | OpenCLIP ViT-B/32 (MIT) | Kotlin optimiser over `Looks.render`; MLP 1.7 MB |
| Download | Qwen3.5-2B Q4_K_M GGUF **1.27 GB**; 4B 2.71 GB; Gemma 4 E2B GGUF 3.43 GB / `.litertlm` 2.58 GB | ~350 MB fp32 (image + text encoder), ~90 MB int8 | MLP 1.7 MB (could even ship in the APK: our own weights) |
| RAM | ≈1.5–3 GB while loaded | ≈0.5 GB | negligible |
| Runtime | llama.cpp (MIT, NDK, JSON schema → GBNF built in), CPU or OpenCL/Adreno; or LiteRT-LM (Apache-2.0, Kotlin API, GPU), constrained decoding there unverified | needs gradients through the image encoder (no phone runtime does training cleanly) or a gradient-free search of ~300–1000 encodes | none |
| Time | our prompt ≈1600 tokens in (fixed: cacheable), ≈150 out. LiteRT-LM GPU (Gemma 3n E2B, S24 Ultra: 816 prefill / 15.6 decode tok/s) → ≈2 + 10 s; llama.cpp CPU 2B (≈50–100 / 20–30 tok/s) → 16–32 s the first time, ≈6–8 s with the prefix state saved | 15–90 s for a search (estimate) | fits: ~1–10 s on thumbnails; MLP < 10 ms |
| NPU? | Possible (llama.cpp Hexagon backend, LiteRT NPU via Play AI packs, QNN) but the runtimes are proprietary Qualcomm `.so`s (a GPL-3.0 problem) and a May 2026 SM8650 study found NPU decode only 1.05–1.2× the CPU with more battery drain. Our own DSP spike (item 101) found the same for image work. **Not worth it.** | – | – |
| Licence | Apache-2.0 (Qwen3.5, Gemma 4) is clean. Avoid Gemma 3/3n (Gemma ToU), Llama 3.2, LFM: use restrictions | ViT-B/32 laion2b MIT. **MobileCLIP weights are research-only: not usable** | ours |
| Evaluation | checklists on rendered effects, judge model, eye | same; circular if the judge is CLIP-like | **exact** known-answer tests (apply a known look, recover it) |

## 2. Desk prototype (this folder)

- `look.py` is the app's `Looks.render` in torch; `check_kotlin.py` runs the compiled Kotlin on
  4000 colours × 17 looks: identical (max difference 0.00002 of 255).
- Test frames: five of the owner's sample frames and seven Kodak images, turned back into scene
  light. There are no log clips on the Mac; the plain Rec.709 look reproduces each source to
  0.02/255.

### Text → look (20 prompts; `eval_text.py`, `results/text_eval.json`)

Each prompt has 1–4 checks written before any results, measured on six frames no method saw
(e.g. "mono": mean chroma < 2.5; "faded": 1 % darkest L* > 8; "warm": mean b* +2; "dreamy":
Dehaze or Clarity ≤ −15; "grain": grain ≥ 25). Also the judge's directional score: SigLIP2, a
different model from the CLIP guide.

| Method | Checks passed | Judge | Mac time |
|---|---|---|---|
| **Gemma 4 E2B** (Q4_K_M) | **89 %** | 0.058 | 2.2 s |
| Gemma 4 E2B, prompt v2 | 88 % | 0.057 | 5.0 s* |
| Qwen3.5-4B | 86 % | 0.054 | 7.7 s |
| Qwen3.5-4B, prompt v2 | 83 % | 0.049 | 8.4 s |
| Qwen3.5-9B (Q4_K_M 5.63 GB; there is no 8B) | 81 % | 0.066 | 5.1 s |
| Qwen3.5-2B, prompt v2 | 80 % | 0.053 | 4.9 s |
| Qwen3.5-2B | 68 % | 0.038 | 4.7 s |
| LLM (2B) then CLIP refine | 53 % | 0.095 | 21 s |
| CLIP guidance alone | 42 % | 0.089 | 37 s |

\* includes LM Studio switching models. Prompt v2 adds four generic rules after seeing v1's
misses (mono only when asked, sepia spelled out, dreamy = Dehaze −, warm/cool/teal) and moves the
black-and-white example last. Its numbers are slightly optimistic.

- **Small models:** the 2B's v1 misses were mostly black and white where none was asked ("warm
  golden hour", "dusty desert heat").
- **CLIP:** the CLIP methods score best with the judge and worst on the checks and by eye. They
  make small or oversaturated changes (teal & orange → a red face; sepia → orange). This is the
  known "text alignment ≠ the look you meant" problem (LUTBench, Nov 2026).
- **All models:** none made a convincing sepia, and teal shadows were often too weak to measure.
- The owner's prompt with Gemma 4 E2B: black and white, grain 80, Texture 60, Clarity −15,
  Dehaze −50, fade 0.35, contrast −0.2.

### Picture → look (`eval_image.py`, `learn_ref.py`, `results/image_eval.json`)

Known-answer test: 13 known looks (the 8 built-ins, the 3 bundled presets, Intense-Green-v2,
T&O1) applied to a reference scene. Each method sees that picture and the user's frame (another
scene). Its look is judged on the scenes it never saw plus the colour chart, as mean ΔE00 against
the true look. Two cases per look, 26 in all.

| Method | Mean ΔE00 | Median | Better than no look |
|---|---|---|---|
| No look | 5.83 | 5.28 | – |
| Style fit: match the picture's colour statistics | 14.2 | 15.2 | 3 / 26 |
| Style fit relative to an average photo, strongly regularised | 7.4 | 6.7 | 9 / 26 |
| **Learned MLP** | **4.02** | **4.16** | **20 / 26** |
| Paired fit (the reference is the user's own frame) | 0.25 | – | – |

- **Learned MLP, per look:** best on black and white (1.9–3.0 vs 12–13), faded looks (1.2–1.6
  vs 7.6) and warm or cool casts. Even or slightly worse on subtle contrast and saturation looks
  (Slide, T&O1) and on Intense-Green.
- **Learned MLP, training:** Unsplash Lite photos (3700 train, 300 val), with random plausible
  looks that never included the 13 test looks. The loss is render error on the photo, two other
  photos and the chart. Validation: ΔE00 3.2 vs 5.3 for no look.
- **Why statistics alone fail:** matching one picture's statistics can't tell the scene's
  colours from the grade, so it repaints the frame in the reference's palette.
- **A real third-party LUT** (`tealmaxx.cube`, fed LogC3), fitted on one frame:
  - On that frame: ΔE00 1.0–1.7.
  - On other frames: 2.7–4.7, against 8.6 with no look.
  - What's missing is mostly per-channel curve shape. A "curves" parameter, or a small residual
    LUT kept with the look, would close it.

The owner's three pictures (`owner.jpg`):
- The learned model leaves them nearly neutral. Their colour is the lights (blue LEDs, red and
  blue lamps), and it reads them correctly as near-neutral grades.
- The style fit repaints the user's frame blue or red, which is probably what's wanted for those.
  Hence the slider in the recommendation.
- The noise-only picture can't be expressed (no grain).

## 3. Recommendation for stage 3 (written before it; what was built is in section 4)

1. **Picture → look first.** It's cheap, needs no download and is pure Kotlin. In the look
   editor, add "From a picture…":
   - The learned MLP gives the grade.
   - A slider runs from "its grade" to "match this picture": blend towards a regularised style
     fit on the current frame.
   - If the picture *is* this frame graded elsewhere, the paired fit is used.
   - Port `features` + the MLP (weights as a 1.7 MB asset, or retrained in Kotlin's float32) and
     a small optimiser over `Looks.render` on a 96 px thumbnail.
   - A grain estimate from the picture's high-frequency noise once there is a grain dial.
2. **Text → look:**
   - Model: Gemma 4 E2B in LiteRT-LM on the GPU, if its constrained decoding holds the schema.
     Otherwise llama.cpp in the NDK with Qwen3.5-2B (1.27 GB) or Gemma 4 E2B GGUF and the
     schema's grammar.
   - Download on demand into app storage, with the model's licence shown (Apache-2.0).
   - Save the fixed prompt prefix's state, so a request costs ≈20 tokens in and ≈150 out.
   - Behind a debug entry first, then a text field in the look editor that fills the sliders
     (editable, sharable as a preset).
3. **Parameters to add:**
   - A **Grain** dial (video and photo; also wanted for Cabin 69 and the Silver Grain case,
     item 97).
   - Later, per-channel curves, if LUT matching matters.
4. **Not:** CLIP, the NPU or Hexagon, Gemma 3/3n, MobileCLIP.

### Bigger models, and a teacher if the small ones fall short (owner's side chat)

- **Qwen3.5-9B** (Apache-2.0; asked for as "8B", which Qwen3.5 doesn't have: sizes 0.8 / 2 /
  4 / 9 / 27 B): 81 % of the checks, the judge's best LLM score (0.066). Not better than the 4B
  (86 %) or Gemma 4 E2B (89 %) for 2–4× the download (5.63 GB text weights). On the X14 it would
  be roughly 15–25 s a look (not measured). **Not worth it as the phone model.** Misses: bleach
  bypass not desaturated or contrasty, warm prompts not warm enough, sepia.
- **27B** (`qwen/qwen3.8-27b`, MLX 4-bit, 16 GB on disk, 15 GiB loaded at a 2k context):
  run on six prompts (0, 1, 3, 9, 11, 15), no thinking, then unloaded.
  - **Getting it to load:** LM Studio's guardrail refused it (estimate 21 GiB). With the
    owner's OK it was turned off for this one run, with LM Studio restarted, then put back.
  - **Memory:** swap rose from 3.4 to 7.5 GB while loading and settled near 5.2 GB. 14 % free
    at the end, 82 % after unloading. The Mac stayed up.
  - **Speed:** 13–35 s a look on the Mac (mean 18 s; the first includes warm-up).
  - **The six prompts, every model:**

    | Model | Checks | Judge | Mac s |
    |---|---|---|---|
    | Gemma 4 E2B | 78 % | 0.056 | 2.7 |
    | Qwen3.5-2B, prompt v2 | 78 % | 0.059 | 4.9 |
    | Qwen3.5-4B | 72 % | 0.048 | 7.6 |
    | **Qwen3.5-27B** | **65 %** | **0.066** | **18.1** |
    | Qwen3.5-9B | 63 % | 0.058 | 5.7 |
    | Qwen3.5-2B | 57 % | 0.035 | 4.7 |

  - **What it got right:** bleach bypass (all three checks; the 9B missed it). Grungy black
    and white: mono, grain 70.
  - **What it missed:** it picks sensible values but holds back, and some cancel each other once
    rendered. Golden hour: warm temperature (+0.35), but fade 0.3, saturation 0.9 and dehaze −20
    pull it back to +1.3 b* (check: > 2). Teal and orange, and cinematic night: a teal shadow
    tint (hue 190, 0.45), undone by an overall warm temperature. Sepia: mono, like the rest.
  - **Verdict:** six prompts is a small sample, but size doesn't buy the checks. The models
    don't see how the parameters add up once rendered. That argues for the render-checked filter
    in the teacher → student plan, or a render-and-retry step, more than for a bigger teacher.
    The judge's best score (0.066, tied with the 9B) says the bigger models read the mood
    better, even when they undercook it.
  - **Raw answers:** `~/Desktop/Android-Projects/AuthRec-ml/27b_raw.json`; scored into
    `results/text_eval.json` as `llm-27b`.
- **Teacher → student, if needed** (not started):
  - **Data:** a bigger model (a 9–14B; the 27B is no better here and 3× slower) writes looks for thousands of varied prompts.
  - **Filter:** each look is rendered and kept only if it passes checks like the ones here (and
    the judge). The data can then be better than the teacher, which matters: the 9B didn't beat
    the 4B here.
  - **Fine-tune:** a LoRA on a 0.8–2B student (or the 4B), with MLX on the Mac.
  - **Payoff on the phone:** the student no longer needs the 1600-token system prompt and
    examples, only the user's ~20 tokens. Prefill drops to almost nothing, and the 0.8B (≈0.5 GB
    Q4) could do.
  - **Numbers (estimates):**
    - ~5–10 k pairs.
    - 9B on the Mac at ~5 s a look: 7–14 h single-stream, a few hours with LM Studio's parallel
      slots.
    - A LoRA epoch over ~1–2 M tokens: 10–30 min on the M4 Pro.
  - **The 6900XT box** (owner's LAN; available only from the next day): llama.cpp with the
    Vulkan backend (no ROCm needed). 16 GB VRAM, less than the Mac's 24 GB, but faster at
    inference: suits data generation with models up to ~14B Q4, not the 27B.

## 4. Stage 3: the prototype on the phone (owner's go-ahead 2026-12-19, "go ahead with the phone prototype using E2B")

**How to open it (stage 3; section 5 has the app's way in):** adb only, a plain screen (app code in
`app/src/main/java/com/authrec/lookgen/`, native in `app/src/main/cpp/lookgen/`). It made a look
from words or from a picture and opened it in the Look Editor on the last frame the camera gave
the editor; it was saved there.

**Runtime: llama.cpp 1.2.0 (MIT), CPU only, vendored as source** like the codecs
(`cpp/third_party/llama.cpp`: include, src, ggml with the CPU backend; Armv8.2 + dot products).
- *Not LiteRT-LM:* no Arm64 command-line tool to time it without building it into the app; its
  AAR plus dependencies is ~23 MB of prebuilt libraries plus gson, kotlin-reflect and coroutines
  (the app has no Maven dependencies); its GPU accelerator is a binary (needs a GPL check); and I
  found no grammar-constrained output in it. Its model card's numbers are faster on GPU (52
  tokens/s decoding on a newer chip): worth a timed try later if speed matters more than these.
- *Prompt:* rendered on the Mac with Gemma 4's own chat template (`export_android.py` →
  `assets/lookgen/prompt.json`; llama.cpp's built-in chat formats don't know Gemma 4). The fixed
  part (system prompt + examples, 1,427 tokens) is evaluated once at load and kept in the cache
  (`swa_full`: Gemma 4's sliding-window layers must keep it too); each look adds the words.
- *Grammar:* hand-written GBNF in `json.dumps` layout (same keys and ranges as the desk schema);
  the answer always parses, values are clamped into the editor's ranges.
- *Model file:* `ggml-org/gemma-4-E2B-it-GGUF`, `gemma-4-E2B-it-Q4_0.gguf`, 2.84 GB, Apache-2.0,
  **not gated** (no Hugging Face login), SHA-256 `8e30dff3…6a52` (from the HF API, checked).

**Getting the model:** one tap. "Download…" shows what it is (name, licence, source, size) and
offers "On Wi-Fi" or "Now, any network"; Android's DownloadManager fetches it into the app's files
folder (resumes, survives the app being closed, shows its own notification), then the app checks
its SHA-256 and shows it as ready, with Delete. "Import a file…" takes a GGUF the user already
has. DownloadManager needs the INTERNET permission, which AuthRec didn't have (it crashed on the
phone); **the owner chose to add it** (2026-12-19, "Add the permission"; only this download uses
it). (Stage 3 also had a fallback to the browser and an import, for a build without the
permission; section 5 removed it.)
Tested on the phone: "On Wi-Fi" with Wi-Fi off queues and waits ("waiting for Wi-Fi"); cancelled.
Not tested: a whole download (the phone was on mobile data) and its completion → check → ready.

**Picture → look:** the learned network from section 2 as plain Kotlin (`RefModel.kt`, 1.7 MB of
weights). `check_ref.py` compares it with torch: looks agree to 0.0003 (Lab in float32 like torch:
in double, greys on a histogram bin edge fell in the neighbouring bin).

**Numbers:**

| | Mac M4 Pro, CPU | X14 over adb | X14 in the app |
|---|---|---|---|
| Model load | 0.6–1.6 s | 2.4–4.1 s | 1.8 s |
| Fixed prompt, once | 1.4 s | 11.5–12.3 s | 9.9 s |
| A look (130–200 tokens) | 3.8–5.7 s | 21–32 s | 14–22 s (~9 tokens/s) |
| First look, from tap to editor | | | 27 s |
| Picture → look | | | 0.1 s |

- The answers on the phone are the same JSON as on the Mac (same seed).
- **Checks, the phone's exact setup on the Mac (`score_cli.py`):** 84 % over three seeds (85.0,
  82.5, 83.8; LM Studio's Q4_K_M with its own schema handling: 89 %). Sepia now comes out right
  (mono plus warm toning).
- **Forced keys (optional, off):** feeding the keys the grammar forces in one batch makes a look
  ~1.5× faster on the Mac but passes ~4 points fewer checks over three seeds (79.4 %); the
  batched path computes slightly different numbers. Forcing the space after the colon was worse:
  the model writes it merged with the value (" -", " false"), and a lone space token pushed it away
  from negative numbers and the mixer.
- A build for newer cores (Armv8.6 i8mm) is no faster at writing the answer (memory-bound).
- **APK:** +7.2 MB (5.6 MB library stored uncompressed, 1.6 MB picture model).
- **Tested on the phone (2026-12-19, 12:13–12:19, 27–30 °C):** download sheet → browser path;
  import from Downloads with checksum (copy + check < 8 s); describe twice (model stays loaded);
  picture → editor; delete. Not tested: an actual browser download of 2.84 GB.

**Next, if wanted:** speed (a look in 15–20 s is usable but slow): the forced keys (−4 points), a
shorter answer format, llama.cpp's OpenCL backend for Adreno, or the teacher → student model
(no long prompt, a 0.8–2B student). Then a real entry point (a "Describe a look" button in the
Look menu or the editor), and a whole download on Wi-Fi.

## 5. App-ready for 1.0 (owner: "yep do it", 2026-12-19)

**The way in:** Looks. Glass: the sheet's row "Make a look from words or a picture" (an action row
with a chevron, first in the sheet, in Simple too); Classic: the look menu's "Make a look from words
or a picture…". The camera grabs its live log frame first, as for the editor (on the ISP source it
opens without one). adb: `am start -n com.authrec/.CameraActivity --es cmd makelook`.

**The screen** (`LookGenActivity`, rebuilt on main's Glass kit like the look editor): the frame
beside a glass panel (under it upright; the screen turns with the phone where the camera's does),
the frame blurred behind both, clear of the cut-out and the keyboard. Header: ✕, "Make a look",
Edit…, Use (lit once there is a look). Tabs Words | Picture (`UiKit.track`). Words: what the model
is and getting it (`UiKit.action` rows: Download, Import a file you already have; a bar with speed
and time left while it downloads, then the checksum), then the field, four ideas to tap, and
"Make the look" (lit). Picture: the system photo picker. The made look shows on the frame at once
(hold to compare with plain Rec.709) with a line in words ("Black and white, contrast −10, fade
15 %…") and the dials it suggests (Texture / Clarity / Dehaze are camera settings, not part of a
look: named, not set). **Use** asks a name (from the words) and saves it among the user's looks;
the camera selects it straight away (the editor's result path). **Edit…** opens the editor on it;
what is saved there comes back the same way. Leaving with an unused look asks first. A row at the
bottom has the model's details and Delete.

**While it works:** a line and a bar under the tabs, with the seconds so far and Cancel: "Opening
the model" (per mille of the file, from llama.cpp's load callback), "Reading its instructions (the
first time only)" (tokens, in steps of 256), "Reading your words", then "Deciding contrast /
warmth / the shadows' colour…" with the share of the answer's settings written so far (read from
the text the model has written). Cancel stops within a step (load: the callback returns false;
prompt: between steps; writing: between tokens) and frees the screen at once.

**Faster first look:** the model is opened as soon as the screen opens (while the words are typed),
and the evaluated instructions are kept in a file beside the model (`prompt.state`, 15 MB; used
only if its tokens are the prompt's: a new prompt or model evaluates again). Mac: the second load
skips the 1,427-token evaluation (1.4 s there, ~10–12 s on the phone) and the answer is identical.

**Getting the model, revised:** on the X14, "Now, any network" through DownloadManager started
over mobile data, then stopped after a second and waited for Wi-Fi ("meteredAllowed=false" in
logcat). The phone's `download_manager_recommended_max_bytes_over_mobile` is 2,147,483,647 (2 GiB),
the model is 2.84 GB, and an app cannot lift that limit (the bypass flag is not in the public API).
So **"Now" is the app's own download** (`ModelStore`): HTTP into `models/<file>.part`, Hugging
Face's redirect followed by hand so the `Range` header survives, resumed from the part's length
whenever the screen next asks for the state (after the app was closed), retried after network
errors (up to 20 in a row, waits growing to 30 s). It runs while AuthRec is open, and the screen
says so. **"On Wi-Fi"** keeps DownloadManager (waits for Wi-Fi, survives the app being closed,
its own notification). No permission beyond INTERNET.

**On the phone (X14, 2026-12-19 15:09–15:14, mobile data with Wi-Fi off, 30–32 °C, the owner's
room, the owner's S-Log3 setup):**

| | |
|---|---|
| Way in | Glass: Looks → "Make a look from words or a picture" (top of the sheet) |
| Download, "Now", mobile data | 2,841,481,184 bytes in ~92 s (~31 MB/s), part → file |
| SHA-256 check → Ready | ~3 s, `checked=true` |
| Preload (screen open, Ready) | model 2.0 s, instructions 1,427 tokens in 10.0 s, `prompt.state` written (15 MB) |
| Next open of the screen | model 1.9 s, instructions from `prompt.state` in 0.0 s: ready in ~2 s, not ~12 s |
| Look from words ("faded 70s film") | 16.8 s (12 + 146 tokens), model already loaded |
| Progress while writing | "Deciding shadows… 4 s", bar, Cancel |
| Cancel after 3 s | screen free in < 0.6 s ("Stopped"), the earlier look kept |
| Look from a picture | 202 ms, named "From a picture" (the picker's names are numbers) |
| Use | saved in files/luts, the camera's LOOK shows it, prefs `view = ★ <name>` |
| Recording with it | 6 s, 2048×1536 HEVC 10-bit S-Log3, look baked in, 216 frames, 0 lost |

Emulator (`Lookgen_Phone`, API 37): Classic's look menu item opens the screen; the in-app download
resumes after a force-stop (from 137 MB, not from zero); Stop deletes the part at once.
Not run: "On Wi-Fi" to the end; the upright layout on the
phone; Edit… from the made look into the editor on the phone.

**Typing in landscape** (owner, 2026-12-21: "you cant see the text window etc (cant see what you are
typing)"): the keyboard leaves about 140 dp, which the title row and the tabs filled. While it's up
only the field (up to three lines) and "Make the look" beside it show, in a wide panel right above
the keyboard (`setTyping`); it moves with the keyboard's slide, about 0.25 s each way. A tap beside
the field, or Back, closes the keyboard only. Upright has room for everything and is unchanged.

## 6. "Bloomy" gave Dehaze +50 (owner, 2026-12-21)

"Dreamy, bloomy, film-like, 16mm, ektachrome" → Texture −20, Clarity −15, **Dehaze +50**: "out of 3
tries, clearly im hinting at film, bloomy, etc which would be reached with usually dehaze to (-) but
it goes +50?". Reproduced on the Mac to the digit (seed 1), and +30 to +50 on every other seed. The
prompt said "dehaze: … − adds haze and a bloom/glow"; the model wrote + for nearly every hazy word
(mist +60, bloom +50) and −60 for "remove the fog". The three tries were one: the seed was always 1.
The eval passed such answers, as its `dreamy` was "Clarity **or** Dehaze ≤ −15".

**Now**
- The model answers with **`haze`** (+ = haze, mist, bloom, glow; − = clear air), turned into
  Dehaze = −haze in `Llm.parse` and `text_llm.to_look`. Section 2's numbers are from before this.
- The prompt says when haze is 0, and has a few facts on film formats (8/16/35 mm) and stocks
  (Kodachrome, Velvia, Ektachrome, Portra, CineStill 800T, Tri-X / HP5). One example had haze its
  words didn't ask for (that leaked into "teal and orange"): now 0.
- **Make the look again with the same words = another take:** take 1 as before (seed 1, temperature
  0.2), later ones seed 2, 3, … at 0.8. A new seed alone wasn't enough: at 0.2 the second look was
  under ΔE 1 from the first (looks the same) in 132 of 224 cases; at 0.8 in 30 of 112.
- The prompt is 1,718 tokens (was 1,427), so the context went from 2,048 to 2,560: at 2,048 the
  longest text the field takes failed ("decode failed"). `prompt.state` is rebuilt by itself (its
  tokens no longer match).

**`eval_words.py`**: the phone's exact setup (Q4_0, llama.cpp on the CPU, our grammar), 56 prompts ×
5 seeds, checks written before any new prompt was tried. *base* = section 2's 20 with `dreamy` and
`soft` tightened; *dev* = 19 on bloom, haze, clear air, formats and stocks, looked at while changing
the prompt; *held* = 17 in other words, never tuned on (they were scored once before the last
one-number change to an example).

| | Before | After | A second or third press (0.8) |
|---|---|---|---|
| **Haze direction right**, all | 94/190 = 49 % | **188/190 = 99 %** | 73/76 = 96 % |
| … held-out words only | 28/70 = 40 % | **70/70 = 100 %** | 28/28 = 100 % |
| All checks | 495/670 = 74 % | **619/670 = 92 %** | 238/268 = 89 % |
| … base (the old 20) | 80 % | 84 % | 81 % |
| … dev | 70 % | 95 % | 91 % |
| … held | 70 % | 100 % | 96 % |

The owner's words: Dehaze −45 on all five seeds. The stock checks mostly show that the facts in the
prompt are used, not that the model knows film.

**Still wrong or weaker:** sepia (never right, before or after), "cinematic night" and "teal and
orange" (teal shadows too weak to measure), "8mm" (fade stays at 0.1), "teal and orange" with Dehaze
−15 on 2 of 5 seeds (was 0), "warm golden hour, soft" under the warm line on 4 of 5 (was fine: its
temperature is higher now, its saturation often lower).

**X14 (2026-12-21 04:19–04:21, 35–36 °C, an update over the 19 December model files):** the old
`prompt.state` was replaced (instructions read once: 14.8 s, on the 19th 10.0 s for the shorter
prompt); the owner's exact words, three presses: Dehaze −45 each time, three different looks, 17–19 s
each, the same numbers as on the Mac.

    eval_words.py <cli> <model.gguf> ../../app/src/main/assets/lookgen/prompt.json --sets base,dev,held --seeds 1,2,3,4,5
    export_android.py --prompt-only      # after changing the prompt in text_llm.py

## Caveats

- The dials (Texture / Clarity / Dehaze) and grain are rough stand-ins here (`dials.py`), so the
  text sheet only shows their direction.
- The frames are display images taken back to scene light, not real log, so highlight
  behaviour is approximate.
- The checklist is mine, the prompt set is small (20), and a check passed is not "the look you
  meant": the contact sheet is the real test.
- Phone timings are estimates from published numbers for SM8650 phones, not measured on the X14.
- The learned MLP is trained on Unsplash photos, which are often already graded: what it calls
  "no grade" is a typical Unsplash look.

## Sources (web research 2026-12-19; not all verified)

- Qwen3.5 small models (2 Mar 2026, Apache-2.0, multimodal): huggingface.co/Qwen/Qwen3.5-2B
- Gemma 4 E2B/E4B (2 Apr 2026, Apache-2.0), `.litertlm` sizes: developers.google.com/edge/litert-lm/models/gemma-4
- LiteRT-LM speeds (Gemma 3n E2B on S24 Ultra, CPU 110/16, GPU 816/15.6 tok/s): huggingface.co/google/gemma-3n-E2B-it-litert-lm
- llama.cpp Hexagon backend on SM8650: NPU prefill slower than CPU, decode 1.05–1.2×, +22–51 % battery: arXiv 2605.27435 (May 2026)
- ExecuTorch on OnePlus 12 (SM8650): Llama 3.2 1B 260/50 tok/s: pytorch.org/blog/unleashing-ai-mobile
- MobileCLIP / MobileCLIP2 weights: Apple ML Research licence, research only: github.com/apple/ml-mobileclip (LICENSE_MODELS)
- CLIPtone (CVPR 2024, arXiv 2404.01123); AceTone (CVPR 2026, arXiv 2604.00530: VLM → LUT tokens); LUTBench (arXiv 2611.23113, Nov 2026: text alignment doesn't guarantee target fidelity)
- Neural Preset (CVPR 2023) code is CC BY-NC-SA: not usable
- Unsplash Lite dataset licence (commercial use allowed): github.com/unsplash/datasets
