# GL bench

Times GPU passes and compares the pictures they leave, on a fixed input on the phone, without the camera or an
encoder in the way. It runs inside AuthRec's debug build (`app/src/debug`, `GlBenchActivity`, its own process;
HyperOS refuses a second app over adb), takes a job file and writes a result file beside it.

- `input.py <out dir> <look.cube> [raw.bin meta.json]` makes the input: a synthetic 4096×3072 RAW (gradients, fine
  stripes at all angles, clipped lamps, hot pixels, noise), or a real one (`cmd=refshot` writes it), with a shading map
  and a look.
- `check.py <input dir> <out dir>` holds the short way of a clip (`QuadPath`) against the long one, in full size and in
  2K, for all log curves, Bayer orders and Dehaze signs, at 4096 and 4080 pixels, without colour NR and (full size) with
  both kinds of it, in 10-bit codes. **Run it after touching either's shaders.** `check.py … cost` compares what they
  cost.
- `bench.py` is for trying things: a `Job` holds the app's own passes (`@name`, `@QuadShaders.name`) for both ways; add
  your own (`j.programs["mine"] = {"cs": "path/mine.comp"}`, `j.pass_(…)`, `j.chain(…)`), then `j.cmp`, `j.duel` or
  `j.time`, and `run(j, name, out)`.

Needs numpy for `input.py`, the phone awake and unlocked, and a debug build installed (`SERIAL=…` picks the phone).

## Reading the numbers

- `DUEL` runs the chains in turns, a few frames each, and gives each one's time relative to the first in the same
  turn: good to ±2 %. `cost` is frame time over the time of a fixed piece of arithmetic (the "meter") run beside it, so
  it doesn't move with the GPU clock. Milliseconds do: never compare them between runs.
- `CMP b vs a`: codes of 1023. `mean level` says there was a picture at all.
- Timer queries read 0 for compute on the X14's driver, so everything is timed with glFinish around a batch. That is
  the work alone: in the app the passes overlap, and the memory bus is kept fast by the camera and the encoder.
  **What a change is worth in a clip is `tools/gpuknock`'s to say.**
