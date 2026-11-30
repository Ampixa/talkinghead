# Release gate changes

Gate changes approved by the owner, with the measurements behind them. Every other gate is unchanged.

## 2026-11-30 · ONNX renderer (`onnx-renderer`)

**Old gate:** the Apple Core ML render loop may not get slower at all (zero slowdown vs `main`).
**New gate:** the median paired change must fall inside the measured run-to-run noise.

**Why:** the branch does not change the Core ML path. Ten interleaved main/branch pairs on a quiet M4 Pro
(one-minute load 1.85–3.96):

| | main | branch | change |
|---|---:|---:|---:|
| frame-weighted ms/frame | 35.6184 | 35.6536 | +0.10% |
| paired median | 35.6437 | 35.6561 | +0.11% |

The paired changes ranged from −0.35% to +0.64% (6 slower, 4 faster). Decoded frames were identical.

**Re-checked after rebasing on `485a905`** (rebased code `aa4b681`):
- 38/38 tests passed;
- the 8 seed-1 cases rendered frame-identical to `main` on Core ML;
- a fresh torch-free Windows install (CPython 3.11, `onnxruntime-directml` 1.24.4, RTX 3050 Ti laptop) auto-selected
  DirectML (probe 101.9 ms vs CPU 1,573.9 ms, every warp and decoder kernel on DirectML);
- `talkinghead --example` there rendered 215 frames at 123.3 ms/frame, 45.88 dB mean and 44.70 dB worst frame vs
  the Mac Core ML render of the same example.

**On by default:** only the qualified Windows DirectML selection. Every other ONNX Runtime provider stays opt-in.
