# talkinghead in the browser

The whole pipeline in a browser tab: [ampixa.com/talkinghead/demo](https://ampixa.com/talkinghead/demo). Nothing is uploaded.

| part | what runs it |
|---|---|
| every network (motion extractor, appearance, HuBERT student, LMDM student, stitching, warp, decoder) | onnxruntime-web 1.31, WebGPU |
| face crop, eye state, motion conditioning and smoothing, stitching, gestures, paste-back maps | the package's own `ampixa_talkinghead/ops/` etc., unchanged, in Pyodide 0.29 (numpy + OpenCV) |
| face landmarks | MediaPipe tasks-vision 1.2.3 (same `face_landmarker.task` as the package) |
| audio decode / resample | Web Audio |
| per-frame warp → decoder → paste-back → H.264 + AAC mp4 | `web/engine.js`, WebCodecs, mp4-muxer |

Models load from [huggingface.co/ampixa/talkinghead](https://huggingface.co/ampixa/talkinghead) (`web/`, `common/`),
pinned to a commit, and are kept in the browser's Cache Storage after the first visit. The eight ONNX graphs total
167.9 MB. With the face landmarker and defaults, the model download is 171.7 MB (171,700,729 bytes).

Requirements: WebGPU, WebCodecs and WebAssembly JSPI (recent desktop Chrome or Edge). The page needs a CSP that allows
`cdn.jsdelivr.net` scripts, `'wasm-unsafe-eval'`, and `connect-src` to `huggingface.co` / `*.hf.co`.

## Files

- `web/engine.js`: the engine (`new Engine().init()`, `register(photoFile)`, `speak(audioFile)` → mp4 Blob).
- `web/py/web_avatar.py`: the Pyodide driver; mirrors `ampixa_talkinghead/avatar.py` for a photo.
- `scripts/sync_pkg.py`: copies the package files the driver imports into `web/py/pkg/` with a manifest (commit hash).
- `export/export_nets.py`: exports six networks to ONNX and checks each against PyTorch; `compress_weights.py` stores
  the weights as int8/fp16 exactly as the package ships them (bit-exact); `make_refs.py` + `bench/models.html` check
  every graph in the browser; `parity_desktop.py` runs the browser driver on the desktop stage by stage against `Avatar`.
- `web/test.html` + `bench/run.mjs`: headless end-to-end run in Chrome (saves the mp4).

## Two things worth knowing

- **The motion extractor reproduces an fp16 overflow on purpose.** The package runs it under CPU fp16 autocast, and the
  downstream models were trained on those outputs. In the channels-first LayerNorm, `(x - u).pow(2)` overflows fp16 once
  `|x - u| > ~256`, which zeroes the normalized value at that position; plain fp32 gives a very different head scale
  (0.9-1.6 vs 1.8-2.0 on the example faces). The ONNX graph is fp32 and emulates exactly that overflow without inf
  (`export_nets._layer_norm_fp16_overflow`): <= 0.0017 from the package's output on all 14 example faces.
- **It is not real time in a browser.** Measured on an M4 Pro (Chrome, WebGPU): warp 109 ms + decoder 115 ms per frame,
  about 240 ms in total, vs 36.5 ms natively with Core ML, which can use the Neural Engine that a browser cannot reach.

## Parity with the Python package

Same photo, audio and seed (face06, Chrome, M4 Pro), SyncNet LSE-C: browser 5.66 vs package 5.44 (english_female_2),
4.54 vs 4.63 (english_male_1). Stage by stage on the desktop: crop transform identical, source keypoints <= 0.0016,
audio features 1.5e-5, motion 7.9e-8 with the package's noise injected. The browser draws its motion noise with numpy
rather than torch, so a given seed gives a different (equally valid) sample than the package.
