# talkinghead

Turn one photo and a speech clip into a lip-synced talking-head video. English and Nepali, with a 172.9 MB model download for real-time rendering on Apple silicon.

**[ampixa.com/talkinghead](https://ampixa.com/talkinghead)** · [try it in your browser](https://ampixa.com/talkinghead/demo) · [weights on Hugging Face](https://huggingface.co/ampixa/talkinghead) · Apache-2.0

<p align="center"><a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/01_monalisa.mp4"><img src="docs/demo/01_monalisa.gif" width="15%" title="Mona Lisa · sanoTTS heart"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/02_napoleon.mp4"><img src="docs/demo/02_napoleon.gif" width="15%" title="Napoleon · sanoTTS hfc"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/03_pearl.mp4"><img src="docs/demo/03_pearl.gif" width="15%" title="Girl with a Pearl Earring · heart-nano"></a> <a href="https://ampixa.com/talkinghead/media/alisha_ne.mp4"><img src="docs/demo/04_alisha_rai_nepali.gif" width="15%" title="Alisha Rai · Nepali (FLEURS)"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/05_face15_english_male_2.mp4"><img src="docs/demo/05_face15_english_male_2.gif" width="15%" title="English (FLEURS)"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/06_face04_nepali_male_1.mp4"><img src="docs/demo/06_face04_nepali_male_1.gif" width="15%" title="Nepali (FLEURS)"></a></p>
<p align="center"><sub>Click a clip for the video with sound · full montage on <a href="https://huggingface.co/ampixa/talkinghead">Hugging Face</a> ·
paintings are public domain; photos: Wikimedia Commons and Alisha Rai (credits in <a href="examples/ATTRIBUTION.md">examples/ATTRIBUTION.md</a>; videos from CC BY-SA photos are CC BY-SA)</sub></p>


```python
from ampixa_talkinghead import Avatar

avatar = Avatar("photo.jpg")                    # face setup, once (~1-3 s)
avatar.speak("speech.wav", "out.mp4")           # render; returns the output path
avatar.speak("speech.wav", "out2.mp4", emotion="happy", head_motion=1.2, gestures="auto")
```

- **Real time on Apple silicon**: render loop 36.5 ms/frame on M4 Pro and 39.9 ms/frame on M3 Pro (25 fps video).
  See the measurements below for whole-call times on the bundled 8.5 s Nepali example.
- **NVIDIA**: TensorRT render loop 40.0–44.4 ms/frame on an RTX 3050 Ti laptop GPU across recorded runs.
- **Small**: the real-time model set is a 172.9 MB download (Core ML) or 168 MB (ONNX for TensorRT); the full-quality set is 248 MB.
- **Lip sync close to the original Ditto, not equal to it**: see [Measured](#measured) for what was measured on which build.

## Install

Use a fresh virtual environment. Installing into an environment shared with other audio/TTS tools can upgrade or
downgrade their pinned packages (numpy, protobuf, torch).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "git+https://github.com/Ampixa/talkinghead.git"                                  # Apple silicon (no PyTorch)
pip install "ampixa-talkinghead[torch] @ git+https://github.com/Ampixa/talkinghead.git"       # CPU / PyTorch fallback
pip install "ampixa-talkinghead[tensorrt] @ git+https://github.com/Ampixa/talkinghead.git"    # NVIDIA (includes PyTorch)
```

Weights download from [huggingface.co/ampixa/talkinghead](https://huggingface.co/ampixa/talkinghead) on first use, only
the files your backend needs (no account or token). Offline: download that repo and set `AMPIXA_TH_WEIGHTS=/path/to/it`.
Python 3.10+, ffmpeg on PATH. The Core ML path requires Apple silicon with macOS 14 or later.

## Quick start

The example photo and audio live in the repository, so clone it to run this as is (or use your own photo and wav):

```bash
git clone https://github.com/Ampixa/talkinghead.git && cd talkinghead
python -c "from ampixa_talkinghead import Avatar; Avatar('examples/faces/face04.jpg').speak('examples/audio/nepali_male_1.wav', 'hello.mp4')"
```

## Local web app

```bash
ampixa-talkinghead-web          # opens http://127.0.0.1:<port> in your browser; --host 0.0.0.0 to share on your LAN
```

Pick a face and a voice (or upload your own), render on this machine at native speed, play and download the mp4.

## In the browser (no install)

[ampixa.com/talkinghead/demo](https://ampixa.com/talkinghead/demo) runs the same networks in a browser tab with
onnxruntime-web on WebGPU, and the package's own Python code (`ops/`) through Pyodide; nothing is uploaded. It is not
real time there (about 245 ms per frame on an M4 Pro, because a browser cannot use the Neural Engine). The source is
in [`browser/`](browser/): the engine, the Pyodide driver, and the scripts that export and verify the ONNX models.

Tip: use a frontal photo with the **mouth closed** — visible teeth in the photo stop the mouth from closing while speaking.

Video mode (dubbing, **experimental, not ready for use yet**) takes a video instead of a photo. It keeps the video's own head motion, and only the mouth
and expression follow the new audio:

```python
Avatar("talking.mp4").speak("new_speech.wav", "dubbed.mp4")
```

The examples are Wikimedia Commons photos and FLEURS speech clips; see `examples/ATTRIBUTION.md`.

## ComfyUI

[voidash/ComfyUI-talkinghead](https://github.com/voidash/ComfyUI-talkinghead) adds two nodes:
- **talkinghead Load Avatar**: IMAGE in, a cached avatar out.
- **talkinghead Speak**: avatar + AUDIO in; frames, audio, fps and VIDEO out. Options: emotion, head motion, gestures
  and seed.

The nodes work with Load Image, Load Audio, Save Video and VideoHelperSuite's Video Combine. ComfyUI needs its own
repository for a node pack, so the nodes live there and install this package as a dependency:

```bash
git clone https://github.com/voidash/ComfyUI-talkinghead.git ComfyUI/custom_nodes/ComfyUI-talkinghead
pip install -r ComfyUI/custom_nodes/ComfyUI-talkinghead/requirements.txt   # use ComfyUI's Python environment
```

Restart ComfyUI and load `example_workflows/talkinghead.json`. It was tested headless on ComfyUI v0.46.0 on an M4 Pro
(a 10 s clip in ~9 s, ~10 s including Save Video). The output matches `Avatar.speak()` (41.5 dB, SyncNet LSE-C within
0.03). The pack does not change ComfyUI's PyTorch.

## Options

`Avatar(source, renderer="auto", network_backend="auto")`: `source` is a photo or a video (25 fps; frames play
forward and back to cover the audio). On Apple silicon, `network_backend="auto"` runs face motion, appearance,
HuBERT, LMDM and stitching with ONNX Runtime while the renderer uses Core ML, so PyTorch is not loaded. Set
`network_backend="torch"` (or `AMPIXA_TH_NETWORK_BACKEND=torch`) for A/B testing; that requires the `[torch]` extra.

| renderer | what | where it runs |
|---|---|---|
| `"auto"` | `"realtime"` on Apple silicon and NVIDIA, `"full"` elsewhere | |
| `"realtime"` | slim renderer | Core ML (Apple silicon), TensorRT (NVIDIA), else PyTorch |
| `"full"` | full-quality renderer | PyTorch (CUDA / MPS / CPU) |

`speak(audio, out, emotion=None, head_motion=None, gestures=None, seed=1)`

- `emotion`: `None` (default expression), `"angry"`, `"disgust"`, `"fear"`, `"happy"`, `"neutral"`, `"sad"`,
  `"surprise"`, `"contempt"`, or an index 0-7.
- `head_motion`: head-movement strength around the source pose. 0 = still, 1.5 = livelier. The default is 1 for
  a photo and 0 for a video, which keeps the video's own head motion.
- `gestures`: `"auto"` adds nods and tilts that follow the speech rhythm. You can also pass a list such as
  `[{"t": 2.0, "type": "nod", "dur": 0.8, "amp": 8}]` (types: `nod`, `double_nod`, `shake`, `tilt`,
  `look_left`, `look_right`, `look_up`; `t` and `dur` in seconds, `amp` in degrees).
- `seed`: the same seed and inputs give the same video.

`avatar.last_stats` holds the timings of the last `speak()` call.

## Which tier does this machine get?

```python
import ampixa_talkinghead
ampixa_talkinghead.device_report()
# {'tier': 'realtime', 'backend': 'coreml', 'renderer': 'realtime', 'ms_per_frame': 30.0, 'device': 'Apple M4 Pro'}
```

`device_report()` times the render networks for about 2 s. Model loading is not timed. Paste-back and
encoding run in a separate process during `speak()` and are not timed either. The tier is `"realtime"` at
40 ms/frame or less (25 fps), otherwise `"offline"`.

How the backend is chosen:

- **Apple silicon**: Core ML. The warp network runs on all compute units. The decoder runs on the Neural
  Engine if its output matches a stored reference (checked once per load); otherwise it moves to all
  compute units and then the GPU. On the M2 Ultra tested with macOS 14.6, the first two configurations failed the
  accuracy check and CPU+GPU passed. On M3 Pro the Neural Engine also gives wrong output for this decoder. Frames go through in batches
  of 4, with paste-back and the hardware H.264 encoder in a child process.
- **NVIDIA**: TensorRT engines are built from ONNX on first use and cached per GPU in
  `~/.cache/ampixa_talkinghead/tensorrt/`. Without `tensorrt` installed, PyTorch CUDA is used.
- **Everything else**: PyTorch on CPU with the full renderer (offline tier; install the `[torch]` extra).

## Measured

### This release

| | real-time renderer | notes |
|---|---|---|
| render loop, M4 Pro (Core ML) | 36.5 ms/frame | 12.2 s Nepali clip |
| render loop, M3 Pro (Core ML) | 39.9 ms/frame | same clip, historical project log |
| render loop, M2 Ultra (Core ML), macOS 14.6 | 31.6 ms/frame | 213 frames, decoder on CPU+GPU (57.5 dB against reference after NE and ALL each scored 8.9 dB) |
| whole `speak()` call, M4 Pro | 10.47–10.50 s first call, 7.47–7.54 s second call | weights cached locally, face04 × nepali_male_1 (213 frames) |
| parent peak RSS, M4 Pro | 943–961 MB | maximum RSS of the rendering Python process during its first `speak()` |
| process-tree peak RSS, M4 Pro | 1,134–1,279 MB | maximum per-sample sum of parent and live descendants, including compositor and ffmpeg |
| render loop, RTX 3050 Ti laptop (TensorRT) | 40.3 ms/frame median | three calls on two clips (40.0–40.5 ms/frame), later runs up to 44.4. Networks alone took 25.7 ms/frame |
| whole `speak()` call, RTX 3050 Ti laptop | 10.6 s for an 8.5 s clip | the very first call takes ~3 min: it builds the TensorRT engines |
| model download | 172.9 MB (Apple), 168 MB (TensorRT) | Apple weights total 172,921,077 bytes, or 172,927,247 bytes including the manifest. Full-quality set 248 MB |

The M4 Pro memory measurements used the same example on macOS 26.5.2 with ONNX Runtime and Core ML. The sampler
reads RSS in decimal MB with psutil, then waits 3 ms before sampling again. Shared pages can appear in multiple
processes' RSS. Each range covers four fresh processes. Whole-call timings come from separate runs
without the RSS sampler. [Memory benchmark](benchmarks/rss_gate.py)

The render loop times stitching, warp, decoding and submission to the compositor. Paste-back and encoding run
concurrently. The loop timer stops before the compositor drains and the audio is muxed. Whole-call times include
audio, motion, any lazy model loading, compositor drain and muxing. Face setup happens in `Avatar()` before the call.

On the small-face Nepali case, this release scored 4.91 SyncNet LSE-C against 5.12 for original Ditto. An earlier
build scored 4.93 on the same input. The bundled face04 × Nepali example scores 4.77. Higher LSE-C indicates more
confident sync. The eight-case [backend comparison](benchmarks/e2e_onnx_gate.py) tests ONNX against PyTorch. A
full comparison of this release against original Ditto is still pending.

### Earlier builds

These numbers come from builds before this release, so treat them as indicative. They used the InsightFace crop;
this release uses MediaPipe, which scored 0.11 LSE-C lower on average in a 6-case A/B.

- **vs the original Ditto, 15 face x clip cases** (Nepali + English, one seed): LSE-C 5.23 vs 5.31. This build had the
  full-quality renderer and the motion model without emotion control.
- **7-case gate against the original Ditto** (change in LSE-C, mean and lower 95% bound):
  - full-quality renderer with the student audio encoder and pre-emotion L2 motion model: +0.01 (lower bound -0.24);
  - real-time renderer shipped here, evaluated with original HuBERT features and pre-emotion L2: -0.51 (lower bound -0.77).
  - The real-time renderer fails the gate (a lower bound below -0.25), and was accepted on visual review. The two renderer gates used different audio features.
  - A successor renderer scored -0.41 but lost 0.8 LSE-C on a small-face photo and was not shipped.
- **Against other lip-sync models, 12 HDTF clips, one RTX 4090.** The talkinghead column is that unshipped successor
  renderer, run on PyTorch CUDA fp16:

| | talkinghead (earlier real-time build) | original Ditto | Wav2Lip | LatentSync | real video |
|---|---|---|---|---|---|
| SyncNet LSE-C (12 clips) | 7.94 | 8.38 | 9.59 | **9.97** | 8.75 |
| identity (face-embedding similarity to the source) | **0.96** | **0.96** | 0.90 | 0.91 | |
| ms / frame, whole pipeline (median) | **43.4** (12 clips) | 69.9 (3 clips) | 85.0 (7 clips) | 552 (1 clip) | |
| peak GPU memory | **1.16 GiB** | 1.26 GiB | 19.5 GB | 14 GB (logged) | |

  - The timing covers face preprocessing, generation, paste-back and writing; model loading is excluded.
  - On the shared, time-sliced RTX 4090, the earlier talkinghead build took 43.4 ms/frame (12-clip median).
    The project log records 552 ms/frame and 14 GB for one LatentSync clip. That gives about 12.7× the frame rate.
    The timed clip sets differed from each other and from the 12 common clips used for quality.
  - Talkinghead used 1.16 GiB of peak allocated GPU memory. LatentSync's logged peak was about 11.3× as large
    if “14 GB” was decimal, or about 12× if the log meant GiB.
  - Wav2Lip and LatentSync dub a real video (they see the true head motion). talkinghead and Ditto animate one photo.

## How it was trained

The audio encoder, motion generator and warp are smaller students trained to copy Ditto. Both tiers keep its
appearance, motion-extraction and stitching weights. The full renderer keeps the original decoder, while the real-time
renderer uses a pruned decoder. The training record gives the data, settings, gate results and the reasons the
emotion-capable motion model and real-time renderer shipped after missing their numerical gate. [Training record](TRAIN.md)

## Responsible use

This makes a photo of a person appear to say words they never said. Only animate photos you have the right to use,
of people who agree to it, or public-domain artworks. Don't use it to deceive, impersonate, harass or defraud.

Every video written by `speak()` carries the MP4 metadata tag
`comment=AI-generated video (ampixa talkinghead, ...)`. That tag is easy to strip; it is a label, not a watermark.
There is no visible or invisible watermark. If you publish a video, say that it is AI-generated.

## Face crop

The crop and eye state come from MediaPipe's face landmarker. The image is retried in windows and at
half scale, so small faces in large photos are found too. Profiles and heavily stylised faces may fail
with `ValueError("no usable frontal face found ...")`. To bring your own landmarks, pass
`Avatar(photo, detector=fn)`, where `fn(img_rgb)` returns (203, 2) pixel coordinates
(see `ampixa_talkinghead/detector.py`).

## Licence

Apache-2.0. See `LICENSE` and `NOTICE` for attribution of the upstream code and models.
