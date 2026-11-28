# talkinghead

Turn one photo and a speech clip into a lip-synced talking-head video. Real time on a laptop, 169 MB, English and Nepali.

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
  On an M4 Pro a whole `speak()` call takes about 7.4 s for an 8.5 s clip once the models are loaded.
- **NVIDIA**: TensorRT render loop 40 ms/frame on an RTX 3050 Ti laptop GPU.
- **Small**: the real-time model set is a 169 MB download (Core ML) or 168 MB (ONNX for TensorRT); the full-quality set is 248 MB.
- **Lip sync close to the original Ditto, not equal to it**: see [Measured](#measured) for what was measured on which build.

## Install

```bash
pip install "git+https://github.com/Ampixa/talkinghead.git"                                  # Apple silicon (no PyTorch)
pip install "ampixa-talkinghead[torch] @ git+https://github.com/Ampixa/talkinghead.git"       # CPU / PyTorch fallback
pip install "ampixa-talkinghead[tensorrt] @ git+https://github.com/Ampixa/talkinghead.git"    # NVIDIA (includes PyTorch)
```

Weights download from [huggingface.co/ampixa/talkinghead](https://huggingface.co/ampixa/talkinghead) on first use, only
the files your backend needs (no account or token). Offline: download that repo and set `AMPIXA_TH_WEIGHTS=/path/to/it`.
Python 3.10+, ffmpeg on PATH.

## Quick start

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

## Streaming PCM

`Avatar.stream()` accepts 16 kHz mono PCM and returns frames without writing a
temporary audio or video file:

```python
session = avatar.stream(seed=1, output="crop")
for pcm_int16 in tts_chunks:
    for rendered in session.push(pcm_int16):
        send_rgb(rendered.index, rendered.crop)  # 512x512 RGB uint8
for rendered in session.flush():
    send_rgb(rendered.index, rendered.crop)
```

PCM may be little-endian int16 bytes, an `int16` numpy array, or a finite float
array in `[-1, 1]`. `output="pasteback"` returns source-sized RGB frames in
`rendered.frame`; `output="both"` returns both forms. A session is sequential,
owns its Avatar until `flush()`, `end()`, or `close()`, and rejects concurrent
calls instead of corrupting model state. `session.stats` reports first-frame and
per-push timings. `output_fps=20` deterministically omits every fifth timeline
frame for a lower-cost live preview while retaining the original frame indices;
the default returns all 25 fps. Crop-only applications may set
`stitching=False` to skip the paste-back boundary correction network; do not
disable it for `output="pasteback"`.

For fixed, video-frame-aligned TTS units, `lip_mode="chunk"` can use each
unit's local audio prediction for lip expression while the normal 80/70-frame
stream still carries pose and motion state. This costs one extra motion-model
call per push and requires each push to start on a multiple of 640 samples (the
final push may be shorter); the default `"continuous"` mode is cheaper and
independent of push boundaries.

The latency contract reflects the networks rather than hiding their buffering:

- The audio encoder needs four 50 fps frames (80 ms) of future audio. The
  default also holds two 25 fps motion frames, so a new output frame has about
  160 ms of acoustic/motion context before inference time.
- Motion is predicted in 80-frame windows. Consecutive windows advance 70
  frames, fuse their ten-frame overlap, and carry `Audio2Motion` state through
  `res`. Before a complete window is available, the session deterministically
  pads and refines its provisional future; already returned frames are never
  revised. `motion_lookahead_frames` exposes the latency/quality tradeoff.
- Core ML and TensorRT render at most four frames per call. A short partial
  batch may be returned when that is the only stable output, including at
  startup and flush.
- Motion noise and blinks are seeded. Scripted gestures are deterministic.
  The file API's `gestures="auto"` needs the complete clip, so streaming rejects
  it instead of silently producing a different gesture sequence. If the final
  length is known, pass `expected_samples` to match the file API's seeded blink
  timeline; otherwise a deterministic long-running timeline is used.

`flush()` is required: it marks the last encoder context as final and renders
the tail. Dropping a session with `close()` intentionally discards that tail.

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
  compute units. On M3 Pro the Neural Engine gives wrong output for this decoder. Frames go through in
  batches of 4, with paste-back and the hardware H.264 encoder in a child process.
- **NVIDIA**: TensorRT engines are built from ONNX on first use and cached per GPU in
  `~/.cache/ampixa_talkinghead/tensorrt/`. Without `tensorrt` installed, PyTorch CUDA is used.
- **Everything else**: PyTorch on CPU with the full renderer (offline tier; install the `[torch]` extra).

## Measured

### This release

| | real-time renderer | notes |
|---|---|---|
| render loop, M4 Pro (Core ML) | 36.5 ms/frame | 12.2 s Nepali clip |
| render loop, M3 Pro (Core ML) | 39.9 ms/frame | same clip |
| whole `speak()` call, M4 Pro | 7.4 s for an 8.5 s clip; 12.9 s on the first call | first call loads the models; `examples/` face04 |
| parent RSS, M4 Pro | 576 MB after `Avatar()`; 1.12 GB peak in `speak()` | mbp2, macOS 26.5.2; face04 + 8.5 s Nepali clip; 3 ms psutil sampling |
| compositor RSS, M4 Pro | 158 MB Python child; 98 MB ffmpeg encoder | separate processes, not included in parent RSS |
| render loop, RTX 3050 Ti laptop (TensorRT) | 40.0-40.5 ms/frame (25 fps, just) | networks alone 25.7 ms; Ryzen 5 5600H CPU does paste-back + encoding |
| whole `speak()` call, RTX 3050 Ti laptop | 10.6 s for an 8.5 s clip | the very first call takes ~3 min: it builds the TensorRT engines |
| model download | 169 MB (Core ML), 168 MB (ONNX) | full-quality set 248 MB |

The render loop covers warp, decoder, paste-back and encoding. Audio, motion and model loading are not included; the
`speak()` rows include them.

Lip sync of this exact release (SyncNet LSE-C, higher = more confident sync) has only been checked on single cases so
far: 4.93 vs 5.12 for the original Ditto on one Nepali case (a small face in a full-body photo). A full benchmark
of this release is planned.

### Earlier builds

These numbers come from builds before this release, so treat them as indicative. They used the InsightFace crop;
this release uses MediaPipe, which scored 0.11 LSE-C lower on average in a 6-case A/B.

- **vs the original Ditto, 15 face x clip cases** (Nepali + English, one seed): LSE-C 5.23 vs 5.31. This build had the
  full-quality renderer and the motion model without emotion control.
- **7-case gate against the original Ditto** (change in LSE-C, mean and lower 95% bound):
  - full-quality renderer: +0.01 (lower bound -0.24);
  - real-time renderer shipped here: -0.51 (lower bound -0.77).
  - The real-time renderer fails the gate (a lower bound below -0.25), and was accepted on visual review. It ran with
    the original HuBERT audio features, not this release's audio encoder.
  - A successor renderer scored -0.41 but lost 0.8 LSE-C on a small-face photo and was not shipped.
- **Against other lip-sync models, 12 HDTF clips, one RTX 4090.** The talkinghead column is that unshipped successor
  renderer, run on PyTorch CUDA fp16:

| | talkinghead (earlier real-time build) | original Ditto | Wav2Lip | LatentSync | real video |
|---|---|---|---|---|---|
| SyncNet LSE-C (12 clips) | 7.94 | 8.38 | 9.59 | **9.97** | 8.75 |
| identity (face-embedding similarity to the source) | **0.96** | **0.96** | 0.90 | 0.91 | |
| ms / frame, whole pipeline (median) | **43.4** (12 clips) | 69.9 (3 clips) | 85.0 (7 clips) | 552 (1 clip) | |
| peak GPU memory | **1.2 GB** | 1.3 GB | 19.5 GB | 14 GB | |

  - The timing covers face preprocessing, generation, paste-back and writing; model loading is excluded.
  - The GPU was a shared, time-sliced cloud GPU, and the methods were timed on different numbers of clips.
  - Wav2Lip and LatentSync dub a real video (they see the true head motion). talkinghead and Ditto animate one photo.

## How it was trained

Every large network in Ditto was replaced with a smaller student trained to copy it, on open-licence speech and
Wikimedia Commons portraits. [TRAIN.md](TRAIN.md) gives the recipe stage by stage: data, targets, settings, results
and the check each stage had to pass.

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
