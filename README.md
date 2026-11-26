# talkinghead

Turn one photo and a speech clip into a lip-synced talking-head video. Real time on a laptop, 169 MB, English and Nepali.

**[ampixa.com/talkinghead](https://ampixa.com/talkinghead)** · [try it in your browser](https://ampixa.com/talkinghead/demo) · [weights on Hugging Face](https://huggingface.co/ampixa/talkinghead) · Apache-2.0

<p align="center"><a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/01_monalisa.mp4"><img src="docs/demo/01_monalisa.gif" width="15%" title="Mona Lisa · sanoTTS heart"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/02_napoleon.mp4"><img src="docs/demo/02_napoleon.gif" width="15%" title="Napoleon · sanoTTS hfc"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/03_pearl.mp4"><img src="docs/demo/03_pearl.gif" width="15%" title="Girl with a Pearl Earring · heart-nano"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/04_face06_nepali_female_2.mp4"><img src="docs/demo/04_face06_nepali_female_2.gif" width="15%" title="Nepali (FLEURS)"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/05_face15_english_male_2.mp4"><img src="docs/demo/05_face15_english_male_2.gif" width="15%" title="English (FLEURS)"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/06_face04_nepali_male_1.mp4"><img src="docs/demo/06_face04_nepali_male_1.gif" width="15%" title="Nepali (FLEURS)"></a></p>
<p align="center"><sub>Click a clip for the video with sound · full montage on <a href="https://huggingface.co/ampixa/talkinghead">Hugging Face</a> ·
paintings are public domain; photos: Wikimedia Commons (credits in <a href="examples/ATTRIBUTION.md">examples/ATTRIBUTION.md</a>; videos from CC BY-SA photos are CC BY-SA)</sub></p>


```python
from ampixa_talkinghead import Avatar

avatar = Avatar("photo.jpg")                    # face setup, once (~1-3 s)
avatar.speak("speech.wav", "out.mp4")           # render; returns the output path
avatar.speak("speech.wav", "out2.mp4", emotion="happy", head_motion=1.2, gestures="auto")
```

- **Real time on Apple silicon**: render loop 36.5 ms/frame on M4 Pro and 39.9 ms/frame on M3 Pro (25 fps video).
- **Small**: the real-time model set is a ~169 MB download (Core ML or ONNX), the full-quality set ~248 MB.
- **Accurate lip sync**: SyncNet LSE-C 5.23 over 15 face x clip cases (full-quality renderer; comparison below).

## Install

```bash
pip install "git+https://github.com/Ampixa/talkinghead.git"                                  # Apple silicon / CPU
pip install "ampixa-talkinghead[tensorrt] @ git+https://github.com/Ampixa/talkinghead.git"   # NVIDIA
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

`Avatar(source, renderer="auto")`: `source` is a photo or a video (25 fps; frames play forward and back to cover
the audio).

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
  compute units. On M3 Pro the Neural Engine gives wrong output for this decoder. Frames go through in
  batches of 4, with paste-back and the hardware H.264 encoder in a child process.
- **NVIDIA**: TensorRT engines are built from ONNX on first use and cached per GPU in
  `~/.cache/ampixa_talkinghead/tensorrt/`. Without `tensorrt` installed, PyTorch CUDA is used.
- **Everything else**: PyTorch on CPU with the full renderer (offline tier).

## Measured

| | real-time renderer | full-quality renderer | Ditto |
|---|---|---|---|
| render loop, M4 Pro | 36.5 ms/frame (Core ML) | | |
| render loop, M3 Pro | 39.9 ms/frame (Core ML) | | |
| render networks, RTX 4090 | | ~22 ms/frame (PyTorch fp16) | |
| RTX 3050 Ti laptop | 38.4 ms/frame (TensorRT, network time) | | |
| SyncNet LSE-C, 15 cases | | 5.23 | 5.31 |
| model download | ~169 MB | ~248 MB | |

Against other lip-sync models, same 12 HDTF clips, one RTX 4090 (ms/frame and peak GPU memory: medians over each
model's timed runs; LatentSync's speed and memory from one clip):

| | talkinghead (real-time) | Wav2Lip | LatentSync | real video |
|---|---|---|---|---|
| ms / frame | **46.8** | 85.0 | 552 | |
| peak GPU memory | **1.2 GB** | 19.5 GB | 14 GB | |
| SyncNet LSE-C (higher = more confident sync) | 7.94 | 9.59 | **9.97** | 8.75 |
| identity (face-embedding similarity to the source) | **0.96** | 0.90 | 0.91 | |

Notes:
- Speeds are for the render loop only. A 12.2 s clip on M4 Pro takes ~15 s in total, including ~3 s of
  model loading on the first call.
- The LSE-C figures were measured with the earlier face crop. The MediaPipe-only crop shipped here
  scored 0.11 lower on average (6 cases).
- On a 7-case lip-sync gate against the original model, the real-time renderer scored -0.51 LSE-C and the
  full-quality renderer -0.24 (real-time renderer: slim512_sync, accepted on visual review; a successor scoring -0.41 on that gate was not shipped
  because it lost 0.8 LSE-C on a small-face photo).

## Face crop

The crop and eye state come from MediaPipe's face landmarker. The image is retried in windows and at
half scale, so small faces in large photos are found too. Profiles and heavily stylised faces may fail
with `ValueError("no usable frontal face found ...")`. To bring your own landmarks, pass
`Avatar(photo, detector=fn)`, where `fn(img_rgb)` returns (203, 2) pixel coordinates
(see `ampixa_talkinghead/detector.py`).

## Licence

Apache-2.0. See `LICENSE` and `NOTICE` for attribution of the upstream code and models.
