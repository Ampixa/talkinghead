// ampixa talkinghead, in the browser: photo + speech -> lip-synced mp4, all on the visitor's machine.
//
// Pipeline (mirrors ampixa_talkinghead/avatar.py):
//   Python (Pyodide, the package's own ops/): face crop, eye state, audio features, motion, per-frame keypoints
//   onnxruntime-web (WebGPU): every network; MediaPipe tasks-vision: face landmarks (same .task model as the package)
//   JS: per frame warp -> decoder -> paste-back (the package's PutBack maps) -> WebCodecs H.264 -> mp4 with the audio
//
// Requires the global `ort` (onnxruntime-web, loaded by the page) and a browser with WebGPU + WebCodecs + JSPI.

import {FaceLandmarker, FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";
import {loadPyodide} from "https://cdn.jsdelivr.net/pyodide/v0.29.0/full/pyodide.mjs";
import {ArrayBufferTarget, Muxer} from "https://cdn.jsdelivr.net/npm/mp4-muxer@5.2.2/+esm";

const FPS = 25, SR = 16000;
// Models: the public Hugging Face repo, pinned to the published commit so a later upload can never change this page.
export const HF_MODELS = "https://huggingface.co/ampixa/talkinghead/resolve/4e02c982dae1924c907ea22ecd2d7fe7f1b79e3a/";
const CACHE = "ampixa-talkinghead-4e02c98";  // Cache Storage: HF's CDN links are signed and change, so cache by our URL
// warp needs NCHW (ORT WebGPU has no NHWC 3D pooling); appearance is ~3x faster in NCHW; the rest are faster in NHWC
const NCHW = new Set(["warp", "appearance"]);
// outputs that stay on the GPU and feed another network directly
const GPU_OUT = {appearance: ["f_s"], warp: ["feat"]};

export function checkBrowser() {
  const missing = [];
  if (!("gpu" in navigator)) missing.push("WebGPU");
  if (typeof VideoEncoder === "undefined") missing.push("WebCodecs");
  if (typeof WebAssembly.Suspending === "undefined") missing.push("JSPI (WebAssembly stack switching)");
  return missing;
}

export class Engine {
  // base: where engine.js's py/ files live; models: where web/*.onnx and common/* live (default: the HF repo)
  constructor({base = new URL(".", import.meta.url).href, models = HF_MODELS, onStatus = () => {}, onDownload = () => {}} = {}) {
    this.base = base;
    this.models = models;
    this.status = onStatus;
    this.download = onDownload;  // (bytesDone, bytesTotal) while the model files download
    this.sessions = new Map();
    this.timings = {};
  }

  url(path) { return new URL(path, this.base).href; }

  async #fetch(path) {
    const r = await fetch(this.url(path));
    if (!r.ok) throw new Error(`could not download ${path}: HTTP ${r.status}`);
    return r;
  }

  async #fetchBytes(path) { return (await this.#fetch(path)).arrayBuffer(); }

  // a model file from `models`, through Cache Storage; reports bytes to onDownload
  async #model(rel) {
    const url = new URL(rel, this.models).href;
    let cache = null;
    try { cache = await caches.open(CACHE); } catch (e) { console.warn("Cache Storage unavailable; models will download every visit", e); }
    const hit = cache && await cache.match(url);
    if (hit) { this.#got(rel, 0, 0, true); return hit.arrayBuffer(); }
    const r = await fetch(url);
    if (!r.ok) throw new Error(`could not download ${rel}: HTTP ${r.status}`);
    const total = +r.headers.get("content-length") || 0, parts = [];
    const reader = r.body.getReader();
    let done = 0;
    for (;;) {
      const {done: end, value} = await reader.read();
      if (end) break;
      parts.push(value);
      done += value.length;
      this.#got(rel, done, total, false);
    }
    const buf = await new Blob(parts).arrayBuffer();
    if (cache) {
      try { await cache.put(url, new Response(buf.slice(0), {headers: {"content-type": "application/octet-stream"}})); }
      catch (e) { console.warn(`could not cache ${rel} (storage full?)`, e); }
    }
    return buf;
  }

  #got(rel, done, total, cached) {
    this.progress ??= {};
    this.progress[rel] = {done, total, cached};
    const all = Object.values(this.progress);
    this.download(all.reduce((a, p) => a + p.done, 0), all.reduce((a, p) => a + p.total, 0), all.every((p) => p.cached));
  }
  async #fetchText(path) { return (await this.#fetch(path)).text(); }
  async #fetchJSON(path) { return (await this.#fetch(path)).json(); }

  async init() {
    const missing = checkBrowser();
    if (missing.length) throw new Error(`this browser lacks ${missing.join(", ")}; use a recent Chrome or Edge`);
    if (!(await navigator.gpu.requestAdapter())) throw new Error("WebGPU is present but no GPU adapter is available");
    this.status("loading Python runtime");
    const t0 = performance.now();
    const [py, landmarker] = await Promise.all([this.#initPython(), this.#initLandmarker()]);
    this.py = py;
    this.landmarker = landmarker;
    globalThis.thNet = (name, feeds) => this.#run(name, feeds);
    globalThis.thAppearance = (img256) => this.#appearance(img256);
    globalThis.thMesh = (rgb, w, h) => this.#mesh(rgb, w, h);
    this.status("loading models");
    const names = ["motion_extractor", "appearance", "hubert_body", "hubert_out", "lmdm", "stitch", "warp", "decoder"];
    const bytes = await Promise.all(names.map((n) => this.#model(`web/${n}.onnx`)));
    for (let i = 0; i < names.length; i++) {
      this.status(`preparing model ${i + 1} / ${names.length}`);
      await this.#session(names[i], bytes[i]);
    }
    this.timings.init_s = (performance.now() - t0) / 1000;
  }

  async #initPython() {
    const py = await loadPyodide({indexURL: "https://cdn.jsdelivr.net/pyodide/v0.29.0/full/"});
    await py.loadPackage(["numpy", "opencv-python"]);
    const manifest = await this.#fetchJSON("py/pkg/manifest.json");
    const home = "/home/pyodide";
    const files = [...Object.keys(manifest.files).map((f) => [`py/pkg/${f}`, `${home}/${f}`]), ["py/web_avatar.py", `${home}/web_avatar.py`]];
    await Promise.all(files.map(async ([src, dst]) => {
      const bytes = new Uint8Array(await this.#fetchBytes(src));
      py.FS.mkdirTree(dst.slice(0, dst.lastIndexOf("/")));
      py.FS.writeFile(dst, bytes);
    }));
    const wa = py.pyimport("web_avatar");
    const [meta, npz] = await Promise.all([this.#model("common/defaults.json").then((b) => new TextDecoder().decode(b)),
                                           this.#model("common/defaults.npz")]);
    this.kw = wa.load_defaults(meta, new Uint8Array(npz));
    this.wa = wa;
    this.packageRevision = manifest.package_revision;
    return py;
  }

  async #initLandmarker() {
    const fileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm");
    // CPU delegate: closest to the Python package's MediaPipe (also CPU)
    return FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {modelAssetBuffer: new Uint8Array(await this.#model("common/face_landmarker.task")), delegate: "CPU"},
      runningMode: "IMAGE", numFaces: 1, outputFaceBlendshapes: false, outputFacialTransformationMatrixes: false,
    });
  }

  async #session(name, preloaded = null) {
    if (!this.sessions.has(name)) {
      const opts = {executionProviders: [{name: "webgpu", preferredLayout: NCHW.has(name) ? "NCHW" : "NHWC"}]};
      if (GPU_OUT[name]) opts.preferredOutputLocation = Object.fromEntries(GPU_OUT[name].map((k) => [k, "gpu-buffer"]));
      const bytes = preloaded || await this.#model(`web/${name}.onnx`);
      try {
        this.sessions.set(name, await ort.InferenceSession.create(new Uint8Array(bytes), opts));
      } catch (e) {
        throw new Error(`could not load model ${name}: ${e.message || e}`);
      }
    }
    return this.sessions.get(name);
  }

  // Python -> JS bridge: feeds {name: {data: TypedArray, shape}} -> {name: {data, shape}} (CPU copies)
  async #run(name, feeds) {
    const sess = await this.#session(name);
    const inputs = {};
    for (const [k, v] of Object.entries(feeds)) {
      const data = v.data, shape = Array.from(v.shape);
      const type = data instanceof BigInt64Array ? "int64" : data instanceof Float32Array ? "float32" : null;
      if (!type) throw new Error(`${name}.${k}: unsupported input array ${data && data.constructor.name}`);
      inputs[k] = new ort.Tensor(type, data, shape);
    }
    const out = await sess.run(inputs);
    const res = {};
    for (const [k, t] of Object.entries(out)) {
      res[k] = {data: t.location === "cpu" ? t.data : await t.getData(true), shape: t.dims};
    }
    return res;
  }

  async #appearance(img256) {
    const sess = await this.#session("appearance");
    if (this.fS) this.fS.dispose();
    const out = await sess.run({img256: new ort.Tensor("float32", new Float32Array(img256), [1, 3, 256, 256])});
    this.fS = out.f_s;  // stays on the GPU; fed to the warp every frame
  }

  #mesh(rgb, w, h) {
    const src = rgb, rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0, j = 0; i < w * h; i++, j += 3) {
      rgba[4 * i] = src[j]; rgba[4 * i + 1] = src[j + 1]; rgba[4 * i + 2] = src[j + 2]; rgba[4 * i + 3] = 255;
    }
    const res = this.landmarker.detect(new ImageData(rgba, w, h));
    if (!res.faceLandmarks || !res.faceLandmarks.length) return null;
    const lm = res.faceLandmarks[0], arr = new Float32Array(lm.length * 3);
    lm.forEach((p, i) => { arr[3 * i] = p.x; arr[3 * i + 1] = p.y; arr[3 * i + 2] = p.z; });
    return arr;
  }

  // ---- inputs ----
  async decodePhoto(file) {
    // raw decoded pixels, EXIF orientation applied (cv2.imread does the same), no colour conversion
    const bmp = await createImageBitmap(file, {colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image"});
    const canvas = new OffscreenCanvas(bmp.width, bmp.height), ctx = canvas.getContext("2d");
    ctx.drawImage(bmp, 0, 0);
    const {data} = ctx.getImageData(0, 0, bmp.width, bmp.height);
    const rgb = new Uint8Array(bmp.width * bmp.height * 3);
    for (let i = 0, j = 0; i < data.length; i += 4, j += 3) { rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2]; }
    return {rgb, width: bmp.width, height: bmp.height};
  }

  async decodeAudio(file) {
    const ctx = new AudioContext({sampleRate: 48000});
    let buf;
    try {
      buf = await ctx.decodeAudioData(await file.arrayBuffer());
    } catch (e) {
      throw new Error(`could not decode the audio file: ${e.message || e}`);
    } finally {
      await ctx.close();
    }
    if (!buf.length) throw new Error("the audio file contains no samples");
    // 16 kHz mono for the models (Web Audio downmixes stereo as 0.5 * (L + R), as librosa's mono mean)
    const off = new OfflineAudioContext(1, Math.ceil(buf.duration * SR), SR);
    const src = off.createBufferSource();
    src.buffer = buf;
    src.connect(off.destination);
    src.start();
    const mono16k = (await off.startRendering()).getChannelData(0);
    return {original: buf, mono16k};
  }

  // ---- the pipeline ----
  async register(photoFile) {
    const t0 = performance.now();
    this.status("finding the face");
    const {rgb, width, height} = await this.decodePhoto(photoFile);
    const img = this.wa.array(rgb, "uint8", [height, width, 3]);
    if (this.avatar) this.avatar.destroy();
    try {
      this.avatar = await this.wa.WebAvatar.callPromising(img, this.kw);
    } catch (e) {
      throw new Error(pyError(e));
    } finally {
      img.destroy();
    }
    const [bytes, w, h] = this.avatar.image().toJs();
    this.photo = {rgb: bytes, width: w, height: h};
    this.maps = this.avatar.putback_maps();  // already a JS object (to_js in Python)
    this.timings.register_s = (performance.now() - t0) / 1000;
  }

  async speak(audioFile, {emotion = null, headMotion = 1.0, seed = 1, onFrame = () => {}} = {}) {
    if (!this.avatar) throw new Error("register a photo first");
    const t0 = performance.now();
    this.status("reading the audio");
    const {original, mono16k} = await this.decodeAudio(audioFile);
    this.status("planning the motion");
    let plan;
    try {
      const wav = this.wa.array(mono16k, "float32", [mono16k.length]);
      const kwargs = {wav, head_motion: headMotion, seed};
      if (emotion != null) kwargs.emotion = emotion;  // JS null would arrive as jsnull, not None
      plan = await this.avatar.plan.callPromisingKwargs(kwargs);  // JS object
      wav.destroy();
    } catch (e) {
      throw new Error(pyError(e));
    }
    this.debug = {mono16k, plan};  // for test.html diagnostics
    const t1 = performance.now();
    const blob = await this.#render(plan, original, onFrame);
    const t2 = performance.now();
    this.timings.speak = {frames: plan.n, audio_motion_s: (t1 - t0) / 1000, render_s: (t2 - t1) / 1000,
                          ms_per_frame: (t2 - t1) / plan.n, clip_s: plan.n / FPS};
    return blob;
  }

  async #render(plan, audio, onFrame) {
    const {width: W, height: H, rgb} = this.photo;
    const frame = new Uint8ClampedArray(W * H * 4);
    for (let i = 0, j = 0; i < W * H; i++, j += 3) {
      frame[4 * i] = rgb[j]; frame[4 * i + 1] = rgb[j + 1]; frame[4 * i + 2] = rgb[j + 2]; frame[4 * i + 3] = 255;
    }
    const {muxer, video, audioEnc, done, check} = await this.#encoders(W, H, audio);
    const warp = await this.#session("warp"), decoder = await this.#session("decoder");
    const kpS = plan.kp_s, kpD = plan.kp_d;
    try {
      for (let i = 0; i < plan.n; i++) {
        this.status(`rendering frame ${i + 1} / ${plan.n}`);
        const w = await warp.run({f_s: this.fS, kp_s: new ort.Tensor("float32", kpS.slice(i * 63, i * 63 + 63), [1, 21, 3]),
                                  kp_d: new ort.Tensor("float32", kpD.slice(i * 63, i * 63 + 63), [1, 21, 3])});
        const d = await decoder.run({feat: w.feat});
        w.feat.dispose();
        pasteBack(frame, rgb, W, d.img.data, this.maps);
        const vf = new VideoFrame(frame, {format: "RGBA", codedWidth: W, codedHeight: H, timestamp: Math.round(i * 1e6 / FPS), duration: Math.round(1e6 / FPS)});
        video.encode(vf, {keyFrame: i % (2 * FPS) === 0});
        vf.close();
        while (video.encodeQueueSize > 8) await new Promise((r) => setTimeout(r, 1));
        check();
        onFrame(i, plan.n);
        await new Promise((r) => setTimeout(r, 0));  // let the page repaint progress
      }
      await video.flush();
      await encodeAudio(audioEnc, audio);
      await audioEnc.flush();
      check();
      muxer.finalize();
    } finally {
      if (video.state !== "closed") video.close();
      if (audioEnc.state !== "closed") audioEnc.close();
    }
    return new Blob([done()], {type: "video/mp4"});
  }

  async #encoders(W, H, audio) {
    let vcfg = null;
    for (const codec of ["avc1.640033", "avc1.4d0033", "avc1.42003e"]) {
      const cfg = {codec, width: W, height: H, bitrate: 8e6, framerate: FPS, avc: {format: "avc"}};
      if ((await VideoEncoder.isConfigSupported(cfg)).supported) { vcfg = cfg; break; }
    }
    if (!vcfg) throw new Error(`this browser cannot encode H.264 at ${W}x${H}`);
    let acfg = null, acodec = null;
    for (const [codec, mux] of [["mp4a.40.2", "aac"], ["opus", "opus"]]) {
      const cfg = {codec, sampleRate: audio.sampleRate, numberOfChannels: audio.numberOfChannels, bitrate: 128000};
      if ((await AudioEncoder.isConfigSupported(cfg)).supported) { acfg = cfg; acodec = mux; break; }
    }
    if (!acfg) throw new Error("this browser cannot encode AAC or Opus audio");
    const target = new ArrayBufferTarget();
    const muxer = new Muxer({target, fastStart: "in-memory", firstTimestampBehavior: "offset",
                             video: {codec: "avc", width: W, height: H},
                             audio: {codec: acodec, sampleRate: audio.sampleRate, numberOfChannels: audio.numberOfChannels}});
    const state = {error: null};
    const fail = (what) => (e) => { state.error ??= new Error(`${what} encoder failed: ${e.message || e}`); };
    const video = new VideoEncoder({output: (c, m) => muxer.addVideoChunk(c, m), error: fail("video")});
    video.configure(vcfg);
    const audioEnc = new AudioEncoder({output: (c, m) => muxer.addAudioChunk(c, m), error: fail("audio")});
    audioEnc.configure(acfg);
    return {muxer, video, audioEnc, done: () => target.buffer, check: () => { if (state.error) throw state.error; }};
  }
}

// _compositor.PutBack.__call__ for a float render: cv2.remap(INTER_LINEAR, BORDER_CONSTANT) with OpenCV's
// fixed-point maps (integer source pixel in map1, 5-bit fractions in map2), then mask * warped + (1 - mask) * base,
// clipped and truncated to uint8. `img` is the decoder output [1, 3, 512, 512] in [0, 1] (x255 as the compositor).
function pasteBack(frame, base, W, img, {roi: [x0, x1, y0, y1], mask, map1, map2}) {
  const S = 512, P = S * S;
  const px = (c, x, y) => (x < 0 || y < 0 || x >= S || y >= S) ? 0 : Math.min(Math.max(img[c * P + y * S + x], 0), 1) * 255;
  for (let y = y0, k = 0; y < y1; y++) {
    for (let x = x0; x < x1; x++, k++) {
      const m = mask[k];
      if (m === 0) continue;  // frame already holds the photo there
      const sx = map1[2 * k], sy = map1[2 * k + 1], f = map2[k];
      const ax = (f & 31) / 32, ay = (f >> 5) / 32;
      const o = 4 * (y * W + x);
      for (let c = 0; c < 3; c++) {
        const v = (1 - ay) * ((1 - ax) * px(c, sx, sy) + ax * px(c, sx + 1, sy)) + ay * ((1 - ax) * px(c, sx, sy + 1) + ax * px(c, sx + 1, sy + 1));
        frame[o + c] = Math.trunc(Math.min(Math.max(m * v + (1 - m) * base[3 * (y * W + x) + c], 0), 255));
      }
    }
  }
}

async function encodeAudio(enc, buf) {
  const ch = buf.numberOfChannels, step = 4096;
  for (let s = 0; s < buf.length; s += step) {
    const n = Math.min(step, buf.length - s), data = new Float32Array(n * ch);
    for (let c = 0; c < ch; c++) data.set(buf.getChannelData(c).subarray(s, s + n), c * n);
    const ad = new AudioData({format: "f32-planar", sampleRate: buf.sampleRate, numberOfFrames: n, numberOfChannels: ch,
                              timestamp: Math.round(s * 1e6 / buf.sampleRate), data});
    enc.encode(ad);
    ad.close();
  }
}

function pyError(e) {
  // a PythonError's message ends with the Python exception line; show that, keep the traceback in the console
  console.error(e);
  const lines = String(e.message || e).trim().split("\n");
  return lines[lines.length - 1];
}
