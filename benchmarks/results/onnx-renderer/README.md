# Renderer qualification, November 2026

The comparison starts at Ampixa/talkinghead commit `41fa7b667e98abe4f0e3a900c714d39d276cb240`.
Weights come from `ampixa/talkinghead@4b65dd2b5df7c69264302a086d09dd999f26a185`. Each gate uses seed 1,
face04, face15, face06 and Mona Lisa with both nepali_male_1 and english_female_2. Every decoded frame
must reach 40 dB against the reference, the mean SyncNet LSE-C delta must reach −0.1, and every clip delta
must reach −0.3. A missing case or recovered backend cannot qualify a renderer. Core ML and TensorRT must
also preserve their render-loop speed. The owner fixed these criteria before the runs.

The network probes time warp through decoder with host inputs and outputs. The first pass warms the session.
The render-loop measurements come from `Avatar.speak()` and include stitching, rendering and submission to
the compositor. The two timings have different boundaries. The CPU precision diagnostic compares full
512 × 512 crops on a deterministic random input. Qualification uses decoded videos and the original audio.

To reproduce a comparison, put a clean baseline checkout next to the candidate. Supply the published weights
or let each checkout fetch them. The following example uses the M4 Pro's stock Core ML reference and an
explicit CPU-only ONNX candidate.

```sh
python benchmarks/e2e_onnx_gate.py \
  --reference-root ../talkinghead-baseline --reference-revision 41fa7b667e98abe4f0e3a900c714d39d276cb240 \
  --reference-backend onnx --reference-expect coreml \
  --candidate-renderer onnx-cpu --candidate-backend onnx --candidate-expect onnx-cpu \
  --monalisa ~/github/ditto/runs/showcase/faces/monalisa.jpg \
  --output-dir videos --output-json frames.json
python benchmarks/syncnet_onnx_gate.py --e2e-report frames.json --video-dir videos --output sync.json \
  --python ~/github/ditto/.venv/bin/python --scorer ~/github/ditto/tools/syncnet_score.py
```

Renderer qualification checks both Git source trees, the frozen reference commit and the actual backend of each worker. The frame report records SHA-256 for both encoded MP4s and checks them again after decoding. The SyncNet helper checks both digests before and after scoring and includes them in its output. A report from an older gate without MP4 digests must be regenerated for a new qualification. Use `--same-checkout-networks` for the original small-network comparison.

On Windows the native reference uses torch small networks and TensorRT. Use `--candidate-provider-dir .ort-cuda` to
load the CUDA wheel only in the candidate worker.

## Measurement inventory

`network-probes.json` records individual host-to-host inference times, ORT versions, thread counts, source
graph hashes, frame-level precision diagnostics, and the exploratory full-model CPU export. Expanded fp32,
converted fp16 and dynamic QUInt8 convolution graphs were generated with the procedure in
`benchmarks/renderer_precision.py`. A second export reproduced all six graph hashes. The published
`web/*.onnx` renderer graphs store many weights in fp16 and cast them to fp32 for inference.

The raw timer list begins with warm-up. The precision sweep used six CPU threads, seed 0, one batch-one
source feature volume, and two runs of each format in reversed order. Synthetic crop PSNR is relative to the
expanded fp32 version. The local full-model export used the stock `TorchRenderer("full", "cpu")`, PyTorch
2.14.1, `torch.onnx.export(..., opset_version=20, dynamo=False)` on each subnetwork and three CPU threads.

## Provenance and retention

Codex session `/root`, job `8cfc2354`, collected these measurements on 2026-11-29 UTC in the
`onnx-renderer` worktree on mbp2 and in owner-authorized disposable workspaces on Windows, k2 and the GTX 1650 host.
The original source checkout was `~/github/talkinghead-wt/onnx-renderer`. The local scratch directory
was `~/.claude/jobs/8cfc2354/tmp/codex/onnx-renderer_scratch`. The Windows path was
`~/tmp/onnx-renderer-41fa7b6`. The GTX 1650 measurements used `/tmp/th-ort-1650-1oYWmA` on cdjk during idle intervals. A guard polled for competing CUDA processes and stopped its own process group when another workload appeared. Reproduction requires the source revision and input files identified above,
the graph checksums and wheel versions in the JSON, and Ditto's SyncNet weights and detector.

The release decision for ORT optional providers is the current consumer. The benchmark records are
reference material owned by the talkinghead maintainers (cdjk). Last review 2026-11-29 UTC, next review
2026-12-06. Retain the compact results while this branch or its measurements inform a release.
Remove them when a versioned replacement covers these device, quality and fallback decisions.
The metrics and report are not on Hugging Face. The original weights are on Hugging Face at the pinned
revision. Source and original benchmark tooling use the project licence. The source images/audio retain
the terms in `examples/ATTRIBUTION.md`; this directory redistributes neither input media nor generated video.

The standalone review is `index.html`. It includes the case matrix, the two test orders for CPU formats
and native timing repeats. `gates.json` contains each successful worker’s actual backend, frame count,
render-loop time, decoded PSNR and, when available, paired SyncNet outputs. Its timestamp identifies
the snapshot. Partial rows show completed cases only. Kernel counts come from individual ORT profiles
and the separate GPU trace. The first three CUDA gate workers predated automatic per-graph tracing.
The input videos are separate from the retained metrics. The native comparison uses `onnx` as the
historical candidate-side *file label* even when its recorded backend is Core ML or TensorRT.

## Retained files

| File | Role |
|---|---|
| `README.md` | Fixed protocol, reproduction, source identity, coverage and retention record. |
| `index.html` | Standalone review with speed, image and sync tables, individual clips and failure diagnostics. Open directly in a browser. |
| `gates.json` | Per-clip measurements, backend attempts, hardware, source and input hashes, paired controls, full-model conversions and recovery outcomes. |
| `network-probes.json` | Raw warp and decoder probe samples, provider and thread settings, format hashes and precision comparisons. |
| `audit.txt` | Independent Codex findings, the disposition of earlier findings and the merge verdict. |
| `retention.json` | Per-host cleanup paths, reasons, clip digests, measured storage and checksums of the retained evidence. |

Git preserves these files on the `onnx-renderer` branch of `Ampixa/talkinghead`. Use the corresponding Git revision to restore the compact evidence. Exact discarded video bitstreams, temporary worker state and wall-clock conditions cannot be restored. A Git file blob or model checksum identifies bytes and does not contain the deleted artifact.

## Deviations

- The CPU-only reference on the M4 Pro disabled Apple detection and forced PyTorch CPU before face registration. The worker asserted main's full renderer and PyTorch small networks. A separate comparison kept normal Core ML selection on the same host. On k2 the reference used stock Core ML and the candidate used four ORT CPU threads. Work ran one clip at a time with pauses on the live host.
- Windows scored k2 videos after direct transfer and SHA-256 verification. It used a byte-identical copy of `~/github/ditto/tools/syncnet_score.py` (SHA-256 `e00a0f3679606aa3ee9c184ae902b8c7a7519af5c8c80c4df2b8f00a30bd882d`). SyncNet weights have SHA-256 `961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442`. The face detector has SHA-256 `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`.
- The first Windows suites reused the existing TensorRT environment, including its OpenCV 5.1 installation outside the package's declared range. DirectML needed graph fusion disabled after the original configuration hung the device. Shared-host memory pressure interrupted CPU workers. Only completed target-provider videos with the expected length enter the gate.
- The full CPU reference and published ORT renderer have different capacities. The eight-case gate measures this difference. Expanded fp32, converted fp16 and dynamic QUInt8 additionally received a synthetic-crop comparison and an actual 213-frame face04/Nepali clip. The full-model ONNX export is a separate experiment with locally generated graphs.
- The first timing series ran under contention. Paired four-process repeats are reported in execution order, including slower results. Runtime probes include host transfers. Neither runtime probes nor hardware architecture listings qualify an untested device.
- The first GTX 1650 attempt yielded to another project's training process. Later guarded clips ran during an idle window. No physical Pascal card, AMD GPU, Intel CPU/iGPU or base M1/M2 completed these gates. There was no substitution of another card for Pascal.

To reproduce the full CPU experiment, run `python -m benchmarks.export_full_onnx --out /path/to/new/full-graphs` from the checkout with PyTorch, ONNX and ONNX Runtime installed. The command reads main's public full checkpoints and verifies the combined fp32 graph output against PyTorch. The two output files use the same batch-one interface as `web/warp.onnx` and `web/decoder.onnx`. In a disposable weights directory, provide these two files under `web/`, together with the original small networks in `web/` and original `common/` files. Pass that directory with `--candidate-weights`. Generate alternative formats with `python -m benchmarks.renderer_precision --weights /path/to/disposable-weights --out /path/to/new/formats`. The full decoder needs ONNX Runtime basic constant folding before dynamic convolution quantization. Eighteen convolution filters are computed from checkpoint constants.

The second full-model experiment kept the CPU registration, motion, audio and stitching from stock PyTorch. Only the two renderer graphs ran in ORT. For reproduction, use the full export in a disposable weights directory as above and select `network_backend="torch"` with `renderer="onnx-cpu"`. On Apple silicon, force `renderers.torch_device = lambda *args: "cpu"` before constructing the Avatar to reproduce CPU registration. The benchmark-only full-model selector used in this trial is absent from the public API. The exact input crop and paste-back diagnostics use two frames from Mona Lisa/English. A separate VideoToolbox control re-encoded the same 215 decoded input frames at two input rates.

The torch-free Windows trials used CPython 3.11, ORT DirectML 1.24.4, a Ryzen 5 5600H, and one RTX 3050 Ti laptop GPU (PCI 10DE:25E0) with Windows driver 32.0.16.1062. The explicit, automatic and injected-failure trials used the same published graphs. Frozen main raised a missing PyTorch dependency during face registration in that install, so the independent video control uses frozen main with working TensorRT on the same laptop. All automatic trials constructed `Avatar(photo)` without renderer environment overrides. The injected failure occurred on the first real frame after successful DirectML benchmarking.

On the GTX 1650 the canonical scorer exited with `ValueError: no face detected in frame 0` on frozen main. The ORT CUDA candidate scored 4.63949 LSE-C. A paired delta cannot be computed. The next clip yielded when training resumed, so seven pairs are unavailable. Every decoded frame of the completed pair missed 40 dB. The bitstream SHA-256 values and the independent decode were verified on Windows before the GTX workspace was removed.

The versioned precision converter reproduced all twelve measured graph hashes (two models × three formats × two source capacities). See `reproduced_precision_graphs` in `gates.json`. The final M4 Pro native repeat used the normal constructor with the hardware selector in place. The four face04/Nepali render-loop timings were 32.9, 32.4, 32.2 and 32.2 ms/frame in main, branch, branch, main order. All 213 decoded frames matched throughout.

For the final Windows automatic trials, setuptools 84.2.1 produced a wheel from the staged selector. All 34 production Python files in the wheel matched the tested source tree. The wheel and the installed site-packages tree were hashed again on Windows. The workers asserted the site-packages import path and recorded `installed_wheel` for every accepted clip. The exact wheel hash describes the tested build. Rebuilding with updated documentation or ZIP timestamps can change the wheel digest while preserving every runtime source file.

The paired encoder diagnostic reused each real Mona Lisa motion input for both full renderers, converted each output crop to fp16 as the production compositor does, and applied the same paste-back. Both the original VideoToolbox writer and the stock non-Apple libx264/CRF18 settings received each RGB frame. Across the Nepali and English clips, respectively, minimum pasted RGB PSNR was 94.14 and 94.21 dB. VideoToolbox yielded 37.73 and 32.97 dB, and libx264 yielded 43.88 and 43.69 dB. These comparisons localize a codec-sensitive discrepancy. The original decoded-video gate still failed. The two diagnostics do not qualify a non-Apple CPU deployment.

The eight-case Windows comparison without TensorRT used a separate PyTorch 2.5.1+cu121 environment. Package discovery confirmed no TensorRT distribution or importable module. The task-owned environment reused the original PyTorch files through local hardlinks. Main chose PyTorch CUDA, while the branch was explicitly configured with `AMPIXA_TH_ORT_FALLBACK=directml`. The candidate worker asserted that it used ONNX small networks and never initialized a PyTorch CUDA context. Its videos were also compared to the outputs of the torch-free installed wheel. The two separate, single-clip diagnostic runs injected an initialization failure into an installed TensorRT renderer. They preserve PyTorch small networks.

The frozen main was selected before the first run. During measurement, upstream main advanced to `485a905`. Changes since the frozen baseline included installation documentation, a CLI, packaging metadata, and a mouth-opening warning during image registration. The renderer, model weights and compositing arithmetic used for these comparisons were unchanged upstream. The branch is held from merge. Rebase and requalify any changed render path before a future merge.

A later independent audit reproduced a transient CIM timeout that kept automatic selection disabled for the life of the process. Commit `c0e5d56` retains only a positive hardware match and checks the active runtime on each selection. The corrected wheel repeats the eight cases in two additional suites. In each process the first constructor sees one injected lookup timeout. A fresh constructor uses the real Windows CPU and adapter query. The DirectML route then renders normally. The CPU route additionally injects the first-real-frame DirectML failure. Cold-wall timing starts with the successful constructor. The original and corrected wheel identities are stored separately in `gates.json`. A score is reused only when the new encoded video matches the SHA-256 of the earlier scored video.

During the corrected-wheel trial, CPU also won the production ranking under GPU load. For face06 with Nepali audio the probes measured 1,748.91 ms on CPU and 1,924.13 ms on DirectML. The automatic CPU render finished all 213 frames at 1,803.8 ms/frame with a 45.09 dB minimum. Its MP4 matched the SHA-256 of the scored CPU control. The DirectML-specific gate rejected it as a wrong-provider sample. `automatic_cpu_under_load` preserves that complete comparison. `strict_provider_deferrals` records later CPU-first probes that deferred a DirectML-specific measurement before rendering. Timings of retries conditional on DirectML ranking first should be read separately from the original uninterrupted installed-wheel series.

The corrected-wheel DirectML suite finished 1,712 frames. Its eight accepted candidate MP4s matched the scored outputs from the earlier installed-wheel qualification byte for byte. The weighted render loop was 806.08 ms/frame across changing GPU load. The first four clips took 110.1–114.3 ms/frame, and the last four took 1,399.4–1,623.5 ms/frame. The CPU recovery repeat completed all eight clips at 1,803.08 ms/frame. Its eight candidate MP4s were byte-identical to the original scored CPU recovery clips. Its minimum was 43.82 dB, with mean/worst Δ LSE-C −0.00371/−0.05867. The two provider-specific retests deferred 6 CPU-first probes before rendering (4 in the DirectML series and 2 in the recovery series).

The final independent CLI audit reproduced all 18 group summaries. Its benchmark-only follow-up verified the video digest change in 356e389. Pre- and post-read hashes detect stale files and persistent changes. If another writer replaces a file and restores it during scoring, the two hashes can still match. Each original hardware worker had its own task-owned output directory. Both complete audit texts are in `audit.txt`.

## Closure inventory

The final cleanup removed the job-specific workspaces on all four hosts. The Windows shared weights and original PyTorch files passed the before-and-after checks. The independently observed increases in free space at final removal were mbp2 1.393 GiB, Windows 2.500 GiB, k2 1.324 GiB, GTX 1650 host 6.774 GiB. Earlier removals have separate entries in the receipt. Exact video bytes and temporary runtime states are no longer restorable from those workspaces.

| Retained file | Bytes | SHA-256 or version record |
|---|---:|---|
| `gates.json` | 335,613 | `02874b9a4a1434d1d2f9398db55ce9ca09c139e497ecf36381ba54a10f81794d` |
| `network-probes.json` | 14,889 | `2918a689f03e623ec5ba71caf5d93eec2044c122ab9517ae3033543a413d8d24` |
| `index.html` | 49,101 | `2df0a4293aa2535e9557b5d24c81166282f292c980b61619c95966507b5e0e1f` |
| `audit.txt` | 15,419 | `bd87ac260f3d4605059c62a0731d8e2847eb105b3ebfbbed6ab41100e61ae258` |
| `retention.json` | 146,789 | `40fa9fc98f16fe712fef12977aa3c5e185cef5b604c711b904e8397cfa2f2b0f` |
| `README.md` | 18,261 | Git records this document’s content and revision. |
