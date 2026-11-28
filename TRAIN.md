# How talkinghead was trained

talkinghead distils [Ditto](https://github.com/antgroup/ditto-talkinghead)'s audio encoder, motion generator and warp.
The real-time renderer also uses a pruned decoder. Both tiers retain Ditto's appearance-extraction, motion-extraction
and stitching weights. The full renderer keeps Ditto's original decoder.

This recipe records the targets, settings and evaluation results that survive. The training scripts are absent from
this repository. The exact speech and portrait manifests are missing, including the per-image portrait licences.

```
1. audio encoder   HuBERT-large 315.4M  ->  18.1M      matches the teacher's audio features
2. motion model    47.8M, 100 passes    ->  19.4M, 1   matches the teacher's motion for the same audio
3. warp            45.5M                ->  12.7M      matches the teacher's warped features
4. renderer        full:      student warp + original decoder (55.4M)
                   real time: student warp at half-res motion + 2x-pruned decoder (15.5M), lip-sync loss
5. gate            seven-case comparison with the teacher, plus visual review (see decisions below)
```

## Before you start

**Teacher weights:** the original Ditto PyTorch checkpoints, about 2.2 GB, from Hugging Face
[`digital-avatar/ditto-talkinghead`](https://huggingface.co/digital-avatar/ditto-talkinghead).

**Data** (open licences only):

| what | used for | licence |
|---|---|---|
| LibriSpeech train-clean-100 (English) | audio encoder, motion model | CC BY 4.0 |
| OpenSLR 54 (Nepali) | audio encoder, motion model | CC BY-SA 4.0 |
| FLEURS ne_np / en_us train | added to the speech pool later (see the note in step 1) | CC BY 4.0 |
| 2,495 portraits from Wikimedia Commons (+50 for validation) | warp, renderer | chosen as Creative Commons; the per-image list was not kept |

A scraped TTS set with no consent record was excluded. The evaluation sets (OpenSLR 43 and 83, HDTF) were never used for
training.

**Hardware used:**
- one NVIDIA L40S (shared) for the audio encoder;
- one RTX 4090 (shared cloud GPU) for everything else;
- Apple M4 Pro and M3 Pro for evaluation renders and the Core ML export.

## Step 1: audio encoder

The original uses HuBERT-large (315.4M parameters) to turn 16 kHz audio into one 1024-dim feature vector per video frame.

1. **Make the targets.** Run the teacher on every training clip and save its features. Use the same streaming output
   that the motion model consumes, in fp32 with TF32 off. TF32 on changed the features enough to be rejected (minimum
   cosine 0.9977 vs 1.000000). Stored as fp16, the targets take about 183 MB per hour of audio.
2. **Build the student.**
   - A convolutional front end (50 frames/s) feeds a 4-layer transformer: d 512, feed-forward 2048.
   - Attention is local: 20 frames back and 4 ahead.
   - Pairs of frames are averaged to reach 25 frames/s, then LayerNorm + Linear map to 1024 dims.
   - Total 18.1M parameters.
3. **Train.**

   | setting | value |
   |---|---|
   | data used by the shipped run | manifest v3, 45,108 training and 1,330 validation utterances |
   | loss | L1 + (1 - cosine), masked to valid frames |
   | batch | 32 crops of 100 frames |
   | learning rate | 5e-4, cosine, 2k warm-up steps; front end frozen for the first 2k steps |
   | steps | 50k planned; the shipped checkpoint is step 20,000 |

   Manifest **v2** had 30.08 h of Nepali from 408 training speakers and 30.09 h of English from 229,
   with 1.05 h per language held out by speaker. The exact composition of **v3**, including its language and
   speaker breakdown and whether it included FLEURS, is unknown.
4. **Result:** cosine similarity to the teacher on held-out speakers: 0.979 Nepali, 0.956 English.
5. **Gate:** passed (mean change in lip-sync score -0.03; see step 5).

## Step 2: motion model

The original motion model is a diffusion transformer (47.8M). It turns audio features into head and lip motion in
80-frame windows. Its 50 DDIM steps each use two guidance passes, for 100 network passes per window.

1. **Make the targets.** Run the teacher's full sampler on 29.5 h of speech (1 h held out by speaker). For every window,
   save the starting noise, the conditioning (audio features, source keypoints, emotion and eye state) and the
   teacher's final output. That gives 48,371 training windows. Windows start every 70 frames (80 with 10 overlapping).
2. **Build the student.**
   - The same network with 2 of the teacher's 8 layers, initialised from teacher layers 0 and 4.
   - It takes the initial noisy input at t = 999 and predicts the final motion in one pass.
   - Total 19.4M parameters.
3. **Train.** L1 on the predicted motion, with the 6 mouth dimensions weighted 4×. Batch 64, learning rate 2e-4,
   30k steps.
4. **Emotion fine-tune.** Train L2 for 10k more steps at learning rate 1e-4 on 64,608 training windows in total.
   These combine the template windows with random-emotion windows generated from 10 h of audio (6,464 utterances).
   Without this fine-tune the student follows the emotion control only weakly.
5. **Result:** the emotion control reaches 70–95% of the teacher's effect, up from 40–80%. The student predicts the
   average motion, so it is slightly smoother than any single teacher sample.
6. **Seven-case gate.** Before emotion fine-tuning, L2 with student audio features passed (mean +0.158 LSE-C,
   lower 95% bound −0.151). With the same audio student, the fast warp and the original decoder, L2_emo scored
   −0.011 (lower bound −0.264), missing the −0.25 threshold by 0.014. The release switched to L2_emo for its
   emotion controls. Two other motion students also missed the gate:
   - 1 layer: -0.14.
   - A narrower student trained from scratch: -0.74. Starting from the teacher's layers mattered more than size.

## Step 3: warp

The warp network moves the photo's 3D features to match each frame's keypoints (45.5M).

1. **Training pairs are made on the fly.** Take a training portrait and a saved motion window from step 2. Turn them
   into keypoints, run the teacher warp, and use its output as the target.
2. **Build the student.** Remove the deepest level of the motion network (1024 channels), starting from the teacher's
   remaining weights. Shrink the mask convolution from 7×7×7 to 3×3×3 (centre crop of the teacher's kernel). That
   one convolution was two thirds of the warp's run time. Total 12.7M parameters.
3. **Train.** L1 on the warped features + L1 on the image the frozen original decoder makes from them. Batch 2 faces × 4
   frames, learning rate 2e-4, 15k steps.
   - **Freeze the teacher's BatchNorm statistics.** Letting them update stalled training at about 25 dB; frozen, it
     reached 34.7 dB after 1k steps.
4. **Result:** 37.9 dB against the teacher on held-out faces.
5. **Gate.** The stack with student audio features, pre-emotion L2 and the original decoder passed
   (mean +0.009, lower bound −0.241).

## Step 4: renderer

**Full-quality renderer:** the step 3 warp + the original decoder, unchanged. This is `full/` in the weights.

**Real-time renderer** (`coreml/`, `onnx/`, `realtime/`):
1. **Half-resolution motion.** Run the warp's motion field at 32×32 instead of 64×64 and upsample it. This adds no
   parameters.
2. **Prune the decoder to half width.**
   - Fold spectral norm into the weights first.
   - Keep channels by L1 weight magnitude: one set for the residual stream, one per block and one per SPADE layer.
   - Widths become: middle 256, first upsample 128, output 32, SPADE hidden 64. Total 15.5M parameters, down from 55.4M.
   - Pruned and untrained, it is only 6.2 dB against the teacher, so it must be fine-tuned.
3. **Fine-tune warp and decoder together.**
   - Loss: mouth-weighted L1 (×10 inside the mouth box) + image-gradient L1 + VGG perceptual loss (×0.05).
   - The slim512 precursor started at learning rate 1e-4 with 30k steps planned. It ran out of GPU memory at
     about 15.1k. Training resumed as slim512b from the 14k checkpoint at 5e-5 for 16k more steps.
   - Result: 31.1 dB overall, 30.4 dB on the mouth.
4. **Add a lip-sync loss.**
   - Train on 5 consecutive frames per face.
   - Add 1 - cosine between frozen SyncNet's lip embedding of the student frames and of the teacher frames, weight 0.5.
   - Learning rate 5e-5, 12k steps.
   - The checkpoint is chosen on mouth PSNR.
5. **Gate:** **failed** (mean −0.512, lower bound −0.774). The owner accepted this real-time renderer after visual review.
   - Before the lip-sync loss it was -0.69. Weight 2.0 reached -0.41, but that version lost lip sync on a small-face
     photo and was not shipped.
   - Shrinking the decoder by depth instead (fewer blocks) failed at every size tried.

## Step 5: the gate

The team compared candidate stacks with the original pipeline. Work continued after some candidates missed the
numerical threshold. The release decisions for L2_emo and the real-time renderer are recorded in steps 2 and 4.

1. **Render** 7 face × clip cases, Nepali and English, with seed 1. Five of the cases use a private portrait that is not
   published.
2. **Score** each render with SyncNet lip-sync confidence (LSE-C).
3. **Measure the noise floor.** Render the original with 3 seeds; its spread is 0.03–0.29 per case, 0.13 on average.
4. **Compute** the student's score minus the original's 3-seed mean, per case, and the mean over the 7 cases with a
   95% confidence interval.
5. **Pass** if the lower bound of that interval is above -0.25, and the owner's side-by-side review agrees.

**Limits of this gate:**
- It is small: 7 cases and one seed.
- The -0.25 margin was set after seeing the first stage's results.
- The review was not blind.
- The renderer gates in step 4 used the original audio encoder's features, not the step 1 student's.

A full benchmark of the shipped combination is still to be done.
