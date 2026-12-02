---
layout: post
title: "Matching audio codec representations without training"
description: "I tested Plato's Key (orthogonal Procrustes plus one global scale) and closed-form Ridge regression across EnCodec, DAC, Mimi, and WavLM. Procrustes transfers intelligible speech. Ridge nearly matches native codec quality."
tags: machine-learning tts audio-codecs speech
---

Hazy Research recently published [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). One orthogonal rotation and one global scalar let one frozen LLM use another LLM's hidden states for factual recall, with no gradient training.

My immediate question was simple. Does this work for neural audio codecs?

If you can rotate continuous latents from Codec A into Codec B's decoder space in closed form, you can swap decoders on a frozen TTS model, mix a fast streaming encoder with a stronger decoder, or test whether two codecs actually preserve the same usable speech information. You don't even have to hunt for paired prompts. Pass the same audio clips through both encoders, and you have exact frame-by-frame pairs.

So I ran the experiment on three public audio codecs (EnCodec 24 kHz, DAC 24 kHz, and Mimi) plus a frozen semantic encoder (WavLM Base Plus).

Short answer: Plato's Key works. It turns random noise into intelligible speech with strong speaker preservation on unseen speakers. Short second answer: plain closed-form Ridge regression beats it on almost every pair, and on `Mimi -> EnCodec` it basically matches EnCodec's own native reconstruction.

![Cross-codec and WavLM transfer WER results and PCA bottleneck sweep](/assets/images/codec-plato-key-results.png)
*Whisper WER (lower is better) on 15 unseen-speaker LibriSpeech test-clean clips across five transfer pairs (left), and a PCA bottleneck sweep on DAC to EnCodec (right). Data: local CPU evaluation on 2026-12-02.*

## The setup

I kept the dataset small enough to run cleanly on a 16-core CPU machine. I took 11.14 minutes of clean English speech from LibriSpeech `test-clean` at 24 kHz and split it by speaker so test voices never appear in the fit set:

- **Fit:** 95 clips
- **Validation:** 16 clips (for frame lag and Ridge regularization)
- **Test:** 15 unseen-speaker clips across 3 speakers (80 seconds total)

I extracted continuous latents from four frozen models:

- **EnCodec 24 kHz** (`facebook/encodec_24khz`): 75 Hz, 128 dims
- **DAC 24 kHz** (`descript/dac_24khz`): 75 Hz, 1024 dims
- **Mimi** (`kyutai/mimi`): 12.5 Hz, 512 dims
- **WavLM Base Plus** (`microsoft/wavlm-base-plus`): 50 Hz, 768 dims (layer 6 and layer 9)

For every codec, I saved both pre-quantizer encoder outputs (`z_e`) and post-quantizer summed embeddings (`z_q`). When frame rates differed, I stacked adjacent frames into one wider vector. Six frames of 75 Hz EnCodec or DAC match one frame of 12.5 Hz Mimi. Four frames of 50 Hz WavLM match one frame of Mimi. Two frames of WavLM match three frames of EnCodec or DAC at 25 Hz.

I also swept frame shifts from -3 to +3 on the validation split to check for causality or receptive-field lag. Zero shift won on every single pair.

## Two closed-form maps, no gradients

Both methods run in seconds on CPU with standard linear algebra. Neither trains a neural network.

Given centered paired training matrices `Z_A` (shape `d_A x N`) and `Z_B` (shape `d_B x N`) with means `mu_A` and `mu_B`:

```python
# 1. Plato's Key: orthogonal Procrustes + one global Frobenius scalar
U, _, Vt = svd(Z_B @ Z_A.T, full_matrices=False)
R = U @ Vt                                         # semi-orthogonal rotation
s = norm(Z_B, "fro") / norm(Z_A, "fro")            # single global scale
z_hat_B = mu_B + s * R @ (z_A - mu_A)

# 2. Closed-form Ridge regression (alpha picked on validation split)
W = (Z_B @ Z_A.T) @ inv(Z_A @ Z_A.T + alpha * I)   # full linear map
z_hat_B = mu_B + W @ (z_A - mu_A)
```

I tested four conditions on every pair:

1. **Procrustes + Scale** (Plato's Key)
2. **Ridge Raw** (best `alpha` from `1e-3` to `1e4` on validation MSE)
3. **Ridge + Scale** (Ridge multiplied by the global Frobenius norm ratio)
4. **Random Orthogonal + Scale** (a random semi-orthogonal matrix with the exact same Frobenius scale, as a lower bound)

Then I decoded the mapped test latents through the target codec's frozen decoder, both directly (`cont`) and after re-quantizing through its RVQ codebooks (`requant`). I scored every clip with `faster-whisper base.en` WER (speech intelligibility), multi-resolution STFT loss (spectral distance to ground truth), and `microsoft/wavlm-base-plus-sv` speaker cosine similarity.

## What happened

First, the upper bounds on the 15 unseen-speaker test clips. Original ground truth audio gets **13.02% WER** with `faster-whisper base.en`. Native self-reconstruction gets **10.94% WER** on EnCodec (`z_e`, continuous), **11.98%** on DAC (`z_e`, continuous), and **12.50%** on Mimi (`z_q`, re-quantized), all with 0.99 speaker similarity.

Now look at the cross-codec and semantic-to-codec transfers on pre-quantizer latents (`z_e`):

| Transfer | Decode | Method | WER | STFT vs GT | Spk Cos |
|---|---|---|---:|---:|---:|
| Mimi -> EnCodec (x6) | cont | Plato's Key | 26.04% | 2.533 | 0.868 |
| Mimi -> EnCodec (x6) | cont | **Ridge Raw** | **11.46%** | **1.623** | **0.951** |
| DAC -> EnCodec (75 Hz) | cont | Plato's Key | 18.75% | 2.392 | 0.829 |
| DAC -> EnCodec (75 Hz) | cont | **Ridge + Scale** | **14.06%** | **1.344** | **0.976** |
| EnCodec -> DAC (75 Hz) | requant | Plato's Key | 25.00% | 3.435 | 0.946 |
| EnCodec -> DAC (75 Hz) | requant | **Ridge Raw** | **19.27%** | **1.654** | **0.932** |
| EnCodec (x6) -> Mimi | requant | Plato's Key | 21.88% | 2.813 | 0.943 |
| EnCodec (x6) -> Mimi | requant | **Ridge + Scale** | **19.27%** | **2.790** | **0.930** |
| WavLM L6 (x4) -> Mimi | requant | Plato's Key | 16.15% | 2.170 | 0.890 |
| WavLM L6 (x4) -> Mimi | requant | **Ridge Raw** | **14.06%** | **2.032** | **0.913** |
| WavLM L6 (x2) -> DAC (x3) | cont | **Plato's Key** | **25.00%** | **2.240** | **0.828** |
| WavLM L6 (x2) -> DAC (x3) | cont | Ridge Raw | 25.00% | 2.558 | 0.812 |
| Random orthogonal (all pairs) | any | Lower bound | 99-138% | 2.5-3.0 | 0.42-0.70 |

Three results jumped out right away.

**Plato's Key really does transfer speech.** Every random rotation with the exact same vector norm produces unintelligible noise (99% to 138% WER). A single Procrustes rotation brings WER down to 16% to 26% and keeps speaker similarity between 0.83 and 0.95 on voices the map never saw.

**Distillation shows up in the geometry.** `WavLM L6 -> Mimi` got the best Procrustes result of the entire sweep: 16.15% WER, only 3.65 points above Mimi's own self-reconstruction. That makes sense because Mimi explicitly distills semantic representations from WavLM during training.

**Ridge closes almost the whole gap.** On `Mimi -> EnCodec`, closed-form Ridge hits 11.46% WER and 0.951 speaker similarity. On `DAC -> EnCodec`, Ridge + Scale hits 14.06% WER and 0.976 speaker similarity with an STFT loss of 1.344 (EnCodec's own self-reconstruction is 1.159). On `WavLM L6 -> Mimi`, Ridge hits 14.06% WER. All from 95 clips of speech and one matrix solve.

## Listen to the examples

Numbers hide artifacts. Here are two unseen-speaker test clips across the three cleanest transfer pairs so you can judge intelligibility, timbre, and noise directly.

### Speaker 7176
*"All about him was a tumult of bright and broken color..."*

| Condition | Audio |
|---|---|
| Original (24 kHz) | <audio controls preload="none" src="/assets/audio/codec-plato-key/gt_spk7176.mp3"></audio> |
| EnCodec Self-Recon | <audio controls preload="none" src="/assets/audio/codec-plato-key/self_encodec_spk7176.mp3"></audio> |
| DAC -> EnCodec (Plato's Key) | <audio controls preload="none" src="/assets/audio/codec-plato-key/dac2enc_procrustes_spk7176.mp3"></audio> |
| DAC -> EnCodec (Ridge + Scale) | <audio controls preload="none" src="/assets/audio/codec-plato-key/dac2enc_ridge_scale_spk7176.mp3"></audio> |
| DAC -> EnCodec (Random Orth) | <audio controls preload="none" src="/assets/audio/codec-plato-key/dac2enc_random_spk7176.mp3"></audio> |
| Mimi -> EnCodec (Plato's Key) | <audio controls preload="none" src="/assets/audio/codec-plato-key/mimi2enc_procrustes_spk7176.mp3"></audio> |
| Mimi -> EnCodec (Ridge Raw) | <audio controls preload="none" src="/assets/audio/codec-plato-key/mimi2enc_ridge_spk7176.mp3"></audio> |
| Mimi Self-Recon | <audio controls preload="none" src="/assets/audio/codec-plato-key/self_mimi_spk7176.mp3"></audio> |
| WavLM L6 -> Mimi (Plato's Key) | <audio controls preload="none" src="/assets/audio/codec-plato-key/wavlm2mimi_procrustes_spk7176.mp3"></audio> |
| WavLM L6 -> Mimi (Ridge Raw) | <audio controls preload="none" src="/assets/audio/codec-plato-key/wavlm2mimi_ridge_spk7176.mp3"></audio> |
| WavLM L6 -> Mimi (Random Orth) | <audio controls preload="none" src="/assets/audio/codec-plato-key/wavlm2mimi_random_spk7176.mp3"></audio> |

### Speaker 1995
*"John Taylor who had supported her through college was interested in..."*

| Condition | Audio |
|---|---|
| Original (24 kHz) | <audio controls preload="none" src="/assets/audio/codec-plato-key/gt_spk1995.mp3"></audio> |
| EnCodec Self-Recon | <audio controls preload="none" src="/assets/audio/codec-plato-key/self_encodec_spk1995.mp3"></audio> |
| DAC -> EnCodec (Plato's Key) | <audio controls preload="none" src="/assets/audio/codec-plato-key/dac2enc_procrustes_spk1995.mp3"></audio> |
| DAC -> EnCodec (Ridge + Scale) | <audio controls preload="none" src="/assets/audio/codec-plato-key/dac2enc_ridge_scale_spk1995.mp3"></audio> |
| Mimi -> EnCodec (Plato's Key) | <audio controls preload="none" src="/assets/audio/codec-plato-key/mimi2enc_procrustes_spk1995.mp3"></audio> |
| Mimi -> EnCodec (Ridge Raw) | <audio controls preload="none" src="/assets/audio/codec-plato-key/mimi2enc_ridge_spk1995.mp3"></audio> |
| Mimi Self-Recon | <audio controls preload="none" src="/assets/audio/codec-plato-key/self_mimi_spk1995.mp3"></audio> |
| WavLM L6 -> Mimi (Plato's Key) | <audio controls preload="none" src="/assets/audio/codec-plato-key/wavlm2mimi_procrustes_spk1995.mp3"></audio> |
| WavLM L6 -> Mimi (Ridge Raw) | <audio controls preload="none" src="/assets/audio/codec-plato-key/wavlm2mimi_ridge_spk1995.mp3"></audio> |

Listen to `DAC -> EnCodec (Ridge + Scale)` next to `EnCodec Self-Recon`. They are surprisingly close. Then listen to `Plato's Key` on the same pair. You hear every word clearly, with a heavier metallic buzz sitting on top of the voice.

## Why Plato's Key fell behind Ridge here

In the Hazy Research LLM paper, Ridge beat orthogonal Procrustes in only 7% of comparisons. Here, Ridge won on nearly every codec pair and cut STFT loss by up to 1.8 points.

I checked the singular value spectra of the cached `z_e` latents to see why. They do not look alike at all:

- **EnCodec (128 dims):** The top 10 principal axes carry 69.8% of total variance. The ratio between the first singular value and the median singular value is 18.7x.
- **DAC (1024 dims):** The top 10 axes carry 36.8% of variance, and the singular value drops 359.3x by the midpoint.
- **Mimi (512 dims):** Much flatter spectrum. The top 10 axes carry 25.9% of variance, with a 10.7x drop to the midpoint.
- **WavLM layer 6 (768 dims):** Per-channel standard deviation varies by 16.7x across dimensions.

LLM hidden states pass through LayerNorm or RMSNorm at every block, which keeps channel scales fairly even. An LLM swap also sits inside a deep transformer that only needs the right direction to retrieve one next token ("Paris").

Audio codecs have no such mercy. Their latent channels carry wildly uneven variance across dimensions, and their widths do not match (128 vs 512 vs 1024). A single global scalar `s` cannot stretch quiet axes or dampen loud axes to match the target codec's spectrum. On top of that, a waveform decoder turns every latent frame straight into audio samples, so small per-channel scale errors show up immediately as hiss and buzz.

Ridge fixes per-dimension scaling directly in one matrix solve, with zero gradient steps.

## Practical details that actually mattered

A few things broke or surprised me during the runs:

- **Use pre-quantizer latents (`z_e`), not post-quantizer (`z_q`).** `z_e` beat `z_q` on every single pair. Quantization noise hurts the linear fit.
- **Check whether the target codec projects inside its quantizer.** Bypassing Mimi's quantizer (`z_e` continuous decode) produced 100% WER even on Mimi's own self-reconstruction, because Mimi's quantizer projects `z_e` into the decoder input space. Passing mapped latents through Mimi's quantizer (`requant`) fixed it completely. For EnCodec, direct continuous decoding worked best.
- **Skip Frobenius rescaling on Ridge by default.** Rescaling Ridge helped slightly when shrinkage was mild (`DAC -> EnCodec`), but it amplified noise and hurt STFT loss when shrinkage was larger (`EnCodec -> DAC` and `WavLM -> DAC`). Raw Ridge was the safest default.
- **Low-variance dimensions still carry speech.** On `DAC -> EnCodec`, I ran a PCA bottleneck sweep with Procrustes at 16, 32, 64, and 128 components. Latent cosine similarity peaked at 64 dims (0.558), yet WER kept dropping from 57.29% (16 dims) to 37.50% (32 dims), 23.96% (64 dims), and 18.75% (128 dims). Dimensions 65 to 128 hold less than 1% of the variance in EnCodec and still carry real phonetic detail.

## When to use which

If you want to map between two audio codecs or decode semantic features through a frozen codec, use closed-form Ridge regression on `z_e`. It takes ten minutes of speech, runs in seconds on CPU, needs one hyperparameter sweep for `alpha`, and gets close to native decoder quality. If you still hear mild artifacts, that Ridge matrix is a much better starting point for a tiny fine-tuned adapter than random init.

Keep Plato's Key for the two cases where Ridge cannot help: unpaired corpora (via Wasserstein Procrustes, where the rigid rotation constraint stops the point cloud from collapsing) and strict geometric probes where you want to measure how much of the alignment is pure rotation.
