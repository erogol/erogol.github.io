---
layout: post
title: "Giving a frozen text-only LLM speech understanding with a text-only linear map"
description: "One text-only linear matrix maps frozen Qwen3-ASR-0.6B audio states into frozen Qwen3-1.7B, Llama-3.2-1B, and SmolLM2-1.7B, hitting 73.3% to 86.7% spoken QA, and a 3.7-second CPU solve swaps WavLM into Qwen3-ASR at 6.77% WER."
tags: machine-learning speech llm audio representation-learning
---

*One text-only linear matrix maps frozen Qwen3-ASR-0.6B audio states into frozen Qwen3-1.7B, Llama-3.2-1B, and SmolLM2-1.7B, hitting 73.3% to 86.7% spoken QA.*

![Speech into a frozen text-only LLM via Layer-6 linear map](/assets/images/audio-llm-ridge/layer6_ridge_hero.png)
*Layer-6 linear transfer from frozen Qwen3-ASR-0.6B into frozen text-only Qwen3-1.7B using one text-only Ridge matrix.*

## TL;DR

This post tests two applications of closed-form linear representation transfer (solving one linear matrix on CPU with zero neural-network training).

1. **Add speech understanding to a frozen text-only LLM.** A linear Ridge matrix fitted on 60 English text documents (12,521 tokens, zero audio used to fit the map) maps Qwen3-ASR-0.6B Layer-6 audio states into four frozen text-only LLMs. On 15 unseen-speaker LibriSpeech QA clips, Qwen3-1.7B scores **13/15 (86.7%)** (vs. 15/15 ground-truth text, 14/15 raw ASR cascade, 2/15 wrong audio) and **21/27 (77.8%)** factual items on 12 out-of-domain synthetic speech clips (vs. 0/27 wrong audio). With word-end alignment across tokenizers, Llama-3.2-1B-Instruct scores **12/15 (80.0%)** (vs. 13/15 text, 1/15 wrong audio) and SmolLM2-1.7B-Instruct scores **11/15 (73.3%)** with plain Ridge (**12/15** with post-hoc Ridge+Scale, vs. 14/15 text, 1/15 wrong audio).
2. **Replace an ASR model's audio encoder without training.** Using 300 paired audio clips, a 3.7-second CPU solve (Ridge+Scale, closed-form Ridge plus one global norm scalar) swaps WavLM (a self-supervised speech encoder) into Qwen3-ASR-0.6B at **6.77% word error rate (WER)** against a 3.12% native upper bound on the same 15 unseen-speaker test clips (192 words total). Swapping in Mimi (a neural audio codec) takes 0.74 seconds and reaches **12.50% WER**.

**Scientific takeaway and main limits.** On pure speech QA, a standard ASR-to-text cascade still beats latent transfer (14/15 raw, 15/15 lowercased vs. 13/15), and non-speech acoustics (applause, room reverb, music, speaker gender) do not transfer reliably. Section 1 is a representation-geometry result. Speech and text already share a linear subspace by Layer 6 across LLM families. Section 2 tests the same closed-form linear tool on a practical audio-to-audio encoder swap. All test sets are small (15 human clips from 3 speakers, 192 words total, and 12 synthetic clips).

Connecting two separately trained neural networks usually requires training an adapter with gradient descent on large datasets. Linear representation transfer is simpler. Keep both models frozen, record their internal vectors on a small shared set of inputs, and solve one closed-form linear matrix between them on CPU.

Last week I tested this across [neural audio codecs](https://erogol.com/2026/12/02/matching-audio-codec-representations-without-training). Mapping one audio codec into another means taking frame vectors from one encoder (Mimi or WavLM), multiplying them by one linear matrix to match a second codec's vector space (EnCodec or Mimi), and passing them into the second codec's frozen decoder to reconstruct speech without training (11.46% and 14.06% WER from 95 clips).

Here I apply the same closed-form linear method to speech and text LLMs across Whisper, WavLM, Mimi, Qwen3-ASR-0.6B, and four frozen text-only LLMs (Qwen3-0.6B, Qwen3-1.7B, Llama-3.2-1B-Instruct, and SmolLM2-1.7B-Instruct).

```python
# 1. Slice the T audio-token states (T x 1024) entering Layer 6
h_asr = qwen3_asr.audio_span_at_layer_input(asr_prompt, audio_13hz, layer=6)

# 2. Map into the frozen LLM space (T x 2048) with a text-only Ridge matrix
h_llm = h_asr @ W_ridge_text_only

# 3. Insert T single-space token IDs directly (prevents BPE merging)
prompt_ids = insert_space_token_ids(question, count=len(h_llm))

# 4. Overwrite those T slots entering Layer 6 and generate normally
reply = qwen3_1_7b.generate_overwriting_span(prompt_ids, h_llm, layer=6)
```

## How this differs from Plato's Key and TransLatent

Three linear transfer methods sit behind these experiments, and each relaxes a constraint that failed on speech-to-LLM transfer.

- **Plato's Key (Procrustes)** restricts the map to an orthogonal rotation `Q` plus one global scalar `s`. That worked across same-modality audio codecs (11.46% to 14.06% WER in my last post), but it failed when mapping Whisper into Qwen3 Layer 0 (104.7% WER, 0/15 QA), and Procrustes-centered Ridge collapsed to `beta = 0.0` in all 12 encoder-swap runs.
- **TransLatent** ([Georgia Tech, December 2026](https://arxiv.org/abs/2612.09098)) uses text-only orthogonal rotation at half-depth (Layer 14). On speech, full-prefix replacement broke the receiver's chat state (0/15 QA), and even with our audio-span fix at Layer 14, orthogonal rotation stopped at 7/15 on both Qwen3 models.
- **Our method** drops the orthogonality lock for closed-form Ridge, overwrites only the `T` placeholder tokens at Layer 6 (leaving 22 frozen layers to reason), and uses Ridge+Scale for paired encoder swapping.

![Comparison of Plato's Key, TransLatent, and our Layer-6 Ridge method](/assets/images/audio-llm-ridge/techniques_comparison.png)
*Comparison of Plato's Key, TransLatent, and unconstrained Ridge across the exact experiments run in this post.*

## 1. Adding speech understanding to a frozen text-only LLM

Adapting TransLatent to speech, I used frozen Qwen3-ASR-0.6B (width 1024, 28 layers) as the audio front end and frozen text-only Qwen3-0.6B (width 1024, 28 layers) and Qwen3-1.7B (width 2048, 28 layers) as receivers.

To fit the linear map `W` with zero audio, I packed English transcripts from LibriSpeech test-clean speakers disjoint from the test set into 60 fit documents (12,521 tokens) and 10 held-out validation documents to pick the Ridge regularization weight (`alpha = 0.1` for 0.6B, `1.0` for 1.7B). Both models ran forward on those 60 text documents, and plain linear Ridge (no norm rescaling) mapped Qwen3-ASR-0.6B's hidden states entering Layer L to the receiver's states entering Layer L.

Because a frozen text-only LLM has no audio tokens, prompt construction and slicing matter. On the source side, Qwen3-ASR-0.6B runs its full prompt plus audio through Layers 0 to 5, and I slice only the `T` audio-token positions entering Layer 6 (`T` equals the number of 13 Hz audio frames from Qwen3-ASR-0.6B's audio encoder). On the receiver side, build the normal chat prompt and insert `T` copies of the single space token ID directly in token-ID space where the user's message goes (so BPE cannot merge consecutive spaces). Run Layers 0 to 5 of the frozen text-only LLM on that prompt. Entering Layer 6, overwrite only those `T` placeholder vectors with the mapped audio vectors (T x 1024 or T x 2048). Then run the remaining 22 layers (Layers 6 to 27) normally with Qwen3's `<think>` reasoning trace turned off. Because the mapped vectors land in the text-aligned coordinate space of the user turn, the receiver's upper layers attend to them as if the user had typed the words.

Two choices made this work. First, keep the receiver's native chat prompt intact. Overwriting only the `T` audio-span positions at Layer 14 lifted QA from 0/15 to 8/15 on Qwen3-0.6B and 9/15 on Qwen3-1.7B under Qwen3-ASR's native transcription prompt (`language English<asr_text>`), and to 9/15 on both models under a QA-style source prompt (wrapping the audio in the question prompt inside Qwen3-ASR). Second, hand off early at Layer 6 instead of Layer 14.

I evaluated on 15 hand-written factual comprehension questions over 15 unseen-speaker LibriSpeech test-clean clips (3 speakers, 192 words total, the same 15 test clips used in Section 2). Answers are graded by normalized word-boundary match (stripping punctuation, possessives, numeric commas, and case). Strict match keeps possessives and numeric commas intact and scores 12/15 at Layer 6 on Qwen3-1.7B. Sweeping the handoff layer on these 15 clips shows a steep early-layer gain.

![Spoken QA accuracy by handoff layer and W=I baseline](/assets/images/audio-llm-ridge/layer_decay_chart.png)
*Spoken QA accuracy across handoff layers on 15 unseen-speaker LibriSpeech clips, compared against ground-truth text, raw ASR cascade, wrong audio, and the W = I identity baseline.*

- **Layer 6 (22 layers left)** reached **13/15 (86.7%)** on Qwen3-0.6B and **13/15 (86.7%)** on Qwen3-1.7B.
- **Layer 10 (18 layers left)** reached 11/15 (73.3%) on Qwen3-0.6B and 12/15 (80.0%) on Qwen3-1.7B.
- **Layer 14 (14 layers left)** reached 8/15 (53.3%) on Qwen3-0.6B and 9/15 (60.0%) on Qwen3-1.7B.
- **Layer 18 (10 layers left)** reached 5/15 (33.3%) on Qwen3-0.6B and 4/15 (26.7%) on Qwen3-1.7B.
- **Layers 21 and 24** dropped to 1/15 or 2/15 on both models.

On the same 15 clips, reading ground-truth text scores 15/15 on both Qwen3 models. Feeding Qwen3-ASR-0.6B's predicted transcripts (3.12% WER) into frozen Qwen3-1.7B scores **14/15 (93.3%)** raw (13/15 strict, where the single normalized miss replied "colors" instead of "color") and **15/15 (100.0%)** lowercased (14/15 strict). Swapping in an unrelated audio clip scores 0/15 (0.6B) and 2/15 (1.7B). On a clip asking "What color were his feet and beak?" ("red"), frozen Qwen3-1.7B replies "red". On a clip asking "What did he lack compared to owls, hawks, and eagles?" ("claws"), it replies "he had no rending claws". Listen to all 15 audio clips and the Layer-14 comparison replies (9/15 Ridge vs. 7/15 TransLatent and 2-hop WavLM) on the [Layer-14 Spoken QA samples page](/audio-llm-ridge/spoken-qa-samples.html), or hear Layer-6 vs. Layer-14 side-by-side anchors on the [Speech tasks showcase page](/audio-llm-ridge/speech-tasks-showcase.html).

One sanity check separates same-size transfer from cross-size transfer. Because Qwen3-ASR-0.6B was initialized from Qwen3-0.6B (same width 1024), their text states entering Layer 6 still have a mean cosine similarity of 0.931 (norm ratio 0.80x). Copying Qwen3-ASR-0.6B's Layer-6 audio span directly into Qwen3-0.6B with no map (`W = I`) already scores 11/15 (73.3%) at Layer 6 (and 11/15 at Layer 10, 7/15 at Layer 14). At N = 15, a 2-clip gain (11/15 to 13/15) is small. The real test of the text-only Ridge matrix is Qwen3-1.7B (width 2048), where `W = I` does not exist and the 60-document matrix bridges a 2x width jump between two different pretrained models to hit 13/15.

### Cross-family transfer on Llama and SmolLM2

To test whether transfer depends on shared Qwen3 pretraining or tokenizer, I replaced exact token matching with word-end alignment across tokenizers (matching TransLatent). For each space-delimited word in the 60 fit documents and 10 validation documents (~10.8k aligned fit words, varying by 8 words across tokenizers on boundary edge cases), I paired the last subword token in Qwen3-ASR-0.6B with the last subword token of the same word in the receiver LLM. As a sanity check on Qwen3-1.7B Layer 6, word-end alignment reproduced the exact 13/15 score (12/15 strict).

I checked gated google/gemma-3-1b-it and google/gemma-2-2b-it first, and both returned HTTP 403 errors with the available Hugging Face token. I ran the cross-family test on two accessible non-Qwen families with different tokenizers, layer counts, and pretraining corpora, sweeping five depth pairs (~20%, ~35%, and ~50% of receiver layers) on the same 15 unseen-speaker LibriSpeech clips.

![Cross-family spoken QA transfer across four frozen LLMs](/assets/images/audio-llm-ridge/cross_family_dumbbell.png)
*Spoken QA across four frozen LLMs (N = 15 unseen-speaker clips), showing how text-only Ridge bridges the gap from the wrong-audio floor to the ground-truth text ceiling.*

| Receiver LLM | Handoff | Plain Ridge | Ridge+Scale | GT Text | Wrong Audio | ASR Cascade |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B *(28L, d=1024)* | L6 -> L6 | 13/15 (86.7%) | - | 15/15 (100%) | 0/15 (0%) | - |
| Qwen3-1.7B *(28L, d=2048)* | L6 -> L6 | **13/15 (86.7%)** | - | 15/15 (100%) | 2/15 (13.3%) | 14/15 raw / 15/15 lower |
| Llama-3.2-1B-Instruct *(16L, d=2048)* | L6 -> L3 | **12/15 (80.0%)** | 11/15 (73.3%) | 13/15 (86.7%) | 1/15 (6.7%) | - |
| SmolLM2-1.7B-Instruct *(24L, d=2048)* | L6 -> L8 | **11/15 (73.3%)** | 12/15 (80.0%) | 14/15 (93.3%) | 1/15 (6.7%) | - |

*Note: On same-size Qwen3-0.6B, copying Layer-6 states with no map (`W = I`) scores 11/15 (73.3%).*

On Llama-3.2-1B-Instruct (tiktoken BPE), deeper handoffs scored lower, hitting 9/15 at L10 to L6, 7/15 at L6 to L6, 6/15 at L6 to L8, and 5/15 at L14 to L8. On SmolLM2-1.7B-Instruct (cosmo2 BPE), other depths scored 8/15 (L6 to L5), 10/15 (L10 to L8), 7/15 (L14 to L12), and 6/15 (L6 to L12).

One caveat applies to these sweeps. Both the depth pairs and the Ridge vs. Ridge+Scale check ran on the same 15 test clips. At N = 15, 1 clip equals 6.7 percentage points. Restoring the target norm with Ridge+Scale (`scale = 1.389`) lifted SmolLM2 by 1 clip (11/15 to 12/15) while lowering Llama by 1 clip (12/15 to 11/15). Treat that 1-clip swing as noise rather than a reliable advantage for Ridge+Scale.

Unedited replies show the same grounded behavior across families. On Llama-3.2-1B-Instruct (L6 to L3), audio produced "Red.", "claws.", "Cotton.", and "In her silvery shrine." (while wrong audio produced "Black.", "Eyes.", "Traveling.", and "She sat down on a bench."). On SmolLM2-1.7B-Instruct (L6 to L8, Ridge+Scale), audio produced "Two hundred and fifty thousand dollars." for the plantation value clip (while wrong audio produced "The big plantations were rated at a high value."). Both models still missed rare nouns such as "cormorant" ("Diving bird" on Llama, "A dipper" on SmolLM2).

### Speech tasks and non-speech limits

Because the 60 fit documents and 15 test clips both come from LibriSpeech's 19th-century book prose, I tested the exact same LibriSpeech-fitted map on out-of-domain modern speech. I generated 12 synthetic speech clips using the **Kokoro-82M** text-to-speech model (four voices, 16 kHz mono) covering meeting action items, voice assistant commands, customer support triage, and spoken reasoning. Each clip was graded on 2 to 3 required factual items (27 items total).

Using the same Layer-6 text-only Ridge map, frozen Qwen3-1.7B extracted **21/27 (77.8%)** factual items (passing 7/12 clips completely), against 25/27 (92.6%) on ground-truth text and **0/27 (0%)** on unrelated audio. Three unedited replies illustrate the behavior.

- **Meeting action items.** The clip asks to push the Q4 mobile release to Friday at 3 PM and email the changelog to Marcus before noon. The model outputs "- Update the mobile release to Friday at 3:00 PM" and "- Email the change log to Marcus before noon."
- **Support triage.** The clip mentions order 9421, a cracked espresso machine water tank, and a replacement to the office address. The model outputs "Order number: 9421 / Defect: Cracked water tank / Customer wants: A replacement ship to their office address."
- **Spoken math slip.** The clip says a cafe sold 120 lattes Monday and 95 Tuesday at $5 each. It misheard the sum as 142 lattes, then still multiplied 142 * $5 = $710 inside the frozen LLM.

Listen to all 12 Kokoro-82M clips, Layer-6 vs. Layer-14 human speech anchors, and full outputs on the [Speech tasks showcase page](/audio-llm-ridge/speech-tasks-showcase.html).

Non-speech acoustics do not transfer. On a 6-clip probe (applause, hall reverb versus dry studio, a ringing phone, piano music, and speaker gender), frozen Qwen3-1.7B missed 3.2 seconds of applause, missed piano chords, and guessed "large echoing hall" on a dry close-mic clip because the speaker said "Testing the microphone." Only the ringing phone produced a non-word acoustic cue. Qwen3-ASR-0.6B discards most non-speech acoustics during ASR encoding, and a text-only Ridge map only bridges word space. Listen to all 6 acoustic-probe clips and compare Layer-6 Ridge against the ASR-text cascade on the [Non-speech probe page](/audio-llm-ridge/nonspeech-probe.html).

### What failed before Layer 6

Three simpler audio-to-LLM paths failed before Layer 6 worked. First, mapping Whisper frames directly into Qwen3-1.7B's Layer-0 token embedding table reached 15.62% transcription error (when prompting the LLM to repeat the audio) and 10/15 QA only when forced alignment had the ground-truth transcript. Switching to audio-only frame alignment without transcripts tripled WER to 44.79% and cut QA to 5/15. Second, mapping raw Whisper or WavLM features directly into Qwen3 middle layers (L = 4, 8, 12, 16) failed completely (>= 96% WER, 0/15 to 1/15 QA) because large outlier channels in Qwen3 hidden states dominate L2 loss. Third, a 2-hop chain (WavLM to Qwen3-ASR to TransLatent to Qwen3) dropped Layer-14 QA from 7/15 to 5/15 (0.6B) and 4/15 (1.7B). Compare the 1-hop, 2-hop WavLM, and control outputs on the earlier Layer-14 full-prefix continuation test (where full-prefix Ridge produced empty outputs) on the [Two-hop continuation samples page](/audio-llm-ridge/two-hop-samples.html).

## 2. Replacing an ASR model's audio encoder without training

Section 1 tests whether speech and text share a linear subspace across LLMs. Section 2 tests the same closed-form linear tool on a practical audio-to-audio task. Using 300 paired audio clips (20,826 frames from disjoint LibriSpeech test-clean speakers), I replaced Qwen3-ASR-0.6B's native audio tower with a different frozen speech encoder. Because Qwen3-ASR-0.6B expects a fixed 13 Hz audio frame stream (d = 1024), there is no variable-length text-token alignment problem. To match each encoder's native frame rate to the 13 Hz target grid, I resampled and stacked 4 consecutive frames per step for WavLM-base-plus (50 Hz, 3072 dims). For Mimi (12.5 Hz, 512 dims), I linearly resampled onto the 13 Hz grid and concatenated a 3-frame local context window (t-1, t, t+1, 1536 dims).

I used Ridge+Scale. It fits closed-form Ridge on the paired audio frames, then multiplies the output by one scalar to restore the target matrix norm (Frobenius norm). On the same 15 unseen-speaker test-clean clips (192 words total, where 1 word equals 0.52% WER), the two encoders landed as follows.

![Encoder swap WER on Qwen3-ASR-0.6B without training](/assets/images/audio-llm-ridge/encoder_swap_wer.png)
*Swapping Qwen3-ASR-0.6B's audio encoder on CPU using Ridge+Scale (300 paired fit clips, evaluated on 15 unseen-speaker clips, 192 words).*

- **WavLM-base-plus** reached **6.77% WER** (13 word errors) in **3.7 seconds** on CPU, against a 3.12% native upper bound (6 errors) and a 127.1% random orthogonal matrix baseline.
- **Mimi** reached **12.50% WER** (24 word errors) in **0.74 seconds** on CPU.

Plain Ridge+Scale slightly edged out RMSNorm-weighted Ridge (weighting output channels by the receiver's RMSNorm scale gave 7.29% on WavLM and 13.54% on Mimi, a 1- to 2-word difference) and beat Procrustes-centered Ridge (`W = beta * Q + Delta`, where `Q` is the orthogonal Procrustes matrix).

The 3.7-second CPU matrix also works as a fast starting point for adapter fine-tuning. Fifty AdamW steps of low-LR hybrid fine-tuning (ASR cross-entropy plus feature MSE, `batch_size = 2`, `lr = 1e-5`) held WavLM at **6.25% WER** (12 word errors, 1 word better than step 0). For rough speed context, 100 steps of batch-512 MSE-only AdamW from random initialization reached only **55.21% WER** on WavLM and **17.71% WER** on Mimi (a different loss and batch size, so treat this as a speed signal rather than a controlled ablation). As a small extra check, averaging the separate WavLM and Mimi Ridge outputs after matching their norms held **6.77% WER** without refitting a joint matrix, though it did not beat WavLM alone.

One practical bug applies if you reproduce this on Qwen3-ASR-0.6B. Its audio tower sinusoidal positional embedding is a non-persistent buffer that loads as uninitialized memory (values up to 3e35 or `NaN` rows). Rebuild that sin/cos table after every load.

## What is practical today, and what is still open

Closed-form Ridge+Scale for swapping an ASR audio encoder works on CPU in seconds today. A 3.7-second solve puts a swapped WavLM projector at 6.77% WER on step 0 without gradient training.

For pure speech QA, an ASR-to-text cascade is still the practical default. Feeding Qwen3-ASR-0.6B's predicted transcripts into frozen Qwen3-1.7B scores **14/15 (93.3%)** raw and **15/15 (100.0%)** lowercased on LibriSpeech, compared to 15/15 on ground-truth text. Because Qwen3-ASR-0.6B drops room acoustics and music, Layer-6 latent transfer (13/15 on Qwen3-1.7B, 12/15 on Llama-3.2-1B-Instruct, 11/15 plain Ridge / 12/15 Ridge+Scale on SmolLM2-1.7B-Instruct, and 21/27 vs. 25/27 ground-truth text on Kokoro-82M) does not beat a text cascade yet.

Even after accounting for same-size `W = I` overlap on Qwen3-0.6B (11/15), one linear Ridge matrix fitted on 60 English text documents maps Qwen3-ASR-0.6B (1024) into frozen Qwen3-1.7B (2048) at 86.7% spoken QA and crosses model families into Llama-3.2-1B-Instruct (12/15, 80.0%) and SmolLM2-1.7B-Instruct (11/15 plain Ridge, 12/15 Ridge+Scale). The next step is scaling evaluation to 100+ human clips across more speakers and model families so depth choices and 1-clip differences can be separated from small-sample noise.
