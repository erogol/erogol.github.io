---
layout: post
title: "Theta: a 3B weight-space autoencoder trained on 50,000 Hugging Face models"
description: "A neural network trained on neural networks. Theta maps weights into a smooth latent space to reconstruct and optimize working models."
tags: machine-learning weight-space autoencoder model-check theta
minute: 10
---

*A neural network trained on neural networks. Theta maps weights into a smooth latent space to reconstruct and optimize working models.*

![Theta hero summary diagram](/assets/images/theta-hero.png)
*Theta weight-space pipeline, latent manifold, and headline numbers. Diagram created by KeCHe.*

Weight Space Labs released [Theta](https://www.weightspacelabs.ai/theta/) on December 8, 2026 with MIT-licensed [code](https://github.com/weightspacelabs/theta), [three checkpoints](https://huggingface.co/collections/weightspacelabs/theta) (200M, 1B, and 3B), 50,000 precomputed model embeddings, and evaluation model zoos. It is a conditional variational autoencoder (cVAE) trained on 50,000 curated Hugging Face models (170B weight tokens). It encodes raw PyTorch weights into a smooth, differentiable latent space and decodes them back into working networks.

Without ever training as an optimizer, Theta already shows two concrete results. Theta-3B reconstructs an ImageNet ResNet-50 at 2x dimensional compression to 60.4% top-1 accuracy out of the box, and 67.4% after 10 gradient steps on the latents (original 76.3%). On a small CIFAR-10 CNN, running Adam in Theta's frozen latent space reaches 66% test accuracy in 2.11x fewer steps with Theta-3B, and up to 2.81x fewer steps with Theta-200M.

```python
z = theta.encode(state_dict, lape=lape)           # N x 256 -> N x 128 (lape = layer name/shape embedding)
w_hat = theta.decode(z, lape=lape, description=d) # smooth, differentiable
```

## Why weight space, and why not an LLM

Recent [Weight Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) work showed that a frontier LLM can inspect and edit raw neural network weights written as text. The problem is token economics. Writing weights as text takes roughly two tokens per weight. Repairing a 172k-weight policy took 355k input tokens in a single turn, and reading all 0.8B weights of a small language model would take about 1.7B tokens, roughly 1,000x more compute than fine-tuning the small model on 1B tokens because a frontier LLM costs far more compute per token.

Theta takes the latent diffusion route instead. Just as Stable Diffusion and FLUX operate in the continuous latent space of a VAE rather than raw pixels, Theta maps weight matrices into a continuous latent space where you can run gradients in seconds on one GPU. Encoding a 0.8B language model (3.1M tokens of 256 weights each) costs about 10^16 FLOPs with Theta-3B (the largest checkpoint), under a minute on one H100.

## Architecture

### Tokenization and windows

`ThetaTokenizer` converts any PyTorch `state_dict` into 256-weight vectors. It skips non-floating-point and empty tensors, then reshapes every remaining tensor into 2D (`1 x N` for 1D tensors, `out_channels x rest` for higher-rank tensors).

- **Wide tensors (row width > 2).** Sliced row by row, neuron by neuron, into 256-weight chunks (`_slice_wide`). Keeping each neuron's incoming weights together preserves local structure. A 384-wide ViT-S MLP row becomes two tokens with zero-padding on the second half.
- **Narrow tensors (row width <= 2).** Biases, LayerNorm scales, and narrow matrices are flattened and packed sequentially into 256-weight tokens (`_slice_packed`).
- **Fixed windows.** `make_windows` cuts the token stream into independent 2,048-token windows and pads the last window with zeros. ResNet-50 (25.6M weights) becomes about 100k tokens across roughly 49 windows. Llama-3.2-1B (1.24B weights) becomes about 4.8M tokens.
- **Static topology outside the network.** Theta does not store or generate model architecture. `detokenize` requires the original `reference_statedict` to check `(layer, row, col)` positions and reshape decoded chunks back into tensors.

### Positions and LAPE

Each token carries a 3-tuple `(layer, row, col)`. In code, `pos_columns` is `[1, 2]`, so only `row` and `col` go into sinusoidal embeddings (`2 * d_model`). The `layer` index never enters the sinusoids.

Instead, `layer` looks up a 512-dim **LAPE** (Language-Augmented Positional Embedding) vector. LAPE embeds the tensor's key and shape string (`name` and `shape`) with `Qwen/Qwen3-Embedding-8B` under a fixed instruction prompt describing its functional role, then L2-normalizes the first 512 dimensions. Both encoder and decoder project this 512-dim vector to `d_model`, concatenate it with the two sinusoidal vectors (`3 * d_model` total), project back to `d_model` through a linear `mix` layer, and add the result to the token embedding.

LAPE solves a hard practical problem. Because Hugging Face models use thousands of incompatible module naming schemes, a learned layer-index table would break across architectures. A text embedding of the key and shape lets Theta recognize a query projection or a LayerNorm scale across 2,345 different architecture classes. Checkpoints ship with a bundled `lape.safetensors` store for known tensors, and custom architectures pass an explicit `lape` dict.

![Theta metadata fusion diagram](/assets/images/theta-fusion.png)
*How layer name, shape, LAPE, and model description join the weights during encoding and decoding. Diagram created by KeCHe.*

### Encoder, VAE bottleneck, and AdaLN-Zero decoder

Both stacks use the same non-causal pre-LN Transformer (`GPTTransformer`) with float32 QK-RMSNorm inside attention.

- **Encoder.** Projects 256-dim weight tokens to `d_model`, adds the fused `(row, col)` + LAPE embedding, runs `num_layers` non-causal blocks, and outputs 128-dim vectors. `NormalGaussianSampler` predicts `fc_mean` and `fc_std` during training with a KL penalty toward a standard Gaussian prior. At inference, `forward()` returns `fc_mean(h)` deterministically.
- **Decoder.** Takes the 128-dim latents, projects to `d_model`, adds the same fused `(row, col)` + LAPE embedding, and runs `num_layers` blocks conditioned on a 512-dim model description. A small MLP (`ConditionEmbedder`, 512 to 128 SiLU to 128 LayerNorm) feeds zero-initialized adaptive LayerNorm layers (`AdaLNHead`, 6 shift, scale, and gate chunks per block plus 2 on the final LayerNorm, matching DiT's AdaLN-Zero design).
- **Unconditional fallback.** During training, the description drops out 10% of the time and is replaced by a learned null vector (`LearnedNullSignals`), so the decoder runs unconditionally without a prompt.
- **Training loss.** Theta trains on reconstruction MSE over batch-standardized weights plus a beta-weighted KL term (`beta` = 2e-4, 3e-4, and 6e-4 for 200M, 1B, and 3B, ramped linearly over the first 20k steps).

![Theta architecture diagram](/assets/images/theta-architecture.png)
*Full Theta autoencoder architecture and windowing path. Diagram created by KeCHe.*

## Specs at a glance

Parameter counts and module shapes below come directly from the published `config.json` files and `ThetaAutoEncoder` in `weightspacelabs/theta`. Training data and benchmark numbers come from the release blog post.

- **Checkpoints and exact params.** Theta-200M has 216.20M params (8 encoder + 8 decoder layers, width 1024, 8 heads). Theta-1B has 942.48M params (16 + 16 layers, width 1536, 12 heads). Theta-3B has 3.27B params (14 + 14 layers, width 3072, 24 heads). Notice that 3B is wider and slightly shallower than 1B.
- **Encoder vs decoder split.** In Theta-3B, the encoder holds 1.62B params and the decoder holds 1.65B. The extra 34M params in the decoder are the AdaLN-Zero modulation heads.
- **Attention and MLP.** Non-causal multi-head self-attention with head dim 128, float32 QK-RMSNorm, and no RoPE. Standard 4x GELU MLP without biases.
- **Token size and bottleneck.** 256 raw weights per token compressed 2x in dimension into a 128-dim Gaussian latent.
- **Window length.** Fixed 2,048 tokens per window (524,288 weights), zero-padded at the tail.
- **Conditioning signals.** LAPE (512-dim normalized prefix of `Qwen/Qwen3-Embedding-8B` on tensor name and shape) in both stacks. Model description (512-dim text embedding, 10% dropout) in the decoder only via AdaLN-Zero.
- **Training corpus.** 50,000 curated Hugging Face models (about 170B weight tokens) filtered from 3.2M+ uploads.
- **License.** MIT for both the code (`wsl-theta` on PyPI) and the three checkpoints.

## Data and scale

Weight Space Labs filtered 3.2M+ Hugging Face uploads down to 50,000 models using an 11-signal quality score. The collection totals about 170B weight tokens across four buckets (text, vision, VLM, and other, including audio, speech, RL, and time series), covering 55 of 57 Hub pipeline tasks. Median model size is 282M parameters, capped near 3B parameters (skipping 7B to 70B LLMs for this first release). Every model appears once.

Earlier weight-space papers built explicit permutation-equivariant graph networks because hidden neurons can be reordered without changing a network's function. Weight Space Labs dropped explicit equivariance. Among 41,479 models declaring an architecture class, 2,345 classes are unique and 1,333 appear only once. At internet scale, Theta sees each model once across thousands of topologies, so the authors bet on a plain Transformer learning symmetries implicitly. All three checkpoints (200M, 1B, and 3B) trained on the full 170B weight tokens.

## Results

![Theta-3B reconstruction, refinement, and latent optimization benchmarks](/assets/images/theta-results-chart.png)
*Left, Theta-3B direct decode and 10-step refinement against original top-1 accuracy across six vision networks. Right, CIFAR-10 CNN steps to 66% test accuracy against per-step wall-clock cost. Data from Weight Space Labs (Dec 2026).*

### Embedding models

Averaging Theta's per-token latents gives one vector per model. Across all 50,000 training models (in-sample), a model's nearest neighbor comes from the same domain (text, vision, audio, etc.) 94% of the time. That result suggests you could use weight vectors to search for similar checkpoints or group unlabeled models without running them.

### Reconstruction and 10-step latent refinement

Direct encoding and decoding gives a starting point. Because the decoder is frozen and differentiable, you can run Adam on `z` to minimize per-window squared weight error against the original weights, using no dataset (ResNets re-estimate BatchNorm stats on 512 unlabeled images).

Average top-1 accuracy across the 6 vision networks in the chart above (originals average 77.7%) improves with model size, shown as direct decode -> 10 refinement steps.

- **Theta-200M.** 37.9% -> 44.6% average.
- **Theta-1B.** 47.7% -> 55.1% average.
- **Theta-3B.** 55.0% -> 65.3% average.

The per-network chart shows a clear split on Theta-3B. Unseen CIFAR-10 networks recover close to their originals (ResNet-18 reaches 84.4% vs 86.3%, ViT-S reaches 81.8% vs 85.1%), and ImageNet ResNet-50 reaches 67.4% (original 76.3%). ImageNet ViT-S is the outlier, collapsing from 79.4% to 0.8% on direct decode and reaching only 30.6% after 10 steps. Outside vision, a small GPT-2 (6L x 128) on LM1B goes from 4.75 original loss to 6.49 on direct decode and 5.75 after 10 refinement steps (lower is better).

Across all 50,000 training models, Theta-3B hits a median reconstruction R^2 of 0.87 (0.91 vision, 0.86 text and audio), versus 0.80 for 1B and 0.70 for 200M.

### Latent optimization

You can also train a network from random init `w0` by optimizing `z` on the task loss through the frozen decoder (`w = w0 + dec(z) - dec(z0)`). Theta was never trained as an optimizer. Plain latent optimization steps to target accuracy (median of 10 seeds, speedup over Adam on weights):

- **CIFAR-10 CNN (66% target, 126 tokens, one unpadded window).** Adam takes 7,934 steps. Theta-200M takes 3,534 (2.25x), Theta-1B takes 5,037 (1.58x), and Theta-3B takes 3,766 (2.11x). Step count does not scale monotonically with model size on this small CNN, and the release post does not explain why Theta-1B trails 200M here. Adding a shell constraint that holds each latent token near the prior norm (sqrt(128) ~ 11.3) for 1,500 steps brings Theta-200M down to 2,822 steps (2.81x), beating NiNo (a learned optimizer baseline at 3,542 steps) and an LLM Weight Space Programming baseline (38.5k tokens, plateaued at 31.8%).
- **Tiny ViT, CIFAR-10.** Adam 3,060 steps vs Theta-3B 2,540 (1.20x).
- **Higgs MLP.** Adam 1,730 steps vs Theta-3B 1,400 (1.24x).
- **Geometric mean speedup.** 1.33x (200M), 1.23x (1B), 1.46x (3B).

### Why the KL term matters

Removing the KL term on Theta-3B (at 80k steps) leaves clean ResNet-18 ImageNet reconstruction almost unchanged (66.2% with KL vs 64.2% without), but makes the latent space much less robust to noise. When you mix 20% scale-matched Gaussian noise (`a = 0.2`) into the first window's latents, the decoded ResNet-18 holds 46.8% top-1 with KL versus 29.2% without. On the CIFAR-10 CNN, latent optimization takes 4,456 steps without KL versus 3,766 steps with it.

## What this unlocks next

Theta is an autoencoder, not a generator. Just as image VAEs came before Stable Diffusion and FLUX, a working latent space for weights opens four plausible directions if reconstruction quality, decoder speed, and cross-window context keep scaling.

- **Latent diffusion for weights.** A diffusion or flow model trained inside Theta's latent space could sample working checkpoints directly from a task description instead of training from scratch.
- **Weight editing and model merging.** In a smooth latent space, moving along learned directions could add a skill, remove a behavior, or blend checkpoints without fragile layer-by-layer arithmetic.
- **Fast warm starts and domain adaptation.** Instead of running thousands of SGD steps from random initialization, a latent generator or optimizer could jump close to a strong weight basin and leave only light fine-tuning on raw weights.
- **Model search, auditing, and safety.** One shared embedding space across architectures could let teams index large model hubs, trace unlabeled fine-tunes, or flag suspicious checkpoints directly from their weights without running inference.

None of these work at production scale today, but a differentiable weight latent space is the missing first piece.

## Where it falls short today

The release post lists several current limits, and a few stand out in the code and numbers.

- **Steps are not wall-clock time.** Running gradients through a frozen Transformer decoder is expensive. One latent step costs 4 to 6x an Adam step with Theta-200M, 10 to 15x with 1B, and about 40x with 3B. Even the 2.81x step reduction on a 15k-weight CNN is slower on the clock than plain Adam today.
- **ImageNet ViT-S breaks on direct decode.** Theta-3B drops a 79.4% ImageNet ViT-S to 0.8% top-1 before refinement, and reaches only 30.6% after 10 steps. Vision transformers at ImageNet scale are still far harder to compress than ResNets.
- **Outliers still fail.** On the 50k training set, 682 models have negative reconstruction R^2 on Theta-3B, mostly TimesFM time-series models and Florence-2 checkpoints.
- **Independent windows, fixed topology.** Every 2,048-token window runs independently, so Theta cannot attend across distant layers in a multi-million-parameter model, and you must supply the target `reference_statedict` to decode anything.

Theta is an early proof of concept for weight space. It is not yet faster than Adam on wall-clock time, and it does not generate new architectures, but it shows that a plain Transformer with LAPE can compress 50,000 arbitrary networks into one differentiable latent space.
