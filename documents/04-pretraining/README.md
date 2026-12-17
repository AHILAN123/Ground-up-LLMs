# 04 · Pretraining

The next stage. `explanation.md` §9 has the plan: AdamW (0.9, 0.95), warmup + cosine, clipping at 1.0, no weight
decay on embeddings or norms, `gpt2-mini` vs `modern-mini` on the same tokens, then Muon and value residual. This
folder is what to read *before* pressing go: the reference run to copy, the failures to watch for, the schedule and
optimizer choices, and how to tell whether a difference between runs is real.

Nothing here should be run until you give the go (no training without permission).

---

## Already in your log

- ✓ Kaplan et al., *Scaling Laws for Neural Language Models* ([2001.08361](https://arxiv.org/abs/2001.08361)) and Hoffmann et al., *Chinchilla* ([2203.15556](https://arxiv.org/abs/2203.15556)). See *Resolving Discrepancies* below for why the two disagree.
- ✓ Raschka, [*Pretraining is still not plateauing*](https://sebastianraschka.com/blog/2026/pretraining-is-still-not-plateauing.html).
- ✓ *The Smol Training Playbook*, and Shoeybi et al., *Megatron-LM* ([1909.08053](https://arxiv.org/abs/1909.08053)). Model parallelism; needed only on many GPUs.

---

## The reference run

### ★ Karpathy, *Let's reproduce GPT-2 (124M)* · [video](https://www.youtube.com/watch?v=l8pRSuU81PU) · [build-nanogpt](https://github.com/karpathy/build-nanogpt)

**Why it's here.** Your `GPT_CONFIGS["gpt2-124m"]` is exactly the model in this video, trained end to end, with every
engineering decision explained as it is made.

**Core idea.** Four hours, from an empty file to a 124M model that beats OpenAI's GPT-2 on HellaSwag, trained on
FineWeb-Edu. It covers weight init (including the 1/√(2·n_layers) scaling of residual projections), TF32/bf16,
`torch.compile`, flash attention, "nice numbers" (vocabulary padded to 50304), gradient accumulation (and the
loss-scaling bug it invites), AdamW settings, cosine schedule, and evaluation.

**For this repo.** Watch it next to `explanation.md` §9 and list every difference. Two you will hit on the M4:
`torch.compile` and bf16 on MPS behave differently than on CUDA, and vocabulary padding to a multiple of 64 helps
matmul speed on MPS too.

### ◆ Keller Jordan et al., *modded-nanogpt* (speedrun) · [repo](https://github.com/KellerJordan/modded-nanogpt)

**Why it's here.** The record history is the best *empirical changelog* of what works at the 124M scale.

**Core idea.** A public competition to reach GPT-2-small's validation loss on FineWeb in the fewest GPU-seconds.
Each record is a commit with its change: Muon, QK-norm, ReLU², untied heads, value embeddings, U-net-style skip
connections, logit soft-capping, FlexAttention document masking, sequence-length warmup… The README links the
write-ups.

**For this repo.** Most of the "modern" switches in `gpt.py` appear here as timed, single-change ablations. When
`explanation.md` says "test each switch alone", this repo shows what that looks like when done carefully.

---

## Optimizer

### ★ Keller Jordan, *Muon: An optimizer for hidden layers in neural networks* (Dec 2024) · [post](https://kellerjordan.github.io/posts/muon/)

**Why it's here.** `explanation.md` §6 names Muon as the top candidate. This is the primary source. Moonlight
(cited there) is the scale-up.

**Core idea.** For 2-D weight matrices, take the SGD-momentum (Nesterov) update and replace it with the nearest
semi-orthogonal matrix, so every singular value becomes ≈1. Computing that exactly needs an SVD, so a quintic
**Newton–Schulz** iteration does it in ~5 matmuls, run in bf16. Its coefficients are tuned for speed, not exact
convergence: singular values land roughly in [0.7, 1.3]. Embeddings, the output head and scalar/vector parameters
stay on AdamW.

**For this repo.** Implement it as its own `optim.py` with two parameter groups. That split (matrices → Muon, the
rest → AdamW) is the part people get wrong. nanochat's `muon.py` is a short reference.

### ◆ Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW) (2017) · [1711.05101](https://arxiv.org/abs/1711.05101)

**Why it's here.** The baseline Muon will be compared against. Know exactly what "decoupled" means.

**Core idea.** In Adam, L2 regularization added to the gradient gets rescaled by the adaptive denominator, so
weights with large gradients are barely regularized. Applying the decay *directly to the weights*, separately from
the gradient step, fixes this and makes the learning rate and the weight decay tunable separately.

**For this repo.** `explanation.md` §9 already excludes embeddings and norms from weight decay (following OLMo 2).
Note the interaction with tied embeddings: our embedding *is* the output head, so "no decay on embeddings" also
means no decay on the head.

---

## Schedule and stability

### ★ Wen et al., *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective* (2024) · [2410.05192](https://arxiv.org/abs/2410.05192)

**Why it's here.** Warmup + cosine needs the total number of steps in advance. For exploratory runs you don't know
it. WSD fixes that.

**Core idea.** WSD: warm up, hold a *constant* LR, then decay quickly (~10–20% of steps) at the end. The paper's
picture is a river valley: at a high LR the model moves fast along the river (real progress) but bounces between
the hillsides (noise). The loss looks stuck, but decaying the LR at any point drops it to the river floor. So you
can branch a decay from any checkpoint of the stable phase. Popularized by MiniCPM.

**For this repo.** Use WSD for the `gpt2-mini` vs `modern-mini` comparison. One long constant-LR run, with short
decay branches at checkpoints, gives a loss-vs-tokens curve for each variant at the cost of about one run.

### ◆ Bergsma et al., *Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs* (2025) · [2502.15938](https://arxiv.org/abs/2502.15938)

**Why it's here.** It challenges the cosine-to-10% default most tutorials copy.

**Core idea.** At compute-optimal token counts, linear decay to zero (D2Z) beats cosine to 10% of peak. The gap
widens with more tokens per parameter. The paper explains this by viewing AdamW's weights as an exponential moving
average of past updates.

**For this repo.** We train far past compute-optimal (02-data), which is exactly where the paper says D2Z helps
most. That makes it one more cheap ablation.

### ★ Wortsman et al., *Small-scale proxies for large-scale Transformer training instabilities* (2023) · [2309.14322](https://arxiv.org/abs/2309.14322)

**Why it's here.** It reproduces large-model training failures in *small* models, at our scale, and gives the fix
for each.

**Core idea.** Two instabilities show up at high learning rates even in small models. (1) **Attention-logit
growth**: QK logits blow up and attention collapses to one-hot. Fix: QK-layernorm. (2) **Output-logit
divergence**: logits drift negative and large. Fix: z-loss. They also propose **LR sensitivity**, how fast final
loss degrades as the LR moves away from its optimum, as a better comparison metric than loss at one tuned LR.

**For this repo.** It is the direct evidence for the QK-norm switch, and for z-loss in `explanation.md` §6. Log the
max attention logit and the output-logit norm from the first run. Compare `gpt2-mini` and `modern-mini` with a small
LR sweep, not a single LR.

### ◆ Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* (μP) (2022) · [2203.03466](https://arxiv.org/abs/2203.03466), with EleutherAI × Cerebras, *The Practitioner's Guide to μP* · [blog](https://blog.eleuther.ai/mutransfer/)

**Why it's here.** You will tune the LR on small runs and want it to transfer when width grows (384 → 768).

**Core idea.** Under the standard parameterization, the optimal LR shifts with width. μP rescales init, learning
rates and the output multiplier per layer type, so that the optimal hyperparameters stay roughly fixed as width
grows. Tune on a narrow proxy and copy over (μTransfer). The practitioner's guide ports it to nanoGPT in a few
lines.

**For this repo.** Worth doing only once you scale beyond `gpt2-mini`. Large-scale follow-ups found cases where
transfer breaks, so verify it with two widths before trusting it.

---

## Reading results honestly

### ◆ Porian et al., *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* (2024) · [2406.19146](https://arxiv.org/abs/2406.19146)

**Why it's here.** You read both Kaplan and Chinchilla. This paper explains why they disagree, and the causes are
exactly the small-scale details we control.

**Core idea.** The Kaplan/Chinchilla gap comes from three things: counting the last layer's FLOPs, the warmup
length, and scale-dependent optimizer tuning. At small batch sizes in particular, AdamW β₂ must be raised (e.g. to
0.99 or 0.999). Correct these and Kaplan's own setup reproduces the Chinchilla law.

**For this repo.** On a laptop, batches are small. Check whether β₂ = 0.95 (from `explanation.md` §9) is right for
our batch size, or whether 0.99 is better.

### ◆ Heineman et al. (AI2), *Signal and Noise: A Framework for Reducing Uncertainty in LM Evaluation* (2025) · [2508.13144](https://arxiv.org/abs/2508.13144)

**Why it's here.** Our experiments will produce small differences (fractions of a nat), and we need to know which
are real.

**Core idea.** A benchmark is useful for small-scale decisions only if its **signal** (spread between models)
beats its **noise** (variation across checkpoints and seeds). The paper measures the signal-to-noise ratio, shows
it predicts which small experiments agree with large ones, and improves it by averaging the last checkpoints and
using continuous metrics (bits-per-byte) instead of accuracy.

**For this repo.** For every comparison in `notes.md`, report validation loss averaged over the final few
evaluations, and at least two seeds. The same discipline is essential in 07-jepa, where the reported effects are
small.

---

## Later: when there is more than one GPU

- **Hugging Face, *The Ultra-Scale Playbook*** ([space](https://huggingface.co/spaces/nanotron/ultrascale-playbook)): data, tensor, pipeline and context parallelism, ZeRO, with memory/time numbers measured on up to 512 GPUs.
- **Google DeepMind, *How to Scale Your Model*** ([book](https://jax-ml.github.io/scaling-book/)): roofline analysis and sharding from first principles. It is TPU/JAX-flavoured, but the arithmetic transfers.
