# 03 · Architecture

Stage 3 is built, and `explanation.md` §5 and §10 already cite the papers behind each switch in `gpt.py`: RoPE,
RMSNorm, SwiGLU, GQA, QK-norm, gated attention, weight tying, MobileLLM, OLMo 2, Qwen3, value residual, Muon.
They are **not repeated here**. This folder covers (a) the origins and mechanics of what you built, which the
references don't explain, and (b) the next architectural ideas, including two that bridge to JEPA.

---

## Already in your log or in `explanation.md`

- ✓ Milakov & Gimelshein, *Online normalizer calculation for softmax* ([1805.02867](https://arxiv.org/abs/1805.02867)) and FlashAttention ([2205.14135](https://arxiv.org/abs/2205.14135)). Deeper follow-ups are in 05-inference.
- ✓ RoPE ([2104.09864](https://arxiv.org/abs/2104.09864)), the [EleutherAI RoPE post](https://blog.eleuther.ai/rotary-embeddings/), Raschka on [positional embeddings](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings).
- ✓ Raschka, [attention variants](https://magazine.sebastianraschka.com/p/visual-attention-variants), the [architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/) and the [big architecture comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison).
- ✓ RMSNorm vs DyT: Zhu et al., *Transformers without Normalization* ([2503.10622](https://arxiv.org/abs/2503.10622)), the [norm-free post](https://sunnyguha.com/blog/norm-free/), Raschka's RMSNorm chapter.
- ✓ mHC, *Manifold-Constrained Hyper-Connections* ([2512.24880](https://arxiv.org/abs/2512.24880)). See *Hyper-Connections* below for the paper it builds on.
- ✓ Looped language models ([alphaXiv](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning)). The latent-reasoning connection is in 07-jepa.
- In `explanation.md` §10: Transformer, GPT-2, weight tying, pre-norm, RMSNorm, RoPE, SwiGLU, GQA, QK-norm, MobileLLM, OLMo 2, Qwen3, Gated Attention, Value Residual, Muon, the small-model trade-off study and the factorial study.

---

## ★ Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA) (2019) · [1911.02150](https://arxiv.org/abs/1911.02150)

**Why it's here.** `explanation.md` explains GQA but not *why* sharing K/V heads exists. The reason is in this paper,
and it is about inference, not quality.

**Core idea.** Incremental decoding is limited by memory bandwidth: every step reloads the whole KV cache. Sharing
one K and one V head across all query heads shrinks the cache by the number of heads. Decoding speeds up a lot, for
a small loss in quality. GQA sits between MQA and full multi-head attention.

**For this repo.** Once there is a KV cache (`explanation.md` §6), measure cache size and tokens per second on the
M4 for `n_kv_heads` = 6, 2, 1. That turns the GQA test (which proved equivalence) into a speed trade-off you have
measured yourself.

## ★ Barbero et al., *Round and Round We Go! What makes Rotary Positional Encodings useful?* (2024) · [2410.06205](https://arxiv.org/abs/2410.06205)

**Why it's here.** `explanation.md` notes that RoPE was slightly *worse* than learned positions in a tiny model.
This paper explains how RoPE is actually used inside a trained model.

**Core idea.** Studying Gemma, they find RoPE's *high* frequencies are used to build precise positional attention
patterns (such as "attend to the previous token"). The *lowest* frequencies barely rotate over the context, so they
act as semantic channels. They propose **p-RoPE**: rotate only a fraction of the dimensions and leave the rest as
pure content. It works as well or better.

**For this repo.** `rope_theta` and "how many dimensions rotate" are two switches you could add to `gpt.py`. After
training, the paper's diagnostic (attention-head usage per frequency band) is a nice way to look inside your own
model.

## ★ Gloeckle et al. (Meta), *Better & Faster Large Language Models via Multi-token Prediction* (2024) · [2404.19737](https://arxiv.org/abs/2404.19737)

**Why it's here.** It is the smallest step from next-token prediction toward "predict something more abstract
further ahead", which is the JEPA intuition. DeepSeek-V3 uses a variant of it.

**Core idea.** A shared trunk with n independent output heads, each predicting token t+1 … t+n. Gains grow with
model size: little help, or a small loss, below ~1B parameters; clear gains on code at 7–13B. The extra heads also
allow self-speculative decoding, up to 3× faster.

**For this repo.** At our size, expect no gain in loss, as the paper reports for small models. What makes it worth
reading is the contrast with **NextLat** (07-jepa): MTP predicts future *tokens*, NextLat predicts the next *hidden
state*. Keep both in mind when you read fusion-notes.md.

## ◆ Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023) · [2309.17453](https://arxiv.org/abs/2309.17453)

**Why it's here.** It names the phenomenon that the gated attention in `explanation.md` (Qiu et al.) removes.

**Core idea.** Trained LMs dump large attention weight on the first token(s) as a "no-op" place for spare
probability mass, because softmax must sum to 1. Keep those sink tokens in a sliding-window KV cache and models
stream millions of tokens stably. Drop them and the model breaks.

**For this repo.** After training, plot the attention to position 0 in `gpt2-mini` against `modern-mini` with
`gate=True`. If the gate works as claimed, the sink should mostly disappear. That would make a short, concrete
section for `notes.md`.

## ◆ DeepSeek-AI, *DeepSeek-V2* (Multi-head Latent Attention) (2024) · [2405.04434](https://arxiv.org/abs/2405.04434)

**Why it's here.** It is the other answer to the KV-cache problem. GQA shares heads. MLA *compresses*.

**Core idea.** Keys and values are projected down to a small shared latent vector per token. Only that latent is
cached, and it is expanded back per head when needed. A decoupled RoPE path handles position, because RoPE does
not commute with the compression. The cache gets much smaller than with GQA, at the same quality or better.
DeepSeek-V3 and Kimi K2 use it.

**For this repo.** A good "read the code" exercise for later. It is also a first example of a *latent bottleneck
inside* the transformer, an idea 07-jepa takes much further.

## ◆ Dai et al., *DeepSeekMoE: Towards Ultimate Expert Specialization* (2024) · [2401.06066](https://arxiv.org/abs/2401.06066)

**Why it's here.** `explanation.md` lists MoE as the largest single gain in the 51M factorial study, and it is the
standard design of 2025–26 frontier open models.

**Core idea.** Two changes to classic MoE (Switch, GShard). **Fine-grained experts**: split each expert into many
small ones and activate more of them, which gives many more combinations. **Shared experts**: always active, to
hold common knowledge so the routed experts can specialize.

**For this repo.** Not for the laptop model, since it multiplies total parameters. Read it so the MoE row in
`explanation.md` §6 is grounded. The routing load-balancing loss is the part that bites in practice.

## ◆ Yang, Kautz & Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024) · [2412.06464](https://arxiv.org/abs/2412.06464)

**Why it's here.** It is the linear-time layer behind 2025–26 hybrid models (Qwen3-Next pairs Gated DeltaNet layers
with standard attention), and it is in `explanation.md` §6.

**Core idea.** A recurrent "fast-weight" memory, updated by the delta rule (write the *correction* between target
and current prediction, not the raw value), plus Mamba2-style gating that can forget. Linear in sequence length.
Hybrids that keep a few full-attention layers beat both pure forms.

**For this repo.** Low priority at a 512-token context. Read the "delta rule as online regression" framing,
though: memory *as a predictor* is conceptually close to the JEPA predictor.

## ◆ Zhu et al. (ByteDance), *Hyper-Connections* (2024) · [2409.19606](https://arxiv.org/abs/2409.19606)

**Why it's here.** You read mHC (14 Dec). This is the paper it fixes.

**Core idea.** Replace the single residual stream with n parallel streams, mixed by learnable (and partly dynamic)
connection weights. This lets the network learn its own depth/width connectivity and avoids the trade-off between
pre-norm (representation collapse) and post-norm (vanishing gradients). mHC then constrains the mixing matrices to
a manifold (doubly stochastic) to restore the identity-mapping stability that plain HC loses at scale.

**For this repo.** Read the two together. A 2026 wave of follow-ups exists (xHC, oHC, GHC); wait for one to be
replicated before implementing any of them.

## ◆ Loshchilov et al. (NVIDIA), *nGPT: Normalized Transformer with Representation Learning on the Hypersphere* (2024) · [2410.01131](https://arxiv.org/abs/2410.01131)

**Why it's here.** A clean, extreme design point, and it bears on JEPA, where hidden-state *geometry* is the whole game.

**Core idea.** Every vector (embeddings, hidden states, weight-matrix rows) is kept at unit norm. Each layer moves
the hidden state along the hypersphere toward its block output, with learned step sizes. The paper reports reaching
the same loss in 4–20× fewer steps, depending on context length. The size of that speed-up has been debated, and
not all of it reproduced independently.

**For this repo.** Don't adopt it yet. But when 07-jepa talks about collapse, anisotropy and "isotropic Gaussian
embeddings" (LeJEPA), nGPT is the architecture-side version of the same concern.
