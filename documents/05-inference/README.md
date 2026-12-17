# 05 · Inference

What happens after training: making `generate()` fast, sampling well, and shrinking the model. Your log already
covers FlashAttention, quantization and an inference-engine video, so this folder is short and fills the gaps:
the arithmetic of why decoding is slow, the KV-cache memory problem, speculative decoding, and where top-p came
from.

---

## Already in your log

- ✓ Online softmax ([1805.02867](https://arxiv.org/abs/1805.02867)), FlashAttention ([2205.14135](https://arxiv.org/abs/2205.14135)), beam search and top-k/top-p (3 Dec).
- ✓ *Why quantised models lose quality* ([alphaXiv 2612.00568](https://www.alphaxiv.org/pdf/2612.00568)), the LLM quantization video series, the Pruna AI [optimization overview](https://huggingface.co/blog/PrunaAI/introduction-to-ai-model-optimization-techniques).
- ✓ *Build your own inference engine* (video, 16 Dec).

---

## ★ kipply, *Transformer Inference Arithmetic* (2022) · [blog](https://kipp.ly/blog/transformer-inference-arithmetic/)

**Why it's here.** Before optimizing anything, know whether you are limited by compute or by memory bandwidth.
This essay teaches you to work that out on paper.

**Core idea.** From first principles: KV-cache size per token (2 · n_layers · n_kv_heads · d_head · bytes), FLOPs
per token (≈ 2 · parameters), and the ratio of the chip's FLOPs to its memory bandwidth. Prefill (the prompt) runs
in parallel and is compute-bound. Decoding is one token at a time and memory-bound, until the batch is large
enough. That gives latency floors you can compute without running anything.

**For this repo.** Do the arithmetic for `gpt2-mini` on the M4: parameter bytes, KV-cache bytes at 512 tokens, M4
memory bandwidth. Predict tokens per second, then measure it after adding the KV cache. If the two disagree by
more than ~2×, something is wrong.

## ★ Lilian Weng, *Large Transformer Model Inference Optimization* (2023) · [blog](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)

**Why it's here.** One well-organized map of the whole area: distillation, quantization, pruning, sparsity,
architecture changes. Use it as the index, then go to the papers below.

## ★ Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019) · [1904.09751](https://arxiv.org/abs/1904.09751)

**Why it's here.** It is the source of the top-p (nucleus) sampling you read about on 3 Dec, and it explains *why*
greedy and beam search produce repetitive text.

**Core idea.** Human text is not the most probable text: its per-token probability fluctuates. Maximizing
likelihood leads to repetition loops, while pure sampling wanders into the unreliable tail. Nucleus sampling draws
from the smallest set of tokens whose probability adds up to p, which adapts the candidate set to how confident the
model is.

**For this repo.** `generate()` already has greedy decoding and sampling. Adding top-p is a few lines. On a TinyStories
model, comparing greedy, temperature and top-p samples side by side shows degeneration clearly at small scale.

## ◆ Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM) (2023) · [2309.06180](https://arxiv.org/abs/2309.06180)

**Why it's here.** Once the KV cache exists, managing its memory across many requests becomes the bottleneck. This
is the standard solution.

**Core idea.** Store the KV cache in fixed-size blocks, like operating-system virtual-memory pages, instead of one
contiguous buffer per request. Fragmentation nearly disappears, prompts can share prefixes copy-on-write, and
throughput improves 2–4× over earlier serving systems.

**For this repo.** Not needed for single-user generation. Read it if you build your own inference engine (the video
in your log).

## ◆ Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2022) · [2211.17192](https://arxiv.org/abs/2211.17192)

**Why it's here.** It is the main trick for faster decoding without changing outputs, and it reappears in 07-jepa:
NextLat uses its latent predictor for *self*-speculative drafting.

**Core idea.** A small draft model proposes k tokens, and the large model checks them all in one parallel forward
pass. A modified rejection-sampling rule accepts a prefix so that the output distribution is *exactly* the large
model's. You get 2–3× speed-ups when the draft model agrees often.

**For this repo.** A neat experiment once two sizes are trained: `gpt2-mini` drafting for `gpt2-124m`. It shares
the tokenizer, which is the one hard requirement.

## ◆ Dettmers et al., *LLM.int8()* (2022) · [2208.07339](https://arxiv.org/abs/2208.07339), and Frantar et al., *GPTQ* (2022) · [2210.17323](https://arxiv.org/abs/2210.17323)

**Why it's here.** They explain *why* quantization loses quality, the question in the paper you read on 7 Dec.

**Core idea.** LLM.int8(): from about 6.7B parameters, a few hidden dimensions carry huge **outlier** activations.
Naive int8 destroys them. Keeping those few dimensions in fp16 and everything else in int8 preserves quality.
GPTQ: quantize weights to 3–4 bits one column at a time, using second-order (Hessian) information to push each
column's rounding error onto the columns not yet quantized.

**For this repo.** Our models are far below the outlier threshold, so int8 should be nearly free. Check it after
training: a measured "no loss" at 40M parameters is a useful contrast to the 7B literature.

## ◇ FlashAttention-2 (2023) · [2307.08691](https://arxiv.org/abs/2307.08691) and FlashAttention-3 (2024) · [2407.08608](https://arxiv.org/abs/2407.08608)

You read Section 3 of FlashAttention-1. FA2 reorganizes the loops (parallelize over the sequence, fewer non-matmul
FLOPs) for ~2× more speed. FA3 uses Hopper-only features (asynchrony, FP8). On the M4, PyTorch's
`scaled_dot_product_attention` picks the kernel for you, so read these for understanding, not to implement.
