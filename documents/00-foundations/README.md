# 00 · Foundations

Resources that cover the whole pipeline. These are the ones to come back to when a stage-specific paper assumes
background you don't have yet. Kept short on purpose. The stage folders do the real work.

---

## Already in your log

- ✓ **Raschka, *Build a Large Language Model (From Scratch)*** (book + [repo](https://github.com/rasbt/LLMs-from-scratch)).
  `src/data/the-verdict.txt` and the `create_dataloader_v1` signature come from it. Chapters 5–7 (pretraining, then
  finetuning) are the next ones to follow alongside 04-pretraining.
- ✓ **Alammar & Grootendorst, *Hands-On Large Language Models*** ([repo](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models)).
  The visual intuition. Its chapters on embeddings and on contrastive / sentence-embedding training are useful
  background for 07-jepa.
- ✓ **Keshav, *How to Read a Paper*** ([pdf](https://www.cs.princeton.edu/courses/archive/fall10/cos597B/papers/howtoread-keshav.pdf)).
  The ★/◆/◇ marks in these folders map onto its three passes.
- ✓ **Sutton, *The Bitter Lesson*** ([essay](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)). Keep it in
  mind as the counterweight to 07-jepa: JEPA is a bet that the *objective*, not only scale, is the bottleneck.

---

## ★ Stanford CS336: Language Modeling from Scratch · [cs336.stanford.edu](https://cs336.stanford.edu)

**Why it's here.** It is the closest thing to this repo as a course. Its five assignments are your stages: a BPE
tokenizer, a Transformer LM and optimizer written from scratch, GPU kernels and systems, scaling laws, data
filtering, then alignment and RL.

**Core idea.** Taught by Percy Liang and Tatsunori Hashimoto. You understand LMs by building each piece yourself.
Lectures are on YouTube and the assignment handouts are public. The Spring 2026 offering is the latest.

**For this repo.** Use Assignment 1's handout as a checklist against your `bpe.py` and `gpt.py`. It lists the
details people get wrong: pre-tokenization regex, special tokens, AdamW written by hand, cross-entropy with
log-sum-exp stability. The data-filtering assignment and lecture are the best companion to 02-data.

## ★ Karpathy, *Neural Networks: Zero to Hero* · [playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) · [nanoGPT](https://github.com/karpathy/nanoGPT)

**Why it's here.** Two of its videos map directly onto stages you are in: *Let's build the GPT Tokenizer* (Stage 1)
and *Let's reproduce GPT-2 (124M)* (Stage 4, listed again in 04-pretraining).

**Core idea.** Everything in code, with the reasoning spoken aloud: why init std is 0.02, why gradient
accumulation needs the loss divided, why weights are tied, what `torch.compile` and bf16 buy you.

**For this repo.** Skip what you have already built. Watch the GPT-2 reproduction with `gpt.py` open, and note every
place where your model differs.

## ◆ Karpathy, *nanochat* · [repo](https://github.com/karpathy/nanochat)

**Why it's here.** The whole pipeline in ~8k lines: tokenizer (Rust BPE), pretraining, midtraining, SFT, RL,
evaluation, inference with a KV cache, and a chat UI. Released October 2025.

**Core idea.** The "$100 ChatGPT": a ~4-hour run on one 8×H100 node, with a written report at each stage. Uses Muon
for matrices and AdamW for embeddings.

**For this repo.** Read it as a reference implementation after Stage 4 works: how a small, real system wires
Muon, a data mixture, a chat format and evaluation together. Its `muon.py` is short and readable.

## ◆ Hugging Face, *The Smol Training Playbook* · [space](https://huggingfacetb-smol-training-playbook.hf.space/)

✓ Already in your log (10 Dec). Listed because it is the *process* book: ablate one thing at a time, build an eval
suite that has signal at small scale, and expect bugs. One reviewer's example: a bug silently stripped the system
message from every training example. The chapters on tokenizer choice and data mixture tie into 01 and 02.

## ◆ Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) · [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html)

**Why it's here.** It changes how you think about the architecture, and that matters for JEPA, which works on the
hidden states this paper teaches you to read.

**Core idea.** The residual stream is a shared communication channel. Each attention head reads from it and writes
back to it through two independent circuits: QK decides *where* to look, OV decides *what* gets moved. Attention-only
models decompose into paths you can read. The follow-up,
[*In-context Learning and Induction Heads*](https://arxiv.org/abs/2209.11895), finds the two-head circuit behind
copying and shows it forms in a sudden phase change during training.

**For this repo.** A cheap first interpretability experiment once Stage 4 trains: look for induction heads in
`gpt2-mini`, and plot when the loss bump appears. It also tells you which layer's hidden state a JEPA loss should
read from (see 07-jepa/fusion-notes.md).

## ◆ Raschka, *LLM Architecture Gallery* and *The Big LLM Architecture Comparison*

✓ Both in your log (4 and 11 Dec). They are the visual index for 03-architecture. The comparison was last updated
2 Apr 2026 (Gemma 4).
