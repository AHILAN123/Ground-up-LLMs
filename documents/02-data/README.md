# 02 · Data

Your log has a heading, **"Pretraining Mixture design" (11 Dec)**, with nothing under it yet. This folder fills
it, together with the data questions Stage 4 raises right away. The ★ items are the ones that change how
`src/DataLoader/dataloader.py` and the training loop should work.

**The situation.** The corpus is `TinyStories-valid.txt`: 19.4 MB, 4.64M tokens, about 22k stories separated by
`<|endoftext|>`, an average of ~211 tokens per story. `GPTDataset` slides a 256-token window with stride 128 over
the concatenated text. So most windows span two stories, and every token appears in about two windows per epoch.

---

## Already in your log

- ✓ Gururangan et al., *Don't Stop Pretraining* ([2004.10964](https://arxiv.org/abs/2004.10964)). Domain-adaptive pretraining. It matters later, if you continue from a general checkpoint on a domain.
- ✓ *The Smol Training Playbook*: its data chapters cover SmolLM3's multi-stage mixture.

---

## ★ Eldan & Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* (2023) · [2305.07759](https://arxiv.org/abs/2305.07759)

**Why it's here.** It is our corpus, and you should know how it was made and what it was designed to test.

**Core idea.** GPT-3.5/4 generated short stories using only words a 3–4-year-old knows. Each prompt was seeded with
random words and story features, to force diversity. Models under 10M parameters, even with a single layer, learn
fluent and mostly consistent stories. Evaluation is done by GPT-4 grading grammar, creativity and consistency,
not by perplexity alone. The paper also releases **TinyStories-Instruct**, where each story comes with its
generation instructions (words to include, a sentence to include, features, a summary).

**For this repo.** (1) The paper's own models had very small vocabularies of simple words, a further reason to try a
small TinyStories-trained tokenizer (see 01-tokenization, *Magikarp*). (2) TinyStories-Instruct supplies
natural **two-view pairs** (summary ↔ story), which is exactly what LLM-JEPA needs. See 07-jepa/fusion-notes.md.
(3) We currently train on the *valid* split only (about 1% of the full dataset's ~2.1M stories). The full train split is
the obvious way out of the data-constrained regime.

## ★ Muennighoff et al., *Scaling Data-Constrained Language Models* (2023) · [2305.16264](https://arxiv.org/abs/2305.16264)

**Why it's here.** We are ~100× data-limited (01-tokenization, *Compute Optimal Tokenization*), so how many times
to repeat the data is a real decision.

**Core idea.** Over 400 runs, up to 9B parameters and 900B tokens. Up to **~4 epochs**, repeated data is almost as
good as fresh data. After that, returns fall off and reach about zero around 16 epochs or more. The paper fits a
scaling law that discounts repeated tokens, and finds that adding code to the mix, or loosening quality filters,
are reasonable ways to stretch scarce data.

**For this repo.** Plan Stage 4 runs in epochs of *unique* text, and remember the current stride-128 windows already
double-count tokens. Expect validation loss to turn up (overfitting) well before training loss flattens, and log
both. If more than ~4–8 epochs look necessary, switch to the full TinyStories train split instead.

## ★ Zhao et al., *Analysing The Impact of Sequence Composition on Language Model Pre-Training* (2024) · [2402.13991](https://arxiv.org/abs/2402.13991)

**Why it's here.** Our windows run across story boundaries, and this paper measures what that costs.

**Core idea.** The standard trick is to pack documents into fixed-length sequences with a separator between them.
But causal attention lets a token attend to *unrelated* earlier documents, which adds distracting context.
**Intra-document causal masking**, which attends only within the current document, improves both pretraining and
downstream results. Packing related documents together (retrieval-based packing) also helps.

**For this repo.** Two cheap options for `dataloader.py`. (a) Start windows at story starts and pad or trim. (b)
Keep packing, but build a block-diagonal causal mask from the `<|endoftext|>` positions. With
`F.scaled_dot_product_attention` that is an `attn_mask` argument, or use FlexAttention's document masking. Also:
use stride = context length (no overlap) for training, and keep overlap only if you want more windows per epoch
on purpose.

## ★ Lee et al., *Deduplicating Training Data Makes Language Models Better* (2021) · [2107.06499](https://arxiv.org/abs/2107.06499)

**Why it's here.** TinyStories was generated from templates, so near-duplicate stories are likely. Our validation
set is the last 10% of the same file.

**Core idea.** Common datasets contain many near-duplicates and long repeated substrings. Removing them (exact
substring matching with suffix arrays, plus MinHash for near-duplicates) reduces memorized output ~10×, reaches the
same quality in fewer steps, and exposes **train/test overlap** that inflates evaluation scores.

**For this repo.** Before trusting validation loss, check how many validation stories have a near-duplicate in the
training 90%. A 13-gram overlap check is enough at this size. If overlap is high, validation loss mostly measures
memorization.

## ◆ Penedo et al., *The FineWeb Datasets* (2024) · [2406.17557](https://arxiv.org/abs/2406.17557)

**Why it's here.** It is the best documented public pipeline for web pretraining data, and FineWeb-Edu is the natural
corpus after TinyStories.

**Core idea.** 15T tokens from 96 Common Crawl snapshots. Every pipeline choice (text extraction, language ID,
heuristic filters, MinHash dedup) was ablated by training 1.8B models. Surprising result: deduplicating each crawl
*separately* beat deduplicating globally. **FineWeb-Edu** keeps the pages that an LLM-labelled "educational value"
classifier rates highly, and gives large gains on knowledge and reasoning benchmarks.

**For this repo.** When you move beyond stories, `HuggingFaceFW/fineweb-edu` `sample-10BT` is the obvious next
corpus. Its paper is also the model for how to write an ablation section in `notes.md`.

## ◆ Li et al., *DataComp-LM (DCLM)* (2024) · [2406.11794](https://arxiv.org/abs/2406.11794)

**Why it's here.** It turns "what data is best?" into a controlled benchmark, and its winning filter is simple.

**Core idea.** Fix the model and training code, vary only the data. Model-based quality filtering won: a fastText
classifier trained on instruction-style "good" text against random web text. DCLM-Baseline 7B reached 64% MMLU
with 40% less compute than comparable models.

**For this repo.** The fastText classifier idea scales down well. It is the cheapest learned data filter you could
build, and a reasonable small project after Stage 4.

## ◆ Magnusson et al. (AI2), *DataDecide: How to Predict Best Pretraining Data with Small Experiments* (2025) · [2504.11393](https://arxiv.org/abs/2504.11393)

**Why it's here.** All our experiments are small. This paper asks when small experiments predict large ones.

**Core idea.** 1,050 models trained on 25 corpora, at sizes up to 1B. Ranking corpora with *single-scale* small
models predicts the large-scale winner ~80% of the time, about as well as fitting scaling laws. Continuous
likelihood metrics have far more signal at small scale than accuracy does.

**For this repo.** At our scale, compare variants by per-token likelihood on held-out text, not by accuracy on
generated text.

---

## Mixture design (the empty heading in your log)

Read DoReMi for the idea, RegMix for the method you could actually run, and Olmix for how it works in practice.

### ★ Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining* (2023) · [2305.10429](https://arxiv.org/abs/2305.10429)

**Core idea.** Train a small reference model on a default mixture. Then train a small *proxy* model with
Group DRO, which up-weights domains where the proxy's loss most exceeds the reference's (excess loss = "learnable
but not yet learned"). Use those weights for the big run. On The Pile, an 8B model reached baseline accuracy 2.6×
faster.

**For this repo.** "Excess loss over a reference" is the key idea. It also shows up in data selection (e.g.
RHO-1-style token selection).

### ★ Liu et al., *RegMix: Data Mixture as Regression for Language Model Pre-training* (2024) · [2407.01492](https://arxiv.org/abs/2407.01492)

**Core idea.** Train many tiny models (e.g. 512 × 1M parameters) on random mixtures, fit a regression from mixture
weights to validation loss, and pick the predicted optimum for the large model. Simple, parallel, and it matched or
beat DoReMi with much less compute.

**For this repo.** This is the one you could literally run on the M4 once there are two or more sources, such as
TinyStories, FineWeb-Edu and code: many 1M-parameter runs of a few minutes each.

### ◆ Ye et al., *Data Mixing Laws* (2024) · [2403.16952](https://arxiv.org/abs/2403.16952)

**Core idea.** Validation loss is a predictable function (exponential in the weights) of the mixture proportions.
Combine that with ordinary scaling laws and you can predict a large model's loss on a mixture from small runs.

### ◇ AI2 & collaborators, *Olmix: A Framework for Data Mixing Throughout LM Development* (2026) · [2602.12237](https://arxiv.org/abs/2602.12237)

**Core idea.** Real projects keep *changing* their sources: domains get added, removed and re-filtered. Olmix
addresses mixing as a continuing process during development, not a one-off optimization. It is the
practitioner's view, from the OLMo team.

### ◆ Survey: *Rethinking Data Mixture for LLMs: A Comprehensive Survey* (2025) · [2505.21598](https://arxiv.org/abs/2505.21598)

The map of the field: offline methods (DoReMi, RegMix, mixing laws) against online ones (ODM, Aioli), and the
open problems. Use it when the three papers above are not enough.
