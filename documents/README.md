# Documents

A reading foundation for Ground-up-LLMs. It is curated, not a link dump: every entry is here because it changes a
decision in this repo, explains something the code already does, or is a load-bearing piece of the JEPA fusion idea.
Most folders hold 10–20 entries. If an entry gives no reason to read it, it should not be here.

Researched on 18 Dec 2026, starting from `~/PersonalLog/Progress.md` so that nothing you have already read is sold
to you as new.

## How each entry is written

```
### Title (year) · link
Why it's here   what question it answers for us
Core idea       the paper in two or three sentences
For this repo   what to do, check or watch out for in our code
```

| Mark | Meaning |
|---|---|
| ★ | Start here. Read properly (Keshav's second pass). |
| ◆ | Go deeper. Read once the ★ items make sense. |
| ◇ | Frontier, 2025–26. First pass only, unless you are building on it. Results are fresh and mostly unreplicated. |
| ✓ | Already in your PersonalLog. Listed so the folder is complete, with a note on how it connects. |

## Folders

| Folder | Stage in the repo | Why now |
|---|---|---|
| [00-foundations](00-foundations/README.md) | All | Courses and mental models to come back to |
| [01-tokenization](01-tokenization/README.md) | Stage 1, done | Your BPE beats GPT-2 on code, but the vocabulary/corpus mismatch below matters for Stage 4 |
| [02-data](02-data/README.md) | Stage 2, done | Fills the empty "Pretraining Mixture design" heading in your log |
| [03-architecture](03-architecture/README.md) | Stage 3, done | Beyond what `explanation.md` already cites |
| [04-pretraining](04-pretraining/README.md) | Stage 4, **next** | The most urgent folder |
| [05-inference](05-inference/README.md) | After training | KV cache, sampling, quantization |
| [06-post-training](06-post-training/README.md) | Later | SFT, preference tuning, RL with verifiable rewards |
| [07-jepa](07-jepa/README.md) | The research direction | Papers, plus [fusion-notes.md](07-jepa/fusion-notes.md): how JEPA could fit into this repo |

## Three facts about this repo that shaped the lists

Measured on 18 Dec 2026 with `src/Tokenization/tokenizer.json` and `GPT_CONFIGS` in `src/Model/gpt.py`.
Nothing was trained.

1. **Only 24.8% of the vocabulary occurs in the training text.** TinyStories-valid (19.4 MB) uses 12,444 of the
   50,257 token ids, and 6,019 of those occur fewer than 10 times. The other ~37.8k ids come from the Wikipedia and
   Python text the tokenizer was trained on. Their input embeddings never receive a gradient. Because the embeddings
   are tied, the output side only ever pushes them down. See *Fishing for Magikarp* in 01-tokenization.
2. **The models are far larger than the data justifies.** `gpt2-mini` has 40.8M parameters, and 19.3M of them are
   the embedding table. *Compute Optimal Tokenization* (01) puts compute-optimal training at roughly 60 bytes of text
   per parameter, which for 19.4 MB is ~0.3M parameters. So we train well past one epoch, deep in the
   data-constrained regime. See *Scaling Data-Constrained LMs* in 02-data.
3. **The dataloader uses overlapping windows across story boundaries.** `GPTDataset` slides a 256-token window
   with stride 128 over the whole concatenated text. Every token is therefore seen about twice per epoch, and
   attention runs across `<|endoftext|>` into unrelated stories. See *Sequence composition* in 02-data.

## Read next, in this order

You are about to start Stage 4, and JEPA is the direction. This is the shortest path through both:

1. Karpathy, *Let's reproduce GPT-2 (124M)*: 04-pretraining ★. It is your `gpt2-124m` config, trained end to end.
2. *Scaling Data-Constrained Language Models*: 02-data ★. How many epochs of TinyStories still help.
3. *Analysing the Impact of Sequence Composition*: 02-data ★. Decide on the dataloader before training.
4. *Small-scale proxies for large-scale Transformer training instabilities*: 04-pretraining ★. Things to watch on day one.
5. *Understanding Warmup-Stable-Decay*: 04-pretraining ★. A schedule that suits short, exploratory runs.
6. Keller Jordan, *Muon*: 04-pretraining ★. Already the top candidate in `explanation.md` §6.
7. BYOL, then VICReg: 07-jepa ★. Collapse, and how to prevent it, is the core of JEPA.
8. I-JEPA: 07-jepa ★.
9. LeJEPA (SIGReg): 07-jepa ★.
10. NextLat, STP, then *The JEPA Paradox in Language*: 07-jepa. Then [fusion-notes.md](07-jepa/fusion-notes.md).

## Deliberately left out

- **Frontier model reports** (GPT-4, Gemini, Claude): they don't disclose enough to learn from. The open reports
  (OLMo 2, Qwen3, DeepSeek-V3, SmolLM3) are used instead.
- **Agents and RAG**: you already track these in the log, and they are not part of building the model.
- **Survey papers**, except where one is the best map of a field (data mixing, SSL).
- **Anything this research could not check.** Every arXiv id here was looked up. Where only the abstract or the
  authors' own claims were available, the entry says so.
