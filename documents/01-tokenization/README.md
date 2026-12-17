# 01 · Tokenization

Stage 1 is built: byte-level BPE, 50,257 tokens, trained on Wikipedia and Python (`src/Tokenization/notes.md`).
This folder is about what comes next. How to *judge* a tokenizer, what it does to the model you are about to train,
and where tokenization is heading. That last part matters for JEPA, because learned chunks are a natural unit to
predict in latent space.

Read in this order: the ★ items, then *Tokenizer Myths*, then whatever ◇ item you are curious about.

---

## Already in your log

- ✓ Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* ([1508.07909](https://arxiv.org/abs/1508.07909)). The BPE paper your `bpe.py` implements.
- ✓ OpenAI [tiktoken](https://github.com/openai/tiktoken), GPT-2 [encoder.py](https://github.com/openai/gpt-2/blob/master/src/encoder.py), [tiktokenizer](https://tiktokenizer.vercel.app).
- ✓ Dagan et al., *Getting the most out of your tokenizer* ([2402.01035](https://arxiv.org/abs/2402.01035)). Vocabulary size, pre-tokenization regex, code.
- ✓ Schmidt et al., *Tokenization Is More Than Compression* ([2402.18376](https://arxiv.org/abs/2402.18376)). Better compression ≠ better model. This sets up *Decoupling* below.
- ✓ Whittington et al., *Tokenisation is NP-Complete* ([2412.15210](https://arxiv.org/abs/2412.15210)). Why BPE is a greedy approximation.
- ✓ *Tokenization: a survey for modern NLP* ([alphaXiv](https://www.alphaxiv.org/abs/2609.tokenization-survey-modern-nlp)). The map.

---

## ★ Land & Bartolo, *Fishing for Magikarp: Automatically Detecting Under-trained Tokens in LLMs* (2024) · [2405.05417](https://arxiv.org/abs/2405.05417)

**Why it's here.** It describes the exact situation Stage 4 is walking into. 75% of our vocabulary never occurs in
TinyStories (measured: 12,444 of 50,257 ids used).

**Core idea.** Tokens that are in the tokenizer's training data but rare in the model's training data stay
under-trained. When they show up at inference, the model behaves strangely (the "SolidGoldMagikarp" glitch tokens).
The paper finds them from the weights alone, using embedding-matrix indicators, and checks them with prompts.

**For this repo.** Two options before Stage 4. (a) Accept it and measure: after training, list the never-seen ids and
check their output logits stay low. (b) Retrain the tokenizer on TinyStories with a much smaller vocabulary
(4k–8k). That shrinks the 19.3M-parameter embedding table to ~1.5–3M and gives that budget to layers instead.
MobileLLM, cited in `explanation.md`, found that trade pays off at this size. Option (b) is a real experiment worth
writing up in `notes.md`.

## ★ Kudo, *Subword Regularization* (Unigram LM) (2018) · [1804.10959](https://arxiv.org/abs/1804.10959), with Kudo & Richardson, *SentencePiece* · [1808.06226](https://arxiv.org/abs/1808.06226)

**Why it's here.** It is the main alternative to BPE, used by T5, Llama 1–2 and Gemma. Knowing it tells you which
of BPE's properties are essential and which are accidents.

**Core idea.** Unigram works top-down: start from a large vocabulary and prune the tokens whose removal costs the
corpus likelihood least. Every string then has many possible segmentations, with probabilities. Sampling among them
during training (subword regularization) makes models more robust. SentencePiece treats the space as a symbol
(`▁`), so it needs no language-specific pre-tokenizer.

**For this repo.** The cheap version of this idea for BPE is BPE-dropout
([Provilkov et al., 1910.13267](https://arxiv.org/abs/1910.13267)): skip each merge with probability p while
training. *Compute Optimal Tokenization*, below, suggests that slightly lower compression can help at scale, so
BPE-dropout is a natural ablation for `bpe.py`.

## ★ Singh & Strouse, *Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs* (2024) · [2402.14903](https://arxiv.org/abs/2402.14903)

**Why it's here.** It is the clearest demonstration that the pre-tokenization regex, a detail most people copy
blindly, changes what a model can learn.

**Core idea.** GPT-3.5/4 tokenize numbers left-to-right in 3-digit chunks. Forcing right-to-left chunking (by inserting
commas) raises addition accuracy by a large margin, because the digits then line up by place value. Errors under
left-to-right chunking follow a systematic pattern, so the cause is the tokenizer, not noise.

**For this repo.** Look at how your regex splits digits. Llama 3 and GPT-4 style regexes cap number tokens at 3
digits. Splitting into single digits is the other common choice. It matters little for TinyStories, but a lot if
the corpus ever includes math or code.

## ◆ Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages* (2023) · [2305.15425](https://arxiv.org/abs/2305.15425)

**Why it's here.** The same content can cost up to ~15× more tokens depending on language. Your tokenizer is
English- and Python-centric.

**Core idea.** "Tokenization parity": a tokenizer trained mostly on English over-segments other scripts. Those
users pay more per request, get less context, and get worse models.

**For this repo.** Measure bytes/token on a non-English text (Hindi, say) next to the three in `notes.md`. It is a
one-line addition and shows the bias directly.

## ◆ Rajaraman, Jiao & Ramchandran, *Toward a Theory of Tokenization in LLMs* (2024) · [2404.08335](https://arxiv.org/abs/2404.08335)

**Why it's here.** It gives a theoretical reason why tokenization helps at all, not only "it shortens sequences".

**Core idea.** On simple Markov sources, transformers trained on characters can get stuck near a unigram model.
With a good tokenizer, even a unigram model over *tokens* gets close to optimal cross-entropy. The tokenizer, not
the model, carries much of the source's structure.

**For this repo.** Keep it in mind for 07-jepa: a learned chunker (H-Net, below) does the same thing, but end-to-end.

## ◆ Gigant, Peng & Quesnelle (Nous Research), *Decoupling the Benefits of Subword Tokenization via Byte-level Simulation* (2026) · [2604.27263](https://arxiv.org/abs/2604.27263)

**Why it's here.** It answers "why do subwords beat bytes?" with controlled experiments, and the answer isn't the
obvious one.

**Core idea.** They give a 1.7B byte-level Llama each subword benefit separately. What mattered: **sample
throughput**, i.e. 4× more text per FLOP, and **subword boundaries as a prior**. Word-start boundaries help without
leaking the future. Word-end boundaries help more, but they do leak it. What barely mattered: extra
embedding-like parameters, cross-entropy per subword instead of per byte. Next-subword prediction (a kind of
multi-token prediction) was *worse*.

**For this repo.** If you ever try byte-level input, give the model word-start boundaries as an extra input
embedding. It is cheap and causal.

## ◆ Schaeffer & Koyejo, *Tokenizer Myths and Where To Find Them* (2026) · [2611.04215](https://arxiv.org/abs/2611.04215)

**Why it's here.** Read it before you trust any number in a tokenizer paper, or in our own `notes.md`.

**Core idea.** Three myths. (1) Bits-per-byte is tokenizer-agnostic: it isn't. Even an *untrained* uniform model
scores differently across vocabulary sizes, with a BPB minimum near ~24K on English web text. (2) Lower BPB means a
better model: across 49 released models, BPB correlates only weakly with downstream accuracy. (3) The various
"tokenizer-agnostic" metrics agree: they don't, and the 0.989 correlation reported in *Scaling Laws with Vocabulary*
falls to 0.057 once model size is controlled. Their "tokenizer trilemma" shows no metric can satisfy all three
fairness properties at once.

**For this repo.** `notes.md` reports bytes/token. That measures compression, which is fine, but it is not quality.
When you compare models with *different* tokenizers (for example, a 4k vocabulary against the current 50k), report
BPB and downstream behaviour, and state that the two can disagree.

## ◆ Tao et al., *Scaling Laws with Vocabulary* (2024) · [2407.13623](https://arxiv.org/abs/2407.13623)

**Why it's here.** It is the paper behind "bigger models need bigger vocabularies", and it is widely cited.

**Core idea.** It fits the compute-optimal vocabulary size as a function of model size, and predicts that most open
models use vocabularies that are too small.

**For this repo.** Read it *together with* *Tokenizer Myths* (which questions its metric) and *Compute Optimal
Tokenization* (which reaches the opposite prescription and explains why in its Appendix E). Three papers that
disagree with each other are the best way to learn how scaling-law studies go wrong.

## ◆ Limisiewicz et al. (Meta), *Compute Optimal Tokenization* (2026) · [2605.01188](https://arxiv.org/abs/2605.01188)

**Why it's here.** It turns "how many tokens per parameter?" into a tokenizer-independent rule.

**Core idea.** 988 BLT models (50M–7B) with adjustable compression rate. Compute-optimal data scales with
parameters **in bytes, not tokens**: about 60 bytes per parameter for English, whatever the tokenizer. The optimal
compression rate falls slowly as compute grows. At their largest budget, BPE with 90% of its vocabulary masked
slightly beat full BPE. Multilingual tokenizers over-compress high-resource languages and under-compress
low-resource ones.

**For this repo.** Use the 60 bytes/parameter rule as a sanity check. 19.4 MB of TinyStories is compute-optimal at
~0.3M parameters, and `gpt2-mini` has 40.8M. We are data-limited by ~100×, so read 02-data's *Data-Constrained*
entry before you set the number of epochs.

---

## ◇ Frontier: tokenizer-free and learned chunking

These matter for the JEPA direction. A model that learns its own "chunks" has, almost by construction, a natural
unit to predict in latent space.

### ◇ Pagnoni et al. (Meta), *Byte Latent Transformer: Patches Scale Better Than Tokens* (2024) · [2412.09871](https://arxiv.org/abs/2412.09871)

Bytes are grouped into variable-length **patches**, cut where a small byte-level LM's next-byte entropy spikes. A
large latent transformer then runs over the patches. It matches Llama-3-style BPE models at 8B, with better
inference efficiency and robustness to noisy input. Follow-ups: [Fast BLT](https://arxiv.org/abs/2605.08044) (2026)
tackles slow byte-by-byte generation, and [*Breaking the Token Ceiling*](https://arxiv.org/abs/2609.12303) (2026)
distils into smaller byte models.

### ◇ Hwang, Wang & Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (H-Net) (2025) · [2507.07955](https://arxiv.org/abs/2507.07955)

The chunking itself is *learned*, end to end. A routing module places a boundary where adjacent byte
representations differ (by cosine similarity), and a smoothing module keeps the hard decisions differentiable.
A one-stage byte H-Net beats a compute- and data-matched BPE Transformer. Two stages match a token model twice its
size. ICLR 2026. **JEPA link:** H-Net's chunks are learned "concept" units, and predicting the next *chunk
embedding* is exactly what a JEPA-for-text wants. See 07-jepa/fusion-notes.md.

### ◇ Liu et al., *SuperBPE: Space Travel for Language Models* (2025) · [2503.13423](https://arxiv.org/abs/2503.13423)

Two-stage BPE. First learn ordinary subwords, then lift the whitespace pre-tokenization rule so merges can cross
spaces ("by the way" becomes one token). Fewer tokens per byte and better downstream scores at a fixed vocabulary
size. It changes one regex rule in a pipeline like yours, so it is an easy experiment.

### ◇ Minixhofer et al. (AI2), *Bolmo: Byteifying the Next Generation of Language Models* (2025) · [2512.15586](https://arxiv.org/abs/2512.15586)

Instead of training a byte model from scratch, convert an existing subword model (OLMo) into a byte-level one with a
short continued-pretraining stage. This answers the practical question: you don't have to give up a trained
tokenized model to go byte-level.
