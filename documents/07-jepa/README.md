# 07 · JEPA, and fusing it with an LLM

The research direction of this repo. The folder has two parts:

- **This file**: the reading list, in five layers. It starts with why JEPA exists, goes through the vision results
  that made it credible, then the 2025–26 attempts to bring it to language, the critiques of those attempts, and
  the adjacent ideas (concept-level and latent-reasoning models) that a fusion would draw on.
- **[fusion-notes.md](fusion-notes.md)**: the synthesis. What the evidence agrees on, five concrete ways to add
  JEPA to *this* repo ranked by cost and risk, and how to measure whether it worked.

You read LLM-JEPA and its summary on 17 Dec. This folder is built around that paper: what came before it, what
followed, and who disagrees.

## JEPA in one paragraph

A generative model (GPT, MAE) predicts the *input itself*: the next token, the missing pixels. A **Joint-Embedding
Predictive Architecture** encodes a context view x and a target view y with encoders, and trains a **predictor** to
map the context's embedding to the target's *embedding*. The loss lives in representation space, so the model can
ignore unpredictable surface detail (the exact word choice, the leaf texture) and keep what is predictable. The
catch is **collapse**. If every input maps to the same vector, prediction is trivially perfect. So every JEPA needs
an anti-collapse mechanism: an EMA target encoder with stop-gradient, variance/covariance penalties, or (since
2025) SIGReg. The open question for text: a sentence's continuation is *multimodal* (many valid next sentences),
and a single predicted vector regresses to their average. See *The JEPA Paradox* below.

---

## 1 · Why: the position and the self-supervised lineage

### ★ LeCun, *A Path Towards Autonomous Machine Intelligence* (2022) · [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf)

**Why it's here.** The manifesto that defines JEPA, and the argument against pure token prediction you are testing.

**Core idea.** An architecture for agents built around a learned **world model** that predicts in an abstract
representation space, not in pixel or token space, because the world's details are not predictable. JEPA is the
building block. Stacking JEPAs at different time scales gives H-JEPA (hierarchical prediction), and it is framed
as an energy-based model. Generative and contrastive methods are argued to be the wrong long-term path.

**For this repo.** Read sections on JEPA and H-JEPA closely and skim the rest. H-JEPA (predict short-term in
low-level latents, long-term in high-level latents) is the conceptual parent of every "chunk-level" idea in
fusion-notes.md.

### ★ Grill et al., *Bootstrap Your Own Latent* (BYOL) (2020) · [2006.07733](https://arxiv.org/abs/2006.07733)

**Why it's here.** It is the first clean demonstration that predicting another view's *embedding*, with no negative
examples, does not collapse. JEPA inherits its anti-collapse machinery.

**Core idea.** An online network plus a **predictor** predicts the output of a **target network** (an exponential
moving average of the online weights) on a different augmentation of the same image. Stop-gradient on the target.
The asymmetry (predictor on one side, EMA on the other) is what prevents collapse, and the dynamics behind this
were explained only later.

**For this repo.** The "predictor + EMA + stop-gradient" triple is exactly what *Representation Without Reward*
(section 4) tested on an LLM, and found no reliable gain from. Know it well.

### ★ Bardes, Ponce & LeCun, *VICReg* (2021) · [2105.04906](https://arxiv.org/abs/2105.04906)

**Why it's here.** It is the *explicit* alternative to BYOL's architectural tricks, and the conceptual parent of
SIGReg.

**Core idea.** Three loss terms. **Invariance**: MSE between the two views' embeddings. **Variance**: a hinge
keeping each dimension's batch standard deviation above a threshold. **Covariance**: push off-diagonal covariance to
zero so the dimensions carry different information. Collapse is prevented by the loss itself, with no EMA and no
predictor asymmetry.

### ◆ Baevski et al., *data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language* (2022) · [2202.03555](https://arxiv.org/abs/2202.03555)

**Why it's here.** It is the forgotten precursor. Latent prediction applied to *text* worked, back in 2022.

**Core idea.** One recipe for three modalities. A student sees a masked input and regresses the EMA teacher's
*averaged top-K layer representations* of the unmasked input. For text it matched RoBERTa-style masked LM. The
targets are contextual, so they already carry the information the context fixes.

**For this repo.** Averaging over layers and *contextualized* targets are both choices that reduce target ambiguity,
which is the JEPA Paradox's concern. Keep them in mind as design levers.

### ◆ Balestriero, LeCun et al., *A Cookbook of Self-Supervised Learning* (2023) · [2304.12210](https://arxiv.org/abs/2304.12210)

**Why it's here.** The map: contrastive, self-distillation and canonical-correlation families, and the practical
tricks (projectors, augmentations, batch sizes) papers leave unstated. Use it as the reference when a JEPA paper
assumes SSL background.

---

## 2 · JEPA proper (vision and world models)

### ★ Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA) (2023) · [2301.08243](https://arxiv.org/abs/2301.08243)

**Why it's here.** The first concrete JEPA, and the template that LLM-JEPA, T-JEPA and DLLM-JEPA all copy.

**Core idea.** From one image, encode a large *context* block and predict the representations of several *target*
blocks, produced by an EMA target encoder from the full image. The predictor is a narrow ViT that takes positional
mask tokens for the targets. No hand-crafted augmentations. **Masking design is everything**: targets must be large
enough to be semantic, and the context informative but spatially spread out. Much more compute-efficient than
pixel-reconstruction MAE for semantic features.

**For this repo.** The lesson that carries over: *what* you choose to predict (the target's size and position)
matters more than the network. For text, that means choosing the unit (token, span, sentence, step) is the main
design decision.

### ◆ Bardes et al., *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA) (2024) · [2404.08471](https://arxiv.org/abs/2404.08471)

**Core idea.** I-JEPA for video, with spatio-temporal masks. It learns from feature prediction alone, with no pixel
reconstruction, no text supervision and no negatives, and the frozen features work on both motion- and
appearance-heavy tasks. Video is a *sequence*, the closest vision analogue to text.

### ◆ Assran et al. (Meta), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* (2025) · [2506.09985](https://arxiv.org/abs/2506.09985)

**Why it's here.** It is the best evidence that a JEPA world model is *useful*, not only a good feature extractor.

**Core idea.** Pretrained on over 1M hours of video. Then **V-JEPA 2-AC**, an action-conditioned predictor
post-trained on under 62 hours of unlabeled robot video, plans pick-and-place by model-predictive control in latent
space, zero-shot on Franka arms in two labs. Aligned with an 8B LLM it gives strong video QA. That alignment, an
LLM consuming JEPA latents, is the simplest kind of "fusion".

### ◆ Garrido et al., *Learning and Leveraging World Models in Visual Representation Learning* (IWM) (2024) · [2403.00504](https://arxiv.org/abs/2403.00504)

**Why it's here.** It shows the *predictor* is a world model you can keep and use, not a training scaffold to throw
away.

**Core idea.** The predictor is conditioned on the transformation applied (e.g. colour jitter parameters) and must
predict its effect in latent space. Depending on the predictor's capacity and conditioning, the representation
becomes either *invariant* or *equivariant*, and the trained predictor can be fine-tuned for downstream tasks.

**For this repo.** In an LLM fusion, a predictor conditioned on "what happens next" is exactly NextLat's design:
it conditions on the next token. See fusion-notes.md.

### ◆ Littwin et al. (Apple), *How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks* (2024) · [2407.03475](https://arxiv.org/abs/2407.03475)

**Why it's here.** It is the cleanest theoretical answer to "why predict in latent space at all?"

**Core idea.** In deep linear networks, reconstruction objectives (MAE) learn high-*variance* features first. JEPA
objectives learn **high-influence** features first: those with large regression coefficients, which are the
predictive ones. JEPA's bias toward predictive features over noisy-but-large ones grows with depth.

**For this repo.** This is the theoretical case *for* the fusion. Token prediction is reconstruction in input space,
and a JEPA term should tilt the representation toward predictive structure. Whether that survives in practice is
section 4.

### ★ Balestriero & LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* (2025) · [2511.08544](https://arxiv.org/abs/2511.08544) · [code](https://github.com/rbalestr-lab/lejepa)

**Why it's here.** It replaces the fragile collection of anti-collapse tricks with one principled loss, **SIGReg**,
now used by LeWM and StepJEPA. This is the tool you would use.

**Core idea.** The paper argues that the optimal embedding distribution for downstream tasks is an **isotropic
Gaussian**. SIGReg (Sketched Isotropic Gaussian Regularization) enforces it cheaply. Project the batch's
embeddings onto random directions, then test each 1-D projection against N(0,1) by matching characteristic
functions (Epps–Pulley). By the Cramér–Wold theorem, matching all 1-D projections matches the full distribution.
Linear cost, bounded gradients, **one** trade-off hyperparameter, no EMA, no stop-gradient, no
teacher/student. Scales to a 1.8B ViT-g. Minibatch SIGReg has a small O(1/N) bias.

**For this repo.** If a fusion adds a *new* latent space (chunk or step embeddings), SIGReg on that space is the
default anti-collapse choice. `pip install lejepa`, or reimplement it: the math is short.

### ◇ Maes, Le Lidec, Scieur, LeCun & Balestriero, *LeWorldModel: Stable End-to-End JEPA from Pixels* (2026) · [2603.19312](https://arxiv.org/abs/2603.19312) · [code](https://github.com/lucas-maes/le-wm)

**Why it's here.** It proves the SIGReg recipe works *end to end at laptop scale*: ~15M parameters, trained on one
GPU in a few hours.

**Core idea.** Two losses: next-embedding prediction, plus SIGReg on the latents. No pretrained encoder, no EMA, no
stop-gradient, and six loss hyperparameters cut to one. It plans up to 48× faster than foundation-model world
models, and its latents encode physical quantities. It flags physically implausible events through "surprise".

**For this repo.** This is the existence proof that JEPA + SIGReg is trainable at our scale. Read the code before
writing any JEPA loss here.

---

## 3 · JEPA meets language models (2025–26)

Read in this order. LLM-JEPA is the baseline everything else reacts to.

### ✓ Huang, LeCun & Balestriero, *LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures* (ICLR 2026) · [2509.14252](https://arxiv.org/abs/2509.14252) · [code](https://github.com/galilai-group/llm-jepa)

In your log (17 Dec). In brief: loss = next-token CE + λ · JEPA, where the two **views** are naturally paired texts
describing the same thing (NL description ↔ regex, question ↔ SQL). Each view's embedding is the last token's
final-layer hidden state. The predictor is the LLM itself, run on appended predictor tokens. The loss is cosine
distance. Gains on NL-RX, GSM8K, Spider and Rotten Tomatoes across Llama-3, Gemma-2, OpenELM and OLMo, mostly in
fine-tuning, with "encouraging" pretraining results. **Two limits every follow-up attacks:** it needs paired views,
and it costs about 2× compute (two forward passes with gradients). Also note, from the ablation quoted in the
Paradox paper: with the CE weight set to 0 (JEPA alone), accuracy is **0%**.

### ★ Huang, LeCun & Balestriero, *Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA* (STP) (2026) · [2602.22617](https://arxiv.org/abs/2602.22617)

**Why it's here.** Same authors, fixing both LLM-JEPA limits. No views, no extra passes, one line of loss.

**Core idea.** The "Geodesic Hypothesis": error-free hidden-state trajectories along a sequence are locally
straight. For random positions s < r < t, minimize `1 − cos(h_t − h_r, h_r − h_s)`, which pushes the trajectory
into a thin tube around a straight line. The predictor is the **identity**. A learned linear predictor did
*worse*, which the paper predicted. λ ≈ 0.01–0.08. It reports matching full-data accuracy with **1/16 of the data**
on NL-RX-SYNTH, and gains across six datasets and several model families (1B–8B).

**For this repo.** The cheapest possible experiment (fusion-notes.md, option A). Caveats: all evidence is
fine-tuning on fairly structured tasks, and the audit in section 4 could not reproduce STP's gain under LoRA.

### ★ Teoh, Tomar et al., *Next-Latent Prediction Transformers Learn Compact World Models* (NextLat) (2025) · [2511.05963](https://arxiv.org/abs/2511.05963)

**Why it's here.** In my reading it is the most principled text JEPA, because it sidesteps the centroid problem by
construction.

**Core idea.** Alongside next-token loss, a small MLP transition model predicts the **next hidden state from the
current hidden state *and the next token***, with a detached target. The authors prove the hidden states then
converge to **belief states**: compressed sufficient statistics of the history. No parameters or compute are added
at inference. Training stays parallel. The transition model can also draft for self-speculative decoding (up to
3.3× faster).

**For this repo.** Conditioning on the next token removes the branching ambiguity the Paradox paper worries about:
given x_{t+1}, h_{t+1} is nearly deterministic. That is why it is option B in fusion-notes.md. (This
interpretation is mine, not the paper's.)

### ◇ Nam, *DLLM-JEPA: JEPA for Masked Diffusion Language Models* (2026) · [2606.00091](https://arxiv.org/abs/2606.00091)

**Why it's here.** It shows how a *bidirectional* model gets JEPA views for free, and its ablations are informative.

**Core idea.** In a masked diffusion LM (LLaDA, Dream), two views are the *same text* at two masking rates (20% and
70%). The context view's single gradient forward pass gives both the diffusion logits and the JEPA embedding. The
target comes from an EMA copy with no gradient. That is 33% fewer FLOPs than LLM-JEPA and works on any text.
Modest stable gains (+1.8 pp on GSM8K). Ablations: **symmetric** views do *worse* than the baseline, and removing
the predictor loses most of the few-shot gain. So the asymmetry and the predictor are both doing real work.

**For this repo.** We are causal, not bidirectional, but the lesson carries over: the two views must differ in
*difficulty*, not only in sample.

### ◇ Elshabrawy, Utiyama & Aji, *StepJEPA: Step-Level Joint-Embedding Prediction for Adaptive Latent Reasoning* (Dec 2026) · [2611.40377](https://arxiv.org/abs/2611.40377)

**Why it's here.** It is the most ambitious fusion so far. The *reasoning step* becomes the unit of latent
prediction, inside one ordinary causal transformer.

**Core idea.** Each logical step is pooled into K=2 latent vectors (with LayerNorm onto the unit-variance sphere).
The same backbone, distinguished by role embeddings and attention masks, plays four roles: step encoder, latent
transition predictor (JEPA loss against stop-gradient step encodings), step decoder (CE, so every latent can be read
as text), and answer readout. SIGReg prevents collapse, and a halting head decides when to stop. Under 1% extra
parameters. Results: a **19M model from scratch** learns ProntoQA deduction (98.6%) where CoT and latent baselines
stay at chance. At 1B it beats explicit CoT by 25 points on deeper-than-trained arithmetic, with 3.2× fewer
forward passes. **But** on GSM8K it still trails explicit CoT at 1B (46.7 vs 62.0), and the preprint is weeks old.

**For this repo.** A 19M from-scratch result on synthetic reasoning data is within reach of the M4. It would be a
separate track from TinyStories (fusion-notes.md, option E).

### ◇ Chen, Shukor et al. (Meta), *VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language* (ICLR 2026) · [2512.10942](https://arxiv.org/abs/2512.10942)

**Why it's here.** It is the clearest instance of a model that answers *in embedding space* and only decodes to
tokens when needed.

**Core idea.** It predicts continuous embeddings of the target text instead of generating tokens, and a light text
decoder runs only on demand. It matches a token-generative VLM with 50% fewer trainable parameters. Selective
decoding cuts decoding operations by ~2.85×. At 1.6B it is comparable to InstructBLIP and QwenVL on VQA.

**For this repo.** It shows what "LLM fused with JEPA" can look like at the *output* side, not only as an auxiliary
loss.

---

## 4 · The critiques: read before believing section 3

### ★ Dinh & Vo, *The JEPA Paradox in Language: The Geometry of Linguistic Alternatives* (2026) · [2607.23531](https://arxiv.org/abs/2607.23531)

**Why it's here.** It explains *why* pure JEPA hasn't taken over text, and names the property a text JEPA target
must have.

**Core idea.** Deterministic JEPA with squared error learns the **conditional mean** of the target representation.
That is only useful when the target is **conditionally concentrated**: given the context, valid targets cluster
around one point. Image patches mostly are, because of spatial continuity. Masked text mostly isn't ("the cat
_ on the mat": sat, lay, slept…), so the predictor regresses to a meaningless **centroid**. Alternatively the
encoder merges the alternatives, which is collapse. A matched comparison shows this: an I-JEPA on images stays
healthy, while a T-JEPA (BERT-large on C4) shows MI saturation, then rank collapse, then poor transfer, across five
seeds. Appendix J explains why LLM-JEPA and DLLM-JEPA still work: the CE/diffusion loss resolves the ambiguity
and JEPA adds structure on top. Appendix K: SIGReg prevents collapse but doesn't fix predictability.

**For this repo.** This is the single most important design constraint. **Predict what the context nearly
determines.** It is the organizing principle of fusion-notes.md.

### ★ Sengupta (JPMorgan), *Representation Without Reward: A JEPA Audit for LLM Fine-Tuning* (2026) · [2605.15394](https://arxiv.org/abs/2605.15394)

**Why it's here.** It is a careful, pre-registered, *negative* result. It shows what rigorous evaluation of a JEPA
auxiliary looks like.

**Core idea.** 22 JEPA-style auxiliaries (STP variants, SIGReg, VICReg, CPC, BYOL-LLM, I-JEPA-LLM, a
"decoder-visible" JEPA) on Llama-3.2-1B, LoRA, NL-RX. Several cells reach p < 0.10 uncorrected, but **none
survives Bonferroni or Holm correction**. A full-fine-tuning replication of the most promising one is also null.
The auxiliaries *do* change hidden-state geometry (curvature, anisotropy, variance). The change just doesn't reach
the decoded exact-match metric. Their conclusion: "hidden geometry and decoded accuracy are weakly coupled".

**For this repo.** (1) Use ≥3–5 seeds and correct for multiple comparisons. (2) Measure representation changes and
task metrics *separately*, because a change in one is not a change in the other. (3) Note its limits: n=3 seeds,
one model, one task family, LoRA for most cells. Pretraining from scratch, our setting, is untested by both camps.

---

## 5 · Adjacent: latent and concept-level language models

None of these are called JEPA, but each answers part of "what should an LLM predict, if not the next token?"

### ◆ LCM team (Meta), *Large Concept Models: Language Modeling in a Sentence Representation Space* (2024) · [2412.08821](https://arxiv.org/abs/2412.08821)

**Core idea.** Autoregression over **sentences**: predict the next SONAR sentence embedding (variants with MSE
regression, diffusion and quantization), and decode with SONAR's frozen decoder. Language-agnostic, with strong
zero-shot multilingual transfer. The plain MSE variant was weakest and diffusion did better. That is the Paradox's
centroid problem, observed in practice.

### ◇ Shao et al., *Continuous Autoregressive Language Models* (CALM) (2025) · [2510.27688](https://arxiv.org/abs/2510.27688)

**Core idea.** An autoencoder compresses a chunk of K tokens into one continuous vector, and the LM predicts the
next *vector*. Because a single regression target would average the alternatives, the head is trained with an
**energy score** (a likelihood-free, distribution-matching loss), so it can sample. Fewer generation steps per
token. This is the generative counterpart to JEPA's answer to multimodality.

### ◆ Hao et al. (Meta), *Training LLMs to Reason in a Continuous Latent Space* (Coconut) (2024) · [2412.06769](https://arxiv.org/abs/2412.06769)

**Core idea.** Feed the last hidden state back in as the next input embedding (a "continuous thought") instead of
decoding a token. A curriculum gradually replaces written chain-of-thought steps with latent ones. Latent thoughts
can hold several candidate next steps at once (breadth-first search) on planning tasks, but it trails CoT on
GSM8K. StepJEPA is the direct successor.

### ◆ Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn) (2025) · [2502.05171](https://arxiv.org/abs/2502.05171), and Zhu et al., *Scaling Latent Reasoning via Looped Language Models* (Ouro) (2025) · [2510.25741](https://arxiv.org/abs/2510.25741)

**Core idea.** Reason in depth instead of tokens: loop a shared block more times at test time. Ouro pretrains
looped models with a learned early exit, and small looped models match much larger standard ones. This is the
vertical counterpart to the horizontal latent steps of Coconut and StepJEPA. Related to the looped-LM paper in your
log (16 Dec).

### ◇ H-Net (dynamic chunking): see 01-tokenization

Learned, content-dependent chunks are a ready-made unit for chunk-level latent prediction. They are the bridge
between the tokenization stage and a hierarchical (H-JEPA-like) LLM.
