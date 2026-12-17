# Fusion notes: JEPA × this LLM

A synthesis of the papers in [README.md](README.md), turned into options for this repo. These are research notes,
not a plan you have approved. Nothing here has been run, and no training starts without your go.

---

## 1 · What the evidence agrees on

Five points that every paper in the folder supports, or at least none contradicts.

**1. Every text JEPA that works keeps a token-level loss as its anchor.**
LLM-JEPA with the CE weight at 0 scores 0%. DLLM-JEPA never drops the diffusion loss. STP and NextLat are added to
next-token prediction. StepJEPA keeps a CE step decoder "for grounding". The one pure-JEPA text model in the
folder, T-JEPA in the Paradox paper, collapses. So **the fusion is CE + λ·JEPA, not JEPA instead of CE.** The
question is what the JEPA term adds on top.

**2. The target must be conditionally concentrated (the JEPA Paradox).**
A squared-error or cosine predictor learns the conditional *mean*. If many different targets are valid given the
context, the mean is a meaningless centroid. Each working method gets concentration in its own way:

| Method | What it predicts | Why the target is nearly determined |
|---|---|---|
| LLM-JEPA | embedding of the *other view* (regex ↔ its description) | Both views fully describe the same object |
| NextLat | next hidden state h_{t+1} | The predictor is **given the next token**, which removes the branching |
| STP | the *direction* of the trajectory (identity predictor) | It asks only for local straightness, not content |
| DLLM-JEPA | pooled embedding of the same text, more heavily masked | Same document, so same meaning |
| StepJEPA | latent of the next *logical step* | Deduction and arithmetic steps are nearly deterministic |
| I-JEPA | large image blocks | Spatial continuity |

The NextLat row is my own reading, not the paper's claim. **The trap for this repo:** "predict the embedding of the
next sentence of a TinyStory" is *not* concentrated. Story continuations are exactly the multimodal case. Any
chunk-level design must condition on something that pins the target down, or predict a distribution (CALM's energy
score, LCM's diffusion head) instead of a point.

**3. Collapse control is solved well enough; pick one tool.**
Either EMA target + stop-gradient + predictor (BYOL, I-JEPA, DLLM-JEPA) or SIGReg (LeJEPA, LeWM, StepJEPA). With a
CE anchor on the *same* hidden states, collapse is less of a risk (DLLM-JEPA's effective rank stayed at the base
model's). When the JEPA term creates a **new** latent space (chunk or step vectors), use SIGReg: it has one
hyperparameter and no EMA copy to keep in memory.

**4. The effects are small and fragile, so seeds matter more than anything.**
The independent audit (*Representation Without Reward*) found no correction-surviving gain over 22 auxiliaries at
1B, 3 seeds. LLM-JEPA's largest gains come from one 8B task with a lenient metric. DLLM-JEPA's stable-setting gain is
+1.8 pp. Plan for effects of ~1–3% and noise of the same size.

**5. Pretraining from scratch at small scale is almost unexplored.**
Nearly every LLM result is fine-tuning a pretrained 1–8B model. LLM-JEPA reports only "encouraging" pretraining.
StepJEPA's from-scratch result is at 19M parameters, but on synthetic reasoning data. **A careful small-scale
pretraining study, CE vs CE+JEPA from step 0 on TinyStories, is a gap this repo can fill.** It is also the regime
where a JEPA term could matter most: the representation has not yet formed.

---

## 2 · Five ways to fuse, ordered by cost and risk

Each option is an *auxiliary loss computed in the training loop*. `gpt.py` itself barely changes. The one change all
of them need: `GPTModel.forward` currently returns `self.out_head(self.final_norm(x))`. It would also need to return
the hidden states (`final_norm(x)`, and for some options intermediate layers), behind a flag, so inference stays as
it is. Per the code-style rule, the *why* of any such change goes in `explanation.md`, not in comments.

### A · STP: trajectory straightening (cheapest)

- **What:** sample positions s < r < t inside each window and add `λ · (1 − cos(h_t − h_r, h_r − h_s))` on the
  final hidden states. Identity predictor, no new parameters.
- **Data:** none extra.
- **Cost:** about zero. A few vector ops on hidden states you already compute.
- **Sweep:** λ ∈ {0.005, 0.01, 0.02, 0.04, 0.08}, from the paper's best range.
- **Success looks like:** lower validation CE at equal tokens, or equal CE with fewer tokens (the paper's 16× data
  efficiency was in fine-tuning). Also lower trajectory curvature.
- **Risk:** the geodesic hypothesis was tested on structured fine-tuning tasks. Narrative text may simply not be
  locally straight. Sample s, r, t **within one story** (see 02-data, cross-story windows).

### B · NextLat: next-latent prediction (recommended first real JEPA)

- **What:** a small MLP `f(h_t, e(x_{t+1})) → ĥ_{t+1}`, with a regression loss to `stopgrad(h_{t+1})`, added to CE.
  Use the tied embedding `e` for the next token. Check the paper for its exact loss form and normalization before
  implementing.
- **Data:** none extra.
- **Cost:** one small MLP per position during training. Nothing at inference.
- **Why first:** the target is concentrated by construction (point 2), it comes with a theory (belief states), and
  it has a practical bonus: the trained MLP can draft tokens for self-speculative decoding (05-inference).
- **Success looks like:** CE equal or better, and more *compact* hidden states (the paper's claim; use its compactness measure
  next to effective rank). A follow-up probe: do the hidden states linearly encode story state (character names,
  location), better than the baseline's?
- **Risk:** at 40M parameters the gain may be within noise. That is why seeds matter (section 3).

### C · LLM-JEPA with TinyStories-Instruct views

- **What:** TinyStories-Instruct pairs each story with its generation instructions (summary, required words,
  features). Use **summary ↔ story** as the two views. Embed each by its last-token final hidden state, predict the
  story's embedding from the summary's with the model's own predictor tokens, and train with CE + λ·(1 − cos).
- **Data:** download TinyStories-Instruct (02-data).
- **Cost:** about 2× per step (two forward passes with gradients).
- **Why:** it reproduces the exact setting where LLM-JEPA showed gains (paired views describing the same content),
  but in pretraining, at small scale, which is untested.
- **Risk:** the summary → story direction is itself somewhat multimodal (many stories fit one summary). The reverse,
  story → summary, is more concentrated. Try both directions. That ablation is itself a test of the Paradox.

### D · Chunk-level latent prediction (H-JEPA flavoured, research-grade)

- **What:** pool hidden states per sentence (or per learned H-Net chunk) into a chunk vector, with SIGReg on chunk
  vectors and a small predictor from previous chunks to the next one, plus CE. Keep the CE decoder so chunks stay
  readable.
- **The hard part:** point 2. Unconditioned next-sentence prediction in stories is multimodal. Options: condition
  the predictor on the next chunk's first token(s) (NextLat at chunk scale), predict a *distribution* (energy score,
  CALM), or predict the *current* chunk's latent from a partly masked version of it (DLLM-style, made causal).
- **Cost:** moderate. New pooling, predictor and SIGReg code.
- **Why:** it is the actual "LLM that thinks in concepts" version of the idea, and closest to LeCun's H-JEPA.
- **Risk:** high. Do it only after A or B gives a positive signal, so the measurement pipeline is already trusted.

### E · StepJEPA-style latent reasoning (separate track)

- **What:** reproduce StepJEPA's 19M from-scratch ProntoQA result: latent step prediction with SIGReg, a step
  decoder, and halting.
- **Data:** ProntoQA or iGSM (synthetic, step-structured). Not TinyStories.
- **Cost:** moderate code (role embeddings, structured attention masks), small compute (19M parameters).
- **Why:** it is the paper's most striking claim (all baselines at chance, StepJEPA near 100%), it is at our scale,
  and it is fresh (Dec 2026), so an independent replication has real value.
- **Risk:** large engineering surface. Code is "planned for release", so check for it before starting.

**Suggested order:** set up a baseline `modern-mini` run (04-pretraining), then **A → B** as ablations against it,
then **C** once TinyStories-Instruct is in, then D or E depending on what A and B show.

---

## 3 · How to measure it (lessons from the audit)

The audit's main finding was that geometry moved and the task metric didn't. So measure both, separately, and with
enough seeds.

**Protocol**
- Identical data order, identical init seed per pair: baseline vs +aux. **≥3 seeds, ideally 5.**
- A sweep over λ on a log scale. A single λ proves nothing.
- Report paired differences (same seed) with a Holm correction over the λ values and variants you try.
- Average validation loss over the last few evaluations (*Signal and Noise*, 04-pretraining).

**Metrics: task side**
- Validation CE per token. The tokenizer is the same, so this is fair (no BPB caveats from *Tokenizer Myths*).
- **Data efficiency:** validation CE at 25%, 50% and 100% of the token budget. STP's main claim is about efficiency,
  not final loss.
- Generation: repetition rate and distinct-n on sampled stories, and the TinyStories grading prompt if an API
  model is available.

**Metrics: representation side** (computed on held-out windows, final layer)
- **Effective rank** of hidden states: `exp(entropy(normalized eigenvalues))`. Collapse shows up as a falling rank.
- **Anisotropy:** mean pairwise cosine of hidden states. Close to 1 means a cone, which is bad.
- **Trajectory curvature:** the mean angle between consecutive velocity vectors h_{t+1} − h_t (Hosseini & Fedorenko).
  STP should lower it.
- **Gradient cosine** between ∇CE and ∇aux on the shared parameters. Near 0 means the auxiliary is doing something
  CE isn't, which is necessary but not sufficient.
- **Linear probes** for story state (is the main character mentioned yet, which character speaks next). This is the
  test of whether "more abstract" representations actually *contain* more.

**What counts as a positive result:** a CE or data-efficiency gain that survives correction across seeds, *with*
a representation change pointing the same way. A representation change alone is the audit's "structured null", and
worth reporting as exactly that.

---

## 4 · Open questions worth an afternoon of thought

1. **Which layer?** Every paper uses the final layer. Interpretability work (00-foundations, *Transformer
   Circuits*) suggests middle layers hold the most abstract features, and DLLM-JEPA's hidden-state changes concentrated in
   middle layers. A JEPA term on a middle layer is a cheap variant of A and B.
2. **Does weight tying interact with JEPA?** Our embeddings are tied to the output head. NextLat feeds `e(x_{t+1})`
   to the predictor, which is the same matrix the CE loss shapes. That may help (a shared space) or hurt (conflicting
   pressure). Worth one ablation with untied embeddings.
3. **Is SIGReg's isotropic-Gaussian target right for an LM's hidden states?** LM hidden states are famously
   anisotropic, with a few massive-activation dimensions. SIGReg on the *main* hidden state may fight CE. On a
   *separate* projected latent (StepJEPA's W_out projection) it shouldn't. Keep JEPA latents in their own projected
   space.
4. **The tokenizer connection.** 75% of our vocabulary never appears in TinyStories (README, fact 1). A JEPA term
   doesn't touch those rows, but a smaller TinyStories tokenizer would change the CE anchor every option relies on.
   Settle the tokenizer *before* the JEPA ablations, not in the middle.
5. **What is the JEPA bet, in Bitter-Lesson terms?** Sutton says the method that scales with compute wins. JEPA's
   claim is that the *objective* sets how much each FLOP learns (Littwin: predictive features before noisy ones).
   The fair test is **data efficiency at a fixed budget**, which is exactly what a small repo can measure honestly.
