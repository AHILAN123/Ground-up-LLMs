# 06 · Post-training

Turning a pretrained next-token model into something that follows instructions, has preferences, or reasons. This
comes after Stage 4, so the folder is short. It follows the actual historical sequence, so you can see *why* each
method replaced the previous one. For a TinyStories model, the realistic first step is SFT on TinyStories-Instruct
(see 02-data).

---

## Already in your log

- ✓ Raschka, [*LLM Training: RLHF and its alternatives*](https://magazine.sebastianraschka.com/p/llm-training-rlhf-and-its-alternatives) and [*Understanding Reasoning LLMs*](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms).
- ✓ Grootendorst, [*A Visual Guide to Reasoning LLMs*](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-reasoning-llms), and Raschka's *Build a reasoning model from scratch* video series.

---

## ★ Nathan Lambert, *RLHF Book* · [rlhfbook.com](https://rlhfbook.com)

**Why it's here.** One free, maintained textbook covering the whole post-training stack: instruction tuning, reward
models, PPO, DPO, rejection sampling, RL with verifiable rewards, and evaluation. Read it as the spine, and dip into
the papers below for detail.

## ★ Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT) (2022) · [2203.02155](https://arxiv.org/abs/2203.02155)

**Why it's here.** It is the recipe every later method is defined against.

**Core idea.** Three stages: SFT on demonstrations, a reward model trained on human rankings, then PPO against that
reward with a KL penalty to the SFT model. Labelers preferred the 1.3B InstructGPT over the 175B GPT-3. Alignment
can beat scale.

**For this repo.** Only the SFT stage is realistic for us. Still, understanding the KL penalty here makes DPO's
derivation obvious.

## ★ Zhou et al., *LIMA: Less Is More for Alignment* (2023) · [2305.11206](https://arxiv.org/abs/2305.11206)

**Why it's here.** It reframes SFT. The model learns its *knowledge* in pretraining, and SFT mainly teaches a
*format*.

**Core idea.** 1,000 carefully curated examples were enough to make a 65B model competitive with far larger tuned
models. This is the "superficial alignment hypothesis".

**For this repo.** For SFT on TinyStories-Instruct, quality and format consistency matter more than quantity. A few
thousand clean examples is a reasonable starting point.

## ★ Rafailov et al., *Direct Preference Optimization* (DPO) (2023) · [2305.18290](https://arxiv.org/abs/2305.18290)

**Why it's here.** It removed the reward model and PPO from preference tuning, and it is a beautiful derivation.

**Core idea.** The KL-regularized RLHF objective has a closed-form optimal policy. Rearrange it and the reward
becomes a log-ratio between the policy and a reference model. Substituting that into the Bradley-Terry preference
loss gives a simple classification loss on (chosen, rejected) pairs. No sampling, no reward model.

**For this repo.** Work through the derivation by hand once. It is the best exercise in "the loss is the design".
The same habit of mind applies to designing a JEPA loss.

## ◆ Shao et al. (DeepSeek), *DeepSeekMath* (GRPO) (2024) · [2402.03300](https://arxiv.org/abs/2402.03300), and DeepSeek-AI, *DeepSeek-R1* (2025) · [2501.12948](https://arxiv.org/abs/2501.12948)

**Why it's here.** GRPO is *the* RL algorithm of the reasoning-model era, and R1 showed what it can do.

**Core idea.** GRPO drops PPO's value network. Sample a group of answers per prompt, and use each answer's reward
relative to the group mean (divided by the std) as its advantage. R1-Zero applied it with rule-based, *verifiable*
rewards (correct answer, correct format) directly to a base model. Long chain-of-thought, self-verification and
"aha" moments emerged without any reasoning demonstrations.

**For this repo.** Connects to the "Build a reasoning model from scratch" series in your log. Also relevant to
07-jepa: StepJEPA and Coconut are attempts to get reasoning *without* verbalizing the chain-of-thought.

## ◆ Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO) (2025) · [2503.20783](https://arxiv.org/abs/2503.20783)

**Why it's here.** It is the corrective to the R1 hype. Read it straight after R1.

**Core idea.** Some "emergent" behaviour was already in the base models. GRPO's length normalization and std
normalization bias it toward ever-longer *wrong* answers. Dr. GRPO removes those terms, and gets the same accuracy
with far fewer tokens.

**For this repo.** A general lesson that applies to JEPA papers too: check which part of a reported gain comes from
the method, and which from a normalization detail or the base model.

## ◆ Lambert et al. (AI2), *Tülu 3: Pushing Frontiers in Open Language Model Post-Training* (2024) · [2411.15124](https://arxiv.org/abs/2411.15124)

**Why it's here.** A fully open post-training recipe: data, code, evaluation and every ablation. It is the best
worked example of SFT → DPO → RLVR in one pipeline.

**Core idea.** Curated SFT mixtures, on-policy preference data for DPO, then **RL with Verifiable Rewards** on math
and instruction-following, with a decontaminated evaluation suite.

**For this repo.** Reference for *how to organize* post-training experiments, much like FineWeb is for data.
