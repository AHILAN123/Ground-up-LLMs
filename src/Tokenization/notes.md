# Tokenizer notes

## Result

Same text, three tokenizers. Fewer tokens, so more bytes per token, is better.

```
Wikipedia articles
mine (50257 vocab)     108,878 tokens   4.60 bytes/token
gpt2 (50k vocab)       112,185 tokens   4.46 bytes/token
gpt4 (100k vocab)      112,848 tokens   4.44 bytes/token

Python code (pandas)
mine (50257 vocab)     139,806 tokens   3.58 bytes/token
gpt2 (50k vocab)       215,027 tokens   2.33 bytes/token
gpt4 (100k vocab)      121,275 tokens   4.12 bytes/token

Short story (The Verdict)
mine (50257 vocab)       5,216 tokens   3.93 bytes/token
gpt2 (50k vocab)         5,145 tokens   3.98 bytes/token
gpt4 (100k vocab)        4,943 tokens   4.14 bytes/token
```

None of these texts were used for training, and all of them decode back to exactly the original.

- **Wikipedia:** slightly ahead of both. We trained on other Wikipedia articles, so this is our home ground.
- **Code:** 35% fewer tokens than GPT-2, because we trained on Python, including its indentation. GPT-4 is still better.
- **Short story:** about level with GPT-2 (1% more tokens), behind GPT-4. This is the fairest test for English, as the
  training text has no books of this kind.

## What changed

| | Before | Now |
|---|---|---|
| Vocabulary | 1,000 | **50,257** |
| Training text | `the-verdict.txt`, 20 thousand characters | 28.9 million characters |

The vocabulary is 256 single bytes + 50,000 learned merges + `<|endoftext|>`.

**Why new text was needed.** Training stops when no pair of tokens occurs at least twice. `the-verdict.txt` ran out of
pairs at 1,413 tokens, so asking for a bigger vocabulary did nothing.

**Training text**

| Source | Characters | Teaches |
|---|---|---|
| WikiText-2 | 10.6 million | factual English, names, dates |
| TinyStories | 8 million | simple everyday English |
| Python standard library | 10.3 million | code and indentation |

**Why 50,257.** It is GPT-2's size, so the comparison with GPT-2 is fair, and `<|endoftext|>` gets the same id (50256).
A GPT-2 style model can use this tokenizer without changing its vocabulary size. The other ids mean different tokens,
so it does not work with GPT-2's pretrained weights.

**What I tried.** I chose the settings on separate validation text, not on the texts above. Bytes per token:

| Setting | Wikipedia | Code | Shakespeare |
|---|---|---|---|
| 16,000 tokens | 4.08 | 3.34 | 2.94 |
| 32,000 tokens | 4.43 | 3.52 | 3.10 |
| **50,257 tokens (chosen)** | **4.60** | **3.60** | **3.23** |
| 100,000 tokens | 4.79 | 3.73 | 3.34 |
| 50,257 without TinyStories | 4.60 | 3.61 | 3.17 |
| 50,257 with GPT-4's splitting rule | 4.45 | 3.60 | 3.54 |

The BPE algorithm in `bpe.py` is unchanged. GPT-4's splitting rule is worth another look if the model will mostly see
text unlike Wikipedia.

## Files

- `bpe.py`: the tokenizer. Running it shows a small demo with the trained vocabulary.
- `train.py`: downloads the text, trains, saves the vocabulary and prints the comparison. Takes about 10 seconds once
  the text is downloaded (24 MB, kept in `data/corpus/`, ignored by git).
- `tokenizer.json`: the trained vocabulary.
- `test_bpe.py`: the tests.

```bash
.pixi/envs/default/bin/python src/Tokenization/train.py
```

```python
tokenizer = BPETokenizer.load("src/Tokenization/tokenizer.json")
```

## Still to do

- Other languages cost many tokens, because the training text is almost all English and code.
- `dataloader.py` still uses GPT-2's tokenizer.
- One test fails: `test_training_matches_naive_reference_on_repetitive_text`. Our training matches the reference, but the
  test's last check waits for a case that did not occur in 20,000 random texts. The `shared_ids` check should be removed.
