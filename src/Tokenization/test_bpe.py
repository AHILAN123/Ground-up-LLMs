"""Run with: python src/Tokenization/test_bpe.py   (pytest also picks these up)"""
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import regex
import tiktoken

from bpe import GPT2_SPLIT_PATTERN, BPETokenizer, merge_pair

VERDICT = (Path(__file__).resolve().parent.parent / "data" / "the-verdict.txt").read_text(encoding="utf-8")
EOT = "<|endoftext|>"

TRICKY = [
    "", " ", "\n\n  \t x  ", "a", "aaaaaaa", "don't we'll I'VE", "naïve café", "नमस्ते दुनिया", "你好，世界",
    "👩‍👩‍👧 family 🎉🎉", "é combining", "\x00\x01 control", "x = foo(bar)[1:] # 3.14159", "a\r\nb", "   trailing   ",
]


def naive_train(text, num_merges):
    """Textbook BPE: recount every pair from scratch at each step. Slow, but easy to trust."""
    words = Counter(regex.findall(GPT2_SPLIT_PATTERN, text))
    words = [(list(w.encode("utf-8")), f) for w, f in words.items()]
    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    while len(vocab) < 256 + num_merges:
        counts = Counter()
        for ids, freq in words:
            for pair in zip(ids, ids[1:]):
                counts[pair] += freq
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < 2:
            break
        merged = vocab[pair[0]] + vocab[pair[1]]
        new_id = next((i for i, b in vocab.items() if b == merged), len(vocab))
        vocab[new_id] = merged
        if pair not in merges:
            merges.append(pair)
        words = [(merge_pair(ids, pair, new_id), freq) for ids, freq in words]
    return merges, vocab


class TestBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.train(VERDICT, 800)
        cls.gpt2 = tiktoken.get_encoding("gpt2")
        cls.ours_gpt2 = BPETokenizer.from_tiktoken(cls.gpt2)

    def test_training_matches_naive_reference(self):
        merges, vocab = naive_train(VERDICT, 600)
        tok = BPETokenizer.train(VERDICT, 856, special_tokens=())
        self.assertEqual(list(tok.merges), merges)
        self.assertEqual(tok.vocab, vocab)

    def test_training_matches_naive_reference_on_repetitive_text(self):
        # A tiny alphabet produces overlapping pairs and different merges that spell the same bytes.
        rng = random.Random(0)
        shared_ids = 0
        for _ in range(200):
            text = " ".join("".join(rng.choices("abc", k=rng.randint(1, 12))) for _ in range(40))
            merges, vocab = naive_train(text, 80)
            tok = BPETokenizer.train(text, 336, special_tokens=())
            self.assertEqual(list(tok.merges), merges)
            self.assertEqual(tok.vocab, vocab)
            self.assertEqual(tok.decode(tok.encode(text)), text)
            shared_ids += len(merges) > len(vocab) - 256
        self.assertGreater(shared_ids, 0, "the case this test exists for never came up")

    def test_round_trip(self):
        for text in TRICKY + [VERDICT]:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_round_trip_random_unicode(self):
        rng = random.Random(0)
        for _ in range(300):
            text = "".join(chr(rng.choice([rng.randrange(0xD800), rng.randrange(0xE000, 0x110000)])) for _ in range(20))
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_matches_tiktoken_gpt2(self):
        self.assertEqual(self.ours_gpt2.n_vocab, self.gpt2.n_vocab)
        for text in TRICKY + [VERDICT, f"one{EOT}two {EOT}"]:
            ids = self.ours_gpt2.encode(text, allowed_special="all")
            self.assertEqual(ids, self.gpt2.encode(text, allowed_special="all"))
            self.assertEqual(self.ours_gpt2.decode(ids), text)

    def test_special_tokens(self):
        ids = self.tok.encode(f"a{EOT}b", allowed_special={EOT})
        self.assertEqual(ids, [ord("a"), self.tok.special_tokens[EOT], ord("b")])
        self.assertEqual(self.tok.decode(ids), f"a{EOT}b")
        with self.assertRaises(ValueError):
            self.tok.encode(f"a{EOT}b")

    def test_vocab_size(self):
        self.assertEqual(self.tok.n_vocab, 800)
        self.assertLess(max(self.tok.encode(VERDICT)), self.tok.n_vocab)
        with self.assertRaises(ValueError):
            BPETokenizer.train("abc", 256)
        self.assertEqual(BPETokenizer.train("", 1000).n_vocab, 257)  # nothing to learn: stops early

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            for tok in (self.tok, self.ours_gpt2):
                tok.save(Path(d) / "tok.json")
                loaded = BPETokenizer.load(Path(d) / "tok.json")
                self.assertEqual(loaded.vocab, tok.vocab)
                self.assertEqual(loaded.encode(VERDICT), tok.encode(VERDICT))


if __name__ == "__main__":
    unittest.main()
