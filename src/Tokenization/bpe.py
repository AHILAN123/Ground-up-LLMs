"""Byte-level Byte Pair Encoding (BPE) tokenizer, from scratch.

How it works
------------
Training
  1. Split the text into word-like chunks with the GPT-2 regex. Merges never cross a chunk boundary.
  2. Turn every chunk into its UTF-8 bytes. The 256 byte values are the starting vocabulary,
     so there is no such thing as an unknown token.
  3. Find the most frequent pair of adjacent tokens, merge it into a new token, and repeat
     until the vocabulary has the requested size.

Encoding
  Split into chunks and bytes the same way, then replay the merges in the order they were learned.

Decoding
  Concatenate the bytes of every token and decode them as UTF-8.

`encode`, `decode` and `n_vocab` follow tiktoken's interface, so this class can be passed
anywhere the project uses a tiktoken encoding (e.g. GPTDataset).
"""
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import regex  # like `re`, but supports \p{L} (any letter) and \p{N} (any number); installed with tiktoken

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def merge_pair(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`, scanning left to right."""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=(), special_tokens=(), byte_order=range(256)):
        """Build a tokenizer from already learned merges. Use `BPETokenizer.train` to learn them.

        merges:         (left_id, right_id) pairs, in the order they were learned
        special_tokens: strings such as "<|endoftext|>" that always map to one token
        byte_order:     byte_order[i] is the byte that token id i stands for (GPT-2 uses its own order)
        """
        self.byte_order = list(byte_order)
        self.vocab = {i: bytes([b]) for i, b in enumerate(self.byte_order)}  # id -> bytes
        self.byte_to_id = {b: i for i, b in enumerate(self.byte_order)}
        self.merges = {}  # (left_id, right_id) -> (rank, merged_id)

        bytes_to_id = {token: i for i, token in self.vocab.items()}
        for rank, (left, right) in enumerate(merges):
            merged = self.vocab[left] + self.vocab[right]
            # Two different merges can spell the same bytes (ab+c and a+bc); they share one id.
            if merged not in bytes_to_id:
                bytes_to_id[merged] = len(self.vocab)
                self.vocab[len(self.vocab)] = merged
            self.merges[left, right] = (rank, bytes_to_id[merged])

        self.special_tokens = {token: len(self.vocab) + i for i, token in enumerate(special_tokens)}
        self._id_to_bytes = self.vocab | {i: s.encode("utf-8") for s, i in self.special_tokens.items()}
        self._cache = {}  # chunk -> ids; the same words come up again and again

    @property
    def n_vocab(self):
        return len(self._id_to_bytes)

    # ---------------------------------------------------------------- training

    @classmethod
    def train(cls, text, vocab_size, special_tokens=("<|endoftext|>",), min_frequency=2):
        """Learn merges from `text`.

        `vocab_size` includes the 256 bytes and the special tokens. Training stops early, with a
        smaller vocabulary, once no pair occurs at least `min_frequency` times.
        """
        if vocab_size < 256 + len(special_tokens):
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")

        # Special tokens are never split or merged, so they must not influence the statistics.
        parts = regex.split("|".join(map(regex.escape, special_tokens)), text) if special_tokens else [text]
        chunk_freqs = Counter(chunk for part in parts for chunk in regex.findall(GPT2_SPLIT_PATTERN, part))

        # Work on unique chunks weighted by frequency instead of on the full text.
        words = [list(chunk.encode("utf-8")) for chunk in chunk_freqs]
        freqs = list(chunk_freqs.values())

        pair_counts = Counter()
        pair_to_words = defaultdict(set)  # which words may contain a pair, so a merge touches only those
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[w]
                pair_to_words[pair].add(w)

        # Max-heap on count; ties go to the smallest ids, which makes training deterministic.
        # Entries are not updated in place: a changed pair is pushed again and stale entries are skipped.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        vocab = {i: bytes([i]) for i in range(256)}
        bytes_to_id = {token: i for i, token in vocab.items()}
        merges = {}  # used as an ordered set

        while len(vocab) + len(special_tokens) < vocab_size and heap:
            neg_count, pair = heapq.heappop(heap)
            if -neg_count != pair_counts[pair]:
                continue  # stale entry
            if -neg_count < min_frequency:
                break

            merged = vocab[pair[0]] + vocab[pair[1]]
            new_id = bytes_to_id.setdefault(merged, len(vocab))
            vocab[new_id] = merged
            # A pair can come back after it was merged, when another merge spells one of its halves
            # (see __init__). Its original position in the merge order is the one that counts.
            merges.setdefault(pair)

            changed = set()
            for w in pair_to_words.pop(pair):
                old = words[w]
                new = merge_pair(old, pair, new_id)
                if len(new) == len(old):
                    continue  # an earlier merge already removed the pair from this word
                for p in zip(old, old[1:]):
                    pair_counts[p] -= freqs[w]
                    changed.add(p)
                for p in zip(new, new[1:]):
                    pair_counts[p] += freqs[w]
                    pair_to_words[p].add(w)
                    changed.add(p)
                words[w] = new

            for p in changed:
                if pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
                else:
                    del pair_counts[p]

        return cls(merges, special_tokens)

    # ---------------------------------------------------------------- encoding

    def _encode_chunk(self, chunk):
        ids = self._cache.get(chunk)
        if ids is None:
            ids = [self.byte_to_id[b] for b in chunk.encode("utf-8")]
            while len(ids) > 1:
                # Apply the earliest learned merge that is possible anywhere in the chunk.
                pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, (float("inf"),))[0])
                if pair not in self.merges:
                    break
                ids = merge_pair(ids, pair, self.merges[pair][1])
            self._cache[chunk] = ids
        return ids

    def _encode_ordinary(self, text):
        return [i for chunk in regex.findall(GPT2_SPLIT_PATTERN, text) for i in self._encode_chunk(chunk)]

    def encode(self, text, allowed_special=()):
        """Convert text to token ids.

        As in tiktoken, a special token in the text is an error unless it is listed in
        `allowed_special` (or that is "all"), so untrusted text cannot inject control tokens.
        """
        allowed = set(self.special_tokens) if allowed_special == "all" else set(allowed_special)
        for token in self.special_tokens:
            if token not in allowed and token in text:
                raise ValueError(f"text contains special token {token!r}; pass allowed_special={{{token!r}}} to allow it")

        allowed &= set(self.special_tokens)
        if not allowed:
            return self._encode_ordinary(text)

        # Longest first, so that a special token that is a prefix of another one does not shadow it.
        pattern = "|".join(regex.escape(t) for t in sorted(allowed, key=len, reverse=True))
        ids = []
        for part in regex.split(f"({pattern})", text):
            if part in allowed:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode_bytes(self, ids):
        return b"".join(self._id_to_bytes[i] for i in ids)

    def decode(self, ids):
        """Convert token ids to text. Bytes that are not valid UTF-8 (e.g. half an emoji) become U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------- persistence

    def save(self, path):
        data = {
            "byte_order": self.byte_order,
            "special_tokens": list(self.special_tokens),
            "merges": list(self.merges),
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(pair) for pair in data["merges"]], data["special_tokens"], data["byte_order"])

    @classmethod
    def from_tiktoken(cls, encoding):
        """Rebuild a GPT-2 style tiktoken encoding with this class, to check our encoder against a reference."""
        ranks = encoding._mergeable_ranks  # bytes -> id, and for GPT-2 the id is also the merge order
        tokens = sorted(ranks, key=ranks.get)

        merges = []
        for token in tokens[256:]:
            # tiktoken stores only the merged bytes. The pair it was made from is what is left
            # after applying every earlier merge to those bytes.
            parts = [bytes([b]) for b in token]
            while len(parts) > 2:
                rank, i = min((ranks.get(parts[i] + parts[i + 1], float("inf")), i) for i in range(len(parts) - 1))
                parts[i:i + 2] = [parts[i] + parts[i + 1]]
            merges.append((ranks[parts[0]], ranks[parts[1]]))

        return cls(merges, sorted(encoding._special_tokens, key=encoding._special_tokens.get), [t[0] for t in tokens[:256]])


if __name__ == "__main__":
    text = (Path(__file__).resolve().parent.parent / "data" / "the-verdict.txt").read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(text, vocab_size=1000)
    sample = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
    ids = tokenizer.encode(sample, allowed_special="all")
    print("vocab size:", tokenizer.n_vocab)
    print("ids:       ", ids)
    print("tokens:    ", [tokenizer.decode([i]) for i in ids])
    print("round trip:", tokenizer.decode(ids) == sample)
