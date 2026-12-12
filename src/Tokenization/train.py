"""Train our BPE tokenizer, save it to tokenizer.json and compare it with GPT-2 and GPT-4.

Run with: python src/Tokenization/train.py
"""
import io
import os
import re
import sysconfig
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "corpus"  # downloads, ignored by git
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CACHE / "tiktoken"))

import tiktoken

from bpe import BPETokenizer

VOCAB_SIZE = 50257  # same as GPT-2, so <|endoftext|> is also id 50256
OUTPUT = Path(__file__).resolve().parent / "tokenizer.json"

WIKITEXT_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
STORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
STDLIB = Path(sysconfig.get_paths()["stdlib"])
PACKAGES = Path(sysconfig.get_paths()["purelib"])


def download(url):
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        print("downloading", path.name)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
    return path.read_bytes()


def wikipedia(split):
    with zipfile.ZipFile(io.BytesIO(download(WIKITEXT_URL))) as z:
        text = z.read(f"wikitext-2-raw/wiki.{split}.raw").decode("utf-8")
    # WikiText puts spaces around punctuation ("1 @,@ 000 , and"); undo that so it reads like normal text.
    text = re.sub(r" @([-,.])@ ", r"\1", text)
    text = re.sub(r" ([,.;:!?)\]]|'s\b|n't\b)", r"\1", text)
    return re.sub(r"([(\[]) ", r"\1", text)


def python_code(folder):
    skip = {"site-packages", "encodings", "pydoc_data", "test", "tests"}  # other packages, data tables and tests
    files = [p for p in sorted(folder.rglob("*.py")) if not skip & set(p.relative_to(folder).parts)]
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in files)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / ".gitignore").write_text("*\n")

    stories = download(STORIES_URL).decode("utf-8")[:8_000_000]
    corpus = "\n".join([wikipedia("train"), stories, python_code(STDLIB)])
    print(f"training on {len(corpus):,} characters ...")
    mine = BPETokenizer.train(corpus, VOCAB_SIZE)
    mine.save(OUTPUT)

    # None of this text was used for training.
    tests = {
        "Wikipedia articles": wikipedia("test")[:500_000],
        "Python code (pandas)": python_code(PACKAGES / "pandas")[:500_000],
        "Short story (The Verdict)": (ROOT / "src" / "data" / "the-verdict.txt").read_text(encoding="utf-8"),
    }
    gpt2, gpt4 = tiktoken.get_encoding("gpt2"), tiktoken.get_encoding("cl100k_base")
    for title, text in tests.items():
        assert mine.decode(mine.encode(text)) == text
        print(f"\n{title}")
        for name, tokenizer in [(f"mine ({mine.n_vocab} vocab)", mine), ("gpt2 (50k vocab)", gpt2), ("gpt4 (100k vocab)", gpt4)]:
            n = len(tokenizer.encode(text))
            print(f"{name:<20}{n:>10,} tokens   {len(text.encode('utf-8')) / n:.2f} bytes/token")


if __name__ == "__main__":
    main()
