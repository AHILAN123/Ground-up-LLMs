"""Compare our BPE tokenizer with the tokenizers of real models, and draw the results.

Run with: python src/Tokenization/eval_tokenizers.py
Writes PNG charts and results.csv to src/Tokenization/results/. The conclusions are in FINDINGS.md.

Our tokenizer appears twice: trained on the-verdict.txt (what the project does today) and trained
on WikiText-2 (same code, about 500x more text). Texts and vocabularies are downloaded once into
data/eval_cache/. BERT, T5 and Qwen need the `tokenizers` package and are skipped without it.
"""
import csv
import io
import os
import re
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "eval_cache"
RESULTS = Path(__file__).resolve().parent / "results"
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CACHE / "tiktoken"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # one thread for everybody in the speed test

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from bpe import BPETokenizer

EOT = "<|endoftext|>"
VERDICT_VOCAB = 1000  # the size used in bpe.py
WIKI_VOCAB = 32000
MAX_VOCAB = 50257  # GPT-2's size
SWEEP = [300, 500, 1000, 2000, 4000, 8000, 16000, 32000, MAX_VOCAB]

URLS = {
    "wikitext2.zip": "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
    "shakespeare.txt": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "udhr2.zip": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip",
    "argparse.py.txt": "https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/argparse.py",
    "bert.json": "https://huggingface.co/google-bert/bert-base-uncased/resolve/main/tokenizer.json",
    "t5.json": "https://huggingface.co/google-t5/t5-small/resolve/main/tokenizer.json",
    "qwen.json": "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json",
}
LANGUAGES = {"English": "eng", "Spanish": "spa", "Russian": "rus", "Arabic": "arb", "Hindi": "hin", "Chinese": "cmn_hans"}

OURS_VERDICT = "Ours (The Verdict)"
OURS_WIKI = "Ours (WikiText-2)"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a3a3a3"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {OURS_VERDICT: ORANGE, OURS_WIKI: BLUE}  # every other tokenizer is gray context
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


# -------------------------------------------------------------------- data


def fetch(name):
    path = CACHE / name
    if not path.exists():
        print("downloading", name)
        request = urllib.request.Request(URLS[name], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
    return path.read_bytes()


def clean_wikitext(text):
    """Undo WikiText's pre-tokenized spacing ("1 @,@ 000 , and" -> "1,000, and") so it reads like normal text."""
    text = re.sub(r" @([-,.])@ ", r"\1", text)
    text = re.sub(r" ([,.;:!?)\]]|'s\b|n't\b)", r"\1", text)
    return re.sub(r"([(\[]) ", r"\1", text)


def load_texts():
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / ".gitignore").write_text("*\n")  # downloads do not belong in git

    with zipfile.ZipFile(io.BytesIO(fetch("wikitext2.zip"))) as z:
        wiki = {s: clean_wikitext(z.read(f"wikitext-2-raw/wiki.{s}.raw").decode("utf-8")) for s in ("train", "test")}
    training = {
        OURS_VERDICT: (ROOT / "src" / "data" / "the-verdict.txt").read_text(encoding="utf-8"),
        OURS_WIKI: wiki["train"],
    }
    # None of these were used to train our tokenizers.
    domains = {
        "Wikipedia": wiki["test"],
        "Shakespeare": fetch("shakespeare.txt").decode("utf-8"),
        "Python code": fetch("argparse.py.txt").decode("utf-8"),
    }
    with zipfile.ZipFile(io.BytesIO(fetch("udhr2.zip"))) as z:
        languages = {}
        for language, code in LANGUAGES.items():
            lines = z.read(f"udhr2/{code}.txt").decode("utf-8").splitlines()
            languages[language] = "\n".join(line.strip() for line in lines if line.strip())
    return training, domains, languages


# -------------------------------------------------------------- tokenizers


class Adapter:
    """Gives every tokenizer the same interface: encode(str) -> ids, decode(ids) -> str."""

    def __init__(self, name, n_vocab, encode, decode, unk=None):
        self.name, self.n_vocab, self.encode, self.decode, self.unk = name, n_vocab, encode, decode, unk


def ours(name, tokenizer):
    return Adapter(name, tokenizer.n_vocab, tokenizer.encode, tokenizer.decode)


def prefix(tokenizer, vocab_size):
    """The tokenizer as it was when training reached `vocab_size`: BPE adds merges one at a time, so this is exact."""
    merges = list(tokenizer.merges)[: vocab_size - 256 - 1]
    return BPETokenizer(merges, (EOT,), tokenizer.byte_order)


def reference_tokenizers():
    out = []
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("`tokenizers` is not installed: skipping BERT, T5 and Qwen")
    else:
        for name, file, unk in [("BERT", "bert.json", "[UNK]"), ("T5", "t5.json", "<unk>"), ("Qwen2.5", "qwen.json", None)]:
            t = Tokenizer.from_str(fetch(file).decode("utf-8"))
            out.append(Adapter(
                name, t.get_vocab_size(),
                lambda s, t=t: t.encode(s, add_special_tokens=False).ids,
                lambda ids, t=t: t.decode(ids, skip_special_tokens=False),
                t.token_to_id(unk) if unk else None,
            ))
    for name, encoding in [("GPT-2", "gpt2"), ("GPT-4", "cl100k_base"), ("GPT-4o", "o200k_base")]:
        t = tiktoken.get_encoding(encoding)
        out.append(Adapter(name, t.n_vocab, t.encode_ordinary, t.decode))
    return out


# ----------------------------------------------------------------- metrics


def measure(tok, text):
    """Encode line by line, so that no tokenizer is penalised for how it handles very long inputs."""
    lines = text.splitlines(keepends=True)
    encoded = [tok.encode(line) for line in lines]
    n = sum(map(len, encoded))
    pairs = [(line, ids) for line, ids in zip(lines, encoded) if line.strip()]
    return {
        "tokens": n,
        "chars_per_token": len(text) / n,
        "unknown_pct": 100 * sum(ids.count(tok.unk) for ids in encoded) / n if tok.unk is not None else 0.0,
        # Whitespace at the line ends is ignored; changes inside the line are not.
        "exact_lines_pct": 100 * sum(tok.decode(ids).strip() == line.strip() for line, ids in pairs) / len(pairs),
    }


def encode_speed(make_tokenizer, text, repeats=3):
    """Best MB/s of several runs. Each run gets a fresh tokenizer, because ours caches words it has seen."""
    lines = text.splitlines(keepends=True)
    best = float("inf")
    for _ in range(repeats):
        encode = make_tokenizer().encode
        start = time.perf_counter()
        for line in lines:
            encode(line)
        best = min(best, time.perf_counter() - start)
    return len(text.encode("utf-8")) / best / 1e6


# ------------------------------------------------------------------ charts


def new_axes(width, height, title, subtitle, ncols=1, **kwargs):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained", squeeze=False, **kwargs)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.95 / height), w_pad=0.12, h_pad=0.1)
    fig.text(0.12 / width, 1 - 0.16 / height, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.12 / width, 1 - 0.52 / height, subtitle, fontsize=10, color=INK2, va="top")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(length=0, colors=INK2, labelsize=10)
    return fig, axes[0]


def save(fig, name):
    fig.savefig(RESULTS / name, dpi=160, facecolor="white")
    plt.close(fig)


def label_rows(ax, names):
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.invert_yaxis()


def chart_vocab(toks):
    toks = sorted(toks, key=lambda t: t.n_vocab)
    fig, (ax,) = new_axes(8, 4.6, "Vocabulary size", "Number of tokens each tokenizer knows (log scale)")
    for i, t in enumerate(toks):
        ax.plot(t.n_vocab, i, "o", ms=10, color=COLORS.get(t.name, GRAY))
        ax.annotate(f"{t.n_vocab:,}", (t.n_vocab, i), (10, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    label_rows(ax, [t.name for t in toks])
    ax.set_xscale("log")
    ax.set_xlim(500, 600_000)
    ax.xaxis.set_major_locator(FixedLocator([1_000, 10_000, 100_000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="both", color=GRID, lw=0.8)
    save(fig, "1_vocab_size.png")


def chart_sweep(sweep, panels):
    fig, axes = new_axes(
        11, 5, "What a bigger vocabulary buys",
        "Characters per token on text not used for training (higher is better). GPT-2 is cut down to the same vocabulary sizes.",
        ncols=len(panels), sharey=True,
    )
    for ax, panel in zip(axes, panels):
        for name, color in [("GPT-2", GRAY), (OURS_WIKI, BLUE), (OURS_VERDICT, ORANGE)]:
            points = [(r["vocab"], r["chars_per_token"]) for r in sweep if r["tokenizer"] == name and r["text"] == panel]
            ax.plot(*zip(*points), "-o", color=color, lw=2, ms=7, mec="white", mew=1.5, label=name)
            x, y = points[-1]
            finals = [max(r["chars_per_token"] for r in sweep if r["tokenizer"] == n and r["text"] == panel) for n in ("GPT-2", OURS_WIKI)]
            below = y <= min(finals)  # labels of the lower lines go underneath, clear of the line above
            ax.annotate(f"{y:.2f}", (x, y), (0, -16 if below else 9), textcoords="offset points", ha="center", color=INK, fontsize=10)
        ax.set_title(panel, loc="left", fontsize=11, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(250, 75_000)
        ax.xaxis.set_major_locator(FixedLocator([300, 1_000, 4_000, 16_000, 50_000]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylim(0)
        ax.set_xlabel("Vocabulary size (log scale)", color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].legend(frameon=False, loc="lower right", labelcolor=INK)
    save(fig, "2_vocab_vs_compression.png")


def heatmap(ax, values, rows, columns, norm, fmt, missing=()):
    ax.spines["bottom"].set_visible(False)
    for r, row in enumerate(values):
        for c, v in enumerate(row):
            hidden = (r, c) in missing
            color = "#efefef" if hidden else BLUES(norm(v))
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fc=color, ec="white", lw=2))
            dark = not hidden and norm(v) > 0.5
            ax.text(c, r, "lossy" if hidden else fmt(v), ha="center", va="center", fontsize=10,
                    color=INK2 if hidden else "white" if dark else INK)
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xticks(range(len(columns)), columns, color=INK)
    ax.xaxis.tick_top()
    label_rows(ax, rows)


def chart_domains(table, toks, domains):
    fig, (ax,) = new_axes(8, 5, "Compression by type of text", "Characters per token (darker = better). BERT and T5 drop indentation, which flatters them on code.")
    values = [[table[t.name, d]["chars_per_token"] for d in domains] for t in toks]
    heatmap(ax, values, [t.name for t in toks], list(domains), Normalize(1, max(map(max, values))), "{:.2f}".format)
    save(fig, "3_text_types.png")


def chart_languages(table, toks, languages):
    fig, (ax,) = new_axes(
        9.5, 5, "Cost of the same document in six languages",
        "Tokens for the Universal Declaration of Human Rights (lighter = better). Lossy: over 1% of the output is \"unknown\" tokens.",
    )
    values = [[table[t.name, l]["tokens"] for l in languages] for t in toks]
    missing = {(r, c) for r, t in enumerate(toks) for c, l in enumerate(languages) if table[t.name, l]["unknown_pct"] > 1}
    shown = [v for r, row in enumerate(values) for c, v in enumerate(row) if (r, c) not in missing]
    heatmap(ax, values, [t.name for t in toks], list(languages), LogNorm(min(shown), max(shown)), "{:,}".format, missing)
    save(fig, "4_languages.png")


def chart_bars(toks, values, title, subtitle, fmt, filename):
    order = sorted(range(len(toks)), key=lambda i: -values[i])
    fig, (ax,) = new_axes(8, 4.6, title, subtitle)
    ax.barh(range(len(toks)), [values[i] for i in order], height=0.5, color=[COLORS.get(toks[i].name, GRAY) for i in order])
    for row, i in enumerate(order):
        ax.annotate(fmt(values[i]), (values[i], row), (6, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    label_rows(ax, [toks[i].name for i in order])
    ax.set_xlim(0, max(values) * 1.12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    save(fig, filename)


# -------------------------------------------------------------------- main


def main():
    RESULTS.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    plt.rcParams["font.size"] = 10
    matplotlib.set_loglevel("error")  # missing fonts in the list above are fine

    training, domains, languages = load_texts()
    references = reference_tokenizers()

    full = {}
    for name, text in training.items():
        start = time.perf_counter()
        full[name] = BPETokenizer.train(text, MAX_VOCAB)
        print(f"{name}: {len(text):,} characters -> vocabulary {full[name].n_vocab:,} in {time.perf_counter() - start:.1f}s")

    sizes = {OURS_VERDICT: VERDICT_VOCAB, OURS_WIKI: WIKI_VOCAB}
    toks = [ours(name, prefix(full[name], size)) for name, size in sizes.items()] + sorted(references, key=lambda t: t.n_vocab)

    texts = domains | languages
    table = {(t.name, name): measure(t, text) for t in toks for name, text in texts.items()}

    gpt2 = BPETokenizer.from_tiktoken(tiktoken.get_encoding("gpt2"))
    panels = ["Wikipedia", "Shakespeare"]
    sweep = []
    for name, tokenizer in {**full, "GPT-2": gpt2}.items():
        for size in sorted({min(s, tokenizer.n_vocab) for s in SWEEP}):
            t = ours(name, prefix(tokenizer, size))
            sweep += [{"tokenizer": name, "vocab": t.n_vocab, "text": p, **measure(t, domains[p])} for p in panels]

    speeds = []
    for t in toks:
        fresh = (lambda t=t: ours(t.name, prefix(full[t.name], sizes[t.name]))) if t.name in full else (lambda t=t: t)
        speeds.append(encode_speed(fresh, domains["Wikipedia"]))
    # Every text counts equally; otherwise Shakespeare's 40,000 short lines would decide the result.
    exact = [sum(table[t.name, x]["exact_lines_pct"] for x in texts) / len(texts) for t in toks]

    chart_vocab(toks)
    chart_sweep(sweep, panels)
    chart_domains(table, toks, domains)
    chart_languages(table, toks, languages)
    chart_bars(toks, speeds, "Encoding speed", "MB of Wikipedia text per second on one thread (higher is better)", "{:.1f}".format, "5_speed.png")
    chart_bars(toks, exact, "Can the text be recovered?", "Lines that come back unchanged after encode + decode (%), average over the 3 texts and 6 languages",
               lambda v: f"{v:.0f}%" if v in (0, 100) else f"{v:.1f}%", "6_round_trip.png")

    rows = [{"section": "comparison", "tokenizer": t.name, "vocab": t.n_vocab, "text": x, **table[t.name, x]} for t in toks for x in texts]
    rows += [{"section": "vocab_sweep", **r} for r in sweep]
    rows += [{"section": "all_texts", "tokenizer": t.name, "vocab": t.n_vocab, "text": "all", "exact_lines_pct": e, "encode_mb_per_s": s}
             for t, e, s in zip(toks, exact, speeds)]
    fields = ["section", "tokenizer", "vocab", "text", "tokens", "chars_per_token", "unknown_pct", "exact_lines_pct", "encode_mb_per_s"]
    with open(RESULTS / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in rows)

    print(f"\n{'tokenizer':<20}{'vocab':>9}" + "".join(f"{d:>13}" for d in domains) + f"{'MB/s':>7}{'recovered':>11}")
    for t, speed, e in zip(toks, speeds, exact):
        print(f"{t.name:<20}{t.n_vocab:>9,}" + "".join(f"{table[t.name, d]['chars_per_token']:>13.2f}" for d in domains) + f"{speed:>7.1f}{e:>10.1f}%")
    print("(text columns: characters per token, higher is better)\nwrote", RESULTS)


if __name__ == "__main__":
    main()
