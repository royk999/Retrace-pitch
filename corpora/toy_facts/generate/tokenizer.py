"""Word-level tokenizer built from the toy corpus.

Every whitespace/punctuation-separated word is one token, which keeps
attribution figures readable. Answers can span several words
("South Chungcheong Province" is 3 tokens); training/train.py scores every answer token.

Built once and shared by every training seed: TRAK averages over models, so
token ids must mean the same thing in all of them.

Usage:
    python corpora/toy_facts/generate/tokenizer.py --docs corpora/toy_facts/data/v2/docs.jsonl \\
        --queries corpora/toy_facts/v2/queries/queries.jsonl --out runs/toy/tokenizer
    # v4: test and validation queries both go into the vocabulary
    python corpora/toy_facts/generate/tokenizer.py --docs corpora/toy_facts/data/v4/docs.jsonl \\
        --queries corpora/toy_facts/v4/queries/queries.jsonl corpora/toy_facts/v4/queries/val.jsonl \\
        --out runs/toy_v4/tokenizer
"""

import argparse
import sys
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root, so `common` imports

from common.io import load_jsonl  # noqa: E402

SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def build_tokenizer(texts):
    # Whitespace splits on the regex \w+|[^\w\s]+, so "Tarsk." -> ["Tarsk", "."]
    pre = pre_tokenizers.Whitespace()
    words = sorted({w for t in texts for w, _ in pre.pre_tokenize_str(t)})  # sorted -> stable ids
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    for w in words:
        vocab[w] = len(vocab)

    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre
    # No post-processor: train.py adds BOS/EOS explicitly so it's visible where they go.
    return PreTrainedTokenizerFast(
        tokenizer_object=tk,
        pad_token="[PAD]", unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True, nargs="+", help="one or more query files (e.g. test and validation)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    docs, queries = load_jsonl(args.docs), [q for path in args.queries for q in load_jsonl(path)]
    texts = [d["text"] for d in docs] + [q["prompt"] for q in queries] + [q["answer"] for q in queries]
    tok = build_tokenizer(texts)

    assert all(tok.unk_token_id not in tok.encode(t) for t in texts)  # nothing falls back to [UNK]

    tok.save_pretrained(args.out)
    n_multi = sum(len(tok.encode(q["answer"])) > 1 for q in queries)
    print(f"vocab size {len(tok)} ({len(SPECIALS)} special), {n_multi}/{len(queries)} multi-token answers -> {args.out}")


if __name__ == "__main__":
    main()
