"""Word splitting shared by corpus checks, BM25, and the toy tokenizer's vocabulary stats."""
import re

# Same split as the Hugging Face Whitespace pre-tokenizer used by corpora/toy_facts/generate/tokenizer.py:
# runs of word characters, or runs of other non-space characters.
TOKEN_RE = re.compile(r"\w+|[^\w\s]+")


def tokenize(text):
    return TOKEN_RE.findall(text)
