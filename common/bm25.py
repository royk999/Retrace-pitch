"""BM25 core. It lives in common/ so corpus checks don't import from engines/."""
import math
import re
from collections import Counter

from common.text import tokenize


class BM25:
    """Okapi BM25 over lowercased word tokens (punctuation dropped)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(self._terms(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(term for c in self.docs for term in c)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    @staticmethod
    def _terms(text):
        return [t.lower() for t in tokenize(text) if re.match(r"\w", t)]

    def scores(self, query):
        q_terms = self._terms(query)
        out = []
        for c, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            out.append(sum(
                self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + norm)
                for t in q_terms if t in c
            ))
        return out
