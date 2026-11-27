"""Turn titles into a document-term matrix."""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_RE = re.compile(r"[a-z][a-z0-9]+")

# Words that say how a title is phrased rather than what the paper is about. "learning" and
# "model" are here because they appear in 24% and 13% of NeurIPS titles and attach to every
# subject ("language model", "graphical model", "diffusion model").
FILLER_WORDS = frozenset(
    """
    learning model modeling modelling using via based towards toward new novel approach approaches method methods framework
    improved improving better beyond simple general unified fast faster efficient efficiently
    effective study case revisiting rethinking understanding application applications
    problem problems analysis use need make does really
    """.split()
)
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | FILLER_WORDS


def tokenize(text: str) -> list[str]:
    """Lower-case and split into alphanumeric tokens that start with a letter (length >= 2)."""
    return TOKEN_RE.findall(text.lower())


def plural_map(counts: Counter) -> dict[str, str]:
    """Map a plural to its singular only when the singular itself occurs in the corpus.

    ``networks -> network`` and ``policies -> policy`` are merged; ``bias``, ``bayes`` or
    ``series`` are left alone because ``bia``, ``baye`` and ``serie`` are not words here.
    The more frequent of the two spellings does not matter: the singular always wins.
    """
    mapping: dict[str, str] = {}
    for word in counts:
        if len(word) < 4 or not word.endswith("s") or word.endswith("ss"):
            continue
        candidates = [word[:-1]]
        if word.endswith("ies"):
            candidates.insert(0, word[:-3] + "y")
        elif word.endswith("es"):
            candidates.append(word[:-2])
        for singular in candidates:
            if len(singular) >= 3 and singular in counts:
                mapping[word] = singular
                break
    return mapping


class TitleVectorizer:
    """Bag-of-words vectoriser for short titles.

    ``fit`` learns the plural map and the vocabulary (terms that occur in at least
    ``min_df`` documents and in at most a fraction ``max_df`` of them). ``transform``
    returns a sparse matrix of term counts.
    """

    def __init__(self, min_df: int = 10, max_df: float = 0.15, stop_words: Iterable[str] = STOP_WORDS):
        self.min_df = min_df
        self.max_df = max_df
        self.stop_words = frozenset(stop_words)
        self.plurals_: dict[str, str] = {}
        self.vocabulary_: dict[str, int] = {}
        self.terms_: np.ndarray = np.array([], dtype=object)

    def analyze(self, text: str) -> list[str]:
        tokens = (self.plurals_.get(tok, tok) for tok in tokenize(text))
        return [tok for tok in tokens if tok not in self.stop_words]

    def fit(self, texts: Iterable[str]) -> "TitleVectorizer":
        texts = list(texts)
        raw = Counter(tok for text in texts for tok in set(tokenize(text)))
        self.plurals_ = plural_map(raw)
        doc_freq = Counter(tok for text in texts for tok in set(self.analyze(text)))
        ceiling = self.max_df * len(texts)
        terms = sorted(t for t, n in doc_freq.items() if self.min_df <= n <= ceiling)
        self.terms_ = np.array(terms, dtype=object)
        self.vocabulary_ = {term: i for i, term in enumerate(terms)}
        return self

    def transform(self, texts: Iterable[str]) -> sparse.csr_matrix:
        indptr, indices, values = [0], [], []
        for text in texts:
            counts = Counter(self.vocabulary_[t] for t in self.analyze(text) if t in self.vocabulary_)
            indices.extend(counts.keys())
            values.extend(counts.values())
            indptr.append(len(indices))
        shape = (len(indptr) - 1, len(self.terms_))
        matrix = sparse.csr_matrix((values, indices, indptr), shape=shape, dtype=np.float64)
        matrix.sort_indices()
        return matrix

    def fit_transform(self, texts: Iterable[str]) -> sparse.csr_matrix:
        texts = list(texts)
        return self.fit(texts).transform(texts)
