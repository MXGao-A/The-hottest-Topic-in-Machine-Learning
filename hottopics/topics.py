"""Topic models on a document-term matrix: NMF on TF-IDF, or LDA on counts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfTransformer

METHODS = ("nmf", "lda")


@dataclass
class TopicModel:
    """A fitted topic model.

    ``topic_term`` has one row per topic and sums to 1 across terms. ``doc_topic`` has one
    row per document and sums to 1 across topics; a document with no in-vocabulary term
    has an all-zero row and is ignored when shares are computed.
    """

    method: str
    topic_term: np.ndarray
    doc_topic: np.ndarray

    @property
    def n_topics(self) -> int:
        return self.topic_term.shape[0]

    def top_terms(self, terms: np.ndarray, n: int = 10) -> list[list[str]]:
        order = np.argsort(-self.topic_term, axis=1)[:, :n]
        return [[str(terms[i]) for i in row] for row in order]

    def top_term_indices(self, n: int = 10) -> np.ndarray:
        return np.argsort(-self.topic_term, axis=1)[:, :n]

    def labels(self, terms: np.ndarray, n: int = 3) -> list[str]:
        return [" / ".join(words) for words in self.top_terms(terms, n)]


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)


def fit_topics(counts: sparse.csr_matrix, n_topics: int, method: str = "nmf", seed: int = 0) -> TopicModel:
    """Fit ``n_topics`` topics to a matrix of term counts.

    ``"nmf"`` factorises the TF-IDF matrix (Frobenius loss, NNDSVD initialisation with the
    zeros filled at random, so the result depends on ``seed``). ``"lda"`` is scikit-learn's
    variational LDA on the raw counts.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    empty = np.asarray(counts.sum(axis=1)).ravel() == 0

    if method == "nmf":
        tfidf = TfidfTransformer(sublinear_tf=True).fit_transform(counts)
        model = NMF(n_components=n_topics, init="nndsvdar", random_state=seed, max_iter=400, tol=1e-4)
        doc_topic = model.fit_transform(tfidf)
    else:
        model = LatentDirichletAllocation(
            n_components=n_topics,
            learning_method="batch",
            max_iter=30,
            doc_topic_prior=1.0 / n_topics,
            topic_word_prior=0.01,
            random_state=seed,
        )
        doc_topic = model.fit_transform(counts)

    doc_topic = np.asarray(doc_topic, dtype=float)
    doc_topic[empty] = 0.0
    return TopicModel(method=method, topic_term=_row_normalize(model.components_), doc_topic=_row_normalize(doc_topic))
