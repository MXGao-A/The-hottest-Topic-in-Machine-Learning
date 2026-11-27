"""Checks on a topic model: coherence of its top terms and agreement between two fits."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from .topics import TopicModel, fit_topics
from .trends import Window, share_change


def npmi_coherence(top_term_indices: np.ndarray, reference_counts: sparse.spmatrix) -> np.ndarray:
    """Mean normalised pointwise mutual information over the pairs of each topic's top terms.

    Co-occurrence is counted per document in ``reference_counts`` (ideally documents the
    model was not fitted on). NPMI lies in [-1, 1]; a pair that never co-occurs scores -1.
    Returns one value per topic.
    """
    present = (sparse.csc_matrix(reference_counts) > 0).astype(np.float64)
    n_docs = present.shape[0]
    used = np.unique(top_term_indices)
    sub = present[:, used]
    joint = np.asarray((sub.T @ sub).todense()) / n_docs
    position = {term: i for i, term in enumerate(used)}

    scores = np.empty(len(top_term_indices))
    for k, topic in enumerate(top_term_indices):
        values = []
        for a, b in combinations(topic, 2):
            i, j = position[a], position[b]
            p_ab, p_a, p_b = joint[i, j], joint[i, i], joint[j, j]
            if p_ab <= 0.0:
                values.append(-1.0)
            elif p_ab >= 1.0:
                values.append(1.0)
            else:
                values.append(np.log(p_ab / (p_a * p_b)) / -np.log(p_ab))
        scores[k] = float(np.mean(values))
    return scores


def topic_diversity(top_term_indices: np.ndarray) -> float:
    """Fraction of distinct terms among all topics' top terms (1 = no term is shared)."""
    return float(len(np.unique(top_term_indices)) / top_term_indices.size)


def match_topics(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching of topics by cosine similarity of their term distributions.

    Returns ``(match, similarity)``: ``match[i]`` is the row of ``other`` assigned to row
    ``i`` of ``reference`` by the Hungarian algorithm, ``similarity[i]`` their cosine.
    ``other`` needs at least as many rows as ``reference``.
    """
    def unit(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms > 0, norms, 1.0)

    cosine = unit(np.asarray(reference, dtype=float)) @ unit(np.asarray(other, dtype=float)).T
    rows, cols = linear_sum_assignment(-cosine)
    match = np.empty(len(reference), dtype=int)
    match[rows] = cols
    return match, cosine[np.arange(len(reference)), match]


@dataclass
class RefitBootstrap:
    """Result of refitting the topic model on bootstrap resamples of the documents.

    Row ``b`` describes refit ``b``; column ``k`` is the refit topic matched to topic ``k``
    of the reference model.
    """

    similarity: np.ndarray        # (n_boot, n_topics) cosine between matched topics
    change: np.ndarray            # (n_boot, n_topics) share change of the matched topic
    top_riser_agrees: np.ndarray  # (n_boot,) refit's top riser is matched to the reference's

    def interval(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        tail = (1.0 - level) / 2.0
        return np.quantile(self.change, tail, axis=0), np.quantile(self.change, 1.0 - tail, axis=0)


def refit_bootstrap(
    counts: sparse.csr_matrix,
    years: np.ndarray,
    reference: TopicModel,
    recent: Window,
    base: Window,
    n_boot: int = 20,
    seed: int = 0,
) -> RefitBootstrap:
    """Resample documents with replacement, refit, and match each refit to ``reference``.

    Every refit uses a different resample and a different initialisation seed, so the
    spread covers both which papers happen to be in the corpus and the optimiser's
    starting point. A topic whose matched cosine similarity stays near 1 is one the data
    pin down; a low value means that topic is not reproduced when the corpus is perturbed.
    """
    years = np.asarray(years)
    rng = np.random.default_rng(seed)
    k = reference.n_topics
    ref_top = int(share_change(reference.doc_topic, years, recent, base)["change"].to_numpy().argmax())
    similarity, change, agrees = np.empty((n_boot, k)), np.empty((n_boot, k)), np.empty(n_boot, dtype=bool)
    for b in range(n_boot):
        rows = rng.integers(0, counts.shape[0], counts.shape[0])
        refit = fit_topics(counts[rows], k, method=reference.method, seed=seed + b + 1)
        match, similarity[b] = match_topics(reference.topic_term, refit.topic_term)
        refit_change = share_change(refit.doc_topic, years[rows], recent, base)["change"].to_numpy()
        change[b] = refit_change[match]
        agrees[b] = match[ref_top] == int(refit_change.argmax())
    return RefitBootstrap(similarity=similarity, change=change, top_riser_agrees=agrees)
