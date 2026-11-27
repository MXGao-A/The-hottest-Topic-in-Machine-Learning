"""Topic and term shares over time, and how much they changed between two windows."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

Window = tuple[int, int]


def _in_window(years: np.ndarray, window: Window) -> np.ndarray:
    return (years >= window[0]) & (years <= window[1])


def default_windows(years: np.ndarray, width: int = 3) -> tuple[Window, Window]:
    """The last ``width`` years (recent) and the ``width`` years before them (base)."""
    last = int(np.max(years))
    return (last - width + 1, last), (last - 2 * width + 1, last - width)


def yearly_shares(doc_topic: np.ndarray, years: np.ndarray) -> pd.DataFrame:
    """Mean topic weight per year: rows are years, columns topics, each row sums to 1.

    Documents with an all-zero row (no in-vocabulary term) are left out.
    """
    years = np.asarray(years)
    keep = doc_topic.sum(axis=1) > 0
    frame = pd.DataFrame(doc_topic[keep])
    return frame.groupby(years[keep]).mean().rename_axis("year")


def window_share(doc_topic: np.ndarray, years: np.ndarray, window: Window) -> np.ndarray:
    """Mean topic weight over all documents published inside ``window`` (inclusive)."""
    mask = _in_window(np.asarray(years), window) & (doc_topic.sum(axis=1) > 0)
    if not mask.any():
        raise ValueError(f"no documents in window {window}")
    return doc_topic[mask].mean(axis=0)


def share_change(doc_topic: np.ndarray, years: np.ndarray, recent: Window, base: Window) -> pd.DataFrame:
    """Share of each topic in the two windows and the change between them.

    Shares are fractions of documents; ``change`` is ``recent - base``.
    """
    r = window_share(doc_topic, years, recent)
    b = window_share(doc_topic, years, base)
    return pd.DataFrame({"base": b, "recent": r, "change": r - b}).rename_axis("topic")


def term_trends(
    counts: sparse.csr_matrix, terms: np.ndarray, years: np.ndarray, recent: Window, base: Window
) -> pd.DataFrame:
    """Fraction of documents that contain each term in the two windows, and the change.

    A model-free cross-check on the topic trends: no topic model is involved.
    """
    years = np.asarray(years)
    present = (counts > 0).astype(np.float64)
    r_mask, b_mask = _in_window(years, recent), _in_window(years, base)
    r = np.asarray(present[r_mask].mean(axis=0)).ravel()
    b = np.asarray(present[b_mask].mean(axis=0)).ravel()
    frame = pd.DataFrame({"term": terms, "base": b, "recent": r, "change": r - b})
    return frame.sort_values("change", ascending=False).reset_index(drop=True)
