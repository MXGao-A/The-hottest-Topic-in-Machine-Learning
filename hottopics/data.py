"""Corpus loading and a synthetic corpus with planted topic trends."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Track labels used by papers.nips.cc for the Datasets and Benchmarks track (2022 onwards).
DATASET_TRACKS = ("datasets_and_benchmarks", "datasets_and_benchmarks_track")


def load_titles(
    path: str | Path,
    text_column: str = "title",
    year_column: str = "year",
    drop_tracks: Iterable[str] = (),
) -> pd.DataFrame:
    """Read a CSV of documents and return a frame with integer ``year`` and string ``title``.

    Works with the bundled ``data/neurips_titles.csv`` and with any other CSV that has a
    year column and a text column, e.g. the Kaggle "NIPS Papers" ``papers.csv``
    (``text_column="title"`` or ``"abstract"``). Rows with a missing year or empty text
    are dropped. If the file has a ``track`` column it is kept, and rows whose track is in
    ``drop_tracks`` are removed.
    """
    df = pd.read_csv(path)
    missing = {year_column, text_column} - set(df.columns)
    if missing:
        raise ValueError(f"{path} has no column(s) {sorted(missing)}; found {list(df.columns)}")
    df = df.rename(columns={year_column: "year", text_column: "title"})
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df = df[df["title"].ne("") & df["year"].notna()].copy()
    df["year"] = df["year"].astype(int)
    columns = ["year", "title"]
    if "track" in df.columns:
        df = df[~df["track"].isin(set(drop_tracks))]
        columns.append("track")
    return df.sort_values("year", kind="stable").reset_index(drop=True)[columns]


@dataclass
class SyntheticCorpus:
    """Documents drawn from known topics whose yearly shares follow planted trends."""

    docs: pd.DataFrame          # columns: year, title (space-joined pseudo-words), topic
    planted_shares: pd.DataFrame  # index year, columns topic id: probability used to draw topics
    topic_words: list[list[str]]  # vocabulary of each planted topic, most probable first


def make_synthetic_corpus(
    n_topics: int = 8,
    first_year: int = 2001,
    n_years: int = 12,
    docs_per_year: int = 400,
    doc_len: float = 6.0,
    words_per_topic: int = 40,
    background_words: int = 60,
    background_rate: float = 0.3,
    trend_scale: float = 0.15,
    seed: int = 0,
) -> SyntheticCorpus:
    """Generate a corpus of short documents with a known answer.

    Each document belongs to one topic. The topic of a document written in year ``t`` is
    drawn from ``softmax(a_k + b_k * t)``, where the intercepts ``a_k`` and slopes ``b_k``
    are random, so some topics grow and others shrink. Words are pseudo-words
    (``t03w017``, ``bg012``): a document mixes Zipf-distributed words of its topic with
    words from a background vocabulary shared by all topics. Nothing here imitates real
    papers; the corpus exists to check whether the pipeline recovers trends it was given.
    """
    rng = np.random.default_rng(seed)
    years = np.arange(first_year, first_year + n_years)
    t = np.arange(n_years) - (n_years - 1) / 2.0

    intercepts = rng.normal(0.0, 0.4, n_topics)
    slopes = rng.normal(0.0, trend_scale, n_topics)
    logits = intercepts[None, :] + slopes[None, :] * t[:, None]
    shares = np.exp(logits - logits.max(axis=1, keepdims=True))
    shares /= shares.sum(axis=1, keepdims=True)

    zipf = 1.0 / np.arange(1, words_per_topic + 1)
    zipf /= zipf.sum()
    bg_zipf = 1.0 / np.arange(1, background_words + 1)
    bg_zipf /= bg_zipf.sum()
    topic_words = [[f"t{k:02d}w{j:03d}" for j in range(words_per_topic)] for k in range(n_topics)]
    bg_words = [f"bg{j:03d}" for j in range(background_words)]

    rows = []
    for yi, year in enumerate(years):
        doc_topics = rng.choice(n_topics, size=docs_per_year, p=shares[yi])
        lengths = np.maximum(2, rng.poisson(doc_len, size=docs_per_year))
        for k, n in zip(doc_topics, lengths):
            from_bg = rng.random(n) < background_rate
            own = rng.choice(words_per_topic, size=n, p=zipf)
            shared = rng.choice(background_words, size=n, p=bg_zipf)
            words = [bg_words[s] if b else topic_words[k][o] for b, o, s in zip(from_bg, own, shared)]
            rows.append((int(year), " ".join(words), int(k)))

    docs = pd.DataFrame(rows, columns=["year", "title", "topic"])
    planted = pd.DataFrame(shares, index=pd.Index(years, name="year"), columns=range(n_topics))
    return SyntheticCorpus(docs=docs, planted_shares=planted, topic_words=topic_words)
