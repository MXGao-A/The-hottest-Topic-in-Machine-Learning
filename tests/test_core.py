import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hottopics import (  # noqa: E402
    TitleVectorizer, default_windows, fit_topics, load_titles, make_synthetic_corpus,
    match_topics, npmi_coherence, share_change, term_trends, topic_diversity, yearly_shares,
)
from hottopics.data import DATASET_TRACKS  # noqa: E402
from hottopics.text import plural_map, tokenize  # noqa: E402


def test_tokenize_and_plurals():
    assert tokenize("Graph Neural Networks for 3D Point-Clouds") == ["graph", "neural", "networks", "for", "point", "clouds"]
    m = plural_map(Counter(["networks", "network", "policies", "policy", "bias", "series", "loss"]))
    assert m == {"networks": "network", "policies": "policy"}


def test_vectorizer_filters_and_counts():
    texts = ["deep network", "deep networks", "deep kernel", "kernel network"]
    vec = TitleVectorizer(min_df=2, max_df=0.9, stop_words=())
    X = vec.fit_transform(texts)
    assert list(vec.terms_) == ["deep", "kernel", "network"]  # plural merged, all df >= 2
    assert X.shape == (4, 3) and X[1].toarray().tolist() == [[1, 0, 1]]


def test_vectorizer_max_df_drops_common_terms():
    texts = ["deep aa", "deep bb", "deep aa", "deep bb"]
    vec = TitleVectorizer(min_df=1, max_df=0.6, stop_words=())
    vec.fit(texts)
    assert "deep" not in vec.vocabulary_ and {"aa", "bb"} <= set(vec.vocabulary_)


def test_windows_and_share_change():
    years = np.array([2018, 2019, 2020, 2021, 2022, 2023])
    recent, base = default_windows(years, 3)
    assert recent == (2021, 2023) and base == (2018, 2020)
    doc_topic = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [1, 0]], dtype=float)
    ch = share_change(doc_topic, years, recent, base)
    assert ch.loc[0, "base"] == 1.0 and ch.loc[0, "recent"] == pytest.approx(1 / 3)
    assert ch["change"].sum() == pytest.approx(0.0)


def test_yearly_shares_ignore_empty_docs():
    doc_topic = np.array([[1, 0], [0, 0], [0, 1]], dtype=float)
    s = yearly_shares(doc_topic, np.array([2000, 2000, 2001]))
    assert s.loc[2000].tolist() == [1.0, 0.0]


def test_term_trends_document_fractions():
    X = sparse.csr_matrix(np.array([[2, 0], [0, 1], [1, 1], [1, 1]]))
    tt = term_trends(X, np.array(["a", "b"]), np.array([1, 1, 2, 2]), (2, 2), (1, 1)).set_index("term")
    assert tt.loc["a", "base"] == 0.5 and tt.loc["a", "recent"] == 1.0  # counts >1 count once
    assert tt.loc["b", "change"] == 0.5


def test_npmi_extremes_and_diversity():
    X = sparse.csr_matrix(np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    scores = npmi_coherence(np.array([[0, 1], [2, 3]]), X)
    assert scores[0] == pytest.approx(1.0) and scores[1] == -1.0
    assert topic_diversity(np.array([[0, 1], [1, 2]])) == 0.75


def test_match_topics_recovers_permutation():
    rng = np.random.default_rng(1)
    ref = rng.random((5, 30))
    perm = np.array([3, 0, 4, 1, 2])
    match, sim = match_topics(ref, ref[perm])
    assert np.array_equal(perm[match], np.arange(5)) and np.allclose(sim, 1.0)


def test_planted_trends_are_recovered(method="nmf"):
    corpus = make_synthetic_corpus(n_topics=5, n_years=8, docs_per_year=250, trend_scale=0.25, seed=3)
    years = corpus.docs["year"].to_numpy()
    vec = TitleVectorizer(min_df=3, max_df=0.5, stop_words=())
    X = vec.fit_transform(corpus.docs["title"])
    model = fit_topics(X, 5, method=method, seed=0)
    assert np.allclose(model.topic_term.sum(axis=1), 1.0)
    planted = np.zeros((5, len(vec.terms_)))
    for t, words in enumerate(corpus.topic_words):
        for j, w in enumerate(words):
            if w in vec.vocabulary_:
                planted[t, vec.vocabulary_[w]] = 1.0 / (j + 1)
    match, sim = match_topics(planted, model.topic_term)
    assert sim.min() > 0.8
    recent, base = default_windows(years, 3)
    est = share_change(model.doc_topic, years, recent, base)["change"].to_numpy()[match]
    p = corpus.planted_shares
    true = p.loc[recent[0]:recent[1]].mean().to_numpy() - p.loc[base[0]:base[1]].mean().to_numpy()
    assert np.corrcoef(true, est)[0, 1] > 0.9


def test_load_titles_drops_tracks_and_blanks(tmp_path):
    f = tmp_path / "t.csv"
    pd.DataFrame({"year": [2022, 2021, 2022, None], "track": ["conference", "none", DATASET_TRACKS[0], "none"],
                  "title": ["B", "A", "C", "D"]}).to_csv(f, index=False)
    df = load_titles(f, drop_tracks=DATASET_TRACKS)
    assert df["title"].tolist() == ["A", "B"] and df["year"].dtype.kind == "i"


def test_bundled_data_is_readable():
    df = load_titles(ROOT / "data" / "neurips_titles.csv")
    assert len(df) > 20000 and df["year"].min() == 1987 and df["year"].max() == 2024


def test_fetch_parser():
    from fetch_titles import parse_index_page
    html = ('<ul><li class="conference" data-track="conference"><a title="paper title" href="/x">'
            'Attention  is All\nyou Need</a></li><li data-track="datasets_and_benchmarks">'
            '<a title="paper title">D &amp; B</a></li></ul>')
    assert parse_index_page(html) == [("conference", "Attention is All you Need"), ("datasets_and_benchmarks", "D & B")]
