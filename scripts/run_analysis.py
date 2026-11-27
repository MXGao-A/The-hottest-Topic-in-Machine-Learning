"""Which topics are rising in NeurIPS paper titles? Topic model + trend + stability checks.

    python scripts/run_analysis.py                    # bundled NeurIPS titles, ~1 minute
    python scripts/run_analysis.py --synthetic        # planted-trend sanity check, ~10 s

Writes results/*.csv, results/summary.json and figures/*.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hottopics import (  # noqa: E402
    TitleVectorizer,
    default_windows,
    fit_topics,
    load_titles,
    make_synthetic_corpus,
    match_topics,
    npmi_coherence,
    refit_bootstrap,
    share_change,
    term_trends,
    topic_diversity,
    yearly_shares,
)
from hottopics.data import DATASET_TRACKS  # noqa: E402


def heldout_split(n: int, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random document split; coherence is scored on documents the model never saw."""
    rng = np.random.default_rng(seed)
    test = rng.random(n) < frac
    return np.flatnonzero(~test), np.flatnonzero(test)


def run_real(args) -> dict:
    df = load_titles(args.data, drop_tracks=DATASET_TRACKS)
    df = df[df["year"] >= args.first_year].reset_index(drop=True)
    years = df["year"].to_numpy()
    recent, base = default_windows(years, args.window)

    train, test = heldout_split(len(df), 0.2, args.seed)
    vec = TitleVectorizer(min_df=args.min_df).fit(df["title"].iloc[train])
    counts = vec.transform(df["title"])
    terms = vec.terms_

    # Coherence is scored out of sample: fit on 80% of titles, count co-occurrences on the other 20%.
    heldout_model = fit_topics(counts[train], args.topics, method=args.method, seed=args.seed)
    npmi_heldout = npmi_coherence(heldout_model.top_term_indices(10), counts[test])
    # Trends are a descriptive statistic of the whole corpus, so the trend model uses every title.
    full = fit_topics(counts, args.topics, method=args.method, seed=args.seed)
    npmi_insample = npmi_coherence(full.top_term_indices(10), counts)

    change = share_change(full.doc_topic, years, recent, base)
    change.insert(0, "label", full.labels(terms, 4))
    change["npmi_insample"] = npmi_insample
    boot = refit_bootstrap(counts, years, full, recent, base, n_boot=args.boot, seed=args.seed)
    lo, hi = boot.interval(0.95)
    change["change_lo95"], change["change_hi95"] = lo, hi
    change["refit_similarity"] = boot.similarity.mean(axis=0)
    change = change.sort_values("change", ascending=False)

    shares = yearly_shares(full.doc_topic, years)
    shares.columns = full.labels(terms, 3)
    words = term_trends(counts, terms, years, recent, base)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    change.round(5).to_csv(out / "topic_trends.csv")
    shares.round(5).to_csv(out / "topic_shares_by_year.csv")
    words.head(30).round(5).to_csv(out / "rising_terms.csv", index=False)
    words.tail(30).iloc[::-1].round(5).to_csv(out / "falling_terms.csv", index=False)

    top = change.index[0]
    summary = {
        "data": str(Path(args.data).relative_to(ROOT)) if Path(args.data).is_relative_to(ROOT) else str(args.data),
        "documents": int(len(df)),
        "years": [int(years.min()), int(years.max())],
        "vocabulary": int(len(terms)),
        "method": args.method,
        "topics": args.topics,
        "recent_window": list(recent),
        "base_window": list(base),
        "heldout_npmi_mean": round(float(npmi_heldout.mean()), 4),
        "insample_npmi_mean": round(float(npmi_insample.mean()), 4),
        "topic_diversity": round(topic_diversity(full.top_term_indices(10)), 4),
        "bootstrap_refits": args.boot,
        "top_riser": {
            "label": change.loc[top, "label"],
            "base_share": round(float(change.loc[top, "base"]), 4),
            "recent_share": round(float(change.loc[top, "recent"]), 4),
            "change_ci95": [round(float(change.loc[top, "change_lo95"]), 4),
                            round(float(change.loc[top, "change_hi95"]), 4)],
            "refit_top_riser_agreement": round(float(boot.top_riser_agrees.mean()), 3),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    _plot(shares, change, words, recent, base)

    pd.set_option("display.width", 160)
    print(f"{len(df)} titles {years.min()}-{years.max()}, vocabulary {len(terms)}, {args.method} k={args.topics}")
    print(f"windows: base {base[0]}-{base[1]} vs recent {recent[0]}-{recent[1]}")
    print(f"held-out NPMI {summary['heldout_npmi_mean']:.3f}, topic diversity {summary['topic_diversity']:.2f}")
    cols = ["label", "base", "recent", "change", "change_lo95", "change_hi95", "refit_similarity"]
    print(change[cols].to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nrising terms (share of titles containing the term):")
    print(words.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return summary


def _plot(shares: pd.DataFrame, change: pd.DataFrame, words: pd.DataFrame, recent, base) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    rising = change.index[:4].tolist()
    falling = change.index[-2:].tolist()
    smooth = shares.rolling(3, min_periods=1, center=True).mean()
    for k in range(shares.shape[1]):
        if k not in rising + falling:
            ax.plot(smooth.index, smooth.iloc[:, k], color="0.82", lw=0.8)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]
    for color, k in zip(palette, rising + falling):
        ax.plot(smooth.index, smooth.iloc[:, k], color=color, lw=2, label=smooth.columns[k])
    ax.set_title("Topic share of NeurIPS titles (3-year centred mean)")
    ax.set_ylabel("mean topic weight")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    c = change.iloc[::-1]
    y = np.arange(len(c))
    err = np.vstack([c["change"] - c["change_lo95"], c["change_hi95"] - c["change"]]).clip(min=0)
    ax.barh(y, c["change"], color=np.where(c["change"] > 0, "#1f77b4", "#d62728"), alpha=0.8)
    ax.errorbar(c["change"], y, xerr=err, fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.set_yticks(y, [s[:38] for s in c["label"]], fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(f"Share change {base[0]}-{base[1]} to {recent[0]}-{recent[1]} (95% bootstrap refit band)")
    ax.set_xlabel("change in share")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(fig_dir / "topic_trends.png", dpi=130)
    plt.close(fig)


def run_synthetic(args) -> dict:
    corpus = make_synthetic_corpus(seed=args.seed)
    docs = corpus.docs
    years = docs["year"].to_numpy()
    recent, base = default_windows(years, 3)
    vec = TitleVectorizer(min_df=5, max_df=0.5, stop_words=())
    counts = vec.fit_transform(docs["title"])
    k = corpus.planted_shares.shape[1]
    model = fit_topics(counts, k, method=args.method, seed=args.seed)

    # planted topic-term distribution in the vectoriser's vocabulary
    planted = np.zeros((k, len(vec.terms_)))
    for t, words in enumerate(corpus.topic_words):
        for j, w in enumerate(words):
            if w in vec.vocabulary_:
                planted[t, vec.vocabulary_[w]] = 1.0 / (j + 1)
    match, sim = match_topics(planted, model.topic_term)

    est = share_change(model.doc_topic, years, recent, base)["change"].to_numpy()[match]
    p = corpus.planted_shares
    true = p.loc[recent[0]:recent[1]].mean().to_numpy() - p.loc[base[0]:base[1]].mean().to_numpy()
    corr = float(np.corrcoef(true, est)[0, 1])
    print(f"synthetic corpus: {len(docs)} docs, {k} planted topics, {args.method}")
    print(f"matched topic cosine similarity: min {sim.min():.3f}, mean {sim.mean():.3f}")
    print(f"planted vs recovered share change: correlation {corr:.3f}, "
          f"top riser recovered: {int(np.argmax(true)) == int(np.argmax(est))}")
    for t in np.argsort(-true):
        print(f"  topic {t}: planted {true[t]:+.3f}  recovered {est[t]:+.3f}")
    return {"similarity_min": float(sim.min()), "correlation": corr}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "neurips_titles.csv")
    ap.add_argument("--synthetic", action="store_true", help="run the planted-trend check instead")
    ap.add_argument("--method", choices=["nmf", "lda"], default="nmf")
    ap.add_argument("--topics", type=int, default=20)
    ap.add_argument("--window", type=int, default=3, help="years per comparison window")
    ap.add_argument("--first-year", type=int, default=1987)
    ap.add_argument("--min-df", type=int, default=10)
    ap.add_argument("--boot", type=int, default=20, help="bootstrap refits")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_synthetic(args) if args.synthetic else run_real(args)


if __name__ == "__main__":
    main()
