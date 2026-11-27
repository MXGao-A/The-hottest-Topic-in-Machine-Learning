<div align="center">

# Topic Trends in NeurIPS Titles

**Which research topics gained or lost share at NeurIPS, 1987-2024: an NMF topic model on paper titles, with checks on how far the trends can be trusted**

[![tests](https://github.com/MXGao-A/The-hottest-Topic-in-Machine-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/MXGao-A/The-hottest-Topic-in-Machine-Learning/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![stack](https://img.shields.io/badge/stack-scikit--learn%20%C2%B7%20SciPy%20%C2%B7%20pandas-4B8BBE)
[![license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

<img src="figures/topic_trends.png" alt="Topic shares of NeurIPS titles over time, and the change in share between 2019-2021 and 2022-2024 with bootstrap bands" width="100%">

</div>

The repository name asks what "the hottest topic in machine learning" is. This project answers a narrower, measurable version of that question: **among NeurIPS main-track paper titles, which topics' share grew most between 2019-2021 and 2022-2024?** It does not measure citations, industry use or anything beyond word use in one conference's titles.

> [!NOTE]
> **History.** Until November 2026 this repository held only an empty `model.ipynb` and a one-line README (October 2023). The analysis package, data, scripts, tests and the filled-in notebook were added in November 2026 with an AI coding assistant (Claude), in the spirit of the repository name. There was no earlier code to fix, so there is no bug-fix list. The project has nothing to do with equity data, so the Qlib stock dataset used in my other repositories is not used here.

## At a glance

| | |
|---|---|
| **Data** | 23,835 NeurIPS main-track titles, 1987-2024, scraped from papers.nips.cc (bundled, 2 MB; Datasets & Benchmarks track excluded) |
| **Model** | Bag-of-words with plural merging and a filler-word list, 1,610-term vocabulary; NMF with 20 topics on TF-IDF (LDA also available) |
| **Top riser** | "language / large / vision / scale": 3.0% -> 7.6% of title weight, change +4.6 pts, 95% bootstrap band [+3.3, +5.3] pts |
| **Largest fallers** | "network / neural / recurrent / convolutional" and "kernel / robust / estimation / sparse": -2.3 pts each |
| **Model-free cross-check** | Share of titles containing `language` 1.4% -> 6.5%, `diffusion` 0.5% -> 5.3%, `llm` 0% -> 1.8% |
| **Planted-trend check** | On a synthetic corpus with known trends, recovered share changes correlate 0.98 with the planted ones (NMF) |
| **Runtime** | ~45 s and ~230 MB RAM on 2 CPUs for the full analysis, ~2 s for the synthetic check |

All numbers above were produced in this session by `python scripts/run_analysis.py` (written to [`results/`](results/)) and `python scripts/run_analysis.py --synthetic`.

## Quick start

```bash
git clone https://github.com/MXGao-A/The-hottest-Topic-in-Machine-Learning.git
cd The-hottest-Topic-in-Machine-Learning
pip install -r requirements.txt

python -m pytest -q tests                    # 12 tests, ~2 s
python scripts/run_analysis.py --synthetic   # planted-trend sanity check, ~2 s
python scripts/run_analysis.py               # full analysis on the bundled titles, ~45 s
jupyter nbconvert --to notebook --execute model.ipynb --output model.ipynb   # same, as a notebook
```

No network access is needed. Options: `--method lda`, `--topics K`, `--window YEARS`, `--first-year`, `--boot N`, `--data other.csv` (any CSV with `year` and `title` columns).

## Method

1. **Text.** Titles are lower-cased and split into alphanumeric tokens. Plurals are merged into a singular only when the singular also occurs (`networks -> network`, but `bias` is left alone). English stop words and phrasing words that attach to every subject (`learning`, `model`, `via`, `towards`, `efficient`, ...) are removed. Terms must occur in at least 10 titles and at most 15% of titles.
2. **Topics.** NMF on sublinear TF-IDF with 20 topics. Each title gets a topic-weight vector summing to 1; a topic's share in a window is the mean weight over titles in that window.
3. **Trend.** Change in share between the last three years (2022-2024) and the three before (2019-2021).
4. **Can it be trusted?**
   * *Synthetic corpus.* Pseudo-word documents whose topic shares follow planted linear-in-logit trends. The pipeline must recover both the topics and the direction and size of the trends.
   * *Bootstrap refits.* Resample titles with replacement, refit with a new seed (20 times), match each refit's topics to the reference by cosine similarity (Hungarian algorithm), and record the matched topic's share change. This gives a band for each change and a stability score (`refit_similarity`).
   * *Held-out coherence.* Top-term NPMI computed on 20% of titles not used to fit the model.
   * *Model-free term counts.* Fraction of titles containing each term in each window, with no topic model involved.

## Results

From `python scripts/run_analysis.py` (seed 0); full table in [`results/topic_trends.csv`](results/topic_trends.csv), yearly shares in [`results/topic_shares_by_year.csv`](results/topic_shares_by_year.csv), terms in [`results/rising_terms.csv`](results/rising_terms.csv) / [`results/falling_terms.csv`](results/falling_terms.csv).

| Topic (top terms) | 2019-21 | 2022-24 | Change | 95% refit band | Refit similarity |
|---|---:|---:|---:|---:|---:|
| language / large / vision / scale | 0.030 | 0.076 | **+0.046** | [+0.033, +0.053] | 0.995 |
| diffusion / generation / latent / video | 0.023 | 0.057 | +0.034 | [-0.011, +0.044] | 0.395 |
| image / text / generation / classification | 0.032 | 0.051 | +0.019 | [+0.006, +0.049] | 0.843 |
| ... 14 topics with changes between -0.017 and +0.008 ... | | | | | |
| deep / network / generative / ensemble | 0.045 | 0.026 | -0.019 | [-0.025, -0.014] | 0.996 |
| kernel / robust / estimation / sparse | 0.123 | 0.100 | -0.023 | [-0.028, +0.013] | 0.614 |
| network / neural / recurrent / convolutional | 0.076 | 0.053 | **-0.023** | [-0.027, -0.018] | 0.998 |

What this says, and how firmly:

* **Large language models are the clearest riser.** The topic is reproduced in every refit (similarity 0.995), its band excludes zero, and the raw term counts agree. It was the top riser in 70% of refits.
* **Diffusion / generative models are rising, but the topic is unstable.** The term `diffusion` goes from 0.5% to 5.3% of titles, yet NMF carves this topic differently from refit to refit (similarity 0.40), so its band reaches below zero. Trust the term count more than the topic number here.
* **The generic "neural network" vocabulary is falling,** which mostly reflects titles no longer saying "deep neural network" rather than less neural-network research.
* **Synthetic check** (`--synthetic`): 8 planted topics, matched cosine similarity 0.957-0.961, correlation between planted and recovered share changes 0.978, top riser recovered. With `--method lda`: similarity >= 0.90, correlation 0.965.

## Repository layout

```text
hottopics/            analysis package
  text.py             tokeniser, plural merging, TitleVectorizer
  topics.py           NMF / LDA wrapper (TopicModel)
  trends.py           yearly shares, window share change, model-free term trends
  evaluate.py         NPMI coherence, topic diversity, topic matching, bootstrap refits
  data.py             CSV loader, synthetic corpus with planted trends
scripts/
  run_analysis.py     end-to-end run; writes results/ and figures/
  fetch_titles.py     re-downloads the titles from papers.nips.cc (needs network)
data/                 neurips_titles.csv + README on provenance
results/, figures/    outputs of run_analysis.py
model.ipynb           notebook walk-through of the same analysis (executed, outputs saved)
tests/                pytest suite (tokeniser, shares, NPMI, matching, planted-trend recovery, parser)
```

## Status / limitations

* **Titles only.** Eight-word titles are a thin signal; abstracts would give better topics. `load_titles(..., text_column="abstract")` accepts other CSVs, but none is bundled.
* **One conference.** NeurIPS grew about 50-fold (90 to 4,493 papers a year) over the period and its mix of subfields changed; shares say nothing about absolute activity or about ML outside NeurIPS.
* **Coherence is low in absolute terms.** Mean held-out NPMI is -0.27 (in-sample -0.02). Pairs that never co-occur score -1, and in short titles most pairs rarely co-occur, so the held-out value is also pulled down by the smaller (20%) reference set. Use it to compare settings, not as an absolute quality score.
* **Single seed, single K.** Results are for 20 topics and seed 0; the bootstrap covers seed and sampling variation for that K, but other K values were not explored systematically.
* **LDA on small corpora** can collapse a topic (seen with a 2,000-document synthetic corpus), so the test suite checks planted-trend recovery for NMF only; LDA recovers well on the default 4,800-document synthetic corpus.
* The notebook outputs were produced on Python 3.13 / scikit-learn 1.9; small numeric differences on other versions are possible.

## References

* Lee, D. and Seung, H. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature* 401.
* Blei, D., Ng, A. and Jordan, M. (2003). Latent Dirichlet allocation. *JMLR* 3.
* Bouma, G. (2009). Normalized (pointwise) mutual information in collocation extraction. *GSCL*.
* Röder, M., Both, A. and Hinneburg, A. (2015). Exploring the space of topic coherence measures. *WSDM*.
* Title data: NeurIPS proceedings, <https://papers.nips.cc> (see [`data/README.md`](data/README.md)).
