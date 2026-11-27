# Data

`neurips_titles.csv` (24,779 rows, 2 MB): every paper title listed in the NeurIPS proceedings at
<https://papers.nips.cc>, 1987-2024, with columns `year`, `track`, `title`. Produced by
`scripts/fetch_titles.py` (one request per year, titles only). The year counts match the
proceedings (e.g. 679 papers in 2017, 3,540 in 2023, 4,493 in 2024), and the 2017 list was
re-fetched and compared title by title on 27 Nov 2026.

`track` is `none` for years where the site does not label tracks, `conference` for the main
track, and `datasets_and_benchmarks` / `datasets_and_benchmarks_track` for the Datasets &
Benchmarks track (2022 onwards). The analysis drops the latter two, leaving 23,835 titles.

Titles are bibliographic metadata of NeurIPS proceedings; the papers themselves belong to their
authors. Refresh or extend with

    python scripts/fetch_titles.py --first 1987 --last 2024 --out data/neurips_titles.csv
