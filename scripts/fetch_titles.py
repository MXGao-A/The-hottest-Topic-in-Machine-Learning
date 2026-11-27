"""Download NeurIPS paper titles (year, track, title) from the public proceedings site.

One request per conference year to https://papers.nips.cc/paper_files/paper/<year>,
with a pause between requests. Only titles are kept: no authors, abstracts or PDFs.

    python scripts/fetch_titles.py --first 1987 --last 2024 --out data/neurips_titles.csv

The repository already contains the output of this script (see data/README.md), so the
analysis runs without network access; re-run it only to refresh or extend the data.
"""
from __future__ import annotations

import argparse
import csv
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE_URL = "https://papers.nips.cc/paper_files/paper/{year}"
USER_AGENT = "python-urllib (title-trend research script; one request per year)"


class _TitleParser(HTMLParser):
    """Collect (track, title) pairs from one proceedings index page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[str, str]] = []
        self._track = "none"
        self._in_title = False
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "li" and "data-track" in attrs:
            self._track = attrs["data-track"] or "none"
        elif tag == "a" and attrs.get("title") == "paper title":
            self._in_title = True
            self._buffer = []

    def handle_data(self, data):
        if self._in_title:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._in_title:
            title = " ".join("".join(self._buffer).split())
            if title:
                self.rows.append((self._track, title))
            self._in_title = False


def parse_index_page(html: str) -> list[tuple[str, str]]:
    """Return the (track, title) pairs listed on a proceedings index page."""
    parser = _TitleParser()
    parser.feed(html)
    return parser.rows


def fetch_year(year: int, timeout: float = 120.0) -> list[tuple[str, str]]:
    request = urllib.request.Request(BASE_URL.format(year=year), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        html = response.read().decode("utf-8", errors="replace")
    return parse_index_page(html)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", type=int, default=1987)
    ap.add_argument("--last", type=int, default=2024)
    ap.add_argument("--out", type=Path, default=Path("data/neurips_titles.csv"))
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    args = ap.parse_args()

    rows: list[tuple[int, str, str]] = []
    for year in range(args.first, args.last + 1):
        found = fetch_year(year)
        print(f"{year}: {len(found)} titles")
        rows.extend((year, track, title) for track, title in found)
        time.sleep(args.pause)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["year", "track", "title"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
