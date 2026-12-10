"""Speed and quality of tidymatch on synthetic customers with known duplicates.

Run with: uv run python benchmarks/bench.py [entities ...]

For comparison it also runs RapidFuzz on every pair of a small sample, which is what you get
without blocking: perfect candidate recall, but the work grows with the square of the rows.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from rapidfuzz import fuzz, process, utils
from synthetic import cluster_quality, make_customers, pair_quality

import tidymatch as tm

ON = {"name": "fuzzy", "address": "fuzzy", "city": "fuzzy"}
THRESHOLD = 0.85


def run_tidymatch(n_entities: int) -> None:
    df = make_customers(n_entities)
    start = time.perf_counter()
    result = tm.dedupe(df, on=ON, threshold=THRESHOLD)
    seconds = time.perf_counter() - start
    entity = df["entity"].to_numpy()
    q = cluster_quality(entity, result.clusters)
    print(
        f"tidymatch  {len(df):>10,} rows  {seconds:>7.1f} s  "
        f"precision {q['precision']:.3f}  recall {q['recall']:.3f}  "
        f"({len(result.pairs):,} pairs)"
    )


def run_rapidfuzz_all_pairs(n_rows: int) -> None:
    df = make_customers(n_rows * 2 // 3).head(n_rows)
    text = [
        " ".join(v for v in row if v) for row in df.select("name", "address", "city").iter_rows()
    ]
    start = time.perf_counter()
    scores = process.cdist(
        text,
        text,
        scorer=fuzz.token_sort_ratio,
        processor=utils.default_process,
        workers=-1,
        dtype=np.uint8,
    )
    seconds = time.perf_counter() - start
    left, right = np.nonzero(np.triu(scores >= THRESHOLD * 100, k=1))
    q = pair_quality(df["entity"].to_numpy(), left, right)
    print(
        f"rapidfuzz all pairs {len(df):>6,} rows  {seconds:>7.1f} s  "
        f"precision {q['precision']:.3f}  recall {q['recall']:.3f}  "
        f"(1M rows would take ~{seconds * (1_000_000 / len(df)) ** 2 / 3600:.0f} h)"
    )


def main() -> None:
    sizes = [int(a) for a in sys.argv[1:]] or [10_000, 100_000, 750_000]
    run_rapidfuzz_all_pairs(20_000)
    for n in sizes:
        run_tidymatch(n)


if __name__ == "__main__":
    main()
