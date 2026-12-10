# tidymatch

Fuzzy deduplication and record linkage at million-row scale for pandas, Polars and Arrow, written in Rust. **No blocking rules to write, no model to train.**

```python
import polars as pl
import tidymatch as tm

customers = pl.read_parquet("customers.parquet")

result = tm.dedupe(customers, on=["name", "address", "city"])
customers.with_columns(cluster=result.clusters)  # same id = same customer
```

## Why tidymatch

- **[RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)** scores two strings very fast, but leaves you to choose which pairs to compare. Comparing all pairs of a million rows takes many hours.
- **[Splink](https://github.com/moj-analytical-services/splink)** links records at scale and is very accurate, but you write blocking rules, define comparisons and train a model first.
- **tidymatch** sits in between: one function call, any number of rows. It finds candidate pairs on its own with TF-IDF weighted character trigrams and word pairs, scores them field by field with RapidFuzz algorithms, and returns clusters. It is the quickest way from a messy table to "these rows are the same customer".

See [How it works](docs/how-it-works.md) for the details.

## Install

```bash
uv add "tidymatch[polars]"     # or [pandas], [pyarrow]
pip install "tidymatch[pandas]"
```

Wheels are built for Linux, macOS and Windows, Python 3.11 and newer.

## Usage

```python
# Choose a comparator per column, and weights
result = tm.dedupe(
    customers,
    on={"name": "fuzzy", "address": "fuzzy", "email": "exact"},
    weights={"name": 2},
    threshold=0.85,
)
result.clusters  # cluster id of every row
result.is_duplicate  # True for every row but the first of its cluster
result.pairs  # matched pairs with the score of every column

# Match messy names to a reference list
pairs = tm.link(invoices, suppliers, on="name")
```

## Speed and quality

Synthetic customer records (name, street address, city) where a third of the customers have 1 to 3 messy copies: typos, abbreviations, initials, swapped names, missing cities. Names come from small lists, so many different people share a name, which makes this harder than most real data. Pairwise precision and recall of the clusters, on an 8-core laptop (i7-11800H), with default settings:

| Rows | tidymatch | Precision | Recall |
|---:|---:|---:|---:|
| 16,726 | 0.1 s | 0.995 | 0.962 |
| 166,695 | 1.9 s | 0.919 | 0.945 |
| 999,714 | 29.6 s | 0.975 | 0.881 |

For scale: RapidFuzz `process.cdist` over all pairs of 20,000 rows takes 23 s on the same machine, so a million rows would take about 16 hours.

Run `uv run python benchmarks/bench.py` to measure on your machine.

## Development

```bash
uv sync --all-extras        # builds the Rust extension
uv run pytest
uv run ruff check && uv run ruff format --check && uv run pyright
cargo test --lib            # Rust unit tests
```

## License

MIT
