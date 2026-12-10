from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import tidymatch as tm

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
from synthetic import cluster_quality, make_customers

COMPANIES = {
    "name": [
        "Acme Corporation",
        "ACME Corp.",
        "Acme Corporaton",
        "Globex Inc",
        "Initech",
        "Jon Smith",
        "Smith, John",
        "Umbrella Group",
    ],
    "city": ["Boston", "Boston", "boston", None, "Austin", "Denver", "Denver", "Chicago"],
}


def test_dedupe_finds_clusters():
    r = tm.dedupe(pl.DataFrame(COMPANIES), on=["name", "city"], threshold=0.8)
    assert r.clusters.tolist() == [0, 0, 0, 3, 4, 5, 5, 7]
    assert r.is_duplicate.tolist() == [False, True, True, False, False, False, True, False]
    assert r.n_clusters == 5
    assert len(r.pairs) == 4
    assert set(r.pairs.field_scores) == {"name", "city"}


def test_same_result_for_every_input_type():
    expected = tm.dedupe(pa.table(COMPANIES), on=["name", "city"]).clusters
    for data in (pl.DataFrame(COMPANIES), pd.DataFrame(COMPANIES)):
        np.testing.assert_array_equal(tm.dedupe(data, on=["name", "city"]).clusters, expected)


def test_pairs_are_ordered_and_scored():
    r = tm.dedupe(pl.DataFrame(COMPANIES), on="name", threshold=0.7)
    assert (r.pairs.left < r.pairs.right).all()
    assert ((r.pairs.score >= 0.7) & (r.pairs.score <= 1)).all()
    table = pl.DataFrame(r.pairs.to_dict())
    assert table.columns == ["left", "right", "score", "score_name"]


def test_missing_values_are_skipped():
    df = pl.DataFrame({"name": ["Globex Inc", "Globex Inc"], "city": ["Austin", None]})
    r = tm.dedupe(df, on=["name", "city"])
    assert r.clusters.tolist() == [0, 0]
    assert np.isnan(r.pairs.field_scores["city"][0])
    assert r.pairs.score[0] == 1.0


def test_comparators_and_weights():
    df = pl.DataFrame({"name": ["John Smith", "Smith John"], "zip": ["02139", "02139"]})
    assert tm.dedupe(df, on={"name": "token_sort", "zip": "exact"}).clusters.tolist() == [0, 0]
    r = tm.dedupe(df, on={"name": "exact", "zip": "exact"}, weights={"name": 3}, threshold=0.2)
    assert r.pairs.score[0] == pytest.approx(0.25)


def test_link_maps_to_master_list():
    master = pl.DataFrame({"name": ["Acme Corporation", "Globex Incorporated", "Initech"]})
    messy = pl.DataFrame({"name": ["acme corp", "INITECH LLC", "Hooli", "Globex Incorporatd"]})
    p = tm.link(messy, master, on="name", threshold=0.6)
    assert dict(zip(p.left.tolist(), p.right.tolist(), strict=True)) == {0: 0, 1: 2, 3: 1}


def test_normalize():
    assert tm.normalize("  Café-Bar  Ltd. ") == "cafe bar ltd"


def test_quality_on_synthetic_customers():
    df = make_customers(5_000, seed=7)
    r = tm.dedupe(df, on=["name", "address", "city"])
    q = cluster_quality(df["entity"].to_numpy(), r.clusters)
    assert q["precision"] > 0.95
    assert q["recall"] > 0.9


def test_errors():
    df = pl.DataFrame(COMPANIES)
    with pytest.raises(KeyError, match="nope"):
        tm.dedupe(df, on="nope")
    with pytest.raises(ValueError, match="unknown comparator"):
        tm.dedupe(df, on={"name": "cosine"})  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="threshold"):
        tm.dedupe(df, on="name", threshold=2)
    with pytest.raises(ValueError, match="weights for columns not in on"):
        tm.dedupe(df, on="name", weights={"city": 2})
    with pytest.raises(ValueError, match="at least one"):
        tm.dedupe(df, on=[])
    with pytest.raises(TypeError, match="collect"):
        tm.dedupe(df.lazy(), on="name")


def test_empty_and_null_only():
    empty = pl.DataFrame({"name": pl.Series([], dtype=pl.String)})
    assert tm.dedupe(empty, on="name").clusters.tolist() == []
    nulls = pl.DataFrame({"name": [None, None, "!!!"]}, schema={"name": pl.String})
    assert tm.dedupe(nulls, on="name").clusters.tolist() == [0, 1, 2]


def test_non_string_columns_are_cast():
    df = pl.DataFrame({"name": ["Ann Lee", "Ann Lee"], "zip": [2139, 2139]})
    assert tm.dedupe(df, on={"name": "fuzzy", "zip": "exact"}).clusters.tolist() == [0, 0]
