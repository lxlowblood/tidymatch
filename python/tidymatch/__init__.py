"""Fuzzy deduplication and record linkage at million-row scale.

No blocking rules to write and no model to train: tidymatch finds candidate pairs on its own
with TF-IDF weighted character trigrams, scores them field by field with RapidFuzz-style
similarities, and groups duplicates into clusters. The core is written in Rust and uses
every CPU core.

Every function accepts a pandas or Polars DataFrame, a pyarrow Table, or any object with
``__arrow_c_stream__``.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np

from tidymatch import _core

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["Comparator", "Dedupe", "Pairs", "dedupe", "link", "normalize"]

Comparator: TypeAlias = Literal[
    "fuzzy", "jaro_winkler", "levenshtein", "ratio", "token_sort", "exact"
]
"""How two values of a field are compared. All scores are between 0 and 1.

- ``"fuzzy"`` (default): the better of ``"ratio"`` and ``"token_sort"``.
- ``"jaro_winkler"``: Jaro-Winkler similarity, good for short names.
- ``"levenshtein"``: normalized Levenshtein similarity.
- ``"ratio"``: normalized Indel similarity, as ``rapidfuzz.fuzz.ratio``.
- ``"token_sort"``: ``"ratio"`` after sorting the words.
- ``"exact"``: 1 if equal after normalization, else 0.
"""

On: TypeAlias = "str | Sequence[str] | Mapping[str, Comparator]"


@dataclass(frozen=True, slots=True)
class Pairs:
    """Matched pairs of rows, with their scores."""

    left: npt.NDArray[np.uint64]
    """Row positions on the left (for :func:`dedupe`, the smaller row of each pair)."""
    right: npt.NDArray[np.uint64]
    """Row positions on the right."""
    score: npt.NDArray[np.float64]
    """Weighted mean of the field scores, between 0 and 1."""
    field_scores: dict[str, npt.NDArray[np.float64]]
    """Score of every field, NaN where either side is missing."""

    def __len__(self) -> int:
        return len(self.score)

    def to_dict(self) -> dict[str, npt.NDArray[Any]]:
        """Columns ready for ``pl.DataFrame(...)`` or ``pd.DataFrame(...)``."""
        return {
            "left": self.left,
            "right": self.right,
            "score": self.score,
            **{f"score_{k}": v for k, v in self.field_scores.items()},
        }


@dataclass(frozen=True, slots=True)
class Dedupe:
    """Result of :func:`dedupe`."""

    clusters: npt.NDArray[np.int64]
    """Cluster id of every row: the position of the first row of its cluster. A row without
    duplicates is its own cluster."""
    pairs: Pairs
    """The matched pairs that formed the clusters."""

    @property
    def is_duplicate(self) -> npt.NDArray[np.bool_]:
        """True for every row except the first of its cluster."""
        return self.clusters != np.arange(len(self.clusters))

    @property
    def n_clusters(self) -> int:
        """Number of distinct entities."""
        return int((~self.is_duplicate).sum())


def _table(data: Any) -> Any:
    module = type(data).__module__
    if module.startswith("pandas"):
        pa: Any = importlib.import_module("pyarrow")
        return pa.Table.from_pandas(data, preserve_index=False)
    if hasattr(data, "__arrow_c_stream__") or hasattr(data, "__arrow_c_array__"):
        return data
    if module.startswith("polars") and hasattr(data, "to_arrow"):
        # Older Polars releases export Arrow only through to_arrow().
        return data.to_arrow()
    if module.startswith("polars") and hasattr(data, "collect"):
        msg = "tidymatch needs a materialized table: call .collect() on the LazyFrame first"
        raise TypeError(msg)
    msg = (
        f"tidymatch cannot read {type(data).__name__!r}: pass a pandas, Polars or pyarrow "
        "table, or any object with __arrow_c_stream__"
    )
    raise TypeError(msg)


def _fields(
    on: On, weights: Mapping[str, float] | None
) -> tuple[list[str], list[str], list[float]]:
    if isinstance(on, str):
        spec: dict[str, str] = {on: "fuzzy"}
    elif isinstance(on, Mapping):
        spec = dict(on)
    else:
        spec = dict.fromkeys(on, "fuzzy")
    if not spec:
        msg = "on needs at least one column"
        raise ValueError(msg)
    weights = weights or {}
    unknown = set(weights) - set(spec)
    if unknown:
        msg = f"weights for columns not in on: {sorted(unknown)}"
        raise ValueError(msg)
    names = list(spec)
    return names, [spec[n] for n in names], [float(weights.get(n, 1.0)) for n in names]


def _pairs(names: list[str], raw: Any) -> Pairs:
    left, right, score, fields = raw
    return Pairs(
        left=left, right=right, score=score, field_scores=dict(zip(names, fields, strict=True))
    )


def dedupe(
    data: Any,
    on: On,
    *,
    threshold: float = 0.85,
    weights: Mapping[str, float] | None = None,
    top_k: int = 10,
    min_cosine: float = 0.3,
    probes: int = 12,
    budget: int = 5_000,
) -> Dedupe:
    """Find rows that describe the same entity and group them into clusters.

    Args:
        data: A pandas, Polars or pyarrow table.
        on: Columns to match on. A list uses the ``"fuzzy"`` comparator for every column; a
            dict maps each column to its :data:`Comparator`.
        threshold: Lowest weighted score for two rows to count as duplicates.
        weights: Relative weight of each column in the score. Defaults to 1 for every column.
        top_k: Candidates kept per row. Raise it when one entity has many copies.
        min_cosine: Lowest TF-IDF cosine similarity, over all ``on`` columns joined, for a
            pair to be scored at all. Lower it to catch more distant matches, at the cost of
            more comparisons.
        probes: Rarest trigrams of each row used to look up candidates.
        budget: Most index entries scanned per row while looking up candidates. Raise it
            when many records share common words (for example frequent first and last
            names), at the cost of speed.

    Values are normalized before comparison: lowercase, accents removed, punctuation turned
    into spaces. Missing values are skipped, and the score uses the remaining columns.
    Clusters are the connected components of the matched pairs.
    """
    names, comps, w = _fields(on, weights)
    table = _table(data)
    pairs, clusters = _core.dedupe(
        table, names, comps, w, threshold, top_k, min_cosine, probes, budget
    )
    return Dedupe(clusters=clusters, pairs=_pairs(names, pairs))


def link(
    left: Any,
    right: Any,
    on: On,
    *,
    threshold: float = 0.85,
    weights: Mapping[str, float] | None = None,
    top_k: int = 1,
    min_cosine: float = 0.3,
    probes: int = 12,
    budget: int = 5_000,
) -> Pairs:
    """Match the rows of ``left`` to the rows of ``right`` that describe the same entity.

    By default each left row gets at most its single best match (``top_k=1``). For example,
    map messy supplier names to a clean master list. The arguments are as in
    :func:`dedupe`; ``on`` columns must exist in both tables.
    """
    names, comps, w = _fields(on, weights)
    raw = _core.link(
        _table(left),
        _table(right),
        names,
        comps,
        w,
        threshold,
        top_k,
        min_cosine,
        probes,
        budget,
    )
    return _pairs(names, raw)


def normalize(text: str) -> str:
    """Normalize a string the way tidymatch does before comparing it.

    >>> normalize("  Café-Bar  Ltd. ")
    'cafe bar ltd'
    """
    return _core.normalize_text(text)
