from typing import Any

import numpy as np
import numpy.typing as npt

_Pairs = tuple[
    npt.NDArray[np.uint64],
    npt.NDArray[np.uint64],
    npt.NDArray[np.float64],
    list[npt.NDArray[np.float64]],
]

def dedupe(
    data: Any,
    on: list[str],
    comparators: list[str],
    weights: list[float],
    threshold: float,
    top_k: int,
    min_cosine: float,
    probes: int,
    budget: int,
) -> tuple[_Pairs, npt.NDArray[np.int64]]: ...
def link(
    left: Any,
    right: Any,
    on: list[str],
    comparators: list[str],
    weights: list[float],
    threshold: float,
    top_k: int,
    min_cosine: float,
    probes: int,
    budget: int,
) -> _Pairs: ...
def normalize_text(text: str) -> str: ...
