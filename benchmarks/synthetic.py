"""Synthetic customer records with known duplicates, for benchmarks and quality checks.

Every entity gets one clean record. About a third of the entities also get 1 to 3 messy
copies: typos, dropped or swapped words, abbreviations, changed case and missing values.
"""

from __future__ import annotations

import numpy as np
import polars as pl

FIRST = [
    "james",
    "mary",
    "robert",
    "patricia",
    "john",
    "jennifer",
    "michael",
    "linda",
    "david",
    "elizabeth",
    "william",
    "barbara",
    "richard",
    "susan",
    "joseph",
    "jessica",
    "thomas",
    "sarah",
    "charles",
    "karen",
    "christopher",
    "lisa",
    "daniel",
    "nancy",
    "matthew",
    "betty",
    "anthony",
    "margaret",
    "mark",
    "sandra",
    "donald",
    "ashley",
    "steven",
    "kimberly",
    "paul",
    "emily",
    "andrew",
    "donna",
    "joshua",
    "michelle",
    "kenneth",
    "carol",
    "kevin",
    "amanda",
    "brian",
    "dorothy",
    "george",
    "melissa",
    "timothy",
    "deborah",
    "ronald",
    "stephanie",
    "edward",
    "rebecca",
    "jason",
    "sharon",
    "jeffrey",
    "laura",
    "ryan",
    "cynthia",
    "jacob",
    "kathleen",
    "gary",
    "amy",
    "nicholas",
    "angela",
    "eric",
    "shirley",
    "jonathan",
    "anna",
    "stephen",
    "brenda",
    "larry",
    "pamela",
    "justin",
    "emma",
    "scott",
    "nicole",
    "brandon",
    "helen",
    "benjamin",
    "samantha",
    "samuel",
    "katherine",
    "gregory",
    "christine",
    "alexander",
    "debra",
    "frank",
    "rachel",
    "patrick",
    "carolyn",
    "raymond",
    "janet",
    "jack",
    "catherine",
    "dennis",
    "maria",
    "jerry",
    "heather",
    "tyler",
    "diane",
    "aaron",
    "ruth",
    "jose",
    "julie",
    "adam",
    "olivia",
]
LAST = [
    "smith",
    "johnson",
    "williams",
    "brown",
    "jones",
    "garcia",
    "miller",
    "davis",
    "rodriguez",
    "martinez",
    "hernandez",
    "lopez",
    "gonzalez",
    "wilson",
    "anderson",
    "thomas",
    "taylor",
    "moore",
    "jackson",
    "martin",
    "lee",
    "perez",
    "thompson",
    "white",
    "harris",
    "sanchez",
    "clark",
    "ramirez",
    "lewis",
    "robinson",
    "walker",
    "young",
    "allen",
    "king",
    "wright",
    "scott",
    "torres",
    "nguyen",
    "hill",
    "flores",
    "green",
    "adams",
    "nelson",
    "baker",
    "hall",
    "rivera",
    "campbell",
    "mitchell",
    "carter",
    "roberts",
    "gomez",
    "phillips",
    "evans",
    "turner",
    "diaz",
    "parker",
    "cruz",
    "edwards",
    "collins",
    "reyes",
    "stewart",
    "morris",
    "morales",
    "murphy",
    "cook",
    "rogers",
    "gutierrez",
    "ortiz",
    "morgan",
    "cooper",
    "peterson",
    "bailey",
    "reed",
    "kelly",
    "howard",
    "ramos",
    "kim",
    "cox",
    "ward",
    "richardson",
    "watson",
    "brooks",
    "chavez",
    "wood",
    "james",
    "bennett",
    "gray",
    "mendoza",
    "ruiz",
    "hughes",
    "price",
    "alvarez",
    "castillo",
    "sanders",
    "patel",
    "myers",
    "long",
    "ross",
    "foster",
    "jimenez",
    "powell",
    "jenkins",
    "perry",
    "russell",
    "sullivan",
    "bell",
    "coleman",
    "butler",
    "henderson",
    "barnes",
    "gonzales",
    "fisher",
    "vasquez",
    "simmons",
    "romero",
    "jordan",
    "patterson",
    "alexander",
    "hamilton",
    "graham",
    "reynolds",
    "griffin",
    "wallace",
    "moreno",
    "west",
    "cole",
    "hayes",
    "bryant",
    "herrera",
    "gibson",
    "ellis",
    "tran",
    "medina",
    "aguilar",
    "stevens",
    "murray",
    "ford",
    "castro",
    "marshall",
    "owens",
    "harrison",
    "fernandez",
    "mcdonald",
    "woods",
    "washington",
    "kennedy",
    "wells",
    "vargas",
    "henry",
    "chen",
    "freeman",
    "webb",
    "tucker",
    "guzman",
    "burns",
    "crawford",
    "olson",
    "simpson",
]
STREETS = [
    "main",
    "oak",
    "pine",
    "maple",
    "cedar",
    "elm",
    "washington",
    "lake",
    "hill",
    "park",
    "view",
    "sunset",
    "river",
    "spring",
    "church",
    "north",
    "south",
    "mill",
    "forest",
    "meadow",
    "ridge",
    "highland",
    "jackson",
    "lincoln",
    "franklin",
    "chestnut",
    "walnut",
    "willow",
    "cherry",
    "dogwood",
    "hickory",
    "madison",
    "jefferson",
    "adams",
    "center",
    "union",
    "school",
]
KINDS = ["street", "avenue", "road", "drive", "lane", "court", "boulevard", "place"]
ABBREV = {
    "street": "st",
    "avenue": "ave",
    "road": "rd",
    "drive": "dr",
    "lane": "ln",
    "court": "ct",
    "boulevard": "blvd",
    "place": "pl",
}
CITIES = [
    "springfield",
    "franklin",
    "greenville",
    "bristol",
    "clinton",
    "fairview",
    "salem",
    "madison",
    "georgetown",
    "arlington",
    "ashland",
    "burlington",
    "manchester",
    "milton",
    "oxford",
    "riverside",
    "dover",
    "hudson",
    "kingston",
    "marion",
    "newport",
    "jackson",
    "auburn",
    "dayton",
    "lexington",
    "milford",
    "winchester",
    "cleveland",
    "centerville",
]
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _typo(rng: np.random.Generator, s: str) -> str:
    if len(s) < 3:
        return s
    i = int(rng.integers(1, len(s) - 1))
    kind = rng.integers(0, 4)
    if kind == 0:  # delete
        return s[:i] + s[i + 1 :]
    if kind == 1:  # insert
        return s[:i] + LETTERS[rng.integers(0, 26)] + s[i:]
    if kind == 2:  # substitute
        return s[:i] + LETTERS[rng.integers(0, 26)] + s[i + 1 :]
    return s[: i - 1] + s[i] + s[i - 1] + s[i + 1 :]  # transpose


def _messy(rng: np.random.Generator, rec: dict[str, str | None]) -> dict[str, str | None]:
    out = dict(rec)
    name = str(out["name"])
    first, last = name.split(" ", 1)
    r = rng.random()
    if r < 0.15:
        name = f"{last}, {first}"
    elif r < 0.30:
        name = f"{first[0]}. {last}"
    if rng.random() < 0.5:
        name = _typo(rng, name)
    if rng.random() < 0.3:
        name = name.upper()
    out["name"] = name
    address = str(out["address"])
    for full, short in ABBREV.items():
        if rng.random() < 0.5:
            address = address.replace(full, short)
    if rng.random() < 0.3:
        address = _typo(rng, address)
    out["address"] = address
    if rng.random() < 0.1:
        out["city"] = None
    elif rng.random() < 0.2:
        out["city"] = _typo(rng, str(out["city"]))
    if rng.random() < 0.3:
        out["email"] = None
    return out


def make_customers(n_entities: int, seed: int = 0) -> pl.DataFrame:
    """Customers with an ``entity`` column holding the true identity of every row."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, str | int | None]] = []
    for e in range(n_entities):
        first = FIRST[rng.integers(0, len(FIRST))]
        last = LAST[rng.integers(0, len(LAST))]
        number = int(rng.integers(1, 9999))
        street = f"{STREETS[rng.integers(0, len(STREETS))]} {KINDS[rng.integers(0, len(KINDS))]}"
        rec: dict[str, str | None] = {
            "name": f"{first} {last}",
            "address": f"{number} {street}",
            "city": CITIES[rng.integers(0, len(CITIES))],
            "email": f"{first}.{last}{rng.integers(1, 999)}@example.com",
        }
        rows.append({"entity": e, **rec})
        if rng.random() < 1 / 3:
            for _ in range(int(rng.integers(1, 4))):
                rows.append({"entity": e, **_messy(rng, rec)})
    order = rng.permutation(len(rows))
    return pl.DataFrame([rows[i] for i in order])


def pair_quality(entity: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    """Precision and recall of predicted duplicate pairs against the true entities."""
    true_pairs = 0
    _, counts = np.unique(entity, return_counts=True)
    true_pairs = int((counts * (counts - 1) // 2).sum())
    correct = int((entity[left] == entity[right]).sum())
    found = len(left)
    return {
        "precision": correct / found if found else 1.0,
        "recall": correct / true_pairs if true_pairs else 1.0,
    }


def cluster_quality(entity: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    """Pairwise precision and recall of predicted clusters against the true entities."""
    df = pl.DataFrame({"entity": entity, "cluster": clusters})

    def pairs(col: list[str]) -> int:
        c = df.group_by(col).len()["len"].to_numpy()
        return int((c * (c - 1) // 2).sum())

    both, pred, true = pairs(["entity", "cluster"]), pairs(["cluster"]), pairs(["entity"])
    return {
        "precision": both / pred if pred else 1.0,
        "recall": both / true if true else 1.0,
    }
