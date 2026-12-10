# Guide

Examples use Polars. Every function also takes a pandas DataFrame, a pyarrow Table or any Arrow stream.

```python
import polars as pl
import tidymatch as tm
```

## Deduplicate a table

```python
customers = pl.DataFrame(
    {
        "name": ["Acme Corporation", "ACME Corp.", "Globex Inc", "Jon Smith", "Smith, John"],
        "city": ["Boston", "Boston", "Springfield", "Denver", "Denver"],
    }
)

result = tm.dedupe(customers, on=["name", "city"], threshold=0.8)

customers.with_columns(cluster=result.clusters)  # same id = same entity
customers.filter(~result.is_duplicate)  # keep the first row of each entity
result.n_clusters  # number of distinct entities
```

## Comparators

Pass a dict to choose how each column is compared:

```python
tm.dedupe(
    customers,
    on={"name": "fuzzy", "email": "exact", "phone": "levenshtein"},
    weights={"name": 2},  # name counts twice as much as the other columns
)
```

| Comparator | Good for |
|---|---|
| `"fuzzy"` (default) | Names, companies, addresses: best of `"ratio"` and `"token_sort"` |
| `"ratio"` | Text where word order matters, as `rapidfuzz.fuzz.ratio` |
| `"token_sort"` | Text where word order does not matter |
| `"jaro_winkler"` | Short strings with typos, like first names |
| `"levenshtein"` | Codes and identifiers with typos |
| `"exact"` | Emails, postcodes, ids |

Every comparator works on normalized text (lowercase, no accents, no punctuation) and scores between 0 and 1.

## Inspect the matches

```python
pairs = pl.DataFrame(result.pairs.to_dict())
# left, right, score, score_name, score_city
```

Look at pairs with scores just above and below your threshold to tune it.

## Link two tables

`link` matches messy records to a reference list, one best match per left row by default:

```python
suppliers = pl.DataFrame({"name": ["Acme Corporation", "Globex Incorporated", "Initech"]})
invoices = pl.DataFrame({"name": ["acme corp", "INITECH LLC", "Hooli", "Globex Incorporatd"]})

pairs = tm.link(invoices, suppliers, on="name", threshold=0.6)
pl.DataFrame(
    {
        "invoice_name": invoices["name"].gather(pairs.left),
        "supplier": suppliers["name"].gather(pairs.right),
        "score": pairs.score,
    }
)
```

Left rows without a match above the threshold (here `"Hooli"`) are not in the result. The `on` columns must have the same names in both tables; rename them first if they differ.

## Large tables

The defaults handle a million rows in well under a minute on a laptop. See [How it works](how-it-works.md) for the knobs that trade speed for recall.
