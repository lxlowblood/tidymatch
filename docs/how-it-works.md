# How it works

Comparing every record with every other one is the obvious way to find duplicates, and it stops working fast: one million rows make half a trillion pairs. Tools like Splink solve this with blocking rules you write by hand, such as "same postcode" or "same first three letters of the surname". Good rules take time to find, and every rule misses the duplicates that break it (a typo in the postcode).

tidymatch finds candidates on its own, in three steps. All of them run in Rust on every CPU core.

## 1. Normalize

Each value is lowercased, accents are removed, and punctuation becomes spaces: `"  Café-Bar  Ltd. "` becomes `"cafe bar ltd"`. Missing and empty values are skipped.

## 2. Find candidates

Each record becomes a sparse vector of features taken from all `on` columns:

- the character trigrams of every word (`"smith"` gives `" sm"`, `"smi"`, `"mit"`, `"ith"`, `"th "`),
- every whole word,
- every pair of words within a column, in any order (`"john smith"` and `"smith john"` share the pair).

Features are weighted by TF-IDF, so rare features count a lot and common ones barely count: `"ltd"`, `"street"` or a very common first name add little, an unusual surname adds a lot. Word pairs matter most when every word on its own is common: there are many Johns and many Smiths, but far fewer John Smiths.

An inverted index maps each feature to the records that have it. To find the candidates of a record, tidymatch looks up only its rarest features (`probes`, 12 by default), stopping once it has scanned `budget` index entries (5,000 by default). The records found are ranked by the exact cosine similarity of the full vectors, and the best `top_k` with a cosine of at least `min_cosine` become candidate pairs.

This makes the work per record roughly constant, so the total grows linearly with the number of rows instead of with its square.

## 3. Score and cluster

Each candidate pair is scored column by column with the chosen comparator (see [`Comparator`](guide.md#comparators)), and the column scores are averaged with the given weights. Columns missing on either side are left out of the average. Pairs scoring at least `threshold` are matches.

Matches are grouped into clusters with union-find: if A matches B and B matches C, all three are one entity. The cluster id is the row position of the first row in the cluster.

## Tuning

| You see | Try |
|---|---|
| Duplicates that are clearly the same are missed | Raise `probes`, `budget` or `top_k`, or lower `min_cosine` |
| Different entities merged into one cluster | Raise `threshold`, add a column that tells them apart, or use `"exact"` on it |
| Too slow | Lower `budget` or `top_k` |

`dedupe(...).pairs` holds the score of every column for every matched pair, which helps to pick the threshold.
