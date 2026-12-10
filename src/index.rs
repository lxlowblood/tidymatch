//! Automatic blocking: TF-IDF weighted character trigrams and an inverted index.
//!
//! Every record becomes a sparse unit vector of trigram weights. Rare trigrams weigh more
//! than common ones, so "ltd" or "street" barely count while a surname counts a lot. To find
//! the candidates of a record, the index is probed with only its rarest trigrams, which keeps
//! the work per record small even at millions of rows. The candidates are then ranked by the
//! exact cosine similarity of the full vectors.

use rayon::prelude::*;

use xxhash_rust::xxh3::xxh3_64;

use crate::text::trigrams;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Candidates kept per record, best first.
    pub top_k: usize,
    /// Lowest TF-IDF cosine similarity for a pair to become a candidate.
    pub min_cosine: f32,
    /// Number of the record's rarest trigrams used to probe the index.
    pub probes: usize,
    /// Most index entries scanned per record. Rarest trigrams are probed first; at least
    /// two are always probed.
    pub budget: usize,
}

thread_local! {
    /// Per-thread score accumulator, all zeros between queries, and the rows it touched.
    static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<u32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

pub struct Corpus {
    /// Start of each row in `ids` / `weights`.
    row_off: Vec<usize>,
    ids: Vec<u32>,
    weights: Vec<f32>,
    df: Vec<u32>,
    /// Indexed rows are `index_start..index_end`.
    index_start: usize,
    n_index: usize,
    post_off: Vec<usize>,
    post_rows: Vec<u32>,
    post_w: Vec<f32>,
}

/// Most words per field used to form word pairs.
const MAX_PAIR_WORDS: usize = 8;

/// Blocking features of a record, with their counts: character trigrams of every word, every
/// whole word, and every unordered pair of words within a field. Word pairs are what keep
/// candidate lists short when each word on its own is common ("john" + "smith").
fn row_grams(text: &str) -> Vec<(u64, u32)> {
    let mut g = Vec::new();
    let mut key: Vec<u8> = Vec::with_capacity(64);
    for field in text.split('\u{1f}') {
        trigrams(field, &mut g);
        let words: Vec<&str> = field.split(' ').filter(|w| !w.is_empty()).collect();
        for w in &words {
            key.clear();
            key.push(1);
            key.extend_from_slice(w.as_bytes());
            g.push(xxh3_64(&key));
        }
        let head = &words[..words.len().min(MAX_PAIR_WORDS)];
        for (i, a) in head.iter().enumerate() {
            for b in &head[i + 1..] {
                let (x, y) = if a <= b { (a, b) } else { (b, a) };
                key.clear();
                key.push(2);
                key.extend_from_slice(x.as_bytes());
                key.push(b' ');
                key.extend_from_slice(y.as_bytes());
                g.push(xxh3_64(&key));
            }
        }
    }
    g.sort_unstable();
    let mut out: Vec<(u64, u32)> = Vec::with_capacity(g.len());
    for h in g {
        match out.last_mut() {
            Some((last, tf)) if *last == h => *tf += 1,
            _ => out.push((h, 1)),
        }
    }
    out
}

impl Corpus {
    /// Vectorize `texts` and index the rows in `index`. IDF is computed over all texts.
    pub fn build(texts: &[String], index: std::ops::Range<usize>) -> Self {
        let grams: Vec<Vec<(u64, u32)>> = texts.par_iter().map(|t| row_grams(t)).collect();

        // Grams are distinct within a row, so the run lengths of the sorted list are the
        // document frequencies.
        let mut all: Vec<u64> = grams.par_iter().flatten().map(|(g, _)| *g).collect();
        all.par_sort_unstable();
        let mut vocab: Vec<u64> = Vec::new();
        let mut df: Vec<u32> = Vec::new();
        for g in all {
            if vocab.last() == Some(&g) {
                *df.last_mut().unwrap() += 1;
            } else {
                vocab.push(g);
                df.push(1);
            }
        }

        let ids_per_row: Vec<Vec<u32>> = grams
            .par_iter()
            .map(|row| {
                row.iter()
                    .map(|(g, _)| vocab.binary_search(g).expect("gram in vocabulary") as u32)
                    .collect()
            })
            .collect();

        let n = texts.len() as f32;
        let idf: Vec<f32> = df
            .iter()
            .map(|&d| ((1.0 + n) / (1.0 + d as f32)).ln() + 1.0)
            .collect();

        // Row vectors, L2-normalized. Ids are already sorted because the vocabulary is.
        let mut row_off = Vec::with_capacity(texts.len() + 1);
        row_off.push(0);
        for row in &ids_per_row {
            row_off.push(row_off.last().unwrap() + row.len());
        }
        let weights_per_row: Vec<Vec<f32>> = grams
            .par_iter()
            .zip(ids_per_row.par_iter())
            .map(|(row, ids)| {
                let mut w: Vec<f32> = row
                    .iter()
                    .zip(ids)
                    .map(|((_, tf), &id)| *tf as f32 * idf[id as usize])
                    .collect();
                let norm = w.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    w.iter_mut().for_each(|x| *x /= norm);
                }
                w
            })
            .collect();
        drop(grams);
        let ids: Vec<u32> = ids_per_row.into_iter().flatten().collect();
        let weights: Vec<f32> = weights_per_row.into_iter().flatten().collect();

        // Inverted index over the indexed rows, row numbers ascending within each list.
        let mut counts = vec![0usize; vocab.len() + 1];
        for r in index.clone() {
            for &id in &ids[row_off[r]..row_off[r + 1]] {
                counts[id as usize + 1] += 1;
            }
        }
        for i in 1..counts.len() {
            counts[i] += counts[i - 1];
        }
        let post_off = counts.clone();
        let total = *post_off.last().unwrap();
        let mut post_rows = vec![0u32; total];
        let mut post_w = vec![0f32; total];
        let mut next = counts;
        for r in index.clone() {
            for k in row_off[r]..row_off[r + 1] {
                let id = ids[k] as usize;
                let at = next[id];
                post_rows[at] = (r - index.start) as u32;
                post_w[at] = weights[k];
                next[id] += 1;
            }
        }

        Self {
            row_off,
            ids,
            weights,
            df,
            index_start: index.start,
            n_index: index.len(),
            post_off,
            post_rows,
            post_w,
        }
    }

    fn row(&self, r: usize) -> (&[u32], &[f32]) {
        let (a, b) = (self.row_off[r], self.row_off[r + 1]);
        (&self.ids[a..b], &self.weights[a..b])
    }

    fn cosine(&self, a: usize, b: usize) -> f32 {
        let ((ia, wa), (ib, wb)) = (self.row(a), self.row(b));
        let (mut i, mut j, mut dot) = (0, 0, 0f32);
        while i < ia.len() && j < ib.len() {
            match ia[i].cmp(&ib[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    dot += wa[i] * wb[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        dot
    }

    /// Candidate pairs `(query row, indexed row as local position, cosine)` for every row in
    /// `queries`. With `skip_self`, a row is never its own candidate (deduplication).
    pub fn candidates(
        &self,
        queries: std::ops::Range<usize>,
        params: Params,
        skip_self: bool,
    ) -> Vec<(u32, u32, f32)> {
        let n_index = self.n_index;
        queries
            .into_par_iter()
            .map(|q| {
                SCRATCH.with_borrow_mut(|(acc, touched)| {
                    if acc.len() < n_index {
                        acc.resize(n_index, 0.0);
                    }
                    let (ids, ws) = self.row(q);
                    // Probe with the rarest trigrams, within the work budget. Always probe the
                    // two rarest, so records made only of common words still find matches.
                    let mut probe: Vec<usize> = (0..ids.len()).collect();
                    probe.sort_unstable_by_key(|&k| self.df[ids[k] as usize]);
                    let mut scanned = 0usize;
                    let mut n_probe = 0;
                    for &k in probe.iter().take(params.probes) {
                        let df = self.df[ids[k] as usize] as usize;
                        if n_probe >= 2 && scanned + df > params.budget {
                            break;
                        }
                        scanned += df;
                        n_probe += 1;
                    }
                    probe.truncate(n_probe);

                    for &k in &probe {
                        let id = ids[k] as usize;
                        for p in self.post_off[id]..self.post_off[id + 1] {
                            let j = self.post_rows[p];
                            if acc[j as usize] == 0.0 {
                                touched.push(j);
                            }
                            acc[j as usize] += ws[k] * self.post_w[p];
                        }
                    }
                    let self_local = if skip_self {
                        q.checked_sub(self.index_start).map(|v| v as u32)
                    } else {
                        None
                    };
                    let mut cands: Vec<(u32, f32)> = touched
                        .drain(..)
                        .filter(|&j| Some(j) != self_local)
                        .map(|j| {
                            let s = acc[j as usize];
                            (j, s)
                        })
                        .collect();
                    for &(j, _) in &cands {
                        acc[j as usize] = 0.0;
                    }
                    if let Some(j) = self_local {
                        acc[j as usize] = 0.0;
                    }
                    let shortlist = params.top_k * 8;
                    if cands.len() > shortlist {
                        cands.select_nth_unstable_by(shortlist, |a, b| b.1.total_cmp(&a.1));
                        cands.truncate(shortlist);
                    }
                    let mut scored: Vec<(u32, f32)> = cands
                        .into_iter()
                        .map(|(j, _)| (j, self.cosine(q, j as usize + self.index_start)))
                        .filter(|&(_, c)| c >= params.min_cosine)
                        .collect();
                    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    scored.truncate(params.top_k);
                    scored
                        .into_iter()
                        .map(|(j, c)| (q as u32, j, c))
                        .collect::<Vec<_>>()
                })
            })
            .flatten()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params {
            top_k: 5,
            min_cosine: 0.3,
            probes: 8,
            budget: 10_000,
        }
    }

    #[test]
    fn finds_near_duplicates() {
        let texts: Vec<String> = [
            "acme corporation",
            "acme corporatoin",
            "globex inc",
            "initech",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let c = Corpus::build(&texts, 0..texts.len());
        let pairs = c.candidates(0..texts.len(), params(), true);
        assert!(pairs.iter().any(|&(q, j, _)| q == 0 && j == 1));
        assert!(!pairs.iter().any(|&(q, j, _)| q == j));
        assert!(!pairs.iter().any(|&(q, j, _)| (q, j) == (2, 3)));
    }
}
