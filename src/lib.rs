//! Python bindings for tidymatch.

mod index;
mod text;

use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::input::AnyRecordBatch;
use rayon::prelude::*;

use crate::index::{Corpus, Params};
use crate::text::{Comparator, normalize};

/// Normalized values of the match fields: `fields[f][row]`, `None` for null or empty.
type Fields = Vec<Vec<Option<String>>>;

/// Separates fields in a blocking text. Normalized text never contains it.
const FIELD_SEP: &str = "\u{1f}";

fn load_fields(py: Python<'_>, data: AnyRecordBatch, on: &[String]) -> PyResult<Fields> {
    let (batches, schema) = data.into_table()?.into_inner();
    let positions: Vec<usize> = on
        .iter()
        .map(|c| {
            schema
                .index_of(c)
                .map_err(|_| PyKeyError::new_err(format!("column {c:?} not found")))
        })
        .collect::<PyResult<_>>()?;
    py.detach(|| {
        positions
            .iter()
            .map(|&p| {
                let mut values: Vec<Option<String>> = Vec::new();
                for batch in &batches {
                    let col = arrow_cast::cast(batch.column(p), &DataType::LargeUtf8)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let s = col.as_string::<i64>();
                    let part: Vec<Option<String>> = (0..s.len())
                        .into_par_iter()
                        .map(|i| {
                            if s.is_null(i) {
                                return None;
                            }
                            let v = normalize(s.value(i));
                            (!v.is_empty()).then_some(v)
                        })
                        .collect();
                    values.extend(part);
                }
                Ok(values)
            })
            .collect()
    })
}

fn blocking_texts(fields: &Fields) -> Vec<String> {
    let n = fields.first().map_or(0, Vec::len);
    (0..n)
        .into_par_iter()
        .map(|r| {
            let parts: Vec<&str> = fields.iter().filter_map(|f| f[r].as_deref()).collect();
            parts.join(FIELD_SEP)
        })
        .collect()
}

struct Scoring {
    comparators: Vec<Comparator>,
    weights: Vec<f64>,
    threshold: f64,
}

impl Scoring {
    fn new(comparators: &[String], weights: Vec<f64>, threshold: f64) -> PyResult<Self> {
        let comparators = comparators
            .iter()
            .map(|c| {
                Comparator::parse(c).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "unknown comparator {c:?}: use fuzzy, jaro_winkler, levenshtein, \
                         ratio, token_sort or exact"
                    ))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        if weights.len() != comparators.len() || weights.iter().any(|w| *w < 0.0 || !w.is_finite())
        {
            return Err(PyValueError::new_err(
                "one non-negative weight per field is needed",
            ));
        }
        if !(0.0..=1.0).contains(&threshold) {
            return Err(PyValueError::new_err("threshold must be between 0 and 1"));
        }
        Ok(Self {
            comparators,
            weights,
            threshold,
        })
    }

    /// Per-field scores (NaN where a side is missing) and their weighted mean over the
    /// fields present on both sides.
    fn score(&self, a: &Fields, ra: usize, b: &Fields, rb: usize) -> (f64, Vec<f64>) {
        let mut per_field = Vec::with_capacity(self.comparators.len());
        let (mut total, mut weight) = (0.0, 0.0);
        for (f, comp) in self.comparators.iter().enumerate() {
            match (&a[f][ra], &b[f][rb]) {
                (Some(x), Some(y)) => {
                    let s = comp.score(x, y);
                    per_field.push(s);
                    total += s * self.weights[f];
                    weight += self.weights[f];
                }
                _ => per_field.push(f64::NAN),
            }
        }
        let score = if weight > 0.0 { total / weight } else { 0.0 };
        (score, per_field)
    }

    fn score_pairs(&self, a: &Fields, b: &Fields, pairs: &[(u32, u32)]) -> Scored {
        let kept: Vec<(u32, u32, f64, Vec<f64>)> = pairs
            .par_iter()
            .filter_map(|&(i, j)| {
                let (s, per) = self.score(a, i as usize, b, j as usize);
                (s >= self.threshold).then_some((i, j, s, per))
            })
            .collect();
        let mut out = Scored {
            left: Vec::with_capacity(kept.len()),
            right: Vec::with_capacity(kept.len()),
            score: Vec::with_capacity(kept.len()),
            fields: vec![Vec::with_capacity(kept.len()); self.comparators.len()],
        };
        for (i, j, s, per) in kept {
            out.left.push(u64::from(i));
            out.right.push(u64::from(j));
            out.score.push(s);
            for (f, v) in per.into_iter().enumerate() {
                out.fields[f].push(v);
            }
        }
        out
    }
}

struct Scored {
    left: Vec<u64>,
    right: Vec<u64>,
    score: Vec<f64>,
    fields: Vec<Vec<f64>>,
}

type PyPairs<'py> = (
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
    Vec<Bound<'py, PyArray1<f64>>>,
);

impl Scored {
    fn into_py(self, py: Python<'_>) -> PyPairs<'_> {
        (
            self.left.into_pyarray(py),
            self.right.into_pyarray(py),
            self.score.into_pyarray(py),
            self.fields
                .into_iter()
                .map(|f| f.into_pyarray(py))
                .collect(),
        )
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Cluster id of every row: the smallest row number among the rows it is linked to.
fn clusters(n: usize, left: &[u64], right: &[u64]) -> Vec<i64> {
    let mut parent: Vec<usize> = (0..n).collect();
    for (&a, &b) in left.iter().zip(right) {
        let (ra, rb) = (find(&mut parent, a as usize), find(&mut parent, b as usize));
        if ra != rb {
            // Keep the smaller row number as the root.
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    }
    (0..n).map(|i| find(&mut parent, i) as i64).collect()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, on, comparators, weights, threshold, top_k, min_cosine, probes, budget))]
fn dedupe<'py>(
    py: Python<'py>,
    data: AnyRecordBatch,
    on: Vec<String>,
    comparators: Vec<String>,
    weights: Vec<f64>,
    threshold: f64,
    top_k: usize,
    min_cosine: f32,
    probes: usize,
    budget: usize,
) -> PyResult<(PyPairs<'py>, Bound<'py, PyArray1<i64>>)> {
    let scoring = Scoring::new(&comparators, weights, threshold)?;
    let fields = load_fields(py, data, &on)?;
    let params = Params {
        top_k,
        min_cosine,
        probes,
        budget,
    };
    let (scored, ids) = py.detach(|| {
        let texts = blocking_texts(&fields);
        let n = texts.len();
        let corpus = Corpus::build(&texts, 0..n);
        let mut pairs: Vec<(u32, u32)> = corpus
            .candidates(0..n, params, true)
            .into_iter()
            .map(|(a, b, _)| (a.min(b), a.max(b)))
            .collect();
        pairs.par_sort_unstable();
        pairs.dedup();
        let scored = scoring.score_pairs(&fields, &fields, &pairs);
        let ids = clusters(n, &scored.left, &scored.right);
        (scored, ids)
    });
    Ok((scored.into_py(py), ids.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, on, comparators, weights, threshold, top_k, min_cosine, probes, budget))]
fn link<'py>(
    py: Python<'py>,
    left: AnyRecordBatch,
    right: AnyRecordBatch,
    on: Vec<String>,
    comparators: Vec<String>,
    weights: Vec<f64>,
    threshold: f64,
    top_k: usize,
    min_cosine: f32,
    probes: usize,
    budget: usize,
) -> PyResult<PyPairs<'py>> {
    let scoring = Scoring::new(&comparators, weights, threshold)?;
    let a = load_fields(py, left, &on)?;
    let b = load_fields(py, right, &on)?;
    let params = Params {
        top_k,
        min_cosine,
        probes,
        budget,
    };
    let scored = py.detach(|| {
        let mut texts = blocking_texts(&a);
        let na = texts.len();
        texts.extend(blocking_texts(&b));
        let corpus = Corpus::build(&texts, na..texts.len());
        let mut pairs: Vec<(u32, u32)> = corpus
            .candidates(0..na, params, false)
            .into_iter()
            .map(|(q, j, _)| (q, j))
            .collect();
        pairs.par_sort_unstable();
        scoring.score_pairs(&a, &b, &pairs)
    });
    Ok(scored.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (text))]
fn normalize_text(text: &str) -> String {
    normalize(text)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dedupe, m)?)?;
    m.add_function(wrap_pyfunction!(link, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_text, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_take_smallest_row() {
        assert_eq!(clusters(5, &[3, 1], &[4, 3]), vec![0, 1, 2, 1, 1]);
    }
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
