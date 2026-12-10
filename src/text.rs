//! Text normalization, character n-grams and field comparators.

use rapidfuzz::distance::{indel, jaro_winkler, levenshtein};
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;
use xxhash_rust::xxh3::xxh3_64;

/// Lowercase, strip accents, turn punctuation into spaces and collapse whitespace.
///
/// `"  Café-Bar  Ltd. "` becomes `"cafe bar ltd"`.
pub fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending_space = false;
    for c in s.nfkd().filter(|c| !is_combining_mark(*c)) {
        if c.is_alphanumeric() {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            out.extend(c.to_lowercase());
        } else {
            pending_space = true;
        }
    }
    out
}

/// Hashes of the character trigrams of every token (appended to `out`), each token padded with a space on both
/// sides so that word starts and ends count. Repeated grams are kept, to count term frequency.
pub fn trigrams(text: &str, out: &mut Vec<u64>) {
    let mut buf: Vec<char> = Vec::with_capacity(32);
    let mut bytes = [0u8; 12];
    for token in text.split(' ').filter(|t| !t.is_empty()) {
        buf.clear();
        buf.push(' ');
        buf.extend(token.chars());
        buf.push(' ');
        for w in buf.windows(3) {
            let mut n = 0;
            for c in w {
                n += c.encode_utf8(&mut bytes[n..]).len();
            }
            out.push(xxh3_64(&bytes[..n]));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparator {
    /// Best of the plain and the token-sorted Indel ratio. Good default for names and
    /// addresses, robust to word order ("Smith John" vs "John Smith").
    Fuzzy,
    JaroWinkler,
    Levenshtein,
    /// Indel ratio, as `rapidfuzz.fuzz.ratio`.
    Ratio,
    /// Indel ratio after sorting the words.
    TokenSort,
    /// 1 when equal after normalization, else 0.
    Exact,
}

impl Comparator {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "fuzzy" => Self::Fuzzy,
            "jaro_winkler" => Self::JaroWinkler,
            "levenshtein" => Self::Levenshtein,
            "ratio" => Self::Ratio,
            "token_sort" => Self::TokenSort,
            "exact" => Self::Exact,
            _ => return None,
        })
    }

    /// Similarity in `[0, 1]` of two normalized strings.
    pub fn score(self, a: &str, b: &str) -> f64 {
        if a == b {
            return 1.0;
        }
        match self {
            Self::Exact => 0.0,
            Self::JaroWinkler => jaro_winkler::normalized_similarity(a.chars(), b.chars()),
            Self::Levenshtein => levenshtein::normalized_similarity(a.chars(), b.chars()),
            Self::Ratio => indel::normalized_similarity(a.chars(), b.chars()),
            Self::TokenSort => token_sort(a, b),
            Self::Fuzzy => indel::normalized_similarity(a.chars(), b.chars()).max(token_sort(a, b)),
        }
    }
}

fn sorted_tokens(s: &str) -> String {
    let mut words: Vec<&str> = s.split(' ').collect();
    words.sort_unstable();
    words.join(" ")
}

fn token_sort(a: &str, b: &str) -> f64 {
    let (a, b) = (sorted_tokens(a), sorted_tokens(b));
    indel::normalized_similarity(a.chars(), b.chars())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes() {
        assert_eq!(normalize("  Café-Bar  Ltd. "), "cafe bar ltd");
        assert_eq!(normalize("ÅNGSTRÖM & Co"), "angstrom co");
        assert_eq!(normalize("!!!"), "");
    }

    #[test]
    fn trigram_counts() {
        let mut g = Vec::new();
        trigrams("ab cde", &mut g);
        // " ab", "ab " + " cd", "cde", "de "
        assert_eq!(g.len(), 5);
        g.clear();
        trigrams("", &mut g);
        assert!(g.is_empty());
    }

    #[test]
    fn comparators() {
        assert_eq!(Comparator::Exact.score("a", "a"), 1.0);
        assert_eq!(Comparator::Exact.score("a", "b"), 0.0);
        assert_eq!(Comparator::TokenSort.score("john smith", "smith john"), 1.0);
        assert!(Comparator::Fuzzy.score("jon smith", "smith john") > 0.9);
        assert!(Comparator::JaroWinkler.score("martha", "marhta") > 0.95);
    }
}
