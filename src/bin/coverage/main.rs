//! **How much of the evaluation a text can cover, before any training.**
//!
//! A rank's context is `rank - 1` symbols. If that context never occurs in the learning text, the rank has nothing to read
//! at that position and the position is uncovered: the model there is guessing from a shorter context or from nothing. The
//! count below is that fraction, per rank and per size of learning text, and it costs no training: it is a set of contexts
//! and a walk over the evaluation.
//!
//! The question the curve answers: does coverage fall as the text grows, in which case more data keeps paying, or does it
//! stop, in which case the ceiling is this one.

use std::collections::HashSet;

/// The alphabet of the learning text, and a text in it. A symbol the learning text never showed is not a symbol a rank can
/// have a context for, so it is left out of the count rather than counted as covered. The alphabet is built once from the
/// whole learning text and every size of it is read through the same one, so the count of positions is the same number at
/// every size and the curve is a curve about coverage and not about the alphabet.
fn alphabet_of(train: &[u8]) -> Vec<char> {
    let mut alphabet: Vec<char> = String::from_utf8_lossy(train).chars().collect::<HashSet<char>>().into_iter().collect();
    alphabet.sort_unstable();
    alphabet
}

fn codes(alphabet: &[char], text: &[u8]) -> Vec<Option<u32>> {
    String::from_utf8_lossy(text)
        .chars()
        .map(|c| alphabet.binary_search(&c).ok().map(|i| i as u32))
        .collect()
}

/// The hash of a window, rolled from the one before it: `h = sum code_i * base^(len-1-i)`, all in wrapping arithmetic, so
/// a window costs one multiply and one add and not one pass.
const BASE: u64 = 1_099_511_628_211;

fn rolling_hashes(codes: &[u32], len: usize) -> Vec<u64> {
    if len == 0 || codes.len() < len {
        return Vec::new();
    }
    let mut power = 1u64;
    for _ in 0..len - 1 {
        power = power.wrapping_mul(BASE);
    }
    let mut h = 0u64;
    for code in &codes[..len] {
        h = h.wrapping_mul(BASE).wrapping_add(u64::from(*code));
    }
    let mut out = Vec::with_capacity(codes.len() - len + 1);
    out.push(h);
    for at in len..codes.len() {
        h = h
            .wrapping_sub(u64::from(codes[at - len]).wrapping_mul(power))
            .wrapping_mul(BASE)
            .wrapping_add(u64::from(codes[at]));
        out.push(h);
    }
    out
}

/// One rank on one size of learning text: how many evaluation positions have a context the learning text showed, out of how
/// many were counted.
fn cover(train: &[u32], eval: &[Option<u32>], rank: usize) -> (usize, usize) {
    let ctx = rank - 1;
    if ctx == 0 {
        let counted = eval.iter().filter(|code| code.is_some()).count();
        return (counted, counted);
    }
    let seen: HashSet<u64> = rolling_hashes(train, ctx).into_iter().collect();
    let mut counted = 0usize;
    let mut covered = 0usize;
    for window in eval.windows(ctx + 1) {
        let mut h = 0u64;
        let mut whole = true;
        for code in &window[..ctx] {
            match code {
                Some(code) => h = h.wrapping_mul(BASE).wrapping_add(u64::from(*code)),
                None => {
                    whole = false;
                    break;
                }
            }
        }
        if !whole || window[ctx].is_none() {
            continue;
        }
        counted += 1;
        if seen.contains(&h) {
            covered += 1;
        }
    }
    (covered, counted)
}

/// **A count of zero is not a share.** With no position counted the fraction was `1 - 0/1`, printed as 100.00%
/// uncovered: a number the run never measured, and one that reads as the worst possible coverage. The line says
/// `not measured` instead, with the zero that made it so.
fn coverage_line(size: usize, rank: usize, covered: usize, counted: usize, seconds: f64) -> String {
    if counted == 0 {
        return format!(
            "COVER|size {size}|rank {rank}|context {}|not measured|0 positions counted|{seconds:.3} s|measured",
            rank - 1
        );
    }
    let uncovered = 1.0 - covered as f64 / counted as f64;
    format!(
        "COVER|size {size}|rank {rank}|context {}|uncovered {uncovered:.4}|{:.2}%|{covered} covered of {counted} positions|{seconds:.3} s|measured",
        rank - 1,
        uncovered * 100.0
    )
}

pub fn run() {
    let corpus_path = rutrix::model::required("CORPUS");
    let eval_path = rutrix::model::required("EVAL");
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|error| {
        eprintln!("the learning text {corpus_path}: {error}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|error| {
        eprintln!("the evaluation text {eval_path}: {error}");
        std::process::exit(2);
    });
    let max_rank: usize = std::env::var("MAX_RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let sizes: Vec<usize> = match std::env::var("SIZES") {
        Ok(list) => list.split(',').filter_map(|v| v.trim().parse().ok()).collect(),
        Err(_) => vec![1_000_000, 3_000_000, 10_000_000, corpus.len()],
    };
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|ranks 1 to {max_rank}|sizes {sizes:?}|no training|measured",
        rutrix::model::sha256(&corpus),
        corpus.len(),
        rutrix::model::sha256(&eval),
        eval.len()
    );
    let alphabet = alphabet_of(&corpus);
    let eval_codes = codes(&alphabet, &eval);
    let positions = eval_codes.iter().filter(|c| c.is_some()).count();
    println!("EVAL|{positions} positions whose symbol the learning text showed|of {} symbols|measured", eval_codes.len());
    for size in sizes {
        let take = size.min(corpus.len());
        let train_codes: Vec<u32> = codes(&alphabet, &corpus[..take]).into_iter().flatten().collect();
        println!(
            "TEXT|{take} bytes of the learning text|{} symbols|{} distinct|measured",
            train_codes.len(),
            alphabet.len()
        );
        for rank in 1..=max_rank {
            let began = std::time::Instant::now();
            let (covered, counted) = cover(&train_codes, &eval_codes, rank);
            println!("{}", coverage_line(take, rank, covered, counted, began.elapsed().as_secs_f64()));
        }
    }
}

/// **The command as its own binary.** This check was a module of the model binary; the model binary is gone, so the
/// command the workflow runs stands alone.
fn main() {
    run();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A count of zero is not a share.** The line for a rank that counted nothing says `not measured` and not 100.00%,
    /// and a rank that counted something still says the share.
    #[test]
    fn a_rank_with_no_position_says_not_measured() {
        let none = coverage_line(1_000_000, 16, 0, 0, 0.5);
        println!("TEST|{none}");
        assert!(none.contains("not measured"), "a zero count printed {none}");
        assert!(!none.contains("100.00"), "a zero count printed a share: {none}");
        let some = coverage_line(1_000_000, 5, 2192700, 2192888, 0.5);
        println!("TEST|{some}");
        assert!(some.contains("uncovered 0.0001"), "a real count printed {some}");
    }

    /// The count itself: a context the text never showed is uncovered, one it showed is covered, and a symbol the learning
    /// text does not hold is not a position at all.
    #[test]
    fn a_context_the_text_never_showed_is_uncovered() {
        let train = vec![0u32, 1, 2, 0, 1, 2, 0, 1, 2];
        let eval = vec![Some(0), Some(1), Some(2), Some(0), Some(1), Some(2)];
        let (covered, counted) = cover(&train, &eval, 3);
        println!("TEST|rank 3 on a repeating three|{covered} covered of {counted} positions|measured");
        assert_eq!((covered, counted), (4, 4), "a context of two symbols that the text holds");
        // Three contexts of three: `0 1 2` and `1 2 0` are in the text and `2 0 2` is not, so two of three are covered.
        let other = vec![Some(0), Some(1), Some(2), Some(0), Some(2), Some(1)];
        let (covered, counted) = cover(&train, &other, 4);
        println!("TEST|rank 4 on the same text, one context it never showed|{covered} covered of {counted} positions|measured");
        assert_eq!((covered, counted), (2, 3), "two contexts of three the text holds, one it does not");
        let unknown = vec![Some(0), None, Some(1)];
        let (covered, counted) = cover(&train, &unknown, 2);
        println!("TEST|a symbol the learning text does not hold|{covered} covered of {counted} positions|measured");
        assert_eq!((covered, counted), (0, 0), "an unknown symbol is not a position");
    }
}
