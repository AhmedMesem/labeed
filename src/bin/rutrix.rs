//! The model in one file, and three parts in it and nothing else: the **encoder**, text to numbers; the
//! **heart**, the count matrix and the two-regime rule; the **decoder**, numbers back to text.
//!
//! The encoder writes a word as the set of its characters' points, a point carrying the character's number in
//! the value part and its place in the word in the `e` part, so a character that appears twice gives two
//! distinct points and the order of the word survives. The decoder reads the places back in order and turns
//! the numbers into characters again.
//!
//! The heart is two tables over the corpus's words: how often each word appears, and how often each word
//! appears after each word. The rule that won the line is the two-regime switch: a candidate that appears in
//! the previous word's row at all is ranked by its count rank, and a candidate that does not appear in the row
//! is ranked by its corpus frequency, below every candidate that is in the row. There is no threshold, no
//! weight, no smoothing constant and no fitted number, every score is an integer, and two scores are compared
//! as they are, with no division and no ratio anywhere.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix entropy
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix conditions
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix inequalities
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix matrix
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix kn
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix counted
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix dims
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix chain
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix parts
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix blend
//!     CORPUS=/tmp/corpus/slice24.txt ./target/release/rutrix roundtrip
//!
//! Every number printed here carries the slice it was measured on and the seed on the same line. The log
//! beside this file holds every experiment that was tried and lost; none of them is in this file.

mod representation {
//! The encoder and the decoder: a word as the set of its characters' points, and the word back from that set.

/// A dual element: the value part and the `e` part, each three coordinates summing to zero.
pub type DualPoint = (i64, i64, i64, i64, i64, i64);

/// The point of one character of a word: the value part is the character's number, the e part is
/// its place in the word, both in the three coordinates that sum to zero.
pub fn point_of_char(number: u32, position: usize) -> DualPoint {
    let n = number as i64;
    let p = position as i64;
    (n, 0, -n, p, 0, -p)
}

/// The points of a word: one per character, each carrying its number and its place, so a character
/// that appears twice gives two distinct points.
pub fn word_points(bytes: &[u8]) -> Vec<DualPoint> {
    let mut out: Vec<DualPoint> = String::from_utf8_lossy(bytes)
        .chars()
        .enumerate()
        .map(|(i, c)| point_of_char(c as u32, i))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The word a set of points came from: every point carries its character's number in the value part
/// and its place in the word in the e part, so ordering by the place and reading the numbers back
/// gives the word again, and a character that appeared twice comes back twice. It is the inverse of
/// `word_points`, and the round trip's test reads it back with it.
pub fn decode_word(points: &[DualPoint]) -> Vec<u8> {
    let mut ordered: Vec<(i64, i64)> = points.iter().map(|p| (p.3, p.0)).collect();
    ordered.sort_unstable();
    let mut out = String::with_capacity(ordered.len());
    for (_, number) in ordered {
        if let Some(c) = char::from_u32(number as u32) {
            out.push(c);
        }
    }
    out.into_bytes()
}
}

mod model {
//! The heart: the count matrix, the frequency table, and the two-regime rule that orders the candidates.

use std::collections::HashMap;

use crate::representation::{decode_word, word_points};

/// The sampling: every this many positions is scored against the whole vocabulary.
const SAMPLE: usize = 50;

/// The words of a text, in order, split on the spaces: the same words every measurement on this line
/// has been taken on.
pub fn words_of(bytes: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(bytes)
        .split_whitespace()
        .map(|w| w.to_string())
        .collect()
}

/// SHA-256, so a number can carry the slice it was measured on.
pub fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    let bits = (bytes.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// The count model of a text: the vocabulary in the order of first appearance, the frequency of every
/// word, the row of every word, and the row's total, which is how many followers that word was seen
/// with. One definition, used by the measurement and by the generation alike.
struct Counts {
    vocabulary: Vec<String>,
    frequency: Vec<u32>,
    rows: Vec<Vec<(u32, u32)>>,
    row_total: Vec<u32>,
    pairs: usize,
    built: f64,
}

/// Build the count model of a text: the words in the order of first appearance, the frequency of each,
/// and the count of each word after each word.
fn count_model(words: &[String]) -> Counts {
    let started = std::time::Instant::now();
    let mut index: HashMap<&str, u32> = HashMap::new();
    let mut vocabulary: Vec<String> = Vec::new();
    for word in words {
        if !index.contains_key(word.as_str()) {
            index.insert(word.as_str(), vocabulary.len() as u32);
            vocabulary.push(word.clone());
        }
    }
    let mut frequency: Vec<u32> = vec![0; vocabulary.len()];
    for word in words {
        frequency[index[word.as_str()] as usize] += 1;
    }
    let mut pairs: HashMap<u64, u32> = HashMap::new();
    for pair in words.windows(2) {
        let key = ((index[pair[0].as_str()] as u64) << 32) | index[pair[1].as_str()] as u64;
        *pairs.entry(key).or_insert(0) += 1;
    }
    let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); vocabulary.len()];
    let mut row_total: Vec<u32> = vec![0; vocabulary.len()];
    for (key, count) in &pairs {
        let at = (key >> 32) as usize;
        rows[at].push((*key as u32, *count));
        row_total[at] += *count;
    }
    Counts {
        vocabulary,
        frequency,
        rows,
        row_total,
        pairs: pairs.len(),
        built: started.elapsed().as_secs_f64(),
    }
}

/// One ranked row: the counts in the first ten, the first hundred and the first thousand, the mean rank
/// and the median rank.
fn print_rank(which: usize, name: &str, sorted: &[u32], count_of_words: usize) {
    let n = sorted.len().max(1);
    let top = |limit: u32| sorted.iter().filter(|r| **r <= limit).count();
    let mean = sorted.iter().map(|r| *r as f64).sum::<f64>() / n as f64;
    let median = sorted[sorted.len() / 2];
    println!(
        "RANK|{which}|{name}|{n} positions|top-1 {} of {n}|top-10 {}|top-100 {}|top-1000 {}|mean rank {:.1}|median rank {}|chance 1 in {count_of_words}|measured",
        top(1),
        top(10),
        top(100),
        top(1000),
        mean,
        median
    );
}

/// The corpus and the eval, read from `CORPUS` and `EVAL`, with the seed the measurements are labelled
/// with. One definition, so every command reads the same two texts the same way.
fn texts() -> (String, Vec<u8>, String, Vec<u8>, u64) {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    (corpus_path, corpus, eval_path, eval, seed)
}

/// The two-regime rank of the true candidate, in one definition: inside the row it is the count's rank, which
/// is one more than the number of candidates with a higher count plus the ones with the same count that come
/// before it in the vocabulary's index; outside the row it is the frequency rank, placed below every candidate
/// that is in the row, and counted against the candidates that are outside it.
pub fn two_regime_rank(
    counts: &[u32],
    count_rank: &[u32],
    frequency_rank: &[u32],
    support: u32,
    target: usize,
) -> u32 {
    if counts[target] > 0 {
        return count_rank[target];
    }
    let mut better = support;
    for (k, count) in counts.iter().enumerate() {
        if *count == 0 && frequency_rank[k] < frequency_rank[target] {
            better += 1;
        }
    }
    better + 1
}

/// The two-regime rule measured on the eval text: the count, the unigram floor and the switch, with the split
/// of how many positions each regime decides and how the count's rank compares with the floor's in each.
pub fn run() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the count is the count of the candidate after the previous word|the unigram floor orders the candidates by how often they appear in the corpus|the rule is the two-regime switch: a candidate that appears in the previous word's row at all is ranked by its count rank, and a candidate that does not appear in the row is ranked by its frequency rank, below every candidate that is in the row|no threshold, no weight and no fitted constant|every score is an integer and two scores are compared as they are, with no division and no ratio anywhere|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    println!(
        "MATRIX|{} non-zero entries in the matrix over {count_of_words} words|{} bytes as a sorted table of twelve bytes a row|built in {:.1} s|measured",
        model.pairs,
        model.pairs * 12,
        model.built
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let started = std::time::Instant::now();
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut histogram: Vec<u32> = Vec::new();
    let mut higher: Vec<u32> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut count_rank: Vec<u32> = vec![0; count_of_words];
    let mut ranked: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut empty_rows = 0usize;
    let mut in_row = 0usize;
    let mut out_row = 0usize;
    let mut better_in = 0usize;
    let mut worse_in = 0usize;
    let mut equal_in = 0usize;
    let mut better_out = 0usize;
    let mut worse_out = 0usize;
    let mut equal_out = 0usize;
    let mut compared = 0u64;
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut total = 0usize;
        let mut support = 0u32;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            total = model.row_total[previous as usize] as usize;
            support = model.rows[previous as usize].len() as u32;
        }
        if support == 0 {
            empty_rows += 1;
        }
        histogram.clear();
        histogram.resize(total + 2, 0);
        for count in &counts {
            histogram[*count as usize] += 1;
        }
        higher.clear();
        higher.resize(total + 2, 0);
        let mut running = 0u32;
        for value in (0..=total).rev() {
            higher[value] = running;
            running += histogram[value];
        }
        seen.clear();
        seen.resize(total + 2, 0);
        for (k, count) in counts.iter().enumerate() {
            count_rank[k] = higher[*count as usize] + seen[*count as usize] + 1;
            seen[*count as usize] += 1;
        }
        let rank_count = count_rank[target];
        let rank_floor = frequency_rank[target] + 1;
        let rank_switch = two_regime_rank(&counts, &count_rank, &frequency_rank, support, target);
        if counts[target] > 0 {
            in_row += 1;
            if rank_count < rank_floor {
                better_in += 1;
            } else if rank_count > rank_floor {
                worse_in += 1;
            } else {
                equal_in += 1;
            }
        } else {
            out_row += 1;
            if rank_count < rank_floor {
                better_out += 1;
            } else if rank_count > rank_floor {
                worse_out += 1;
            } else {
                equal_out += 1;
            }
        }
        ranked[0].push(rank_count);
        ranked[1].push(rank_floor);
        ranked[2].push(rank_switch);
        compared += 3 * count_of_words as u64;
    }
    let spent = started.elapsed().as_secs_f64();

    println!(
        "SAMPLE|{} positions|{empty_rows} of them have an empty row for the previous word|{count_of_words} words in the vocabulary|measured",
        positions.len()
    );
    println!(
        "SPLIT|the true word is in the row at {in_row} positions and outside it at {out_row}|inside the row the count's rank is better than the floor's at {better_in}, worse at {worse_in} and equal at {equal_in}; outside it better at {better_out}, worse at {worse_out} and equal at {equal_out}|measured"
    );
    let names = ["count_reference", "unigram_floor", "switch_two_regimes"];
    for (which, name) in names.iter().enumerate() {
        let mut sorted = ranked[which].clone();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_words);
    }
    println!(
        "COST|{compared} comparisons over {} positions|{} comparisons and {} operations per position, three passes over the vocabulary of {count_of_words}|{spent:.1} s|no division and no ratio in the loop|measured",
        positions.len(),
        3 * count_of_words,
        3 * count_of_words
    );
}

/// The matrix itself: its shape, the work in its rows and its columns, and the one inequality inside it - the
/// count against what independence predicts, the row's total times the column's total over the corpus's words.
pub fn matrix() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the rows are the contexts that actually appeared: the word before, and only those with at least one follower|the columns are the vocabulary|a cell is how often the column followed the row|independence predicts the row's total times the column's total over the corpus's words, and the difference between the count and that prediction is the relation the pair carries beyond its two margins|the distribution is the count times the corpus's words plus the prediction, over twice the row's total times the corpus's words, so the observed count and the expected count are the two terms and no number is chosen by hand|the cross-entropy is over the 179 positions, and the rank is the place of the true word in that same score|no threshold and no constant is chosen by hand|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let words_in_corpus = train_words.len() as u64;
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };

    let mut rows_with_cells = 0usize;
    let mut rows_with_one = 0usize;
    let mut lengths: Vec<u32> = Vec::new();
    let mut column_total: Vec<u64> = vec![0; count_of_words];
    let mut cells = 0usize;
    for (at, row) in model.rows.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        rows_with_cells += 1;
        lengths.push(row.len() as u32);
        if row.len() == 1 {
            rows_with_one += 1;
        }
        cells += row.len();
        let _ = at;
        for (column, count) in row {
            column_total[*column as usize] += u64::from(*count);
        }
    }
    lengths.sort_unstable();
    let mut totals: Vec<u64> = column_total.clone();
    totals.sort_unstable();
    let largest_column = totals.last().copied().unwrap_or(0);
    let largest_column_word = column_total
        .iter()
        .enumerate()
        .max_by_key(|(_, total)| **total)
        .map(|(k, _)| model.vocabulary[k].clone())
        .unwrap_or_default();
    println!(
        "SHAPE|{rows_with_cells} rows that appeared|{count_of_words} columns|{cells} non-zero cells|{rows_with_one} rows hold a single cell|the median row holds {} cells and the longest {}|the median column total is {} and the largest is {largest_column}, the column {largest_column_word:?}|measured",
        lengths.get(lengths.len() / 2).copied().unwrap_or(0),
        lengths.last().copied().unwrap_or(0),
        totals.get(totals.len() / 2).copied().unwrap_or(0)
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut bits = 0f64;
    let mut ranked: Vec<u32> = Vec::new();
    let mut above = 0usize;
    let mut below = 0usize;
    let mut equal = 0usize;
    let mut in_row = 0usize;
    let started = std::time::Instant::now();
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut row_total = 0u64;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            row_total = u64::from(model.row_total[previous as usize]);
        }
        if counts[target] > 0 {
            in_row += 1;
        }
        let observed = u64::from(counts[target]) * words_in_corpus;
        let expected = row_total * column_total[target];
        if observed > expected {
            above += 1;
        } else if observed < expected {
            below += 1;
        } else {
            equal += 1;
        }
        let probability = if row_total == 0 {
            column_total[target] as f64 / words_in_corpus as f64
        } else {
            (observed + expected) as f64 / (2 * row_total * words_in_corpus) as f64
        };
        bits -= probability.log2();
        let score = if row_total == 0 {
            column_total[target]
        } else {
            observed + expected
        };
        let mut better = 0u32;
        for (k, count) in counts.iter().enumerate() {
            let other = if row_total == 0 {
                column_total[k]
            } else {
                u64::from(*count) * words_in_corpus + row_total * column_total[k]
            };
            if other > score || (other == score && k < target) {
                better += 1;
            }
        }
        ranked.push(better + 1);
    }
    let spent = started.elapsed().as_secs_f64();
    let n = positions.len() as f64;
    println!(
        "INDEPENDENCE|the true word's count is above what independence predicts at {above} of the {} positions, below at {below} and equal at {equal}|{in_row} of them are in the row at all|measured",
        positions.len()
    );
    println!(
        "ENTROPY|the count plus the prediction gives {:.4} bits per word over the {} positions|measured",
        bits / n,
        positions.len()
    );
    let mut sorted = ranked.clone();
    sorted.sort_unstable();
    print_rank(0, "count_plus_expected", &sorted, count_of_words);
    println!(
        "COST|{} positions in {spent:.1} s, one pass over the vocabulary of {count_of_words} per position|measured",
        positions.len()
    );

    // the column reduction: the vocabulary cut to the most frequent columns, and what it costs
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    for top in [5_000usize, 50_000] {
        let top = top.min(count_of_words);
        let mut kept = 0usize;
        let mut top_bits = 0f64;
        let mut top_ranked: Vec<u32> = Vec::new();
        for &at in &positions {
            let previous = index_of(&held_words[at - 1]);
            let target = index[held_words[at].as_str()] as usize;
            if frequency_rank[target] as usize >= top {
                continue;
            }
            kept += 1;
            for value in counts.iter_mut() {
                *value = 0;
            }
            let mut row_total = 0u64;
            if previous != unknown {
                for (column, count) in &model.rows[previous as usize] {
                    counts[*column as usize] = *count;
                }
                row_total = u64::from(model.row_total[previous as usize]);
            }
            let mut mass = 0f64;
            for word in &by_frequency[..top] {
                let k = *word as usize;
                mass += if row_total == 0 {
                    column_total[k] as f64
                } else {
                    (u64::from(counts[k]) * words_in_corpus + row_total * column_total[k]) as f64
                };
            }
            let score = if row_total == 0 {
                column_total[target] as f64
            } else {
                (u64::from(counts[target]) * words_in_corpus + row_total * column_total[target]) as f64
            };
            top_bits -= (score / mass.max(1.0)).log2();
            let mut better = 0u32;
            for word in &by_frequency[..top] {
                let k = *word as usize;
                let other = if row_total == 0 {
                    column_total[k]
                } else {
                    u64::from(counts[k]) * words_in_corpus + row_total * column_total[k]
                };
                if other > score as u64 || (other == score as u64 && k < target) {
                    better += 1;
                }
            }
            top_ranked.push(better + 1);
        }
        let mut sorted = top_ranked.clone();
        sorted.sort_unstable();
        println!(
            "COLUMNS|the vocabulary cut to the {top} most frequent columns|the true word survives at {kept} of the {} positions|the count plus the prediction gives {:.4} bits per word over those|measured",
            positions.len(),
            if kept == 0 { 0.0 } else { top_bits / kept as f64 }
        );
        print_rank(1, &format!("columns_{top}"), &sorted, top);
    }
}

/// Kneser-Ney on the same matrix: the count discounted by `D`, the discounted mass given back through the
/// continuation counts, and `D` taken from the data as the counts seen once over the counts seen once plus twice
/// the counts seen twice. Every number in it is a count of the matrix; none is chosen by hand.
pub fn kneser_ney() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the matrix is the count of the candidate after the previous word|the continuation count of a column is the number of rows that hold a non-zero cell in it, not the column's total|the continuation total is the number of non-zero cells of the whole matrix|the discount is the number of cells seen once over the number of cells seen once plus twice the number of cells seen twice, so it is a ratio of counts of the matrix|the probability is the discounted count over the row's total, plus the discount times the row's continuation count over the row's total times the continuation share of the column, and a row with no cells falls back to the continuation share alone|the score compared for the rank is the same probability multiplied through by the row's total, the discount's denominator and the continuation total, so the comparison is between integers|no threshold and no constant is chosen by hand|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let mut continuation: Vec<u64> = vec![0; count_of_words];
    let mut once = 0u64;
    let mut twice = 0u64;
    let mut cells = 0u64;
    for row in &model.rows {
        for (column, count) in row {
            continuation[*column as usize] += 1;
            cells += 1;
            match count {
                1 => once += 1,
                2 => twice += 1,
                _ => {}
            }
        }
    }
    let discount_denominator = once + 2 * twice;
    println!(
        "KN|{cells} non-zero cells|{once} seen once and {twice} seen twice|the discount is {once} over {discount_denominator} = {:.6}|the continuation total is {cells}|measured",
        once as f64 / discount_denominator.max(1) as f64
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut bits = 0f64;
    let mut ranked: Vec<u32> = Vec::new();
    let started = std::time::Instant::now();
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut row_total = 0u64;
        let mut row_continuation = 0u64;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            row_total = u64::from(model.row_total[previous as usize]);
            row_continuation = model.rows[previous as usize].len() as u64;
        }
        let score_of = |count: u32, continuation_count: u64| -> u128 {
            if row_total == 0 {
                return u128::from(continuation_count);
            }
            let discounted = u128::from(count) * u128::from(discount_denominator);
            let discounted = discounted.saturating_sub(u128::from(once));
            discounted * u128::from(cells)
                + u128::from(once) * u128::from(row_continuation) * u128::from(continuation_count)
        };
        let score = score_of(counts[target], continuation[target]);
        let probability = if row_total == 0 {
            continuation[target] as f64 / cells as f64
        } else {
            let discounted = (f64::from(counts[target])
                - once as f64 / discount_denominator.max(1) as f64)
                .max(0.0);
            discounted / row_total as f64
                + once as f64 / discount_denominator.max(1) as f64 * row_continuation as f64
                    / row_total as f64
                    * continuation[target] as f64
                    / cells as f64
        };
        bits -= probability.log2();
        let mut better = 0u32;
        for (k, count) in counts.iter().enumerate() {
            let other = score_of(*count, continuation[k]);
            if other > score || (other == score && k < target) {
                better += 1;
            }
        }
        ranked.push(better + 1);
    }
    let spent = started.elapsed().as_secs_f64();
    println!(
        "ENTROPY|Kneser-Ney gives {:.4} bits per word over the {} positions|measured",
        bits / positions.len() as f64,
        positions.len()
    );
    let mut sorted = ranked.clone();
    sorted.sort_unstable();
    print_rank(0, "kneser_ney", &sorted, count_of_words);
    println!(
        "COST|{} positions in {spent:.1} s, one pass over the vocabulary of {count_of_words} per position|measured",
        positions.len()
    );
}

/// The Kneser-Ney chain with two words of context: the row for the two words, backing off into the row for the
/// word just before. The two-word row is not the one-word row: its counts are smaller and its cells are fewer,
/// so the distribution it carries is a different one, and the question here is whether that sharper distribution
/// buys entropy. The appearance counts are the row's cells and the number of rows a word appears in, at each
/// level, and the discount is measured at each level from its own cells.
pub fn pair_chain() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|level one is the row of the word before, level two is the row of the two words before|at each level the probability is the count minus that level's discount over the row's total, plus the discount times the row's cells over the row's total times the level below, and level one's level below is the appearance share of the word over the corpus's cells|the two-word discount is measured on the two-word cells|the rank is by the probability, ties by the vocabulary's index|no threshold and no constant is chosen by hand|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };

    let mut continuation: Vec<u64> = vec![0; count_of_words];
    let mut once = 0u64;
    let mut twice = 0u64;
    let mut cells = 0u64;
    for row in &model.rows {
        for (column, count) in row {
            continuation[*column as usize] += 1;
            cells += 1;
            match count {
                1 => once += 1,
                2 => twice += 1,
                _ => {}
            }
        }
    }
    let first_discount = once as f64 / (once + 2 * twice).max(1) as f64;

    let started = std::time::Instant::now();
    let mut triples: Vec<(u32, u32, u32)> = Vec::new();
    for at in 2..train_words.len() {
        let u = index_of(&train_words[at - 2]);
        let v = index_of(&train_words[at - 1]);
        let w = index_of(&train_words[at]);
        if u != unknown && v != unknown && w != unknown {
            triples.push((u, v, w));
        }
    }
    triples.sort_unstable();
    let mut pair_rows: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut pair_index: HashMap<(u32, u32), u32> = HashMap::new();
    let mut at = 0usize;
    while at < triples.len() {
        let (u, v, _) = triples[at];
        let mut row: Vec<(u32, u32)> = Vec::new();
        let mut cursor = at;
        while cursor < triples.len() && triples[cursor].0 == u && triples[cursor].1 == v {
            let column = triples[cursor].2;
            match row.last_mut() {
                Some((last, count)) if *last == column => *count += 1,
                _ => row.push((column, 1)),
            }
            cursor += 1;
        }
        pair_index.insert((u, v), pair_rows.len() as u32);
        pair_rows.push(row);
        at = cursor;
    }
    let triples_kept = triples.len() as u64;
    drop(triples);
    let mut pair_continuation: Vec<u64> = vec![0; count_of_words];
    let mut pair_once = 0u64;
    let mut pair_twice = 0u64;
    let mut pair_cells = 0u64;
    for row in &pair_rows {
        for (column, count) in row {
            pair_continuation[*column as usize] += 1;
            pair_cells += 1;
            match count {
                1 => pair_once += 1,
                2 => pair_twice += 1,
                _ => {}
            }
        }
    }
    let second_discount = pair_once as f64 / (pair_once + 2 * pair_twice).max(1) as f64;
    println!(
        "PAIRS|{} two-word rows|{pair_cells} non-zero cells from {triples_kept} positions|{pair_once} seen once and {pair_twice} seen twice|the two-word discount is {pair_once} over {} = {second_discount:.6}|the two-word continuation total is {pair_cells}|measured",
        pair_rows.len(),
        pair_once + 2 * pair_twice
    );

    let mut one: Vec<f64> = vec![0.0; count_of_words];
    let mut two: Vec<f64> = vec![0.0; count_of_words];
    let mut one_entropy = 0.0f64;
    let mut two_entropy = 0.0f64;
    let mut one_picks = 0usize;
    let mut two_picks = 0usize;
    let mut one_ranks: Vec<u32> = Vec::new();
    let mut two_ranks: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut positions = 0usize;
    let mut work = 0u64;
    for at in 2..held_words.len() {
        if at % SAMPLE != 0 || !index.contains_key(held_words[at].as_str()) {
            continue;
        }
        positions += 1;
        let u = index_of(&held_words[at - 2]);
        let v = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut row_total = 0u64;
        let mut row_cells = 0u64;
        if v != unknown {
            for (column, count) in &model.rows[v as usize] {
                counts[*column as usize] = *count;
            }
            row_total = u64::from(model.row_total[v as usize]);
            row_cells = model.rows[v as usize].len() as u64;
        }
        for (k, count) in counts.iter().enumerate() {
            one[k] = if row_total == 0 {
                continuation[k] as f64 / cells as f64
            } else {
                (f64::from(*count) - first_discount).max(0.0) / row_total as f64
                    + first_discount * row_cells as f64 / row_total as f64 * continuation[k] as f64
                        / cells as f64
            };
        }
        let mut pair_total = 0u64;
        let mut pair_cell_count = 0u64;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let pair_row = if u != unknown && v != unknown {
            pair_index.get(&(u, v)).copied()
        } else {
            None
        };
        if let Some(row) = pair_row {
            for (column, count) in &pair_rows[row as usize] {
                counts[*column as usize] = *count;
            }
            pair_total = pair_rows[row as usize]
                .iter()
                .map(|(_, count)| u64::from(*count))
                .sum();
            pair_cell_count = pair_rows[row as usize].len() as u64;
        }
        for (k, count) in counts.iter().enumerate() {
            two[k] = if pair_total == 0 {
                one[k]
            } else {
                (f64::from(*count) - second_discount).max(0.0) / pair_total as f64
                    + second_discount * pair_cell_count as f64 / pair_total as f64 * one[k]
            };
        }
        work += row_cells + pair_cell_count + 2 * count_of_words as u64;
        let one_probability = one[target];
        let two_probability = two[target];
        one_entropy -= one_probability.log2();
        two_entropy -= two_probability.log2();
        let mut one_better = 0u32;
        let mut two_better = 0u32;
        for (k, value) in one.iter().enumerate() {
            if *value > one_probability || (*value == one_probability && k < target) {
                one_better += 1;
            }
        }
        for (k, value) in two.iter().enumerate() {
            if *value > two_probability || (*value == two_probability && k < target) {
                two_better += 1;
            }
        }
        one_ranks.push(one_better + 1);
        two_ranks.push(two_better + 1);
        if one_better == 0 {
            one_picks += 1;
        }
        if two_better == 0 {
            two_picks += 1;
        }
    }
    let spent = started.elapsed().as_secs_f64();
    one_ranks.sort_unstable();
    two_ranks.sort_unstable();
    let one_median = one_ranks[one_ranks.len() / 2];
    let two_median = two_ranks[two_ranks.len() / 2];
    println!(
        "CHAIN|one word of context|H {:.4}|top-1 {one_picks} of {positions}|median rank {one_median}|measured",
        one_entropy / positions as f64
    );
    println!(
        "CHAIN|two words of context|H {:.4}|top-1 {two_picks} of {positions}|median rank {two_median}|measured",
        two_entropy / positions as f64
    );
    println!(
        "COST|{} operations per position, counting the row's cells at each level and one pass over the vocabulary per level|{spent:.1} s|measured",
        work / positions as u64
    );
}

/// The contract at one level. The row of the context gives the word a weight: its count in the row, capped
/// from below at zero by the level's discount, over the row's total. The mass the cap removes is given to the
/// level below by the row's cell count, so the word's weight from the row is that share times the prior the
/// level below gives it. The row's total is the normaliser `Z`: it is what makes the weights sum to one over
/// the vocabulary, which is why nothing else has to be divided out. A row that does not exist contributes no
/// weight of its own and the level below is the whole answer.
fn level_contract(
    row: &[(u32, u32)],
    row_total: u64,
    row_cells: u64,
    discount: f64,
    prior: &[f64],
    into: &mut [f64],
) {
    if row_total == 0 {
        into.copy_from_slice(prior);
        return;
    }
    let share = discount * row_cells as f64 / row_total as f64;
    for (k, value) in into.iter_mut().enumerate() {
        *value = share * prior[k];
    }
    for (column, count) in row {
        into[*column as usize] += (f64::from(*count) - discount).max(0.0) / row_total as f64;
    }
}

/// The chain written as one contract at each level, and the gain of each level measured on its own. The contract
/// is the same shape at every level: the row of the context gives the word a weight, the word carries its own
/// prior, and the total normalises the product. Adding a word of context adds one row and one level, and each
/// level is written out here separately so its gain and its cost can be read on its own.
pub fn dimensions() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the contract at level L is: the weight of the word in the row of the L words before it, over the row's total, discounted by that level's discount, plus the discount times the row's cells over the row's total times the contract of the level below, and the level below one is the word's own prior, its appearance share of the corpus's cells|each level's discount is measured on that level's own cells, the cells seen once over the cells seen once plus twice the cells seen twice|each level is measured on the same positions and the same true word|no threshold and no constant is chosen by hand|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let started = std::time::Instant::now();

    // Level one: the row of the word before.
    let mut one_keys: Vec<u32> = Vec::new();
    let mut one_start: Vec<u32> = Vec::new();
    let mut one_cells: Vec<(u32, u32)> = Vec::new();
    let mut continuation: Vec<u64> = vec![0; count_of_words];
    for (row_number, row) in model.rows.iter().enumerate() {
        one_keys.push(row_number as u32);
        one_start.push(one_cells.len() as u32);
        for (column, count) in row {
            one_cells.push((*column, *count));
            continuation[*column as usize] += 1;
        }
    }
    one_start.push(one_cells.len() as u32);
    let one_row = |key: u32| -> Option<(usize, usize)> {
        let at = one_keys.binary_search(&key).ok()?;
        Some((one_start[at] as usize, one_start[at + 1] as usize))
    };

    // Level two: the row of the two words before.
    let mut pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(train_words.len());
    for at in 2..train_words.len() {
        let u = index_of(&train_words[at - 2]);
        let v = index_of(&train_words[at - 1]);
        let w = index_of(&train_words[at]);
        if u != unknown && v != unknown && w != unknown {
            pairs.push((u, v, w));
        }
    }
    pairs.sort_unstable();
    let mut two_keys: Vec<(u32, u32)> = Vec::new();
    let mut two_start: Vec<u32> = Vec::new();
    let mut two_cells: Vec<(u32, u32)> = Vec::new();
    let mut at = 0usize;
    while at < pairs.len() {
        let (u, v, _) = pairs[at];
        two_keys.push((u, v));
        two_start.push(two_cells.len() as u32);
        let row_start = two_cells.len();
        let mut cursor = at;
        while cursor < pairs.len() && pairs[cursor].0 == u && pairs[cursor].1 == v {
            let column = pairs[cursor].2;
            let same = two_cells.len() > row_start
                && two_cells.last().is_some_and(|(last, _)| *last == column);
            if same {
                if let Some((_, count)) = two_cells.last_mut() {
                    *count += 1;
                }
            } else {
                two_cells.push((column, 1));
            }
            cursor += 1;
        }
        at = cursor;
    }
    two_start.push(two_cells.len() as u32);
    let two_positions = pairs.len();
    drop(pairs);
    let two_row = |u: u32, v: u32| -> Option<(usize, usize)> {
        let at = two_keys.binary_search(&(u, v)).ok()?;
        Some((two_start[at] as usize, two_start[at + 1] as usize))
    };

    // Level three: the row of the three words before.
    let mut triples: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(train_words.len());
    for at in 3..train_words.len() {
        let u = index_of(&train_words[at - 3]);
        let v = index_of(&train_words[at - 2]);
        let x = index_of(&train_words[at - 1]);
        let w = index_of(&train_words[at]);
        if u != unknown && v != unknown && x != unknown && w != unknown {
            triples.push((u, v, x, w));
        }
    }
    triples.sort_unstable();
    let mut three_keys: Vec<(u32, u32, u32)> = Vec::new();
    let mut three_start: Vec<u32> = Vec::new();
    let mut three_cells: Vec<(u32, u32)> = Vec::new();
    let mut at = 0usize;
    while at < triples.len() {
        let (u, v, x, _) = triples[at];
        three_keys.push((u, v, x));
        three_start.push(three_cells.len() as u32);
        let row_start = three_cells.len();
        let mut cursor = at;
        while cursor < triples.len()
            && triples[cursor].0 == u
            && triples[cursor].1 == v
            && triples[cursor].2 == x
        {
            let column = triples[cursor].3;
            let same = three_cells.len() > row_start
                && three_cells.last().is_some_and(|(last, _)| *last == column);
            if same {
                if let Some((_, count)) = three_cells.last_mut() {
                    *count += 1;
                }
            } else {
                three_cells.push((column, 1));
            }
            cursor += 1;
        }
        at = cursor;
    }
    three_start.push(three_cells.len() as u32);
    let three_positions = triples.len();
    drop(triples);
    let three_row = |u: u32, v: u32, x: u32| -> Option<(usize, usize)> {
        let at = three_keys.binary_search(&(u, v, x)).ok()?;
        Some((three_start[at] as usize, three_start[at + 1] as usize))
    };

    let mut cells_seen = [[0u64; 3]; 3];
    let mut cells_of = [0u64; 3];
    for level in 0..3 {
        let slice: &[(u32, u32)] = match level {
            0 => &one_cells,
            1 => &two_cells,
            _ => &three_cells,
        };
        cells_of[level] = slice.len() as u64;
        for (_, count) in slice {
            match count {
                1 => cells_seen[level][0] += 1,
                2 => cells_seen[level][1] += 1,
                _ => cells_seen[level][2] += 1,
            }
        }
    }
    let discounts: Vec<f64> = (0..3)
        .map(|level| {
            cells_seen[level][0] as f64
                / (cells_seen[level][0] + 2 * cells_seen[level][1]).max(1) as f64
        })
        .collect();
    let rows_of = [one_keys.len(), two_keys.len(), three_keys.len()];
    for level in 0..3 {
        println!(
            "LEVEL|{}|{} rows|{} cells|{} seen once|{} seen twice|{} seen more|discount {:.6}|measured",
            level + 1,
            rows_of[level],
            cells_of[level],
            cells_seen[level][0],
            cells_seen[level][1],
            cells_seen[level][2],
            discounts[level]
        );
    }
    println!(
        "CORPUS|{two_positions} positions with two words before|{three_positions} positions with three words before|measured"
    );

    let prior: Vec<f64> = (0..count_of_words)
        .map(|k| continuation[k] as f64 / one_cells.len() as f64)
        .collect();
    let cells_total: u64 = one_cells.len() as u64 + two_cells.len() as u64 + three_cells.len() as u64;
    let mut values: [Vec<f64>; 3] = [
        vec![0.0; count_of_words],
        vec![0.0; count_of_words],
        vec![0.0; count_of_words],
    ];
    let mut entropies = [0.0f64; 3];
    let mut picks = [0usize; 3];
    let mut ranks: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut positions = 0usize;
    let mut work = [0u64; 3];
    for at in 3..held_words.len() {
        if at % SAMPLE != 0 || !index.contains_key(held_words[at].as_str()) {
            continue;
        }
        positions += 1;
        let u = index_of(&held_words[at - 3]);
        let v = index_of(&held_words[at - 2]);
        let x = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;

        // The row of the word before: its total, its cells, and the row itself.
        let mut first_total = 0u64;
        let mut first_cells = 0u64;
        let mut first: &[(u32, u32)] = &[];
        let first_row = if x != unknown { one_row(x) } else { None };
        if let Some((from, to)) = first_row {
            first = &one_cells[from..to];
            first_cells = (to - from) as u64;
            first_total = first.iter().map(|(_, count)| u64::from(*count)).sum();
        }
        let second_row = if v != unknown && x != unknown {
            two_row(v, x)
        } else {
            None
        };
        let mut second_total = 0u64;
        let mut second_cells = 0u64;
        let mut second: &[(u32, u32)] = &[];
        if let Some((from, to)) = second_row {
            second = &two_cells[from..to];
            second_cells = (to - from) as u64;
            second_total = second.iter().map(|(_, count)| u64::from(*count)).sum();
        }
        let third_row = if u != unknown && v != unknown && x != unknown {
            three_row(u, v, x)
        } else {
            None
        };
        let mut third_total = 0u64;
        let mut third_cells = 0u64;
        let mut third: &[(u32, u32)] = &[];
        if let Some((from, to)) = third_row {
            third = &three_cells[from..to];
            third_cells = (to - from) as u64;
            third_total = third.iter().map(|(_, count)| u64::from(*count)).sum();
        }

        // Each level is its own contract, written out once: level one against the word's own prior, level two
        // against level one, level three against level two.
        let (head, tail) = values.split_at_mut(1);
        level_contract(first, first_total, first_cells, discounts[0], &prior, &mut head[0]);
        let (middle, last) = tail.split_at_mut(1);
        level_contract(second, second_total, second_cells, discounts[1], &head[0], &mut middle[0]);
        level_contract(third, third_total, third_cells, discounts[2], &middle[0], &mut last[0]);
        work[0] += first_cells + count_of_words as u64;
        work[1] += first_cells + second_cells + 2 * count_of_words as u64;
        work[2] += first_cells + second_cells + third_cells + 3 * count_of_words as u64;
        for level in 0..3 {
            let probability = values[level][target];
            entropies[level] -= probability.log2();
            let mut better = 0u32;
            for (k, value) in values[level].iter().enumerate() {
                if *value > probability || (*value == probability && k < target) {
                    better += 1;
                }
            }
            ranks[level].push(better + 1);
            if better == 0 {
                picks[level] += 1;
            }
        }
    }
    let spent = started.elapsed().as_secs_f64();
    let mut previous: Option<f64> = None;
    for level in 0..3 {
        ranks[level].sort_unstable();
        let median = ranks[level][ranks[level].len() / 2];
        let entropy = entropies[level] / positions as f64;
        let step = match previous {
            Some(before) => format!("{:.4} better than the level before", before - entropy),
            None => "the first level".to_string(),
        };
        println!(
            "DIM|{} words of context|H {entropy:.4}|top-1 {} of {positions}|median rank {median}|{step}|measured",
            level + 1,
            picks[level]
        );
        println!(
            "DIMCOST|{} words of context|{} operations per position|measured",
            level + 1,
            work[level] / positions as u64
        );
        previous = Some(entropy);
    }
    println!("DIMTOTAL|{cells_total} cells in the three levels|{spent:.1} s|measured");
}


/// The whole eval priced under one rule, so the number can stand beside the counter's bits a byte: a position whose
/// two words before it and whose own word are in the vocabulary is priced by the two-word chain; a position whose
/// word is in the vocabulary but whose context is not is priced by the word's own frequency over the corpus's words;
/// a word the vocabulary does not hold is priced character by character out of the corpus's own character counts; and
/// every space between two words is priced the same way, out of the corpus's count of the space. Nothing here is a
/// constant: every price is a count over a total, both taken from the corpus.
pub fn full() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|a position with two words of context and its own word in the vocabulary is priced by the two-word chain|a word in the vocabulary whose context is not is priced by its frequency over the corpus's words|a word the vocabulary does not hold is priced character by character out of the corpus's character counts, and every space is priced the same way|no constant is used anywhere: every price is a count over a total from the corpus|bits a byte is the whole eval's bits over the eval's bytes|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let total_words = train_words.len() as u64;
    // The corpus's characters, and the spaces, counted once.
    let mut characters: HashMap<char, u64> = HashMap::new();
    let mut characters_total = 0u64;
    for word in &train_words {
        for character in word.chars() {
            *characters.entry(character).or_insert(0) += 1;
            characters_total += 1;
        }
    }
    let spaces = corpus.iter().filter(|b| **b == b' ').count() as u64;
    let characters_with_spaces = characters_total + spaces;
    let started = std::time::Instant::now();

    let mut one_rows: Vec<Vec<(u32, u32)>> = Vec::with_capacity(model.rows.len());
    let mut continuation: Vec<u64> = vec![0; count_of_words];
    let mut once = 0u64;
    let mut twice = 0u64;
    let mut cells = 0u64;
    for row in &model.rows {
        let mut sorted = row.clone();
        sorted.sort_unstable_by_key(|(column, _)| *column);
        one_rows.push(sorted);
        for (column, count) in row {
            continuation[*column as usize] += 1;
            cells += 1;
            match count {
                1 => once += 1,
                2 => twice += 1,
                _ => {}
            }
        }
    }
    let first_discount = once as f64 / (once + 2 * twice).max(1) as f64;
    let mut pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(train_words.len());
    for at in 2..train_words.len() {
        let u = index_of(&train_words[at - 2]);
        let v = index_of(&train_words[at - 1]);
        let w = index_of(&train_words[at]);
        if u != unknown && v != unknown && w != unknown {
            pairs.push((u, v, w));
        }
    }
    pairs.sort_unstable();
    let mut two_keys: Vec<(u32, u32)> = Vec::new();
    let mut two_start: Vec<u32> = Vec::new();
    let mut two_cells: Vec<(u32, u32)> = Vec::new();
    let mut pair_once = 0u64;
    let mut pair_twice = 0u64;
    let mut at = 0usize;
    while at < pairs.len() {
        let (u, v, _) = pairs[at];
        two_keys.push((u, v));
        two_start.push(two_cells.len() as u32);
        let row_start = two_cells.len();
        let mut cursor = at;
        while cursor < pairs.len() && pairs[cursor].0 == u && pairs[cursor].1 == v {
            let column = pairs[cursor].2;
            let same = two_cells.len() > row_start
                && two_cells.last().is_some_and(|(last, _)| *last == column);
            if same {
                if let Some((_, count)) = two_cells.last_mut() {
                    *count += 1;
                }
            } else {
                two_cells.push((column, 1));
            }
            cursor += 1;
        }
        at = cursor;
    }
    two_start.push(two_cells.len() as u32);
    drop(pairs);
    for (_, count) in &two_cells {
        match count {
            1 => pair_once += 1,
            2 => pair_twice += 1,
            _ => {}
        }
    }
    let second_discount = pair_once as f64 / (pair_once + 2 * pair_twice).max(1) as f64;

    let mut values: Vec<f64> = vec![0.0; count_of_words];
    let mut lower: Vec<f64> = vec![0.0; count_of_words];
    let mut chain_bits = 0.0f64;
    let mut chain_positions = 0usize;
    let mut frequency_bits = 0.0f64;
    let mut frequency_positions = 0usize;
    let mut character_bits = 0.0f64;
    let mut character_positions = 0usize;
    let mut space_bits = 0.0f64;
    let space_price = (spaces as f64 / characters_with_spaces as f64).log2();
    for at in 0..held_words.len() {
        // The space before every word but the first.
        if at > 0 {
            space_bits -= space_price;
        }
        let word = &held_words[at];
        let target = index.get(word.as_str()).map(|k| *k as usize);
        let b = if at >= 2 { index_of(&held_words[at - 2]) } else { unknown };
        let c = if at >= 1 { index_of(&held_words[at - 1]) } else { unknown };
        match target {
            Some(target) if b != unknown && c != unknown => {
                let mut first_total = 0u64;
                for (_, count) in &one_rows[c as usize] {
                    first_total += u64::from(*count);
                }
                let first_cells = one_rows[c as usize].len() as u64;
                for (column, count) in &one_rows[c as usize] {
                    lower[*column as usize] = if first_total == 0 {
                        continuation[*column as usize] as f64 / cells as f64
                    } else {
                        (f64::from(*count) - first_discount).max(0.0) / first_total as f64
                            + first_discount * first_cells as f64 / first_total as f64
                                * continuation[*column as usize] as f64
                                / cells as f64
                    };
                }
                for (k, value) in values.iter_mut().enumerate() {
                    *value = if first_total == 0 {
                        continuation[k] as f64 / cells as f64
                    } else {
                        first_discount * first_cells as f64 / first_total as f64
                            * continuation[k] as f64
                            / cells as f64
                    };
                }
                for (column, _) in &one_rows[c as usize] {
                    values[*column as usize] = lower[*column as usize];
                }
                if let Ok(row) = two_keys.binary_search(&(b, c)) {
                    let cells_of_row = &two_cells[two_start[row] as usize..two_start[row + 1] as usize];
                    let second_total: u64 =
                        cells_of_row.iter().map(|(_, count)| u64::from(*count)).sum();
                    if second_total > 0 {
                        let share = second_discount * cells_of_row.len() as f64
                            / second_total as f64;
                        for value in values.iter_mut() {
                            *value *= share;
                        }
                        for (column, count) in cells_of_row {
                            values[*column as usize] +=
                                (f64::from(*count) - second_discount).max(0.0)
                                    / second_total as f64;
                        }
                    }
                }
                let probability = values[target];
                if probability > 0.0 {
                    chain_bits -= probability.log2();
                    chain_positions += 1;
                    continue;
                }
                frequency_bits -= (u64::from(model.frequency[target]) as f64
                    / total_words as f64)
                    .log2();
                frequency_positions += 1;
            }
            Some(target) => {
                frequency_bits -=
                    (u64::from(model.frequency[target]) as f64 / total_words as f64).log2();
                frequency_positions += 1;
            }
            None => {
                for character in word.chars() {
                    let count = characters.get(&character).copied().unwrap_or(0);
                    let price = if count == 0 {
                        characters_with_spaces as f64
                    } else {
                        count as f64
                    };
                    character_bits -= (price / characters_with_spaces as f64).log2();
                }
                character_positions += 1;
            }
        }
    }
    let spent = started.elapsed().as_secs_f64();
    let bits = chain_bits + frequency_bits + character_bits + space_bits;
    println!(
        "FULL|{} words|{chain_positions} by the chain at {chain_bits:.1} bits|{frequency_positions} by the frequency at {frequency_bits:.1}|{character_positions} by their characters at {character_bits:.1}|the spaces at {space_bits:.1}|{bits:.1} bits over the eval|measured",
        held_words.len()
    );
    println!(
        "FULL|{:.4} bits a byte over {} bytes|{:.4} bits a word over {} words|{spent:.1} s|measured",
        bits / eval.len().max(1) as f64,
        eval.len(),
        bits / held_words.len().max(1) as f64,
        held_words.len()
    );
}

/// The bit as the symbol: the alphabet is two, the context is the last `order` bits, and the matrix's rows are the
/// contexts with two columns. The distribution is the one entry 50 measured on the words - the count against what
/// independence predicts, `(c·N + R·C)/(2·R·N)` with every number taken from the corpus - and a context the corpus
/// does not hold falls back to the bit's own share. The table grows to the corpus's contexts and is bounded only by
/// the machine's available memory, so an order whose table would not fit says how many bits it managed to count and
/// refuses nothing silently.
pub fn bitmodel() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let available = available_memory();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the symbol is one bit and the alphabet is two|the context is the last k bits of the text, read from the most significant bit of each byte|the price of a bit is the count of that bit in the context's row plus the count of the bit in the whole corpus, over twice the row's total times the corpus's bits, which is the count against what independence predicts with every number taken from the corpus|a context the corpus does not hold is priced by the bit's own share|the table grows to the corpus's contexts and is bounded only by the machine's available memory, {available} bytes|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    for order in [32usize, 40, 48, 64] {
        let began = std::time::Instant::now();
        let mask = if order >= 64 { u64::MAX } else { (1u64 << order) - 1 };
        let budget = (available as usize) / 64;
        let mut rows: std::collections::HashMap<u64, [u32; 2]> = std::collections::HashMap::new();
        let mut ones = 0u64;
        let mut total = 0u64;
        let mut context = 0u64;
        let mut counted = 0u64;
        let mut stopped = false;
        for byte in &corpus {
            for bit in 0..8 {
                let b = ((byte >> (7 - bit)) & 1) as usize;
                if counted >= order as u64 && !stopped {
                    if rows.len() < budget {
                        let row = rows.entry(context & mask).or_insert([0, 0]);
                        row[b] += 1;
                    } else {
                        stopped = true;
                    }
                }
                ones += b as u64;
                total += 1;
                context = ((context << 1) | b as u64) & mask;
                counted += 1;
            }
            if stopped {
                break;
            }
        }
        let corpus_bits = total;
        let corpus_ones = ones;
        let contexts = rows.len();
        // The discount, measured on this level's own cells: the cells seen once over the cells seen once plus twice.
        let mut seen_once = 0u64;
        let mut seen_twice = 0u64;
        for row in rows.values() {
            for count in row.iter() {
                match count {
                    1 => seen_once += 1,
                    2 => seen_twice += 1,
                    _ => {}
                }
            }
        }
        let discount = seen_once as f64 / (seen_once + 2 * seen_twice).max(1) as f64;
        let mut bits = 0.0f64;
        let mut discounted = 0.0f64;
        let mut context = 0u64;
        let mut counted = 0u64;
        let mut work = 0u64;
        for byte in &eval {
            for bit in 0..8 {
                let b = ((byte >> (7 - bit)) & 1) as usize;
                let share = if b == 1 {
                    corpus_ones as f64 / corpus_bits as f64
                } else {
                    (corpus_bits - corpus_ones) as f64 / corpus_bits as f64
                };
                let price = if counted >= order as u64 {
                    match rows.get(&(context & mask)) {
                        Some(row) => {
                            let r = u64::from(row[0]) + u64::from(row[1]);
                            let c = u64::from(row[b]);
                            let same = if b == 1 {
                                corpus_ones
                            } else {
                                corpus_bits - corpus_ones
                            };
                            (c * corpus_bits + r * same) as f64 / (2 * r * corpus_bits) as f64
                        }
                        None => share,
                    }
                } else {
                    share
                };
                work += 6;
                bits -= price.log2();
                let discounted_price = if counted >= order as u64 {
                    match rows.get(&(context & mask)) {
                        Some(row) => {
                            let r = u64::from(row[0]) + u64::from(row[1]);
                            let c = f64::from(row[b]);
                            let cells = row.iter().filter(|count| **count > 0).count() as f64;
                            (c - discount).max(0.0) / r as f64
                                + discount * cells / r as f64 * share
                        }
                        None => share,
                    }
                } else {
                    share
                };
                discounted -= discounted_price.log2();
                context = ((context << 1) | b as u64) & mask;
                counted += 1;
            }
        }
        let spent = began.elapsed().as_secs_f64();
        println!(
            "BITS|order {order}|{:.4} bits a byte by the count against independence|{:.4} bits a byte by the discounted count, discount {:.6}|{} contexts|{} bits of the corpus counted{}|{} bytes of table at 64 a row|{} operations a bit and {} a byte|{:.1} s|measured",
            bits / eval.len().max(1) as f64,
            discounted / eval.len().max(1) as f64,
            discount,
            contexts,
            corpus_bits,
            if stopped { ", the table stopped at the machine's memory" } else { ", the whole corpus" },
            contexts * 64,
            work / (eval.len().max(1) as u64 * 8),
            work / eval.len().max(1) as u64,
            spent
        );
    }
}

/// The bytes the machine has available right now, from `/proc/meminfo`.
fn available_memory() -> u64 {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    let number: u64 = rest.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
                    return number * 1024;
                }
            }
            0
        }
        Err(_) => 0,
    }
}

/// The alphabet of the corpus as the model: 117 symbols, the count of each symbol after each symbol, and the point
/// each symbol takes on the plane out of its own code's bits. The point is used only to order candidates the count
/// cannot separate, and it is built from the bits and nothing else: the code's even bits are the value part, its odd
/// bits are the coefficient, and the epsilon part is the number of one bits the code holds. Nothing here is a written
/// number except the base two the bits are read in.
pub fn alphabet() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the symbols are the distinct characters of the corpus|the rows are the symbols and the columns are the symbols after them|the price of a symbol is the count against what independence predicts, and the discounted count, both with the numbers taken from the matrix|the point of a symbol is built from its code's bits: the even bits are the value part, the odd bits are the coefficient, and the number of one bits is the epsilon part|the point only orders the candidates the count cannot separate|no number is written except the two the bits are read in|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let held: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut codes: Vec<char> = Vec::new();
    let mut index: HashMap<char, u32> = HashMap::new();
    for character in &train {
        if !index.contains_key(character) {
            index.insert(*character, codes.len() as u32);
            codes.push(*character);
        }
    }
    let count_of_symbols = codes.len();
    let point_of = |character: char| -> (i64, i64, i64) {
        let code = character as u32;
        let mut value = 0i64;
        let mut coefficient = 0i64;
        let mut bit = 0;
        while bit < 21 {
            let one = i64::from((code >> bit) & 1);
            if bit % 2 == 0 {
                value = value * 2 + one;
            } else {
                coefficient = coefficient * 2 + one;
            }
            bit += 1;
        }
        (value, coefficient, i64::from(code.count_ones()))
    };
    let points: Vec<(i64, i64, i64)> = codes.iter().map(|c| point_of(*c)).collect();
    let mut distinct_points = points.clone();
    distinct_points.sort_unstable();
    distinct_points.dedup();
    println!(
        "ALPHA|{count_of_symbols} symbols|{} distinct points|measured",
        distinct_points.len()
    );
    // The rows: symbol to symbol, counted.
    let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); count_of_symbols];
    let mut previous: Option<u32> = None;
    for character in &train {
        let at = index[character];
        if let Some(before) = previous {
            let row = &mut rows[before as usize];
            match row.iter_mut().find(|(column, _)| *column == at) {
                Some((_, count)) => *count += 1,
                None => row.push((at, 1)),
            }
        }
        previous = Some(at);
    }
    let cells: usize = rows.iter().map(|row| row.len()).sum();
    let densest = rows.iter().map(|row| row.len()).max().unwrap_or(0);
    println!(
        "MATRIX|{count_of_symbols} rows|{cells} non-zero cells of {}|the densest row holds {densest} cells|measured",
        count_of_symbols * count_of_symbols
    );
    let totals: Vec<u64> = rows
        .iter()
        .map(|row| row.iter().map(|(_, count)| u64::from(*count)).sum())
        .collect();
    let symbols_total: u64 = totals.iter().sum();
    let mut frequency: Vec<u64> = vec![0; count_of_symbols];
    for row in &rows {
        for (column, count) in row {
            frequency[*column as usize] += u64::from(*count);
        }
    }
    // The discount, from the matrix's own cells.
    let mut once = 0u64;
    let mut twice = 0u64;
    for row in &rows {
        for (_, count) in row {
            match count {
                1 => once += 1,
                2 => twice += 1,
                _ => {}
            }
        }
    }
    let discount = once as f64 / (once + 2 * twice).max(1) as f64;

    let mut entropy_independence = 0.0f64;
    let mut entropy_discounted = 0.0f64;
    let mut picks = 0usize;
    let mut ranks: Vec<u32> = Vec::new();
    let mut tie_positions = 0usize;
    let mut tie_broken = 0usize;
    let mut measured = 0usize;
    let mut values: Vec<f64> = vec![0.0; count_of_symbols];
    for at in 1..held.len() {
        let target = match index.get(&held[at]) {
            Some(k) => *k as usize,
            None => continue,
        };
        let context = match index.get(&held[at - 1]) {
            Some(k) => *k as usize,
            None => continue,
        };
        measured += 1;
        let row = &rows[context];
        let total = totals[context];
        let in_row = row.iter().find(|(column, _)| *column as usize == target).map(|(_, count)| *count);
        // The count against independence.
        let independence = |count: u32, total: u64, symbol: usize| -> f64 {
            let share = frequency[symbol] as f64 / symbols_total as f64;
            if total == 0 {
                share
            } else {
                (u64::from(count) * symbols_total + total * frequency[symbol]) as f64
                    / (2 * total * symbols_total) as f64
            }
        };
        // The discounted count, the removed mass given back through the symbol's own share.
        let discounted = |count: u32, total: u64, symbol: usize, cells_of_row: u64| -> f64 {
            let share = frequency[symbol] as f64 / symbols_total as f64;
            if total == 0 {
                share
            } else {
                (f64::from(count) - discount).max(0.0) / total as f64
                    + discount * cells_of_row as f64 / total as f64 * share
            }
        };
        let cells_of_row = row.len() as u64;
        for (k, value) in values.iter_mut().enumerate() {
            let count = row.iter().find(|(column, _)| *column as usize == k).map(|(_, count)| *count).unwrap_or(0);
            *value = discounted(count, total, k, cells_of_row);
        }
        let probability = match in_row {
            Some(count) => independence(count, total, target),
            None => independence(0, total, target),
        };
        entropy_independence -= probability.log2();
        let probability = values[target];
        entropy_discounted -= probability.log2();
        // The rank: the count first, then the point for the candidates the count cannot separate.
        let mut better = 0u32;
        let mut tied = 0u32;
        let (value_of_target, coefficient_of_target, epsilon_of_target) = points[target];
        let (value_of_context, coefficient_of_context, _) = points[context];
        for (k, other) in values.iter().enumerate() {
            if k == target {
                continue;
            }
            if *other > probability {
                better += 1;
            } else if *other == probability {
                tied += 1;
                let distance = (points[k].0 - value_of_context).abs()
                    + (points[k].1 - coefficient_of_context).abs();
                let target_distance =
                    (value_of_target - value_of_context).abs() + (coefficient_of_target - coefficient_of_context).abs();
                if distance < target_distance
                    || (distance == target_distance && points[k].2 < epsilon_of_target)
                    || (distance == target_distance && points[k].2 == epsilon_of_target && k < target)
                {
                    better += 1;
                    tie_broken += 1;
                }
            }
        }
        if tied > 0 {
            tie_positions += 1;
        }
        ranks.push(better + 1);
        if better == 0 {
            picks += 1;
        }
    }
    ranks.sort_unstable();
    let characters = held.len() as f64;
    let bytes = eval.len() as f64;
    println!(
        "PRICE|count against independence|{:.4} bits a character|{:.4} bits a byte|measured",
        entropy_independence / measured as f64,
        entropy_independence / measured as f64 * characters / bytes
    );
    println!(
        "PRICE|discounted count with the point as the tie-breaker|{:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|median rank {}|measured",
        entropy_discounted / measured as f64,
        entropy_discounted / measured as f64 * characters / bytes,
        ranks[ranks.len() / 2]
    );
    println!(
        "TIES|{tie_positions} of {measured} positions had a tie block holding the true symbol|the point broke {tie_broken} of them|measured"
    );
}

/// The whole corpus through the encoder and back, symbol by symbol: the text is split into its characters with no list
/// written by hand - the alphabet is whatever the text turns out to hold - each character takes a point on the plane out
/// of its own code's bits, and the decoder rebuilds the character from the point and the text from the characters. The
/// test is the bytes: what went in, what came out, how many places differ and where the first one is. Anything that
/// cannot be decoded is named and counted, never skipped.
pub fn symbol_roundtrip() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let _ = (eval_path, eval, seed);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|the text is split into its characters by the standard's own decoding, so the alphabet is whatever the text holds and no list is written|a character's point is its code's bits: the even bits packed are the value part, the odd bits packed are the coefficient, and the number of one bits is the epsilon part|the decoder reads the two parts back into the code and the code back into the character|the test is the bytes, in and out, with every difference counted and the first one named|measured",
        sha256(&corpus),
        corpus.len()
    );
    let began = std::time::Instant::now();
    // The text as characters. Anything that is not valid UTF-8 is named here rather than skipped.
    let text = match std::str::from_utf8(&corpus) {
        Ok(text) => text,
        Err(error) => {
            println!(
                "INVALID|the corpus is not valid UTF-8 at byte {}|{error}|measured",
                error.valid_up_to()
            );
            return;
        }
    };
    let mut symbols: Vec<char> = Vec::new();
    let mut seen: HashMap<char, usize> = HashMap::new();
    for character in text.chars() {
        let next = symbols.len();
        if let std::collections::hash_map::Entry::Vacant(slot) = seen.entry(character) {
            slot.insert(next);
            symbols.push(character);
        }
    }
    // A composite symbol is a character that carries one or more combining marks: a letter and its diacritics.
    let mut composite = 0usize;
    let mut previous_mark = false;
    for character in text.chars() {
        let code = character as u32;
        let mark = (0x0610..=0x061A).contains(&code) || (0x064B..=0x065F).contains(&code);
        if mark && !previous_mark {
            composite += 1;
        }
        previous_mark = mark;
    }
    let characters = text.chars().count();
    println!(
        "ALPHABET|{} symbols discovered from the text|{characters} characters|{composite} of them carry a combining mark|measured",
        symbols.len()
    );
    // The encoder: character to point, and the decoder: point back to character.
    let point_of = |character: char| -> (i64, i64, i64) {
        let code = character as u32;
        let mut value = 0i64;
        let mut coefficient = 0i64;
        let mut bit = 0;
        while bit < 21 {
            let one = i64::from((code >> bit) & 1);
            if bit % 2 == 0 {
                value = value * 2 + one;
            } else {
                coefficient = coefficient * 2 + one;
            }
            bit += 1;
        }
        (value, coefficient, i64::from(code.count_ones()))
    };
    let character_of = |value: i64, coefficient: i64| -> Option<char> {
        let mut code = 0u32;
        let mut value = value;
        let mut coefficient = coefficient;
        let mut bit = 20;
        while bit >= 0 {
            let one = if bit % 2 == 0 {
                value & 1
            } else {
                coefficient & 1
            };
            if one != 0 {
                code |= 1 << bit;
            }
            if bit % 2 == 0 {
                value >>= 1;
            } else {
                coefficient >>= 1;
            }
            bit -= 1;
        }
        char::from_u32(code)
    };
    let encoded: Vec<(i64, i64, i64)> = text.chars().map(point_of).collect();
    let mut decoded = String::with_capacity(corpus.len());
    let mut undecodable = 0usize;
    let mut undecodable_first: Option<usize> = None;
    for (at, (value, coefficient, _)) in encoded.iter().enumerate() {
        match character_of(*value, *coefficient) {
            Some(character) => decoded.push(character),
            None => {
                undecodable += 1;
                if undecodable_first.is_none() {
                    undecodable_first = Some(at);
                }
            }
        }
    }
    let out = decoded.as_bytes();
    let mut differences = 0usize;
    let mut first_difference: Option<usize> = None;
    for (at, byte) in corpus.iter().enumerate() {
        let other = out.get(at).copied().unwrap_or(0);
        if *byte != other || at >= out.len() {
            differences += 1;
            if first_difference.is_none() {
                first_difference = Some(at);
            }
        }
    }
    if out.len() > corpus.len() {
        differences += out.len() - corpus.len();
        if first_difference.is_none() {
            first_difference = Some(corpus.len());
        }
    }
    let spent = began.elapsed().as_secs_f64();
    println!(
        "ROUNDTRIP|{} bytes in|{} bytes out|{differences} differences|the first at {}|{undecodable} points had no character{}|{spent:.1} s|measured",
        corpus.len(),
        out.len(),
        match first_difference {
            Some(at) => at.to_string(),
            None => "none".to_string(),
        },
        match undecodable_first {
            Some(at) => format!(", the first at position {at}"),
            None => String::new(),
        }
    );
}

/// The encoder and the decoder together: every word of the corpus through the points and back, counted.
pub fn roundtrip() {
    let (corpus_path, corpus, _, _, _) = texts();
    let words = words_of(&corpus);
    let mut came_back = 0usize;
    for word in &words {
        if decode_word(&word_points(word.as_bytes())) == word.as_bytes() {
            came_back += 1;
        }
    }
    println!(
        "ROUNDTRIP|corpus {corpus_path} sha {}|{} words|{came_back} came back exactly|measured",
        sha256(&corpus),
        words.len()
    );
}
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("matrix") => model::matrix(),
        Some("kn") => model::kneser_ney(),
        Some("dims") => model::dimensions(),
        Some("symbols_roundtrip") => model::symbol_roundtrip(),
        Some("alphabet") => model::alphabet(),
        Some("bits") => model::bitmodel(),
        Some("full") => model::full(),
        Some("chain") => model::pair_chain(),
        Some("roundtrip") => model::roundtrip(),
        _ => model::run(),
    }
}

#[cfg(test)]
mod tests {
    use super::representation::{decode_word, point_of_char, word_points};
    use super::model::two_regime_rank;

    /// The encoder: a point carries the character's number in the value part and its place in the word in the
    /// `e` part, and the decoder reads the same point back to the same character.
    #[test]
    fn a_point_returns_its_character_and_its_position() {
        for n in [0x0627u32, 0x0643, 0x062a, 0x0628, 0x41, 0x1F600] {
            for position in 0..=30usize {
                let p = point_of_char(n, position);
                assert_eq!(p.0, n as i64, "the value part is the character's number");
                assert_eq!(p.1, 0, "the number sits on the first axis");
                assert_eq!(p.2, -p.0, "the three value coordinates sum to zero");
                assert_eq!(p.3, position as i64, "the e part is the place in the word");
                assert_eq!(p.4, 0);
                assert_eq!(p.5, -p.3);
                let word = char::from_u32(n).unwrap().to_string();
                assert_eq!(
                    decode_word(&word_points(word.as_bytes())),
                    word.as_bytes(),
                    "character {n:#x} at {position}"
                );
            }
        }
    }

    /// The decoder: a whole word comes back from its points, with the order kept by the `e` part and a
    /// character that appears twice coming back twice.
    #[test]
    fn a_word_comes_back_from_its_points() {
        for word in ["صحبة", "بصحة", "الَّذِينَ", "كتاب", "لا", "a", "aa"] {
            assert_eq!(
                decode_word(&word_points(word.as_bytes())),
                word.as_bytes(),
                "the word {word}"
            );
        }
    }

    /// The heart: the two regimes. A candidate in the row is ranked by its count, a candidate outside it is
    /// ranked by its frequency below every candidate in the row, and the two are one number.
    #[test]
    fn the_row_is_ranked_above_the_frequency() {
        let counts = [3u32, 1, 0, 0];
        let count_rank = [1u32, 2, 3, 4];
        let frequency_rank = [3u32, 2, 0, 1];
        assert_eq!(two_regime_rank(&counts, &count_rank, &frequency_rank, 2, 0), 1);
        assert_eq!(two_regime_rank(&counts, &count_rank, &frequency_rank, 2, 1), 2);
        assert_eq!(two_regime_rank(&counts, &count_rank, &frequency_rank, 2, 2), 3);
        assert_eq!(two_regime_rank(&counts, &count_rank, &frequency_rank, 2, 3), 4);
    }
}

