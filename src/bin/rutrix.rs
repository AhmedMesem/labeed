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

