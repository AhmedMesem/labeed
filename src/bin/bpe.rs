//! **Words instead of letters.** A symbol is 6.86 bits and says almost nothing on its own; a tuple of two or three symbols
//! says more and costs the same one step. This trains the merges of the byte-pair encoding on a slice of the training text,
//! cuts the training and the evaluation text with them, and prices the result both per tuple and per character, so the two
//! are read on one scale.
//!
//! Nothing here trains a model. It measures what a segmentation is worth to the counts that the bars are made of.

use std::collections::HashMap;
use std::fs;

/// The merges of the byte-pair encoding: repeatedly take the most frequent adjacent pair and give it an index of its own.
fn train_merges(text: &[u32], until: usize) -> Vec<(u32, u32)> {
    let mut sequence: Vec<u32> = text.to_vec();
    let mut merges: Vec<(u32, u32)> = Vec::new();
    let mut next = text.iter().copied().max().unwrap_or(0) + 1;
    while merges.len() < until {
        let mut pairs: HashMap<(u32, u32), usize> = HashMap::new();
        for w in sequence.windows(2) {
            *pairs.entry((w[0], w[1])).or_insert(0) += 1;
        }
        let Some((best, count)) = pairs.into_iter().max_by_key(|(_, c)| *c) else {
            break;
        };
        if count < 2 {
            break;
        }
        let mut out = Vec::with_capacity(sequence.len());
        let mut i = 0usize;
        while i < sequence.len() {
            if i + 1 < sequence.len() && sequence[i] == best.0 && sequence[i + 1] == best.1 {
                out.push(next);
                i += 2;
            } else {
                out.push(sequence[i]);
                i += 1;
            }
        }
        sequence = out;
        merges.push(best);
        next += 1;
    }
    merges
}

/// The text cut with the merges, in the order they were learned.
fn apply(text: &[u32], merges: &[(u32, u32)]) -> Vec<u32> {
    let mut sequence: Vec<u32> = text.to_vec();
    let first = text.iter().copied().max().unwrap_or(0) + 1;
    for (next, best) in (first..).zip(merges.iter()) {
        let mut out = Vec::with_capacity(sequence.len());
        let mut i = 0usize;
        while i < sequence.len() {
            if i + 1 < sequence.len() && sequence[i] == best.0 && sequence[i + 1] == best.1 {
                out.push(next);
                i += 2;
            } else {
                out.push(sequence[i]);
                i += 1;
            }
        }
        sequence = out;
    }
    sequence
}

/// The price of the next token under a count model of order `order`, with the shorter orders behind it as the backoff.
/// The price of the next token under a count model of order `order`, interpolated with the shorter orders behind it:
/// `p = λ·p(context) + (1-λ)·p(one shorter)` down to the unigram, which is the standard Jelinek-Mercer mix and is used
/// here instead of add-half smoothing because add-half makes a context seen once more confident than the data supports.
fn price(train: &[u32], eval: &[u32], order: usize, alphabet: usize) -> (f64, usize) {
    let mut counts: Vec<HashMap<Vec<u32>, HashMap<u32, u64>>> = vec![HashMap::new(); order + 1];
    let mut single: HashMap<u32, u64> = HashMap::new();
    for w in train.windows(order + 1) {
        for back in 1..=order {
            let context = w[order - back..order].to_vec();
            *counts[back].entry(context).or_default().entry(w[order]).or_insert(0) += 1;
        }
    }
    for token in train {
        *single.entry(*token).or_insert(0) += 1;
    }
    let total: u64 = single.values().sum();
    let mut bits = 0.0f64;
    let mut tokens = 0usize;
    for w in eval.windows(order + 1) {
        let target = w[order];
        let mut prob = (*single.get(&target).unwrap_or(&0) as f64 + 0.5) / (total as f64 + 0.5 * alphabet as f64);
        for back in 1..=order {
            let context = w[order - back..order].to_vec();
            if let Some(table) = counts[back].get(&context) {
                let seen: u64 = table.values().sum();
                if seen > 0 {
                    let inside = *table.get(&target).unwrap_or(&0) as f64 / seen as f64;
                    prob = 0.5 * inside + 0.5 * prob;
                }
            }
        }
        bits += -prob.max(1e-30).log2();
        tokens += 1;
    }
    (bits / tokens.max(1) as f64, tokens)
}

fn main() {
    let corpus_path = std::env::var("CORPUS").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/eval.txt".to_string());
    let train_chars: usize = std::env::var("TRAIN_CHARS").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
    let eval_chars: usize = std::env::var("EVAL_CHARS").ok().and_then(|v| v.parse().ok()).unwrap_or(12_800);
    let merges: usize = std::env::var("MERGES").ok().and_then(|v| v.parse().ok()).unwrap_or(2_000);

    let corpus = fs::read_to_string(&corpus_path).expect("the corpus is readable");
    let eval = fs::read_to_string(&eval_path).expect("the evaluation text is readable");
    let mut symbols: Vec<char> = corpus.chars().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    symbols.sort_unstable();
    let alphabet = symbols.len();
    let index_of = |c: char| symbols.binary_search(&c).ok();
    let train: Vec<u32> = corpus.chars().take(train_chars).filter_map(index_of).map(|i| i as u32).collect();
    let eval_codes: Vec<u32> = eval.chars().take(eval_chars).filter_map(index_of).map(|i| i as u32).collect();

    println!(
        "BPE|corpus {corpus_path} {} bytes|eval {eval_path} {} bytes|alphabet {alphabet}|merges {merges}|measured",
        corpus.len(),
        eval.len()
    );

    let learned = train_merges(&train, merges);
    let train_tuples = apply(&train, &learned);
    let eval_tuples = apply(&eval_codes, &learned);
    let vocabulary = alphabet + learned.len();
    println!(
        "SEGMENT|vocabulary {vocabulary}|training {} tuples from {} symbols|evaluation {} tuples from {} symbols|chars a tuple {:.4} on the evaluation text|measured",
        train_tuples.len(),
        train.len(),
        eval_tuples.len(),
        eval_codes.len(),
        eval_codes.len() as f64 / eval_tuples.len() as f64
    );

    let chars_per_tuple = eval_codes.len() as f64 / eval_tuples.len() as f64;
    for order in [1usize, 2, 6] {
        let (per_char_token, char_tokens) = price(&train, &eval_codes, order, alphabet);
        let (per_tuple, tuple_tokens) = price(&train_tuples, &eval_tuples, order, vocabulary);
        println!(
            "PRICE|order {order}|characters: {per_char_token:.4} bits a symbol over {char_tokens} positions|tuples: {per_tuple:.4} bits a tuple over {tuple_tokens} positions|per character {:.4}|measured",
            per_tuple / chars_per_tuple
        );
    }
}
