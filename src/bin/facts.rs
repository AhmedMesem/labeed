//! **The fact table measured: does memorising pay, and at what corpus size does it stop?**
//!
//! The run counts the bigram on a training prefix, then streams the text after it through the model with
//! the table switched on. Every position is priced twice: once by the bigram alone and once by the model
//! with the table answering where it is unsure. The difference is the table's earning, the rows are its
//! store, and `J = N·H + 8·V + log2(M)` decides whether the pair of them is cheaper than the baseline.
//!
//! **Two texts, because they answer two questions.** The stream is the text the rows were written on, and
//! the table's `H` there says what memorising is worth to the text it memorised. The held-out text is text
//! the rows never saw, and the table's `H` there says what memorising is worth to text it has not met,
//! which is the only number that matters for a model that keeps reading. Both are printed, and the corpus
//! size is `STREAM`, so the sweep is the same binary at several lengths and one line a length.
//!
//! `SURE` is `6c00ba4`'s margin: the table is read and written only where the model's first prediction is
//! within `SURE` of its second. `K` is the context width, `TRAIN` the prefix the bigram is counted on.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::bigram::Bigram;
use labeed::facts::{row_bits, Facts};
use labeed::objective;
use labeed::token::VOCAB;
use labeed::BITS;

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

/// The row's total, once, so a position is a lookup and not a sum over the vocabulary.
fn totals(bigram: &Bigram) -> Vec<f64> {
    (0..VOCAB)
        .map(|previous| bigram.counts[previous * VOCAB..(previous + 1) * VOCAB].iter().sum())
        .collect()
}

/// The chance the bigram gives `next` after `previous`, with the smoothing `bigram.k`.
fn chance(bigram: &Bigram, totals: &[f64], previous: u8, next: u8) -> f64 {
    let row = previous as usize * VOCAB;
    (bigram.counts[row + next as usize] + bigram.k) / (totals[previous as usize] + bigram.k * VOCAB as f64)
}

/// The two largest chances after `previous`, and the margin between them: the model's confidence.
fn margin(bigram: &Bigram, totals: &[f64], previous: u8) -> f64 {
    let row = previous as usize * VOCAB;
    let mut first = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for next in 0..VOCAB {
        let count = bigram.counts[row + next];
        if count > first {
            second = first;
            first = count;
        } else if count > second {
            second = count;
        }
    }
    let denominator = totals[previous as usize] + bigram.k * VOCAB as f64;
    (first - second) / denominator
}

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    let train: usize = env_number("TRAIN", 200_000);
    let stream_bytes: usize = env_number("STREAM", 200_000);
    let k: usize = env_number("K", 4);
    let sure: f64 = env_number("SURE", 0.25);
    let smoothing: f64 = env_number("SMOOTH", 0.1);
    let gates: usize = env_number("GATES", 12);

    let train = train.min(text.len());
    let end = (train + stream_bytes).min(text.len());
    let stream = &text[train..end];

    let mut bigram = Bigram::new(smoothing);
    bigram.train(&text[..train]);
    let totals = totals(&bigram);

    println!(
        "HELD|text {text_path}|bytes {}|train prefix {train}|stream {}|{held_path} bytes {}|measured",
        text.len(),
        stream.len(),
        held.len()
    );

    // **The stream: the rows are written here and priced here.** One pass, and every position is the
    // bigram's bits, the mixed model's bits, and a gate when the model is unsure.
    let mut facts = Facts::new(k, sure);
    let mut bits_model = 0.0;
    let mut bits_mixed = 0.0;
    let mut positions = 0usize;
    for t in k..stream.len() {
        let previous = stream[t - 1];
        let next = stream[t];
        let context = &stream[t - k..t];
        let model_bits = -chance(&bigram, &totals, previous, next).log2();
        let margin = margin(&bigram, &totals, previous);
        bits_model += model_bits;
        bits_mixed += facts.read(context, next, model_bits, margin);
        if margin < sure {
            facts.observe(context, next, model_bits, t, margin);
        }
        positions += 1;
    }
    let stream_answered = facts.answered;
    let stream_saved = facts.saved;

    let h_model = bits_model / (positions as f64 * BITS as f64);
    let h_mixed = bits_mixed / (positions as f64 * BITS as f64);
    println!(
        "TABLE|k {k}|sure {sure}|rows {}|V {} bytes|refused {}|answered {}|saved {:.4} bits|measured",
        facts.written(),
        facts.bytes(),
        facts.refused,
        stream_answered,
        stream_saved
    );
    println!(
        "STREAM|bytes {}|N {positions}|H model {h_model:.6}|H table {h_mixed:.6}|gain {:.6}|bits a bit|measured",
        stream.len(),
        h_model - h_mixed
    );
    for gate in facts.gates.iter().rev().take(gates).rev() {
        println!("{}", gate.line());
    }

    // **The held-out text: what the same rows are worth to text they never saw.** The rows were written on
    // the stream and are read here with the same margin, and the store is the rows' bytes and not a byte
    // more: a table that pays on its own stream and loses here is a table that memorised and learned nothing.
    let mut held_model = 0.0;
    let mut held_mixed = 0.0;
    let mut held_answered = 0usize;
    let mut held_positions = 0usize;
    for t in k..held.len() {
        let previous = held[t - 1];
        let next = held[t];
        let context = &held[t - k..t];
        let model_bits = -chance(&bigram, &totals, previous, next).log2();
        let margin = margin(&bigram, &totals, previous);
        held_model += model_bits;
        match facts.get(context).filter(|_| margin < sure) {
            Some(byte) => {
                held_mixed += row_bits(byte == next);
                held_answered += 1;
            }
            None => held_mixed += model_bits,
        }
        held_positions += 1;
    }
    let h_held_model = held_model / (held_positions as f64 * BITS as f64);
    let h_held_mixed = held_mixed / (held_positions as f64 * BITS as f64);
    println!(
        "EVAL|N {held_positions}|H model {h_held_model:.6}|H table {h_held_mixed:.6}|gain {:.6}|answered {held_answered}|bits a bit|measured",
        h_held_model - h_held_mixed
    );

    // **The law on both texts.** `J` is the table's own bytes at eight bits, and the baseline is the bigram
    // alone. The bigram's counts are printed beside its `J` and not inside it, the way `bigram.rs` prices
    // the baseline; the second line prices both tables so the comparison is not the convention's.
    // `N` in the law is positions times the bits a position is, the way `compare.rs` prices the map: `H` is
    // bits a bit, so `N·H` is positions·8·H and the two factors cancel only when they are both there.
    let m = VOCAB;
    let n_stream = positions * BITS;
    let n_held = held_positions * BITS;
    let j_bigram_stream = objective(h_model, n_stream, 0, m);
    let j_table_stream = objective(h_mixed, n_stream, facts.bytes(), m);
    let j_bigram_held = objective(h_held_model, n_held, 0, m);
    let j_table_held = objective(h_held_mixed, n_held, facts.bytes(), m);
    println!(
        "PRICE|stream|J bigram {j_bigram_stream:.4}|J table {j_table_stream:.4}|dJ {:.4} bits|8V {}|computed",
        j_table_stream - j_bigram_stream,
        8 * facts.bytes()
    );
    println!(
        "PRICE|held|J bigram {j_bigram_held:.4}|J table {j_table_held:.4}|dJ {:.4} bits|8V {}|computed",
        j_table_held - j_bigram_held,
        8 * facts.bytes()
    );
    println!(
        "PRICE|held both priced|J bigram {:.4}|J table {j_table_held:.4}|dJ {:.4} bits|bigram table {} bytes|computed",
        objective(h_held_model, n_held, bigram.bytes(), m),
        j_table_held - objective(h_held_model, n_held, bigram.bytes(), m),
        bigram.bytes()
    );
    ExitCode::SUCCESS
}
