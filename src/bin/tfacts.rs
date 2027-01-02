//! **The fact table on the transformer's own margin, and the same gate.**
//!
//! `facts.rs` puts the table under the bigram, whose confidence is a count of two bytes. The transformer is
//! the model that has to carry it, and its margin is the one that matters: the difference between its first
//! and second byte at a position, read off the same forward the price comes from. Nothing else changes - a
//! row is `k` bytes of context and one byte of next, it costs `k + 1` bytes of store, it is read only where
//! `margin < SURE`, and it is written only at the occurrence where `N*(H_new - H_old) + 8*(k+1) < 0`.
//!
//! **The windows are the price's windows.** `transformer::bits_per_bit` reads a text in windows of `ctx` and
//! prices every byte once; this run reads the same windows in the same order, so the table's `H` and the
//! transformer's `H` are measured on the same positions and the difference is the table and not the framing.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::facts::Facts;
use labeed::transformer::{self, Ablate, Net};
use labeed::{objective, BITS};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

/// The first and second chance in a distribution, and the margin between them.
fn margin(p: &[f64]) -> f64 {
    let mut first = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for chance in p {
        if *chance > first {
            second = first;
            first = *chance;
        } else if *chance > second {
            second = *chance;
        }
    }
    first - second
}

/// One pass over a text: every window forward once, every byte priced once, and the table read and written
/// where the model is unsure. The bits come back as (model alone, model with the table).
fn pass(net: &Net, facts: &mut Facts, text: &[u8], write: bool) -> (f64, f64, usize) {
    let ctx = net.cfg.ctx;
    let k = facts.k;
    let mut bits_model = 0.0;
    let mut bits_mixed = 0.0;
    let mut count = 0usize;
    let mut at = 0usize;
    while at + ctx < text.len() {
        let window = &text[at..at + ctx];
        let tokens: Vec<u16> = window.iter().map(|byte| *byte as u16).collect();
        let trace = transformer::forward_with(net, &tokens, Ablate::None);
        for t in 0..ctx {
            let target = text[at + t + 1];
            let model_bits = transformer::bits_at(&trace, t, target as u16);
            let margin = margin(&trace.p[t]);
            bits_model += model_bits;
            // The context is the `k` bytes before the target, which are the last `k` of the window up to `t`.
            let start = at + t + 1;
            if start >= k {
                let context = &text[start - k..start];
                bits_mixed += facts.read(context, target, model_bits, margin);
                if write && margin < facts.sure {
                    facts.observe(context, target, model_bits, start, margin);
                }
            } else {
                bits_mixed += model_bits;
            }
            count += 1;
        }
        at += ctx;
    }
    (bits_model, bits_mixed, count)
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    let train: usize = env_number("TRAIN", 200_000);
    let stream_bytes: usize = env_number("STREAM", 100_000);
    let k: usize = env_number("K", 4);
    let sure: f64 = env_number("SURE", 0.5);
    let gates: usize = env_number("GATES", 8);

    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let train = train.min(text.len());
    let end = (train + stream_bytes).min(text.len());
    let stream = &text[train..end];

    println!(
        "HELD|checkpoint {load}|step {step}|text {text_path}|stream {}|train prefix {train}|eval {held_path}|bytes {}|measured",
        stream.len(),
        held.len()
    );

    let mut facts = Facts::new(k, sure);
    let (bits_model, bits_mixed, count) = pass(&net, &mut facts, stream, true);
    let h_model = bits_model / (count as f64 * BITS as f64);
    let h_mixed = bits_mixed / (count as f64 * BITS as f64);
    println!(
        "TABLE|k {k}|sure {sure}|rows {}|V {} bytes|refused {}|answered {}|saved {:.4} bits|measured",
        facts.written(),
        facts.bytes(),
        facts.refused,
        facts.answered,
        facts.saved
    );
    println!(
        "STREAM|bytes {}|N {count}|H model {h_model:.6}|H table {h_mixed:.6}|gain {:.6}|bits a bit|measured",
        stream.len(),
        h_model - h_mixed
    );
    for gate in facts.gates.iter().rev().take(gates).rev() {
        println!("{}", gate.line());
    }

    // **The held-out text**: the same rows, read with the same margin, on text they never saw.
    let mut held_facts = facts.clone();
    let (held_model, held_mixed, held_count) = pass(&net, &mut held_facts, &held, false);
    let h_held_model = held_model / (held_count as f64 * BITS as f64);
    let h_held_mixed = held_mixed / (held_count as f64 * BITS as f64);
    println!(
        "EVAL|N {held_count}|H model {h_held_model:.6}|H table {h_held_mixed:.6}|gain {:.6}|answered {}|bits a bit|measured",
        h_held_model - h_held_mixed,
        held_facts.answered
    );

    let m = net.cfg.vocab;
    let n_stream = count * BITS;
    let n_held = held_count * BITS;
    let j_stream = objective(h_model, n_stream, net.bytes(), m);
    let j_stream_table = objective(h_mixed, n_stream, net.bytes() + facts.bytes(), m);
    let j_held = objective(h_held_model, n_held, net.bytes(), m);
    let j_held_table = objective(h_held_mixed, n_held, net.bytes() + facts.bytes(), m);
    println!(
        "PRICE|stream|J model {j_stream:.4}|J table {j_stream_table:.4}|dJ {:.4} bits|8V table {}|computed",
        j_stream_table - j_stream,
        8 * facts.bytes()
    );
    println!(
        "PRICE|held|J model {j_held:.4}|J table {j_held_table:.4}|dJ {:.4} bits|8V table {}|computed",
        j_held_table - j_held,
        8 * facts.bytes()
    );
    println!(
        "STORE|model V {} bytes|table V {} bytes|total {} bytes|H {h_held_mixed:.6}|computed",
        net.bytes(),
        facts.bytes(),
        net.bytes() + facts.bytes()
    );
    ExitCode::SUCCESS
}
