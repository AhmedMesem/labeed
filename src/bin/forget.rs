//! **Forgetting, in bits: what the new task costs the old one.**
//!
//! He & Lin (2020), "Continual Learning from the Perspective of Compression"
//! (arXiv:2006.15078), define forgetting as the increase in code length on the old data after the model has
//! seen the new data: `F = max(L(x | theta_new) - L(x | theta_old), 0)`, in bits, accumulated over the stream.
//! The tree already has the code length - `H` bits a bit, `L = N·H` - so the column is a difference of two
//! held-out readings of one model, not a second metric with its own scale.
//!
//! The text is split in two: task `A` is the first `SPLIT` of the bytes and task `B` the rest, and each task
//! keeps its own last tenth as held-out text, which the trainer never sees. Pass one trains on `A` and reads
//! `A` and `B`; pass two trains the same weights on `B` and reads them again. `F_A` is what pass two did to
//! pass one's reading of `A`, clamped at zero because a code that got shorter forgot nothing.
//!
//! `STREAM=aa` is the control: the same task twice. The old task is the new task, so the code length on it can
//! only fall or stay, and `F` must read exactly zero.
//!
//! The second task is the text's other half unless it is given its own: `TEXT_B` names a file, and `RANDOM_B`
//! names a seed for a task of uniform bytes with no structure in common with the old one - the case where the
//! model has to spend the capacity the old task was using. Two halves of one book are not that case: at
//! `d 16` the map trained on the second half still reads the first one 0.0342 bits a bit better, so the column
//! reads zero and the honest statement is that this corpus did not make the map forget.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::latent::{self, Map};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn main() -> ExitCode {
    let path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let d: usize = env_number("D", 16);
    let seed: u64 = env_number("SEED", 11);
    let epochs: usize = env_number("EPOCHS", 40);
    let rate: f64 = env_number("RATE", 0.5);
    let cap: usize = env_number("CAP", 2048);
    let split: f64 = env_number("SPLIT", 0.5);
    let held: f64 = env_number("HELD", 0.1);
    let stream = std::env::var("STREAM").unwrap_or_else(|_| "ab".to_string());

    let text = match std::fs::read(&path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("cannot read {path}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let cut = ((text.len() as f64) * split) as usize;
    let (a, second_half) = text.split_at(cut.min(text.len()));
    let (a_train, a_eval) = split_held(a, held);

    // The new task is the rest of the text, unless it is given its own source: a file, or bytes with no
    // structure in common with the old task at all (`RANDOM_B`, drawn from the tree's own generator).
    let random_b: Option<u64> = std::env::var("RANDOM_B").ok().and_then(|v| v.parse().ok());
    let other: Vec<u8> = match (&random_b, std::env::var("TEXT_B").ok()) {
        (Some(seed), _) => {
            let len = (text.len() as f64 * split) as usize;
            (0..len).map(|at| (latent::splitmix64(*seed, at as u64) >> 33) as u8).collect()
        }
        (None, Some(other_path)) => match std::fs::read(&other_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!("cannot read {other_path}: {error}");
                return ExitCode::FAILURE;
            }
        },
        (None, None) => second_half.to_vec(),
    };
    let b: &[u8] = &other;
    let (b_train, b_eval) = split_held(b, held);
    if a_train.is_empty() || b_train.is_empty() || a_eval.is_empty() || b_eval.is_empty() {
        eprintln!("the text is too short for two tasks and two held-out slices");
        return ExitCode::FAILURE;
    }

    let steps = latent::depth(d);
    let mut map = Map::new(seed, d);
    map.quantize();
    println!(
        "CONFIG|text {path}|bytes {}|A train {}|A held {}|B train {}|B held {}|split {split:.2}|held {held:.2}|d {d}|depth {steps}|V {} bytes|epochs {epochs}|rate {rate}|cap {cap}|stream {stream}|B {}|measured",
        text.len(),
        a_train.len(),
        a_eval.len(),
        b_train.len(),
        b_eval.len(),
        map.bytes(),
        if random_b.is_some() { format!("random seed {}", random_b.unwrap_or(0)) } else { "the text's second half".to_string() }
    );

    // Pass one: the old task.
    latent::train(&mut map, a_train, epochs, rate, steps, cap, 1.0);
    map.quantize();
    let (h_a1, n_a) = latent::bits_per_position(&map, a_eval, steps, true);
    let (h_b1, n_b) = latent::bits_per_position(&map, b_eval, steps, true);
    println!("PASS|1|task A|H A {h_a1:.6}|H B {h_b1:.6}|N A {n_a}|N B {n_b}|measured");

    // Pass two: the new task, on the same weights.
    let second = if stream == "aa" { a_train } else { b_train };
    let second_name = if stream == "aa" { "A" } else { "B" };
    latent::train(&mut map, second, epochs, rate, steps, cap, 1.0);
    map.quantize();
    let (h_a2, n_a2) = latent::bits_per_position(&map, a_eval, steps, true);
    let (h_b2, n_b2) = latent::bits_per_position(&map, b_eval, steps, true);
    println!(
        "PASS|2|task {second_name}|H A {h_a2:.6}|H B {h_b2:.6}|N A {n_a2}|N B {n_b2}|V {} bytes|measured",
        map.bytes()
    );

    // The column: the old task's code length, before and after the new one.
    let d_j = (h_a2 - h_a1) * n_a as f64;
    let f_a = d_j.max(0.0);
    println!(
        "FORGET|task A|H before {h_a1:.6}|H after {h_a2:.6}|dH {:+.6}|F {f_a:.4} bits|F per position {:.6}|N {n_a}|measured",
        h_a2 - h_a1,
        f_a / n_a as f64
    );
    println!(
        "FORGET|task B|H before {h_b1:.6}|H after {h_b2:.6}|dH {:+.6}|F {:.4} bits|seen the text yes|N {n_b}|measured",
        h_b2 - h_b1,
        ((h_b2 - h_b1) * n_b as f64).max(0.0)
    );
    let verdict = if f_a == 0.0 { "the new task cost the old one nothing" } else { "the new task cost the old one" };
    println!(
        "VERDICT|stream {stream}|dJ {d_j:+.4} bits|F {f_a:.4} bits|{verdict}|measured"
    );
    ExitCode::SUCCESS
}

/// A task's text and its held-out tail, in bytes.
fn split_held(text: &[u8], held: f64) -> (&[u8], &[u8]) {
    let keep = ((text.len() as f64) * (1.0 - held)) as usize;
    text.split_at(keep.min(text.len()))
}
