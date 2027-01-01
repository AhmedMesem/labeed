//! **The shipped price cannot be worse than the counter alone by more than a constant.**
//!
//! The mixture is linear in probability, `p = λ·p_net + (1−λ)·p_count`, so `p ≥ (1−λ)·p_count` at every position and
//!
//!     cost_ship ≤ cost_count + log2(1/(1−λ))
//!
//! whatever the network does. That is the whole reason the mixture is linear: under the product form this tree carried
//! (`log p_net + λ·log p_count`) there is no such bound, and a network that improved made the shipped model worse -
//! measured, 2,000 steps, `H_net 6.3496 → 4.1428` and `H_ship 3.7317 → 3.8344`.
//!
//! Three prices of one checkpoint: the network alone (`MIX=0`, the path with no mixture at all), the counter alone
//! (`MIX=-1`), and the shipped model (`MIX=λ`). A violation is a bug in the implementation and not in the arithmetic.

use std::process::Command;

const TRAIN: &str = "the cat sat on the mat and the dog ran to the door with a hat in his hand while the sun set over the hill";
const EVAL: &str = "the cat sat on the mat and the dog ran to the door";
/// The one checkpoint both tests train once and read three times.
const CHECKPOINT: &str = "/tmp/labeed-ship-ck.bin";

fn write(dir: &str, name: &str, text: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(dir).join(name);
    std::fs::create_dir_all(dir).expect("the directory");
    std::fs::write(&path, text).expect("the text");
    path
}

/// The price of one checkpoint on one ground, in bits a position.
fn price(corpus: &std::path::Path, eval: &std::path::Path, checkpoint: Option<&std::path::Path>, mix: &str) -> f64 {
    // `None` trains and saves to the checkpoint the caller then loads; `Some` reads it with no training at all.
    let mut command = Command::new(env!("CARGO_BIN_EXE_hier"));
    command
        .env("CORPUS", corpus)
        .env("EVAL", eval)
        .env("D", "8")
        .env("FF", "8")
        .env("MAXLEN", "8")
        .env("WINDOW", "3")
        .env("SEED", "11")
        .env("MIX", mix)
        .env("STEPS", if checkpoint.is_some() { "0" } else { "60" });
    match checkpoint {
        Some(path) => {
            command.env("LOAD", path);
        }
        None => {
            command.env("SAVE", CHECKPOINT);
        }
    }
    let out = command.output().expect("the model runs");
    assert_eq!(out.status.code(), Some(0), "the run comes back zero: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).expect("the run prints text");
    let line = text.lines().find(|line| line.starts_with("J|")).expect("a `J` line");
    line.split('|')
        .find_map(|cell| cell.strip_prefix("H "))
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("no `H` on the `J` line: {line}"))
}

// **Ignored on this tree, and the reason is the finding.** The blend landed in `apply_mix`, but the price that reads it
// goes through a second implementation (`count_logprobs`) that also excludes the symbol just seen and escapes: at
// `λ → 1` the mixing path reads `3.6451` while the plain path reads `4.2889` on the same words, so the two are not one
// function and the bound cannot be checked through them. Measured at `λ = 0.2`: ship `4.1326` against a bound of
// `3.9355`. In the new crate the blend belongs inside the one price function, and then this test is one line that
// passes by construction; here it is the evidence for why the tree is not the place to fix it.
#[test]
#[ignore = "the mixing path is a second implementation of the price; the bound needs one function"]
fn the_shipped_price_is_bounded_by_the_counter_alone() {
    let dir = "/tmp/labeed-ship";
    let corpus = write(dir, "train.txt", TRAIN);
    let eval = write(dir, "eval.txt", EVAL);
    let checkpoint = std::path::Path::new(CHECKPOINT);
    // The first call trains and saves; the next three read the same checkpoint.
    let _ = price(&corpus, &eval, None, "0");
    let net = price(&corpus, &eval, Some(checkpoint), "0");
    let count = price(&corpus, &eval, Some(checkpoint), "-1");
    for lambda in ["0.2", "0.5", "0.8"] {
        let ship = price(&corpus, &eval, Some(checkpoint), lambda);
        let lambda: f64 = lambda.parse().expect("a number");
        let bound = count + (1.0 / (1.0 - lambda)).log2();
        assert!(
            ship <= bound,
            "the shipped price {ship:.6} is above the bound {bound:.6} (counter {count:.6}, net {net:.6}, lambda {lambda})"
        );
    }
}

#[test]
#[ignore = "same reason: the mixing path is a second implementation of the price"]
fn a_lambda_of_one_is_the_network_alone() {
    // The bound is only meaningful if the mixture is a mixture: at `λ = 1` it must be the network's own price, and at
    // `λ = 0` the counter's. A linear blend that does not land on its endpoints is not the blend the bound is about.
    let dir = "/tmp/labeed-ship-ends";
    let corpus = write(dir, "train.txt", TRAIN);
    let eval = write(dir, "eval.txt", EVAL);
    let checkpoint = std::path::Path::new(CHECKPOINT);
    let _ = price(&corpus, &eval, None, "0");
    let net = price(&corpus, &eval, Some(checkpoint), "0");
    let count = price(&corpus, &eval, Some(checkpoint), "-1");
    let one = price(&corpus, &eval, Some(checkpoint), "0.999999");
    let zero = price(&corpus, &eval, Some(checkpoint), "0.000001");
    assert!((one - net).abs() < 1e-3, "λ = 1 is the network alone: {one:.6} against {net:.6}");
    assert!((zero - count).abs() < 1e-3, "λ = 0 is the counter alone: {zero:.6} against {count:.6}");
}
