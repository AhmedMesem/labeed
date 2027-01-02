//! **Detection against binding: the same chain read with learned shares and with equal ones.**
//!
//! The read is `c = W·h_T + Σ_s A_s·(W·h_s)` with `A` a softmax over the chain's own trajectory. Two things
//! are in that sum and they are not the same thing: the chain *has* a trajectory (binding - the read can see
//! every state), and the read *chooses* among the states (detection - `A` is learned). Setting
//! `A_s = 1/(T+1)` keeps the first and removes the second, so the difference between the two prices is what
//! detection buys, measured on one set of weights and not on two models.
//!
//! `Last` is the other end: `A` on the final state alone, which keeps neither. The three lines are one model
//! with one step ablated at a time, which is the tree's own rule for a declaration's earn.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::latent::{self, Map, Shares};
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

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    let d: usize = env_number("D", 16);
    let map_bytes: usize = env_number("MAP_BYTES", 120_000);
    let epochs: usize = env_number("EPOCHS", 40);
    let rate: f64 = env_number("RATE", 0.5);
    let cap: usize = env_number("CAP", 2048);

    let mut map = Map::new(11, d);
    map.quantize();
    let steps = latent::depth(d);
    let stride = latent::train(&mut map, &text[..map_bytes.min(text.len())], epochs, rate, steps, cap, 1.0);
    map.quantize();
    println!(
        "CONFIG|text {text_path}|bytes {}|train {map_bytes}|epochs {epochs}|rate {rate}|cap {cap}|stride {stride}|d {d}|depth {steps}|V {} bytes|eval {held_path}|bytes {}|measured",
        text.len(),
        map.bytes(),
        held.len()
    );

    let mut prices = Vec::new();
    for shares in [Shares::Softmax, Shares::Uniform, Shares::Last] {
        let (h, n) = latent::bits_per_position_shares(&map, &held, steps, shares);
        println!(
            "SHARES|{}|H {h:.6}|N {n}|positions|J {:.4} bits|measured",
            shares.name(),
            h * (n * BITS) as f64 + map.store_bits() + ((steps + 1) as f64).log2()
        );
        prices.push((shares.name(), h, n));
    }

    let (_, h_softmax, n) = prices[0];
    let (_, h_uniform, _) = prices[1];
    let (_, h_last, _) = prices[2];
    let n_bits = (n * BITS) as f64;
    println!(
        "GAIN|detection dH {:.6}|binding dH {:.6}|bits a bit|detection bits {:.4}|binding bits {:.4}|computed",
        h_uniform - h_softmax,
        h_last - h_uniform,
        (h_uniform - h_softmax) * n_bits,
        (h_last - h_uniform) * n_bits,
    );
    println!(
        "VERDICT|detection {}|binding {}|computed",
        if h_softmax < h_uniform { "pays" } else { "does not pay" },
        if h_uniform < h_last { "pays" } else { "does not pay" },
    );
    ExitCode::SUCCESS
}
