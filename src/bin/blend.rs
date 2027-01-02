//! **Meet in the middle: `A = (1 - alpha)·uniform + alpha·softmax`, swept.**
//!
//! Two runs set two reads against each other. `#641` measured equal shares as better than the learned ones on
//! the map, and `#647` measured the dimension law's scale driving the softmax to within a hair of equal shares
//! on the transformer. This run asks where the middle is: `alpha = 0` is the law's answer, `alpha = 1` is the
//! model the tree has, and 0.25, 0.5 and 0.75 are the three points between them, priced on the same text with
//! the same weights and the same sample seed.
//!
//! The weights are the walk's, not a walk per alpha: this measures the read on one set of weights, which is what
//! the ablation in `#641` did and what makes the difference the blend and not the training.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::token::Tokenizer;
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

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-curve.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let held = read(&held_path);
    let cap: usize = env_number("CAP", 8_000);
    let eval = &held[..cap.min(held.len())];
    let sample_len: usize = env_number("SAMPLE", 200);
    let temperature: f64 = env_number("TEMP", 0.8);
    let seed: u64 = env_number("SEED", 7);
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "The ".to_string()).into_bytes();
    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    println!(
        "CONFIG|checkpoint {load}|step {step}|d {}|layers {}|heads {}|ctx {}|eval {held_path}|slice {}|temp {temperature}|seed {seed}|measured",
        net.cfg.d,
        net.cfg.layers,
        net.cfg.heads,
        net.cfg.ctx,
        eval.len()
    );

    let ctx = net.cfg.ctx;
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0] {
        // The price, over the same windows the tree's own price takes.
        let tokens = Tokenizer.encode(eval);
        let mut bits = 0.0;
        let mut count = 0usize;
        let mut at = 0usize;
        while at + ctx < tokens.len() {
            let trace = transformer::forward_blend(&net, &tokens[at..at + ctx], Ablate::None, alpha);
            for t in 0..ctx {
                bits += transformer::bits_at(&trace, t, tokens[at + t + 1]);
                count += 1;
            }
            at += ctx;
        }
        let h = bits / (count as f64 * BITS as f64);
        let n = transformer::positions(count);
        let j = objective(h, n, net.bytes(), net.cfg.vocab);
        // The sample, with the same seed at every alpha so the difference is the read and not the draw.
        let mut window: Vec<u16> = prompt.iter().map(|byte| *byte as u16).collect();
        let mut out = prompt.clone();
        for step in 0..sample_len {
            let start = window.len().saturating_sub(ctx);
            let trace = transformer::forward_blend(&net, &window[start..], Ablate::None, alpha);
            let next = transformer::draw(&trace.p[window.len() - start - 1], temperature, seed, step as u64);
            window.push(next as u16);
            out.push(next as u8);
        }
        println!(
            "BLEND|alpha {alpha:.2}|H {h:.6}|N {n}|J {j:.4} bits|J per position {:.6}|measured",
            j / n as f64
        );
        println!("TEXT|alpha {alpha:.2}|{}", String::from_utf8_lossy(&out).escape_debug());
    }
    ExitCode::SUCCESS
}
