//! **The dimension law, asked to set the attention's scale.** `k = λ1²/ρ²`, and `k ≤ 2 + 2/d`.
//!
//! The tree withdrew this law once because no member of its class could be against it. The way it earns a
//! place back is by moving a number, and the only number it can move is the softmax's scale: the tree uses
//! `1/√dk` and the law would use whatever scale puts `k` at its bound. This run measures the two against each
//! other on a trained checkpoint, head by head, position by position, and prints the ratio - because if the
//! scale the law picks is the scale the tree already uses, the law is a definition again and the run says so.
//!
//! **How the scale follows from the bound.** The scores are `S = q·k`, `λ1(S)` is the matrix's spectral norm,
//! and `ρ` is the spread of the keys being attended, which does not depend on the scale. Scaling the scores by
//! `s` scales `λ1` by `s` and leaves `ρ` alone, so `k(s) = s²·k(1)` and the scale that puts `k` at the bound
//! `2 + 2/d` is `s = sqrt((2 + 2/d) / k(1))`. The tree's scale is `1/√dk`; the ratio of the two is the whole
//! measurement.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Net};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

/// The spectral norm of a square matrix, by power iteration on `SᵀS`: the largest singular value is the square
/// root of the largest eigenvalue of that product, and ten iterations of a power method find it for a matrix
/// this size to more digits than the line prints.
fn spectral_norm(s: &[Vec<f64>]) -> f64 {
    let n = s.len();
    if n == 0 {
        return 0.0;
    }
    let mut v = vec![1.0 / (n as f64).sqrt(); n];
    let mut sigma = 0.0;
    for _ in 0..12 {
        let mut w = vec![0.0; n];
        for row in s.iter() {
            let mut dot = 0.0;
            for j in 0..n {
                dot += row[j] * v[j];
            }
            for j in 0..n {
                w[j] += dot * row[j];
            }
        }
        sigma = w.iter().map(|value| value * value).sum::<f64>().sqrt();
        if sigma == 0.0 {
            return 0.0;
        }
        for j in 0..n {
            v[j] = w[j] / sigma;
        }
    }
    sigma.sqrt()
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-curve.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let cap: usize = env_number("CAP", 2_048);
    let held = read(&held_path);
    let text = &held[..cap.min(held.len())];
    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let cfg = net.cfg;
    let ctx = cfg.ctx;
    let dk = cfg.dk();
    let scale_fixed = 1.0 / (dk as f64).sqrt();
    let bound = 2.0 + 2.0 / cfg.d as f64;
    let tokens = Tokenizer.encode(text);
    println!(
        "CONFIG|checkpoint {load}|step {step}|d {}|layers {}|heads {}|dk {dk}|ctx {ctx}|text {held_path}|slice {}|bound {bound:.6}|scale fixed {scale_fixed:.6}|measured",
        cfg.d,
        cfg.layers,
        cfg.heads,
        text.len()
    );

    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); cfg.layers * cfg.heads];
    let mut at = 0usize;
    while at + ctx < tokens.len() {
        let trace = transformer::forward_with(&net, &tokens[at..at + ctx], Ablate::None);
        for (layer, layer_trace) in trace.layers.iter().enumerate() {
            for head in 0..cfg.heads {
                // The head's queries and keys, straight off the projection the forward already computed.
                let key = |s: usize| -> Vec<f64> {
                    let row = &layer_trace.qkv[s];
                    row[cfg.d + head * dk..cfg.d + (head + 1) * dk].to_vec()
                };
                let query = |t: usize| -> Vec<f64> {
                    let row = &layer_trace.qkv[t];
                    row[head * dk..(head + 1) * dk].to_vec()
                };
                // The spread of the keys: the mean squared distance of a key from the mean key.
                let mut mean = vec![0.0; dk];
                for s in 0..ctx {
                    let ks = key(s);
                    for i in 0..dk {
                        mean[i] += ks[i];
                    }
                }
                for value in mean.iter_mut() {
                    *value /= ctx as f64;
                }
                let mut spread = 0.0;
                for s in 0..ctx {
                    let ks = key(s);
                    for i in 0..dk {
                        spread += (ks[i] - mean[i]) * (ks[i] - mean[i]);
                    }
                }
                let rho = (spread / (ctx * dk) as f64).sqrt();
                if rho == 0.0 {
                    continue;
                }
                // The raw scores of the whole window at scale one, then their spectral norm.
                let mut scores = vec![vec![0.0; ctx]; ctx];
                for (t, row) in scores.iter_mut().enumerate() {
                    let qt = query(t);
                    for (s, cell) in row.iter_mut().enumerate().take(t + 1) {
                        let ks = key(s);
                        let mut dot = 0.0;
                        for i in 0..dk {
                            dot += qt[i] * ks[i];
                        }
                        *cell = dot;
                    }
                }
                let lambda = spectral_norm(&scores);
                let k = lambda * lambda / (rho * rho);
                if !k.is_finite() || k <= 0.0 {
                    continue;
                }
                let scale_law = (bound / k).sqrt();
                samples[layer * cfg.heads + head].push(scale_law);
            }
        }
        at += ctx;
    }

    for (id, values) in samples.iter().enumerate() {
        if values.is_empty() {
            continue;
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let ratio = mean / scale_fixed;
        let far = values.iter().filter(|value| (**value / scale_fixed - 1.0).abs() > 0.10).count();
        println!(
            "HEAD|layer {}|head {}|positions {}|scale law {mean:.6}|scale fixed {scale_fixed:.6}|ratio {ratio:.4}|beyond ten per cent {}|{:.4}|measured",
            id / cfg.heads,
            id % cfg.heads,
            values.len(),
            far,
            far as f64 / values.len() as f64,
        );
    }
    let all: Vec<f64> = samples.iter().flatten().copied().collect();
    if all.is_empty() {
        println!("VERDICT|no head produced a scale|measured");
        return ExitCode::SUCCESS;
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    println!(
        "ALL|positions {}|scale law {mean:.6}|scale fixed {scale_fixed:.6}|ratio {:.4}|measured",
        all.len(),
        mean / scale_fixed
    );
    println!(
        "VERDICT|{}|measured",
        if (mean / scale_fixed - 1.0).abs() < 0.10 {
            "the law's scale is the tree's scale: the law moves nothing here"
        } else {
            "the law picks a different scale and the difference is worth a training comparison"
        }
    );
    ExitCode::SUCCESS
}
