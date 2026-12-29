//! **The two rates the work term is priced with, measured on one machine with one bench.**
//!
//! `J` charges a MAC at `c` bits and, with the byte term, charges a byte at `c·ρ` where `ρ` is the rate of multiply-adds
//! over the rate of bytes read on the same machine. The two numbers are a property of the machine and not of the model, so
//! they are measured here rather than quoted: the arithmetic is the same dot product the model's matrices are read with,
//! and the bytes are one sequential scan of a buffer the size of the weights.
//!
//! No second is printed and none is used in a decision: the rates are a ratio, and the ratio is what the term carries.

use std::hint::black_box;
use std::time::Instant;

/// **Multiply-adds per second**, over the same shape the model's matrices have: rows of `d` and a matrix of `rows` of them.
fn macs(d: usize, rows: usize, rounds: usize) -> f64 {
    let weights: Vec<f64> = (0..rows * d).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let vector: Vec<f64> = (0..d).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let began = Instant::now();
    let mut carried = 0.0f64;
    for _ in 0..rounds {
        for row in 0..rows {
            let mut sum = 0.0f64;
            for k in 0..d {
                sum += weights[row * d + k] * vector[k];
            }
            carried += sum;
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(carried);
    (rounds as f64 * rows as f64 * d as f64) / seconds
}

/// **Bytes per second**, over one sequential scan of a buffer, which is how a matrix is read when it is too large to stay
/// in a cache and is read once per symbol.
fn bytes(size: usize, rounds: usize) -> f64 {
    let buffer: Vec<u8> = (0..size).map(|at| (at % 251) as u8).collect();
    let began = Instant::now();
    let mut carried = 0u64;
    for _ in 0..rounds {
        for byte in &buffer {
            carried = carried.wrapping_add(*byte as u64);
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(carried);
    (rounds as f64 * size as f64) / seconds
}

fn main() {
    let d: usize = std::env::var("D").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let size: usize = std::env::var("BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(44_432);
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let repeats: usize = std::env::var("REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let mut mac_rates = Vec::new();
    let mut byte_rates = Vec::new();
    for round in 0..repeats {
        let mac = macs(d, 128, rounds);
        let byte = bytes(size, rounds);
        println!("BENCH|round {round}|mac per second {mac:.0}|bytes per second {byte:.0}|rho {:.4}|measured", mac / byte);
        mac_rates.push(mac);
        byte_rates.push(byte);
    }
    let mean = |values: &Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
    let spread = |values: &Vec<f64>| {
        let m = mean(values);
        (values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (values.len() as f64 - 1.0)).sqrt()
    };
    let (mac, byte) = (mean(&mac_rates), mean(&byte_rates));
    println!(
        "RHO|mac per second {mac:.0} +- {:.0}|bytes per second {byte:.0} +- {:.0}|rho {:.4} +- {:.4}|buffer {size} bytes|measured",
        spread(&mac_rates),
        spread(&byte_rates),
        mac / byte,
        (spread(&mac_rates) / mac + spread(&byte_rates) / byte) * (mac / byte)
    );
}
