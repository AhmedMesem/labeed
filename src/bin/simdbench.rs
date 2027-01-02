//! **What the vector path buys, in wall time.** The bits do not move - `H`, `V`, `J` are the model's and this is
//! the arithmetic a quantised read would use - so the only number here is time, and the only claim is that the
//! two paths return the same integer.
//!
//! The shapes are the ones the tree would use: a `d = 64` row against a column, a `4·d²` row, and the whole
//! store's weight count, so the answer is a throughput at the sizes that matter rather than at a length chosen
//! to make the vector path look good.

use std::process::ExitCode;
use std::time::Instant;

use labeed::simd::{dot, dot_i8, vector_path};

fn draw(seed: u64, len: usize) -> Vec<i8> {
    (0..len).map(|at| (labeed::latent::splitmix64(seed, at as u64) >> 33) as i8).collect()
}

fn main() -> ExitCode {
    let d: usize = std::env::var("D").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let values: usize = std::env::var("VALUES").ok().and_then(|v| v.parse().ok()).unwrap_or(120_576);
    let repeats: usize = std::env::var("REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    println!("CONFIG|d {d}|values {values}|repeats {repeats}|vector path {}|measured", vector_path());

    for len in [d, 4 * d * d, values] {
        let a = draw(31, len);
        let b = draw(32, len);
        let want = dot_i8(&a, &b);
        let got = dot(&a, &b);
        if want != got {
            eprintln!("the two paths disagree at length {len}: {want} against {got}");
            return ExitCode::FAILURE;
        }

        let start = Instant::now();
        let mut sum = 0i32;
        for _ in 0..repeats {
            sum = sum.wrapping_add(dot_i8(&a, &b));
        }
        let scalar = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut sum_vector = 0i32;
        for _ in 0..repeats {
            sum_vector = sum_vector.wrapping_add(dot(&a, &b));
        }
        let vector = start.elapsed().as_secs_f64();
        if sum != sum_vector {
            eprintln!("the two loops disagree at length {len}");
            return ExitCode::FAILURE;
        }
        println!(
            "DOT|length {len}|repeats {repeats}|scalar {:.6} s|vector {:.6} s|ratio {:.3}|same integer {want}|measured",
            scalar,
            vector,
            scalar / vector
        );
    }
    ExitCode::SUCCESS
}
