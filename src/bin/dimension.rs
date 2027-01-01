//! **The dimension of the world, read off the operator rather than the words.**
//!
//! The world is `n` bits with a law and noise, so its transition operator `P` is a stochastic matrix on the `2^n` states.
//! `P` is irreducible and aperiodic, so its spectral radius is `1` and the only eigenvalue on the unit circle is `1`. The
//! number the dimension law asks for is `k = lambda_1^2 / rho^2`, with `rho` the spectral radius and `lambda_1` the largest
//! eigenvalue other than the stationary one, and the bound is `k <= 2 + 2/d`.
//!
//! `d` is printed twice, because the two readings are different numbers: `d = n`, the bits of the space, and `d` from the
//! law's own shape, `mu + dim_F(C)`, which is the quantity this world already computes.

use std::process::ExitCode;
use labeed::knobs;
use labeed::world::Rng;

/// The window law: each bit reads the `w` bits starting at itself, around the ring.
fn tables(n: usize, w: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    (0..n)
        .map(|_| (0..(1usize << w)).map(|_| rng.below(2) as u8).collect())
        .collect()
}

fn step(n: usize, w: usize, tables: &[Vec<u8>], state: u16) -> u16 {
    let mut out = 0u16;
    for (bit, table) in tables.iter().enumerate() {
        let mut key = 0usize;
        for slot in 0..w {
            let at = (bit + slot) % n;
            key |= (((state >> at) & 1) as usize) << slot;
        }
        out |= (table[key] as u16) << bit;
    }
    out
}

/// The functional graph's transient and cycle span, so `d` has a second reading that comes from the law.
fn shape(n: usize, w: usize, tables: &[Vec<u8>]) -> (usize, usize, usize) {
    let mut mu = 0usize;
    let mut on_cycle: Vec<u16> = Vec::new();
    for start in 0..(1u32 << n) {
        let mut seen: Vec<u16> = Vec::new();
        let mut state = start as u16;
        loop {
            if let Some(at) = seen.iter().position(|held| *held == state) {
                mu = mu.max(at);
                if at == 0 {
                    on_cycle.extend(seen.iter().copied());
                }
                break;
            }
            seen.push(state);
            state = step(n, w, tables, state);
        }
    }
    on_cycle.sort_unstable();
    on_cycle.dedup();
    let rank = rank(&on_cycle);
    (mu, on_cycle.len(), rank)
}

/// **The rank of the cycle's states over GF(2)**, which is the `dim_F(C)` the bound is written in. The number of states on
/// the cycles is not that rank: the cycle of this law carries `4096`-scale sets of states that span a much smaller space,
/// and a bound computed on the count reads a larger `d` than the law has. The elimination is the same one `lattice` does
/// on the same set, so the two measurements of one law agree.
fn rank(vectors: &[u16]) -> usize {
    let mut basis: Vec<u16> = Vec::new();
    for vector in vectors {
        let mut held = *vector;
        for other in &basis {
            let lead = 15 - other.leading_zeros();
            if (held >> lead) & 1 == 1 {
                held ^= other;
            }
        }
        if held != 0 {
            basis.push(held);
        }
    }
    basis.len()
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let w = knobs::number("W", 3);
    let noise = knobs::real("NOISE", 0.125);
    let mut rng = Rng::new(seed);
    let tables = tables(n, w, &mut rng);
    let states = 1usize << n;
    let law = |state: u16| step(n, w, &tables, state);

    // One step of `P` on a vector: the law, and a flipped bit with the noise's rate.
    let push = |from: &[f64], into: &mut [f64]| {
        for value in into.iter_mut() {
            *value = 0.0;
        }
        for (state, mass) in from.iter().enumerate() {
            if *mass == 0.0 {
                continue;
            }
            let base = law(state as u16) as usize;
            into[base] += mass * (1.0 - noise);
            for bit in 0..n {
                into[base ^ (1 << bit)] += mass * noise / n as f64;
            }
        }
    };

    // The stationary distribution, and then the largest eigenvalue off it.
    let mut pi = vec![1.0 / states as f64; states];
    let mut next = vec![0.0; states];
    for _ in 0..600 {
        push(&pi, &mut next);
        std::mem::swap(&mut pi, &mut next);
    }
    let rho = pi.iter().sum::<f64>();
    let mut held = pi.clone();
    let mut moved = vec![0.0; states];
    let mut lambda = 0.0;
    for _ in 0..600 {
        push(&held, &mut moved);
        let overlap: f64 = moved.iter().zip(&pi).map(|(a, b)| a * b).sum();
        for (value, p) in moved.iter_mut().zip(&pi) {
            *value -= overlap * p;
        }
        let norm = moved.iter().map(|v| v * v).sum::<f64>().sqrt();
        let was = held.iter().map(|v| v * v).sum::<f64>().sqrt();
        lambda = norm / was;
        for (value, m) in held.iter_mut().zip(&moved) {
            *value = m / norm;
        }
    }

    let (mu, cycle_states, cycle_rank) = shape(n, w, &tables);
    let dim_shape = mu + cycle_rank;
    let k = lambda * lambda / (rho * rho);
    println!("WORLD|n {n}|states {states}|law window {w}|noise rate {noise}|measured");
    println!("SPECTRUM|rho {rho:.6}|lambda1 {lambda:.6}|k = lambda1^2/rho^2 {k:.6}|measured");
    println!(
        "DIMENSION|d = n = {n}|bound 2 + 2/d {:.6}|slack {:.6}|holds {}|measured",
        2.0 + 2.0 / n as f64,
        2.0 + 2.0 / n as f64 - k,
        k <= 2.0 + 2.0 / n as f64
    );
    println!(
        "DIMENSION|d = mu + dim_F(C) = {dim_shape}|mu {mu}|cycle states {cycle_states}|cycle rank {cycle_rank}|bound 2 + 2/d {:.6}|holds {}|measured",
        2.0 + 2.0 / dim_shape as f64,
        k <= 2.0 + 2.0 / dim_shape as f64
    );
    ExitCode::SUCCESS
}
