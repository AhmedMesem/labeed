//! **The lattice the rules live on, and the packing-covering constant read on it.**
//!
//! `lambda_1` is the length of the shortest non-zero vector of the lattice and `rho` is its covering radius, so
//! `k = lambda_1^2 / rho^2` is a packing-covering constant: how far a ball has to stretch to reach every point, against
//! the shortest step. The ambient space `{0,1}^n` under Hamming distance is not a lattice in that sense - it covers itself
//! exactly, so `rho = 0` and the ratio does not exist - so the lattice has to be the one the law actually carries.
//!
//! Two candidates are printed, both subgroups of `F_2^n`: the span of the states on the law's cycles, and the span of the
//! law's image. Both are linear, so `lambda_1` is the minimum weight of a non-zero word and `rho` is the covering radius of a
//! linear code, computed by a breadth-first walk from the lattice over the hypercube.

use std::process::ExitCode;
use labeed::knobs;
use labeed::world::Rng;

fn tables(n: usize, w: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    (0..n).map(|_| (0..(1usize << w)).map(|_| rng.below(2) as u8).collect()).collect()
}

fn step(n: usize, w: usize, tables: &[Vec<u8>], state: u16) -> u16 {
    let mut out = 0u16;
    for (bit, table) in tables.iter().enumerate() {
        let mut key = 0usize;
        for slot in 0..w {
            key |= (((state >> ((bit + slot) % n)) & 1) as usize) << slot;
        }
        out |= (table[key] as u16) << bit;
    }
    out
}

/// The span of a set of vectors over GF(2), as a basis in reduced form.
fn span(vectors: &[u16], n: usize) -> Vec<u16> {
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
        let _ = n;
    }
    basis
}

/// Every element of the lattice, from its basis.
fn elements(basis: &[u16]) -> Vec<u16> {
    let mut held = vec![0u16];
    for vector in basis {
        let mut next = held.clone();
        for old in &held {
            next.push(old ^ vector);
        }
        held = next;
    }
    held.sort_unstable();
    held.dedup();
    held
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let w = knobs::number("W", 3);
    let mut rng = Rng::new(seed);
    let even = knobs::number("EVEN", 0) == 1;
    let tables = tables(n, w, &mut rng);
    let states = 1usize << n;

    // The functional graph: which states lie on cycles, and which states the law can reach at all.
    let mut on_cycle: Vec<u16> = Vec::new();
    let mut image: Vec<u16> = Vec::new();
    for start in 0..states {
        image.push(step(n, w, &tables, start as u16));
        let mut seen: Vec<u16> = Vec::new();
        let mut state = start as u16;
        loop {
            if let Some(at) = seen.iter().position(|held| *held == state) {
                if at == 0 {
                    on_cycle.extend(seen.iter().copied());
                }
                break;
            }
            seen.push(state);
            state = step(n, w, &tables, state);
        }
    }
    on_cycle.sort_unstable();
    on_cycle.dedup();
    image.sort_unstable();
    image.dedup();

    println!(
        "WORLD|n {n}|states {states}|law window {w}|even-weight lattice asked {even}|the ambient space covers itself|rho 0|degenerate|measured"
    );
    let even_points: Vec<u16> = (0..states).map(|state| state as u16).filter(|state| state.count_ones() % 2 == 0).collect();
    let cycle_span = span(&on_cycle, n);
    let image_span = span(&image, n);
    let even_span = span(&even_points, n);
    let candidates: Vec<(&str, Vec<u16>)> = if even {
        vec![("even weight", even_span)]
    } else {
        vec![("cycle span", cycle_span), ("image span", image_span)]
    };
    for (name, basis) in candidates {
        let points = elements(&basis);
        let lambda = points.iter().filter(|point| **point != 0).map(|point| point.count_ones()).min().unwrap_or(0);
        // The covering radius: a breadth-first walk out from the lattice over the hypercube.
        let mut distance = vec![u8::MAX; states];
        let mut frontier: Vec<usize> = Vec::new();
        for point in &points {
            distance[*point as usize] = 0;
            frontier.push(*point as usize);
        }
        let mut rho = 0u8;
        while !frontier.is_empty() {
            let mut next: Vec<usize> = Vec::new();
            for state in frontier {
                for bit in 0..n {
                    let other = state ^ (1 << bit);
                    if distance[other] == u8::MAX {
                        distance[other] = distance[state] + 1;
                        rho = rho.max(distance[other]);
                        next.push(other);
                    }
                }
            }
            frontier = next;
        }
        let d = basis.len();
        let k = (lambda as f64 * lambda as f64) / (rho as f64 * rho as f64);
        let bound = 2.0 + 2.0 / d as f64;
        println!(
            "LATTICE|{name}|dim d {d}|points {}|lambda1 {lambda}|rho {rho}|k {k:.6}|2 + 2/d {bound:.6}|slack {:.6}|holds {}|measured",
            points.len(),
            bound - k,
            k <= bound
        );
        let bound_n = 2.0 + 2.0 / n as f64;
        println!(
            "LATTICE|{name}|d = n = {n}|2 + 2/d {bound_n:.6}|slack {:.6}|holds {}|measured",
            bound_n - k,
            k <= bound_n
        );
    }
    ExitCode::SUCCESS
}
