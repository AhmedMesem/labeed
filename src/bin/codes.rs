//! **Every linear code at a width, exhaustively, and the two lengths the dimension law reads on it.**
//!
//! A law that conserves a linear invariant does not fill the space: its reach is a subspace, so the lattice is a code.
//! `lambda_1` is the minimum weight of a non-zero word and `rho` is the covering radius, and the law's target is a code
//! where `lambda_1^2 / rho^2` reaches `2 + 2/d`. This enumerates **every** subspace of `F_2^n` in reduced row echelon form -
//! each subspace exactly once - so the answer to "does such a code exist" is a count, not a search.

use std::process::ExitCode;
use labeed::knobs;

/// Every increasing choice of `k` positions out of `n`.
fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut held: Vec<usize> = (0..k).collect();
    loop {
        out.push(held.clone());
        let mut at = k;
        let mut moved = false;
        while at > 0 {
            at -= 1;
            if held[at] < n - (k - at) {
                held[at] += 1;
                for later in (at + 1)..k {
                    held[later] = held[later - 1] + 1;
                }
                moved = true;
                break;
            }
        }
        if !moved {
            break;
        }
    }
    out
}

fn main() -> ExitCode {
    let n = knobs::number("N", 8);
    let want = knobs::number("WANT", 3) as u32;
    let states = 1usize << n;
    let mut weight_count = vec![0u64; n + 1];
    let mut radii: Vec<u32> = Vec::new();
    let mut with_want = 0u64;
    let mut total = 0u64;
    let mut best: Option<(Vec<u16>, u32, u32, f64)> = None;

    // Every subspace, once: a pivot set, then the free entries to the right of each row's pivot.
    for k in 1..=n {
        for pivots in combinations(n, k) {
            let mut free: Vec<(usize, usize)> = Vec::new();
            for (row, pivot) in pivots.iter().enumerate() {
                for col in (pivot + 1)..n {
                    if !pivots.contains(&col) {
                        free.push((row, col));
                    }
                }
            }
            for assignment in 0..(1u64 << free.len()) {
                let mut rows: Vec<u16> = Vec::with_capacity(k);
                for (row, pivot) in pivots.iter().enumerate() {
                    let mut held = 1u16 << pivot;
                    for (at, (r, col)) in free.iter().enumerate() {
                        if (assignment >> at) & 1 == 1 && *r == row {
                            held |= 1u16 << col;
                        }
                    }
                    rows.push(held);
                }
                total += 1;
                let mut words: Vec<u16> = vec![0];
                for row in &rows {
                    let mut next = words.clone();
                    for word in &words {
                        next.push(word ^ row);
                    }
                    words = next;
                }
                let mut minimum = u32::MAX;
                for word in &words {
                    if *word != 0 {
                        minimum = minimum.min(word.count_ones());
                    }
                }
                weight_count[minimum as usize] += 1;
                if minimum == want {
                    with_want += 1;
                    // The covering radius: the farthest state from the code.
                    let mut rho = 0u32;
                    for state in 0..states {
                        let mut nearest = u32::MAX;
                        for word in &words {
                            nearest = nearest.min((state as u16 ^ word).count_ones());
                        }
                        rho = rho.max(nearest);
                    }
                    radii.push(rho);
                    let kk = (minimum as f64 * minimum as f64) / (rho as f64 * rho as f64);
                    if best.as_ref().map(|(_, _, _, held)| kk > *held).unwrap_or(true) {
                        best = Some((rows.clone(), minimum, rho, kk));
                    }
                }
            }
        }
    }

    println!("CODES|n {n}|subspaces {total}|enumerated exactly once|measured");
    for (weight, count) in weight_count.iter().enumerate().skip(1) {
        println!("WEIGHT|minimum {weight}|codes {count}|measured");
    }
    radii.sort_unstable();
    radii.dedup();
    let target = 2.0 + 2.0 / n as f64;
    println!(
        "PAIRS|minimum {want}|codes {with_want}|covering radii {:?}|measured",
        radii
    );
    println!(
        "TARGET|2 + 2/d at d = n = {n} = {target:.6}|minimum {want} needs rho = {:.6}|measured",
        ((want * want) as f64 / target).sqrt()
    );
    match best {
        Some((rows, minimum, rho, kk)) => {
            println!(
                "BEST|lambda1 {minimum}|rho {rho}|k {kk:.6}|bound {target:.6}|slack {:.6}|holds {}|measured",
                target - kk,
                kk <= target
            );
            println!(
                "BASIS|{}|a code reaching it",
                rows.iter().map(|row| format!("{row:08b}")).collect::<Vec<String>>().join(" ")
            );
        }
        None => println!("BEST|no code with minimum weight {want}|measured"),
    }
    ExitCode::SUCCESS
}
