//! **The laws on the new architecture, held to the binary that prints them.**
//!
//! `src/bin/onelaw.rs` prices a model whose weights are a matrix and whose data is that matrix's orbit, with no table
//! anywhere. This file is the check that the print is the claim:
//!
//! 1. **The dimension law is deleted and its record is printed.** On a lattice `rho >= lambda_1/2` confines `rho/lambda_1`
//!    to `[0.5, 0.707107]` in two dimensions; on a spectrum `rho = 1` and `lambda_1 <= 1` put `k` under `1` against a bound
//!    of at least `2`. Both readings are empty, and the binary says so and says the law is gone.
//! 2. **The model is its weights.** The store is the matrix, `n*n` bits, and the choice among the moves is `log2(M)`.
//! 3. **The same map found by two searches prices the same**: the routine's fits and their order are in neither price.
//! 4. **The state law's threshold is `price/H`**, and **the destiny law's quantity is the tail plus the cycle**, both read
//!    off the same orbit.
//! 5. **The arithmetic of the threshold holds on any two models**, not only the planted pair.

use std::process::Command;

/// One field of a measured line, by its name, up to the next `|`.
fn field(line: &str, name: &str) -> Option<String> {
    for cell in line.split('|').skip(1) {
        if let Some(rest) = cell.strip_prefix(name)
            && let Some(value) = rest.strip_prefix(' ')
        {
            return Some(value.to_string());
        }
    }
    None
}

/// The first number of a field, and a loud failure when the field is not there.
fn number(line: &str, name: &str) -> f64 {
    let raw = field(line, name).unwrap_or_else(|| panic!("no `{name}` in {line}"));
    let first = raw.split_whitespace().next().unwrap_or_else(|| panic!("`{name}` carries no value in {line}"));
    first.parse().unwrap_or_else(|_| panic!("`{name}` is not a number in {line}"))
}

/// Every line the binary prints.
fn lines() -> Vec<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_onelaw")).output().expect("onelaw runs");
    assert!(out.status.success(), "onelaw exited with {}", out.status);
    String::from_utf8(out.stdout).expect("onelaw prints utf-8").lines().map(str::to_string).collect()
}

fn tagged<'a>(lines: &'a [String], tag: &str) -> Vec<&'a str> {
    lines.iter().filter(|line| line.starts_with(&format!("{tag}|"))).map(String::as_str).collect()
}

/// **The dimension law is deleted.** The lattice record shows the ratio confined by `rho >= lambda_1/2`, the spectral
/// record shows a slack that can never close, and the binary says in two lines that both readings are empty.
#[test]
fn the_dimension_law_is_deleted_and_its_record_is_printed() {
    let lines = lines();
    let rows = tagged(&lines, "LATTICE");
    assert_eq!(rows.len(), 7, "seven lattices are printed as the record");
    for row in &rows {
        let k = number(row, "ratio k");
        let reach = number(row, "rho/lambda_1");
        let d = number(row, "d");
        assert!(reach >= 0.5 - 1e-9, "{row} has rho below half of lambda_1, which a lattice cannot");
        assert!(k <= 4.0 + 1e-9, "{row} has k above four, which rho >= lambda_1/2 forbids");
        if (d - 2.0).abs() < 1e-9 {
            assert!(reach <= std::f64::consts::FRAC_1_SQRT_2 + 1e-6, "{row} has a two-dimensional reach above the square lattice's");
        }
    }
    assert_eq!(tagged(&lines, "RECORD").len(), 1, "the record names the law once");
    assert_eq!(tagged(&lines, "EMPTY").len(), 1, "the lattice reading is printed as empty");
    assert_eq!(tagged(&lines, "CONTRADICTION").len(), 1, "the spectral reading is printed as a contradiction");
    assert_eq!(tagged(&lines, "DELETED").len(), 1, "the deletion is printed once");
    let spectral = tagged(&lines, "CONTRADICTION")[0];
    let measured = number(spectral, "largest reading");
    let smallest = number(spectral, "smallest bound");
    let times = number(spectral, "times under");
    assert!(measured < 1.0, "the spectral reading is under one: {spectral}");
    assert!(smallest >= 2.0, "the smallest bound is at least two: {spectral}");
    assert!((times - smallest / measured).abs() < 1e-3, "{spectral} does not divide its own two numbers");
    for row in tagged(&lines, "MARKOV") {
        if field(row, "the largest k over the twelve readings").is_some() {
            continue;
        }
        assert!(number(row, "k") < 1.0, "{row} has k at or above one, which a stochastic matrix cannot");
        assert!(number(row, "slack") > 1.0, "{row} has a slack under one, so the bound was in reach");
    }
}

/// **The model is its weights and the choice among moves**: `n*n` bits of matrix and `log2(M)` bits of choice, with no
/// table anywhere and the routine outside both.
#[test]
fn the_model_is_its_weights_and_the_choice_among_moves() {
    let lines = lines();
    let model = tagged(&lines, "MODEL").into_iter().next().expect("the model row is printed");
    let n = number(model, "n");
    let weights = number(model, "weights n*n");
    assert_eq!(n, 8.0, "the map is eight bits wide");
    assert_eq!(weights, 64.0, "an eight by eight matrix over GF(2) is sixty-four bits");
    let rows = tagged(&lines, "SEARCH");
    assert_eq!(rows.len(), 2, "two searches are printed");
    for row in &rows {
        assert_eq!(number(row, "store"), weights, "{row} stores something other than the weights");
        assert_eq!(number(row, "fits"), 65.0, "{row} did not walk the whole family of 64 flips and the map");
        let choice = number(row, "choice log2(65)");
        assert!((choice - 65.0f64.log2()).abs() < 1e-6, "{row} charges a choice that is not log2 of the family");
        assert!((number(row, "price") - (weights + choice)).abs() < 1e-6, "{row} prices more than store and choice");
    }
}

/// **The same map found by two searches prices the same**: the order and the number of fits are the routine and are in
/// neither price.
#[test]
fn the_same_map_found_by_two_searches_prices_the_same() {
    let lines = lines();
    let rows = tagged(&lines, "SEARCH");
    let prices: Vec<f64> = rows.iter().map(|row| number(row, "price")).collect();
    let scores: Vec<f64> = rows.iter().map(|row| number(row, "steps reproduced")).collect();
    assert!((prices[0] - prices[1]).abs() < 1e-9, "the same map priced twice: {prices:?}");
    assert_eq!(scores[0], scores[1], "the two searches reproduced a different number of steps: {scores:?}");
    assert_eq!(tagged(&lines, "VALUE").len(), 1, "the price rule is printed once");
}

/// **The state law's threshold and the destiny law's quantity**, off one orbit: `N* = price/H`, and the orbit's cost is
/// its tail plus its cycle in bits.
#[test]
fn the_threshold_is_price_over_h_and_the_destiny_is_tail_plus_cycle() {
    let lines = lines();
    let model = tagged(&lines, "MODEL").into_iter().next().expect("the model row is printed");
    let n = number(model, "n");
    let orbit = tagged(&lines, "ORBIT").into_iter().next().expect("the orbit row is printed");
    let tail = number(orbit, "tail");
    let cycle = number(orbit, "cycle");
    let steps = number(orbit, "orbit");
    let written = number(orbit, "the orbit written out with no model");
    assert_eq!(tail + cycle, steps, "the orbit is its tail plus its cycle");
    assert_eq!(written, steps * n, "the orbit written out is its steps at n bits a step");

    let row = tagged(&lines, "THRESHOLD").into_iter().next().expect("the threshold row is printed");
    let price = number(row, "Dprice");
    let h = number(row, "H");
    let closed = number(row, "N*");
    assert!((closed - price / h).abs() < 1e-6, "{row} prints an N* that is not price/H");
    assert_eq!(number(row, "orbit"), steps, "{row} prices an orbit other than the one printed");
    assert!((number(row, "pays by") - (written - price)).abs() < 1e-6, "{row} does not pay by the orbit less the price");
    assert!(steps > closed, "the planted orbit has to be past the threshold for the map to pay");

    let destiny = tagged(&lines, "DESTINY").into_iter().next().expect("the destiny row is printed");
    assert_eq!(number(destiny, "tail"), tail, "the destiny row names another tail");
    assert_eq!(number(destiny, "cycle"), cycle, "the destiny row names another cycle");
}

/// **The arithmetic of the threshold is not about the planted pair**: for any two models the order flips once, at the
/// ceiling of `Dprice/|DH|`.
#[test]
fn the_arithmetic_of_the_threshold_holds_on_any_two_models() {
    let mut state = 0x2E1F_3C4D_5A6B_7C8Du64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    for _ in 0..64 {
        // The model with the bigger price reads better: it has the lower H, and that is the only way a threshold exists.
        let big_h = 0.05 + 1.9 * next();
        let small_h = big_h + 0.01 + next();
        let small_price = 1.0 + 60.0 * next();
        let big_price = small_price + 0.5 + 20.0 * next();
        let dh = small_h - big_h;
        let dprice = big_price - small_price;
        let closed = dprice / dh;
        assert!(closed < 4_900.0, "the pair is inside the scan: N* {closed}");
        let mut flips = 0;
        let mut first = 0u64;
        for positions in 1..5_000u64 {
            let big = positions as f64 * big_h + big_price;
            let small = positions as f64 * small_h + small_price;
            if big < small {
                if flips == 0 {
                    first = positions;
                }
                flips += 1;
            }
        }
        assert!(flips > 0, "no crossover at DH {dh} and Dprice {dprice}");
        assert_eq!(first, closed.ceil() as u64, "the flip is not at the ceiling of Dprice/DH");
        assert_eq!(flips, 5_000 - first, "the order flips more than once at DH {dh} and Dprice {dprice}");
    }
}
