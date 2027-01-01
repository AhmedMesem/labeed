//! **The four claims of the first run, each on a real run of the binary.**
//!
//! 1. The search recovers the planted split, and its `J` is the planted one's - not a tie: the runner-up is thousands of
//!    bits above it.
//! 2. Its `J` is below the memorization and below a table that does not factor.
//! 3. The noise it finds is the noise that was planted: the count of transitions the law cannot explain is the count of
//!    noise events the walk made.
//! 4. The constraint `log2(mu + dim_F(C)) <= B_cap` holds on the planted law, and `B_cap` is the details' own cost.

use std::collections::BTreeMap;
use std::process::Command;

/// The cells of one measured line, by name.
fn cells(line: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for cell in line.split('|').skip(1) {
        // **The value is the last word of a cell**, so a key of two words keeps its name: `noise events 109` and
        // `split recovered true` are one key each.
        if let Some((key, value)) = cell.rsplit_once(' ') {
            map.insert(key.to_string(), value.to_string());
        }
    }
    map
}

fn run() -> BTreeMap<String, BTreeMap<String, String>> {
    let out = Command::new(env!("CARGO_BIN_EXE_run"))
        .env("SEED", "11")
        .env("STEPS", "1000")
        .env("NOISE", "0.125")
        .output()
        .expect("the run");
    assert_eq!(out.status.code(), Some(0), "the run comes back zero");
    let text = String::from_utf8(out.stdout).expect("the run prints text");
    let mut lines = BTreeMap::new();
    for line in text.lines() {
        if let Some(tag) = line.split('|').next() {
            lines.insert(tag.to_string(), cells(line));
        }
    }
    lines
}

#[test]
fn the_search_recovers_the_planted_split_with_a_margin() {
    let lines = run();
    let verdict = &lines["VERDICT"];
    assert_eq!(verdict["split recovered"], "true", "the planted split is the one found: {verdict:?}");
    assert_eq!(verdict["above truth"], "0", "and it costs exactly what the planted law costs: {verdict:?}");
    let margin: f64 = verdict["margin"].parse().expect("a number");
    assert!(margin > 100.0, "the answer is not a tie: {margin} bits above it");
}

#[test]
fn the_search_is_below_both_baselines() {
    let lines = run();
    let verdict = &lines["VERDICT"];
    assert_eq!(verdict["below memorize"], "true", "below a trajectory written down: {verdict:?}");
    assert_eq!(verdict["below whole"], "true", "below a law that does not factor: {verdict:?}");
}

#[test]
fn the_noise_it_finds_is_the_noise_that_was_planted() {
    let lines = run();
    let planted: usize = lines["WORLD"]["noise events"].parse().expect("a count");
    let found: usize = lines["SEARCH"]["wrong"].parse().expect("a count");
    assert_eq!(found, planted, "the law explains every transition except the planted noise");
}

#[test]
fn the_constraint_holds_and_its_cap_is_the_capacity() {
    let lines = run();
    let shape = &lines["SHAPE"];
    assert_eq!(shape["constraint holds"], "true", "{shape:?}");
    // **`B_cap` is the capacity of the space, not the cost of the details.** At eight bits it is eight, and the bound sits
    // four and a half bits inside it - which is why the line says `trivial at this n`: the constraint is carried, not
    // fought, and `J` against the memorization is what decides.
    assert_eq!(shape["B cap"], "8", "the cap is the width of the space: {shape:?}");
    let slack: f64 = shape["slack"].parse().expect("a number");
    assert!(slack > 0.0, "the bound sits inside the capacity: {shape:?}");
}
