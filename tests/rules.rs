//! **The growth's own numbers, on `mixed` and not on the binary that left.**
//!
//! This file tested `src/bin/rules.rs` until 1 January: the assertions were cells of a binary that has since been deleted,
//! so the new growth - `mixed`, the one the next measurement is built on - had no test and the file that said "the
//! growth's test" was reading a different program. It runs `mixed` now, and every assertion below is a cell of `mixed`'s
//! own output.
//!
//! Each test fails on the distortion it covers: the growth adding a rule it should not, the price of the order going back
//! to `m·log2 m`, and a bit with no rule being charged.

use std::collections::BTreeMap;
use std::process::Command;

fn cells(line: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for cell in line.split('|').skip(1) {
        if let Some((key, value)) = cell.rsplit_once(' ') {
            map.insert(key.to_string(), value.to_string());
        }
    }
    map
}

fn run() -> (BTreeMap<String, BTreeMap<String, String>>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mixed"))
        .env("SEED", "11")
        .env("N", "12")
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
    (lines, text)
}

#[test]
fn the_growth_stops_at_one_rule_because_the_second_does_not_pay() {
    let (lines, _) = run();
    let search = &lines["SEARCH"];
    assert_eq!(search["rules"], "1", "the growth keeps the one rule that pays: {search:?}");
    assert_eq!(search["J"], "1564", "and comes in at the price that rule is worth: {search:?}");
    // **The growth is not the search over rule sets.** The planted world is two rules and this one finds one: the line
    // that says so is the result, and a run that started finding two would fail here rather than pass quietly.
    let verdict = &lines["VERDICT"];
    assert_eq!(verdict["same rules"], "false", "one rule is not the planted pair: {verdict:?}");
}

#[test]
fn the_order_costs_log2_of_the_factorial_and_not_m_log2_m() {
    let (lines, _) = run();
    // `m = 2` rules in an order are one of `2! = 2` sequences, which is `1` bit. `m·log2 m` charged `2`, so the planted
    // law read `60` bits instead of `59` and the price of the order was the difference between two prices and not
    // between two laws.
    let truth = &lines["TRUTH"];
    assert_eq!(truth["bits"], "59", "the planted pair is two rules and one order: {truth:?}");
    assert_eq!(truth["rules"], "2", "the planted sublaw structure is two rules: {truth:?}");
}

#[test]
fn a_bit_no_rule_covers_costs_nothing_and_the_line_says_so() {
    let (lines, text) = run();
    assert!(text.contains("they cost 0 bits"), "a bit with no rule is stated and not charged: {text}");
    let verdict = &lines["VERDICT"];
    assert_eq!(verdict["below memorize"], "true", "the growth is under a trajectory written down: {verdict:?}");
}
