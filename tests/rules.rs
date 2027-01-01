//! **The growth's three claims, each on a real run.**
//!
//! 1. The growth finds the planted window and stops there: the wider window costs more than the corrections it saves.
//! 2. Its `J` is the planted rules' own - and it is below the memorization.
//! 3. The law it reports is two rules, which is the sublaw structure that was planted: the same table on the even bits and
//!    on the odd ones.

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

fn run(n: &str) -> (BTreeMap<String, BTreeMap<String, String>>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rules"))
        .env("SEED", "11")
        .env("N", n)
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
fn the_growth_finds_the_planted_window_and_stops() {
    let (lines, text) = run("12");
    let search = &lines["SEARCH"];
    assert_eq!(search["window"], "3", "the planted window is the one it keeps: {search:?}");
    let verdict = &lines["VERDICT"];
    assert_eq!(verdict["window recovered"], "true", "{verdict:?}");
    // The wider window is in the path and is not the one it kept: the extra bits cost more than they save.
    assert!(text.contains("w4:"), "the wider window was tried: {text}");
}

#[test]
fn its_j_is_the_planted_rules_and_below_the_memorization() {
    let (lines, _) = run("12");
    let verdict = &lines["VERDICT"];
    assert_eq!(verdict["above truth"], "0", "the growth lands on the planted rules: {verdict:?}");
    assert_eq!(verdict["below memorize"], "true", "and below a trajectory written down: {verdict:?}");
}

#[test]
fn the_law_it_reports_is_two_rules() {
    let (lines, _) = run("12");
    let search = &lines["SEARCH"];
    assert_eq!(search["rules"], "2", "the planted sublaw structure is two rules: {search:?}");
}
