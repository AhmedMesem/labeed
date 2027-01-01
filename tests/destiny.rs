//! **The destiny law has no orbit on this model, and the binary says so.**
//!
//! `src/bin/destiny.rs` walks every action the planner offers and looks for a repeat. This file holds the print:
//!
//! 1. **Every action is a translation**, so none of them returns to a state it has been in: `run` adds or takes away a
//!    constant from one variable.
//! 2. **No orbit exists**, so the law's tail and cycle are undefined here and it prices nothing - the prediction written
//!    before the run was zero orbits, and it held.

use std::process::Command;

use labeed::net::{run, Action, VARS};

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

fn number(line: &str, name: &str) -> f64 {
    let raw = field(line, name).unwrap_or_else(|| panic!("no `{name}` in {line}"));
    let first = raw.split_whitespace().next().unwrap_or_else(|| panic!("`{name}` carries no value in {line}"));
    first.parse().unwrap_or_else(|_| panic!("`{name}` is not a number in {line}"))
}

fn lines() -> Vec<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_destiny")).output().expect("destiny runs");
    assert!(out.status.success(), "destiny exited with {}", out.status);
    String::from_utf8(out.stdout).expect("destiny prints utf-8").lines().map(str::to_string).collect()
}

fn tagged<'a>(lines: &'a [String], tag: &str) -> Vec<&'a str> {
    lines.iter().filter(|line| line.starts_with(&format!("{tag}|"))).map(String::as_str).collect()
}

/// **No action returns**, so no orbit exists and the law has nothing to price on this model.
#[test]
fn no_action_returns_so_the_law_has_no_instance() {
    let lines = lines();
    let actions = tagged(&lines, "ACTIONS").into_iter().next().expect("the actions row is printed");
    let count: f64 = actions
        .split('|')
        .nth(1)
        .and_then(|cell| cell.split_whitespace().next())
        .and_then(|first| first.parse().ok())
        .unwrap_or_else(|| panic!("the actions row carries no count: {actions}"));
    assert_eq!(count, 24.0, "four variables, two directions, three step counts");
    let orbits = tagged(&lines, "ORBITS").into_iter().next().expect("the orbits row is printed");
    assert_eq!(number(orbits, "orbits that repeat"), 0.0, "an action repeated within the walk: {orbits}");
    assert_eq!(number(orbits, "walked"), 10_000.0, "the walk is ten thousand steps: {orbits}");
    assert_eq!(tagged(&lines, "REPEAT").len(), 0, "a repeat row is printed for an action that repeats");
    let verdict = tagged(&lines, "VERDICT").into_iter().next().expect("the verdict row is printed");
    assert!(
        field(verdict, "the prediction was zero orbits:").as_deref() == Some("true"),
        "the prediction written before the run did not hold: {verdict}"
    );
    assert!(tagged(&lines, "REACH").len() == 1, "the reach of the law is not stated once");
}

/// **A translation does not return**, checked here without the binary: `run` adds a constant to one variable, so a state
/// and its successor differ in that variable by `times` and can never be equal.
#[test]
fn a_translation_does_not_return() {
    let start = [1i64, 2, 3, 4];
    for var in 0..VARS {
        for times in 1..=3i64 {
            let up = run(&[Action::new(var, true, times)], &start);
            let down = run(&[Action::new(var, false, times)], &start);
            assert_eq!(up[var], start[var] + times, "up does not add times to its own variable");
            assert_eq!(down[var], start[var] - times, "down does not take times from its own variable");
            for other in 0..VARS {
                if other != var {
                    assert_eq!(up[other], start[other], "up moved a variable it does not own");
                }
            }
            assert_ne!(up, start, "a step of {times} on var {var} returned to its own state");
        }
    }
}
