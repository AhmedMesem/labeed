//! **The composition's two claims, each on a real run of the binary.**
//!
//! 1. **Where a bit needs a third input that another output already carries, the chained wiring is the cheaper shape.**
//!    The flat wiring cannot read that bit at all and prices it at a coin; the chained one reads it exactly.
//! 2. **Where every bit reads two context bits, the chain is refused, and the refusal is exact**: the same `H`, and a `J`
//!    higher by the store the wider state adds and the selection the wider candidate set costs. A shape that pays nothing
//!    is not a shape the price keeps.
//!
//! Both are read off `J = H*N + 8V + log2 M`, the tree's own objective, on a held-out walk of the same law.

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

/// The arms of one world, by the arm's own name.
fn arms(text: &str, kind: &str) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() < 3 || parts[0] != "ARM" || parts[1] != kind {
            continue;
        }
        out.insert(parts[2].to_string(), cells(line));
    }
    out
}

fn verdict(text: &str, kind: &str) -> BTreeMap<String, String> {
    for line in text.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() > 1 && parts[0] == "VERDICT" && parts[1] == kind {
            return cells(line);
        }
    }
    panic!("the run printed no verdict for {kind}")
}

fn number(cells: &BTreeMap<String, String>, key: &str) -> f64 {
    cells
        .get(key)
        .unwrap_or_else(|| panic!("the line carries no {key}: {cells:?}"))
        .parse()
        .unwrap_or_else(|_| panic!("{key} is not a number: {cells:?}"))
}

fn run() -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_chain"))
        .env("CHARS", "1500")
        .env("SEED", "11")
        .env("NOISE", "0.02")
        .output()
        .expect("the run");
    assert_eq!(out.status.code(), Some(0), "the run comes back zero");
    String::from_utf8(out.stdout).expect("the run prints text")
}

#[test]
fn the_chain_wins_where_a_bit_needs_a_third_input() {
    let text = run();
    let chainable = arms(&text, "chainable");
    let flat = &chainable["flat"];
    let chain = &chainable["chain"];
    assert!(
        number(chain, "J") < number(flat, "J"),
        "the chained wiring is under the flat one where the third input exists: {chain:?} against {flat:?}"
    );
    assert!(
        number(chain, "H") < number(flat, "H"),
        "and it is under it because it reads the bit, not because it is written down cheaper: {chain:?} against {flat:?}"
    );
    let line = verdict(&text, "chainable");
    assert_eq!(line["the chain wins"], "true");
    assert!(
        line.contains_key("the chain pays from N"),
        "the verdict carries the N the chain pays from: {line:?}"
    );
}

#[test]
fn the_chain_is_refused_where_two_inputs_are_enough() {
    let text = run();
    let plain = arms(&text, "plain");
    let flat = &plain["flat"];
    let chain = &plain["chain"];
    assert!(
        number(chain, "J") > number(flat, "J"),
        "the chain is refused where it saves nothing: {chain:?} against {flat:?}"
    );
    assert_eq!(
        number(chain, "H"),
        number(flat, "H"),
        "and the refusal is exact: the same prediction cost, and only the store differs: {chain:?} against {flat:?}"
    );
    assert_eq!(verdict(&text, "plain")["the chain wins"], "false");
}
