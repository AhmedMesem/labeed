//! **A change is judged on two grounds, or it is not judged.**
//!
//! `J` is one function read twice: on the text the fit read and on a held-out text from the same source. One number cannot
//! tell a rule that reads the data better from a rule that memorized it, so the gate takes both and accepts only when both
//! fall - each read pessimistically, with its own `σ`, because a change whose whole improvement is inside its own error is a
//! measurement that has not been made.
//!
//! Five claims, each on a real run of the binary:
//!
//! 1. A change that carries one ground's number is `no-number-ask`, and never `accepted`.
//! 2. A change that pays on the data and costs on the question is refused, and the line names `ask` as the ground.
//! 3. A change that pays on both is accepted.
//! 4. The store is charged on both grounds: a change that lowers the price a little and grows the store a lot is refused on
//!    each, with the `weights` term named as the one that decided it.
//! 5. The queue is ordered by the ground that binds: a large gain on the data and a loss on the question ranks below a small
//!    gain on both.

use std::collections::BTreeMap;
use std::process::Command;

/// **One cell of a measured line.** A line is `TAG|key value|key value|...`, and a key is one word or two: `dJ ask` and
/// `worst ask` are keys, and a reader that split on the first space would file them under `dJ` and `worst`.
fn cells(line: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for cell in line.split('|').skip(1) {
        let mut words = cell.splitn(3, ' ');
        let Some(first) = words.next() else { continue };
        let second = words.next();
        let rest = words.next();
        match (second, rest) {
            (Some(second), Some(rest)) if second.chars().next().is_some_and(|c| c.is_alphabetic()) => {
                map.insert(format!("{first}_{second}"), rest.to_string());
            }
            (Some(second), None) => {
                map.insert(first.to_string(), second.to_string());
            }
            _ => {}
        }
    }
    map
}

/// One call of the gate, with the two grounds' numbers. `ask` is the second ground, and it is absent when the caller is
/// making the claim that a change with one number is refused.
fn gate(n: &str, dh: &str, sigma: &str, dv: &str, ask: Option<(&str, &str, &str)>) -> BTreeMap<String, String> {
    gate_with(n, dh, sigma, dv, ask, "at=1000")
}

/// The same call, with the shape of the arm named: `checked` is what a change to `ΔV` needs before its numbers are read.
fn gate_with(n: &str, dh: &str, sigma: &str, dv: &str, ask: Option<(&str, &str, &str)>, shape: &str) -> BTreeMap<String, String> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gate"));
    command
        .env("N", n)
        .env("DH", dh)
        .env("SIGMA", sigma)
        .env("DV", dv)
        .env("SHAPE", shape)
        .env("FLOORS", "1000:0.001")
        .env_remove("CHANGES")
        .env_remove("DH_ASK")
        .env_remove("SIGMA_ASK")
        .env_remove("N_ASK");
    if let Some((dh, sigma, n)) = ask {
        command.env("DH_ASK", dh).env("SIGMA_ASK", sigma).env("N_ASK", n);
    }
    let out = command.output().expect("the gate runs");
    let text = String::from_utf8(out.stdout).expect("the gate prints text");
    let line = text.lines().next().expect("one line").to_string();
    assert_eq!(out.status.code(), Some(0), "the gate answers, it does not fail: {line}");
    cells(&line)
}

#[test]
fn a_change_with_one_ground_is_not_a_decision() {
    let line = gate("1000", "-0.01", "0.002", "0", None);
    assert_eq!(line["verdict"], "no-number-ask", "one number is not a decision: {line:?}");
    assert_eq!(line["dJ_ask"], "-", "a ground that was not measured has no number: {line:?}");
}

#[test]
fn a_gain_on_the_data_paid_for_on_the_question_is_refused() {
    let line = gate("1000", "-0.01", "0.002", "0", Some(("0.01", "0.002", "500")));
    assert_eq!(line["verdict"], "rejected", "{line:?}");
    assert_eq!(line["ground"], "ask", "the ground that refused it is the question: {line:?}");
    assert!(line["dJ_data"].parse::<f64>().expect("a number") < 0.0, "the data price did fall: {line:?}");
    assert!(line["dJ_ask"].parse::<f64>().expect("a number") > 0.0, "the question price rose: {line:?}");
}

#[test]
fn a_change_that_pays_on_both_is_accepted() {
    let line = gate("1000", "-0.01", "0.002", "0", Some(("-0.005", "0.002", "500")));
    assert_eq!(line["verdict"], "accepted", "{line:?}");
    assert_eq!(line["ground"], "-", "no ground refused it: {line:?}");
}

#[test]
fn the_store_is_charged_on_both_grounds() {
    // 1000 positions at -0.001 bits and a hundred bytes: -1 bit of price against 800 bits of store.
    let line = gate_with("1000", "-0.001", "0.0001", "100", Some(("-0.001", "0.0001", "1000")), "at=1000 checked");
    assert_eq!(line["verdict"], "rejected", "{line:?}");
    assert_eq!(line["ground"], "both", "each ground refuses it on its own: {line:?}");
    assert_eq!(line["dJ_data"].parse::<f64>().expect("a number"), 799.0, "N*dH + 8*dV: {line:?}");
    assert_eq!(line["dJ_ask"].parse::<f64>().expect("a number"), 799.0, "the same store on the second ground: {line:?}");
    assert_eq!(line["dominant"], "weights", "the store is the term that decided it: {line:?}");
}

#[test]
fn the_queue_is_ordered_by_the_ground_that_binds() {
    let path = "/tmp/labeed-gate-two-grounds.txt";
    // A rule that reads the data by holding it, and a rule that pays a little on both.
    std::fs::write(
        path,
        "memorize -0.05 0.002 0 0 at=1000 ask=0.02 ask_sigma=0.002\n\
         pay -0.01 0.002 0 0 at=1000 ask=-0.006 ask_sigma=0.002\n",
    )
    .expect("the queue file");
    let out = Command::new(env!("CARGO_BIN_EXE_gate"))
        .env("N", "1000")
        .env("N_ASK", "1000")
        .env("CHANGES", path)
        .env("FLOORS", "1000:0.001")
        .output()
        .expect("the gate runs");
    let text = String::from_utf8(out.stdout).expect("the gate prints text");
    // The name of a row is its third field, before the `key value` cells: `RANK|1|pay|dJ ...`.
    let rows: Vec<(String, BTreeMap<String, String>)> = text
        .lines()
        .map(|line| {
            let mut fields = line.split('|');
            fields.next();
            fields.next();
            (fields.next().unwrap_or("").to_string(), cells(line))
        })
        .collect();
    assert_eq!(rows.len(), 2, "one row a change: {text}");
    assert_eq!(rows[0].0, "pay", "the change that pays on both is first: {text}");
    assert_eq!(rows[0].1["verdict"], "accepted", "{text}");
    assert_eq!(rows[1].0, "memorize", "the memorizing rule is ranked on its worse ground: {text}");
    assert_eq!(rows[1].1["dJ"], "-50.0", "the data price did fall a lot: {text}");
    assert_eq!(rows[1].1["verdict"], "rejected", "{text}");
    assert_eq!(rows[1].1["ground"], "ask", "{text}");
}
