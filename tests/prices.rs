//! **The four prices a wrong one comes back through.** A price that is wrong is not a typo: it is a number a verdict
//! stands on, and without a test it returns the next time the code around it moves. Each test below fails on the tree
//! before its price was fixed, and each one is written against the binary's own line rather than against a number in a
//! file: the line is what a reader checks.

use std::collections::BTreeMap;
use std::process::Command;

/// The cells of one measured line, by name - the value is the last word of a cell, so a key of two words keeps its name.
fn cells(line: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for cell in line.split('|').skip(1) {
        if let Some((key, value)) = cell.rsplit_once(' ') {
            map.insert(key.to_string(), value.to_string());
        }
    }
    map
}

fn lines(bin: &str, envs: &[(&str, &str)]) -> (BTreeMap<String, BTreeMap<String, String>>, String) {
    let mut command = Command::new(bin);
    for (key, value) in envs {
        command.env(key, value);
    }
    let out = command.output().expect("the binary runs");
    assert_eq!(out.status.code(), Some(0), "{bin} comes back zero");
    let text = String::from_utf8(out.stdout).expect("it prints text");
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if let Some(tag) = line.split('|').next() {
            map.insert(tag.to_string(), cells(line));
        }
    }
    (map, text)
}

/// **The factor's name is one code over the whole family.** `log2 7`, `log2 8` and `log2 2` are three codes, and their
/// Kraft sum is `2.5`: three codes cannot be one prefix code, and the factor's kind rode along for free. One code over
/// the union is `log2(7+8+1) = 4` bits.
#[test]
fn the_factor_names_are_one_code() {
    let (l, _) = lines(env!("CARGO_BIN_EXE_extract"), &[]);
    let names = &l["NAMES"];
    assert_eq!(names["one code"], "true", "the names are one prefix code: {names:?}");
    let kraft: f64 = names["kraft sum"].parse().expect("a number");
    assert!(kraft <= 1.0 + 1e-9, "a prefix code's Kraft sum is at most one, not {kraft}");
    let bits: f64 = names["name bits"].parse().expect("a number");
    assert!((bits - 4.0).abs() < 0.01, "log2(7+8+1) is 4 bits, not {bits}");
}

/// **The exponent is written on a declared grid.** Eight bits named no grid, and the law was predicted with the `f64`:
/// the price and the object were two different things. The grid is `[0, 4]` at a part in a million, `21.93` bits, and
/// both measured sets are priced on it.
#[test]
fn the_exponent_is_written_on_a_declared_grid() {
    let (_, text) = lines(env!("CARGO_BIN_EXE_kepler"), &[]);
    assert!(text.contains("EXPONENT|range 0..4|step 0.000001|grid 4000000|bits 21.93|"), "the grid is declared: {text}");
    assert!(text.contains("CONSTANT|range 0.001..1|step 0.000001|grid 999000|bits 19.93|"), "and the constant's: {text}");
    assert!(text.contains("VERDICT|law 47 bits|table 80 bits|"), "the planets' law carries both grids: {text}");
    // **And on four moons the law is dearer than the table once both numbers pay their own grids**: `42` against `40`.
    // That is the result the old price was hiding by charging the constant a period's grid.
    assert!(text.contains("MOONS VERDICT|law 42 bits|table 40 bits|cheaper by -2|"), "the moons' verdict: {text}");
}

/// **The width is a choice out of the widths the run tries.** The price was `log2(w+1)`, which is a code for `w` and
/// not the selection: at four widths tried and a window of three the two agree by coincidence, and at two widths and a
/// window of two they differ. The test recomputes the law's bits from the line's own fields at both settings.
#[test]
fn the_width_is_charged_as_a_choice() {
    for maxw in ["4", "2"] {
        let (l, text) = lines(env!("CARGO_BIN_EXE_rules"), &[("MAXW", maxw)]);
        let search = &l["SEARCH"];
        let width = &l["WIDTH"];
        let w: f64 = search["window"].parse().expect("a number");
        let rules: f64 = search["rules"].parse().expect("a number");
        let widths: f64 = width["widths tried"].parse().expect("a number");
        let bits: f64 = search["law bits"].parse().expect("a number");
        assert!(text.contains("WIDTH|"), "the width's choice is printed: {text}");
        let recomputed = rules * 2f64.powf(w) + 12.0 * rules.log2() + widths.log2();
        assert!(
            (bits - recomputed).abs() < 1.0,
            "MAXW={maxw}: the law's bits are {bits}, and its own fields price it at {recomputed:.2}"
        );
        let want = format!("choice {:.2} bits", widths.log2());
        assert!(text.contains(&want), "the choice is log2({widths}) = {want}: {text}");
    }
}

/// **Choosing the model is part of the model.** The run settles on one of `M1`, `M2` and `M3`, so the one it settles on
/// says which for `log2 3 = 1.58` bits; the margin between `M2` and `M3` does not move, the price of the answer does.
#[test]
fn the_model_choice_is_charged() {
    let (l, _) = lines(env!("CARGO_BIN_EXE_planet"), &[]);
    let choice = &l["CHOICE"];
    let bits: f64 = choice["bits"].parse().expect("a number");
    assert!((bits - 3f64.log2()).abs() < 0.01, "log2(3) is 1.58 bits, not {bits}: {choice:?}");
    let claim = &l["CLAIM3"];
    let margin: f64 = claim["margin"].parse().expect("a number");
    let after: f64 = claim["margin after choice"].parse().expect("a number");
    assert!((margin - after - bits).abs() < 0.2, "the choice comes off the margin: {claim:?}");
    let settled: f64 = choice["J settled"].parse().expect("a number");
    let j3: f64 = claim["J3"].parse().expect("a number");
    assert!(settled >= j3, "the settled model pays the choice: {settled} against {j3}");
}

/// **The class assignment is charged once.** The set (`n*log2(C)`) and the program that produced it
/// (`log2(classes*index_bits)`, printed as `search`) describe the same thing, and the program is the cheaper code, so
/// the set's term was the same information twice. At `C = 2, n = 12` that was `12` bits against `2`, and it was the
/// twelve that refused a split the data paid for: `SEED=22` now splits, four bits under the shared table.
#[test]
fn the_class_assignment_is_charged_once() {
    let (l, text) = lines(env!("CARGO_BIN_EXE_classkey"), &[]);
    assert!(
        text.contains("CLASSKEY|classes 2|window 3|description 16|search 2.00|total 18.00|"),
        "the description is the tables and the search is the assignment: {text}"
    );
    assert!(!text.contains("description 28"), "the set's twelve bits are gone: {text}");
    let (l22, _) = lines(env!("CARGO_BIN_EXE_classkey"), &[("SEED", "22")]);
    let verdict = &l22["VERDICT"];
    assert_eq!(verdict["classes"], "2", "the split the data pays for is taken: {verdict:?}");
    let shared: f64 = verdict["shared"].parse().expect("a number");
    let classkey: f64 = verdict["classkey"].parse().expect("a number");
    assert!(classkey < shared, "and it is under the shared table: {shared} against {classkey}");
    let _ = l;
}
