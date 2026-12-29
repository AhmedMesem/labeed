//! **Every knob the two-level run reads, run once.** A key that nothing in this suite ever sets is a path that is never
//! exercised, and a key the run reads without a line in `KNOBS` is a count that is a false claim. The list is read from
//! `src/bin/hier.rs` itself, so a key added there and forgotten in either place fails here.
//!
//! Two checks, both on the source: the array and the keys the file actually reads must be the same set, and then each
//! key is set on a real run and the run has to come back zero.

use std::collections::BTreeSet;
use std::process::Command;

const SOURCE: &str = "src/bin/hier.rs";

/// **The list itself.** Every environment key the transformer reads, in one place, so a key added to the run and left
/// out of here fails the first test below. It lives beside the test and not in the binary because a list nothing in the
/// run reads is a list the run would carry for the compiler to warn about; the check is the same either way, and the
/// first test is what keeps the two in step.
const KNOBS: [&str; 44] = [
    "ATTN", "CHARMASK", "CORPUS", "CUT", "D", "DESTINY_T", "EVAL", "EVAL_AT", "EVAL_CHARS", "EVAL_OUT", "FF", "GRADCHECK",
    "INPUT", "JEPA", "JEPA_DIST", "JEPA_RATIO", "JEPA_SHUFFLE", "LAMBDA", "LOAD", "LYAP", "MAXLEN", "PAIRS", "PERTURB",
    "PERTURB_IN", "PROBE", "RATE", "RESUME", "SAVE", "SAY", "SEED", "SOLVE", "SOLVE_TARGET", "SOLVE_WORDS", "SPAN", "STEPS",
    "TIE", "TIEAVG", "TOPN", "TRAIN_CHARS", "TRAIN_OUT", "UNKNOWN", "VOLUME", "WINDOW", "WR",
];

/// The list above, as a set.
fn declared() -> BTreeSet<String> {
    KNOBS.iter().map(|key| key.to_string()).collect()
}

/// The keys the file actually reads: `number("X"`, `real("X"`, `env::var("X")` and `required("X")`, and nothing else.
fn read(source: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for pattern in ["number(\"", "real(\"", "env::var(\"", "required(\""] {
        let mut rest = source;
        while let Some(at) = rest.find(pattern) {
            let after = &rest[at + pattern.len()..];
            let close = after.find('"').expect("a closing quote");
            names.insert(after[..close].to_string());
            rest = &after[close + 1..];
        }
    }
    names
}

#[test]
fn the_list_and_the_reads_are_the_same_set() {
    let source = std::fs::read_to_string(SOURCE).expect("the two-level run's source");
    let declared = declared();
    let read = read(&source);
    let missing: Vec<&String> = read.difference(&declared).collect();
    let extra: Vec<&String> = declared.difference(&read).collect();
    assert!(missing.is_empty(), "the run reads keys the list does not name: {missing:?}");
    assert!(extra.is_empty(), "the list names keys the run never reads: {extra:?}");
    assert!(declared.len() >= 20, "the list was not read: {} names", declared.len());
}

/// A value for each key that turns its path on. `CORPUS` and `EVAL` are set by the test, not here.
fn value_of(key: &str) -> Option<&'static str> {
    Some(match key {
        // The paths the test sets itself, and the keys that need a saved walk or a file the suite does not carry: `LOAD`,
        // `SAVE`, `SOLVE`, `SOLVE_WORDS`, `SOLVE_TARGET`, `PROBE`, `PAIRS`, `TRAIN_OUT` and `EVAL_OUT` are read by the
        // commands that need one, and running them here would be a run of a different command than the one below.
        "CORPUS" | "EVAL" | "LOAD" | "SAVE" | "SOLVE" | "SOLVE_WORDS" | "SOLVE_TARGET" | "PROBE" | "PAIRS"
        | "TRAIN_OUT" | "EVAL_OUT" | "RESUME" => return None,
        "ATTN" | "CHARMASK" | "GRADCHECK" | "PERTURB" | "TIE" | "TIEAVG" | "TOPN" => "1",
        "PERTURB_IN" => "0.001",
        "JEPA" => "1",
        "JEPA_DIST" => "l2",
        "JEPA_RATIO" => "0.1",
        "JEPA_SHUFFLE" => "0",
        "CUT" => "90",
        "DESTINY_T" => "0.05",
        "D" => "8",
        "EVAL_AT" => "2",
        "EVAL_CHARS" => "64",
        "FF" => "8",
        "INPUT" => "1",
        "LAMBDA" => "0.9",
        "LYAP" => "1",
        "MAXLEN" => "8",
        "RATE" => "0.01",
        "SAY" => "1",
        "SEED" => "7",
        "SPAN" => "2",
        "STEPS" => "2",
        "TRAIN_CHARS" => "2048",
        "UNKNOWN" => "0",
        "VOLUME" => "1",
        "WINDOW" => "2",
        "WR" => "1",
        other => panic!("no value for the key {other}"),
    })
}

#[test]
fn every_key_runs() {
    let dir = std::env::temp_dir().join("rutrix-knobs-hier");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::write(&corpus, "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd").expect("the learning text");
    std::fs::write(&eval, "abcdabcdabcdabcd").expect("the price text");
    let mut failed: Vec<String> = Vec::new();
    for key in declared() {
        let Some(value) = value_of(&key) else { continue };
        let out = Command::new(env!("CARGO_BIN_EXE_hier"))
            .env("CORPUS", &corpus)
            .env("EVAL", &eval)
            .env("STEPS", "2")
            .env("EVAL_CHARS", "64")
            .env("EVAL_AT", "2")
            .env("D", "8")
            .env("FF", "8")
            .env("MAXLEN", "8")
            .env("WINDOW", "2")
            .env(&key, value)
            .output()
            .expect("the binary runs");
        if !out.status.success() {
            failed.push(format!(
                "{key}={value}: {}",
                String::from_utf8_lossy(&out.stderr).trim().lines().last().unwrap_or("")
            ));
        }
    }
    assert!(failed.is_empty(), "these keys did not come back zero: {failed:#?}");
}
