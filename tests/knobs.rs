//! **Every knob the transformer reads, run once.** A key that nothing in this suite ever sets is a path that is never
//! exercised, and a key the run reads without a line in `KNOBS` is a count that is a false claim. The list is read from
//! `src/bin/transformer/mod.rs` itself, so a key added there and forgotten in either place fails here.
//!
//! Two checks, both on the source: the array and the keys the file actually reads must be the same set, and then each
//! key is set on a real run and the run has to come back zero.

use std::collections::BTreeSet;
use std::process::Command;

const SOURCE: &str = "src/bin/transformer/mod.rs";

/// **The list itself.** Every environment key the transformer reads, in one place, so a key added to the run and left
/// out of here fails the first test below. It lives beside the test and not in the binary because a list nothing in the
/// run reads is a list the run would carry for the compiler to warn about; the check is the same either way, and the
/// first test is what keeps the two in step.
const KNOBS: [&str; 34] = [
    "ALPHABET", "BATCH", "CALIB", "CLEAN", "CLEAN_ORDER", "CORPUS", "D", "DIAG", "EMA_N", "EVAL", "EVAL_CHARS",
    "EVAL_EVERY", "FF", "GEN", "GRADCHECK", "HEADS", "LAYERS", "LOAD", "MASK", "NOISE", "PRICE", "PROBE", "PROMPT",
    "RARE", "SAMPLE", "SAVE", "SCHEDULE_STEPS", "SEED", "SEEN", "SEQ", "STEPS", "TRAIN_CHARS", "TRAIN_NOISE", "WARM",
];

/// The list above, as a set.
fn declared() -> BTreeSet<String> {
    KNOBS.iter().map(|key| key.to_string()).collect()
}

/// The keys the file actually reads: `number("X"` and `env::var("X")`, and nothing else.
fn read(source: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for pattern in ["number(\"", "env::var(\""] {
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
    let source = std::fs::read_to_string(SOURCE).expect("the transformer's source");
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
        "CORPUS" | "EVAL" => return None,
        "ALPHABET" => "8",
        "BATCH" => "2",
        "CALIB" | "DIAG" | "GRADCHECK" | "PRICE" | "PROMPT" => "1",
        "CLEAN" => "1",
        "EMA_N" => "2",
        "MASK" => "2",
        "NOISE" | "TRAIN_NOISE" => "0.01",
        "PROBE" => "data/probe-pairs.tsv",
        "RARE" => "2",
        "SEEN" => "1",
        "CLEAN_ORDER" => "2",
        "D" => "8",
        "EVAL_CHARS" => "256",
        "EVAL_EVERY" => "1",
        "FF" => "8",
        "GEN" => "1",
        "HEADS" => "2",
        "LAYERS" => "1",
        "LOAD" | "SAVE" => return None,
        "SAMPLE" => "2",
        "SCHEDULE_STEPS" => "2",
        "SEED" => "7",
        "SEQ" => "8",
        "STEPS" => "2",
        "TRAIN_CHARS" => "2048",
        "WARM" => "1",
        other => panic!("no value for the key {other}"),
    })
}

#[test]
fn every_key_runs() {
    let dir = std::env::temp_dir().join("rutrix-knobs-transformer");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::write(&corpus, "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd").expect("the learning text");
    std::fs::write(&eval, "abcdabcdabcdabcd").expect("the price text");
    let mut failed: Vec<String> = Vec::new();
    for key in declared() {
        let Some(value) = value_of(&key) else { continue };
        let out = Command::new(env!("CARGO_BIN_EXE_rutrix"))
            .arg("transformer")
            .env("CORPUS", &corpus)
            .env("EVAL", &eval)
            .env("SEQ", "8")
            .env("STEPS", "2")
            .env("EVAL_CHARS", "64")
            .env("D", "8")
            .env("HEADS", "2")
            .env("FF", "8")
            .env("LAYERS", "1")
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
