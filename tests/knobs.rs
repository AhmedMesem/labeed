//! **Every knob the block reads, run once.** The counter claims a number of environment keys, and a key that nothing in
//! this suite ever sets is a path that is never exercised: `GROUPNORM` panicked on a list of eleven fields against a model
//! of twelve, and the suite was green because nothing ran it. This test runs the binary with each key set to a value that
//! turns its path on, two steps and two positions, and fails if any of them stops with a non-zero status.
//!
//! The list is the binary's own `KNOBS`, read from the source so a key added there and forgotten here cannot slip: the
//! test parses `src/bin/block/mod.rs` for the array and checks that every name in it appears below.

use std::collections::BTreeMap;
use std::process::Command;

/// A value for each key that turns its path on. A key whose value only has to be present takes `1`.
fn value_of(key: &str) -> Option<&'static str> {
    Some(match key {
        // The run's own settings, set by the test rather than by this table.
        "CORPUS" | "EVAL" => return None,
        "SEED" => "7",
        "D" => "8",
        "HIDDEN" => "4",
        "WINDOW" => "4",
        "CYCLES" => "2",
        "SPLIT" => "1",
        "ORDINARY" => "1",
        "LAMBDA" => "0.1",
        "STEPS" => "2",
        "SAMPLE" => "1",
        "CAP" => "64",
        "FORWARD" => "1",
        "KEPT" => "20",
        "CLIP" => "1",
        "MODE" => "0",
        "CUT" => "1",
        "EVAL_OUT" => "",
        "PAIRS" => "1",
        "TRAIN_OUT" => "",
        "SQUASH" => "1",
        "SCHEDULE" => "1",
        "NORM" => "1",
        "WARM" => "1",
        "FLOOR" => "0.5",
        "EVAL_EVERY" => "2",
        "NORMSTATE" => "1",
        "DECAY" => "0.01",
        "SAVE" => "",
        "LOAD" => return None,
        "PRIOR" => "0",
        "TEACHER_IN" => return None,
        "TEACHER_OUT" => "",
        "EVAL_POSITIONS" => "16",
        "HEAD_SPREAD" => "1",
        "WRAP" => "1",
        "HEAD_SCALE" => "3",
        "STATE_PROBE" => "1",
        "INJECT" => "2",
        "PREHEAD" => "1",
        "EMB" => "4",
        "METRICS" => "1",
        "EVEN" => "1",
        "BRANCH" => "1",
        "BATCH" => "2",
        "CLEAN" => "1",
        "RANK" => "2",
        "GROUPNORM" => "1",
        "SQRTK" => "1",
        "EPS" => "1e-3",
        // The symbol's own bias, held from running: each of the three holds a path of its own.
        "BIAS_RATE" => "2",
        "BIAS_DECAY" => "0.01",
        "BIAS_CAP" => "1",
        "BIAS_FADE" => "1",
        // The two that read the gradient's own distribution instead of a fixed number.
        "CLIP_AUTO" => "1",
        "RATE_AUTO" => "1",
        other => panic!("no value for the knob {other}: add one to value_of"),
    })
}

/// The keys the binary says it reads.
fn knobs_from_source() -> Vec<String> {
    let source = std::fs::read_to_string("src/bin/block/mod.rs").expect("the block's source");
    let start = source.find("const KNOBS: [&str;").expect("the knob list");
    let end = start + source[start..].find("];").expect("the end of the knob list");
    let block = &source[start..end];
    let mut names = Vec::new();
    let mut rest = block;
    while let Some(at) = rest.find('"') {
        let after = &rest[at + 1..];
        let close = after.find('"').expect("a closing quote");
        names.push(after[..close].to_string());
        rest = &after[close + 1..];
    }
    names
}

#[test]
fn every_knob_runs_without_stopping() {
    let dir = std::env::temp_dir().join("rutrix-knobs");
    std::fs::create_dir_all(&dir).expect("a place for the text");
    let corpus = dir.join("corpus.txt");
    let eval = dir.join("eval.txt");
    // A few hundred characters of Arabic, so the alphabet is the one the run really meets and every window is whole.
    let text: String = "السلام عليكم ورحمة الله وبركاته. هذا نص صغير للاختبار، فيه كلمات متكررة وكلمات قليلة. \
                        الكتاب على الطاولة، والقلم بجانبه، والورقة تحته. نقرأ ونكتب ونتعلم من النص."
        .chars()
        .cycle()
        .take(600)
        .collect();
    std::fs::write(&corpus, &text).expect("the learning text");
    std::fs::write(&eval, &text).expect("the held-out text");

    let binary = env!("CARGO_BIN_EXE_rutrix");
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    for key in knobs_from_source() {
        let mut run = Command::new(binary);
        run.arg("block")
            .env("CORPUS", &corpus)
            .env("EVAL", &eval)
            .env("STEPS", "2")
            .env("EVAL_EVERY", "2")
            .env("D", "8")
            .env("WINDOW", "4")
            .env("CYCLES", "1")
            .env("RATE", "1")
            .env("CLIP", "1")
            .env("WRAP", "1")
            .env("BATCH", "1");
        if let Some(value) = value_of(&key) {
            // A key whose value is the empty string still has to be present: SAVE, TRAIN_OUT and the like write a file.
            let written = dir.join(&key);
            let value = if value.is_empty() {
                written.to_str().expect("a path").to_string()
            } else {
                value.to_string()
            };
            run.env(&key, value);
        }
        let done = run.output().expect("the binary runs");
        if !done.status.success() {
            let stderr = String::from_utf8_lossy(&done.stderr);
            let tail: String = stderr.lines().rev().take(3).collect::<Vec<_>>().join(" | ");
            failures.insert(key.clone(), tail);
        }
    }
    assert!(
        failures.is_empty(),
        "{} of the knobs stopped the run: {failures:?}",
        failures.len()
    );
}
