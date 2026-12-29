//! **The runs that used to stop with a panic and now say why.** A run that takes an input it cannot use has to refuse it in
//! words and a code, not with a backtrace: a panic prints a stack and an exit code that says nothing about the input. Two of
//! those refusals are still on the tree - a corpus path that is not there, and a `talk` with no saved walk to speak from -
//! and each is run here and asked for the refusal it should give.
//!
//! The four refusals this file used to hold - the transformer's window, `learn`'s context, a width that does not divide into
//! heads, and a rank that does not fit the key - went with the code they guarded, which is gone from the tree.

use std::process::Command;

/// The two-level binary, run with these variables, and its status and error stream.
fn run(arguments: &[&str], environment: &[(&str, &str)]) -> (i32, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hier"));
    command.args(arguments);
    for (key, value) in environment {
        command.env(key, value);
    }
    let out = command.output().expect("the binary runs");
    let errors = String::from_utf8_lossy(&out.stderr).to_string();
    (out.status.code().unwrap_or(-1), errors)
}

/// **A corpus that is not there.** The path is named in the refusal, so a run that read the wrong variable says which.
#[test]
fn a_corpus_that_is_not_there_is_refused() {
    let (code, errors) = run(&[], &[("CORPUS", "/nonexistent/rutrix/train.txt"), ("STEPS", "1")]);
    assert_ne!(code, 101, "the run panicked: {errors}");
    assert_eq!(code, 2, "the run neither ran nor refused: {errors}");
    assert!(errors.contains("/nonexistent/rutrix/train.txt"), "the refusal does not say what: {errors}");
}

/// **A `talk` with no walk.** Speaking needs a file `SAVE` wrote; without one the command says which variable is missing
/// instead of speaking from zeros, which would be words with nothing behind them.
#[test]
fn a_talk_with_no_walk_is_refused() {
    let dir = std::env::temp_dir().join("rutrix-panics-talk");
    let _ = std::fs::create_dir_all(&dir);
    let corpus = dir.join("train.txt");
    std::fs::write(&corpus, "abcdabcdabcdabcd").expect("a text");
    let (code, errors) = run(&["talk"], &[("CORPUS", &corpus.to_string_lossy())]);
    assert_ne!(code, 101, "the run panicked: {errors}");
    assert_eq!(code, 2, "the run neither ran nor refused: {errors}");
    assert!(errors.contains("LOAD"), "the refusal does not say what: {errors}");
}
