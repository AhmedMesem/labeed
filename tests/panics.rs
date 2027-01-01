//! **The runs that used to stop with a panic and now say why.** A run that takes an input it cannot use has to refuse it in
//! words and a code, not with a backtrace: a panic prints a stack and an exit code that says nothing about the input. Two of
//! those refusals are still on the tree - a corpus path that is not there, and a `talk` with no saved walk to speak from -
//! and each is run here and asked for the refusal it should give.
//!
//! The four refusals this file used to hold - the transformer's window, `learn`'s context, a width that does not divide into
//! heads, and a rank that does not fit the key - went with the code they guarded, which is gone from the tree.

use std::io::Write;
use std::process::{Command, Stdio};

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
    let (code, errors) = run(&[], &[("CORPUS", "/nonexistent/labeed/train.txt"), ("STEPS", "1")]);
    assert_ne!(code, 101, "the run panicked: {errors}");
    assert_eq!(code, 2, "the run neither ran nor refused: {errors}");
    assert!(errors.contains("/nonexistent/labeed/train.txt"), "the refusal does not say what: {errors}");
}

/// **A `talk` with no walk.** Speaking needs a file `SAVE` wrote; without one the command says which variable is missing
/// instead of speaking from zeros, which would be words with nothing behind them.
#[test]
fn a_talk_with_no_walk_is_refused() {
    let dir = std::env::temp_dir().join("labeed-panics-talk");
    let _ = std::fs::create_dir_all(&dir);
    let corpus = dir.join("train.txt");
    std::fs::write(&corpus, "abcdabcdabcdabcd").expect("a text");
    let (code, errors) = run(&["talk"], &[("CORPUS", &corpus.to_string_lossy())]);
    assert_ne!(code, 101, "the run panicked: {errors}");
    assert_eq!(code, 2, "the run neither ran nor refused: {errors}");
    assert!(errors.contains("LOAD"), "the refusal does not say what: {errors}");
}

/// **The width a walk is spoken at is the walk's.** `talk` built its walk at `GROUND_D` and then ran the forward at `D`,
/// so a run that named one and not the other asked a matrix for rows it does not have: `GROUND_D=8` with the default
/// `D=16` read a 16-wide matrix out of a 64-cell one and stopped with `range end index 80 out of range for slice of
/// length 64` and a backtrace. The two keys are one width and the walk carries it, so the speaking paths read
/// `GROUND_D` like the four other commands that speak already did.
#[test]
fn a_walk_is_spoken_at_its_own_width() {
    let dir = std::env::temp_dir().join("labeed-panics-width");
    let _ = std::fs::create_dir_all(&dir);
    let corpus = dir.join("train.txt");
    std::fs::write(&corpus, "the cat sat on the mat. the cat sat on the mat. the cat sat on the mat.\n")
        .expect("a text");
    let walk = dir.join("walk.bin");
    let corpus = corpus.to_string_lossy().to_string();
    let walk_text = walk.to_string_lossy().to_string();
    let (code, errors) = run(
        &[],
        &[
            ("CORPUS", &corpus),
            ("EVAL", &corpus),
            ("D", "8"),
            ("MAXLEN", "6"),
            ("STEPS", "1"),
            ("SAVE", &walk_text),
        ],
    );
    assert_eq!(code, 0, "the training run did not finish: {errors}");
    // **The width the walk was written at, asked for at another.** `D=16` is the value that used to reach the forward;
    // the walk is eight wide, and the run has to speak at eight.
    let mut command = Command::new(env!("CARGO_BIN_EXE_hier"));
    command.arg("talk").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (key, value) in [
        ("CORPUS", corpus.as_str()),
        ("GROUND_D", "8"),
        ("MAXLEN", "6"),
        ("LOAD", walk_text.as_str()),
        ("D", "16"),
        ("SAY", "4"),
        ("MIX", "0"),
    ] {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("the binary runs");
    let mut input = child.stdin.take().expect("a prompt can be written");
    input.write_all(b"the ").expect("the prompt is written");
    drop(input);
    let out = child.wait_with_output().expect("the run finishes");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert_ne!(out.status.code().unwrap_or(-1), 101, "the run panicked: {said}");
    assert!(said.contains("8 of context"), "the forward did not run at the walk's width: {said}");
    assert!(said.contains("SAID|"), "the run did not speak: {said}");
}
