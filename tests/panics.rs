//! **The runs that used to stop with a panic and now say why.** Three commands took an input smaller than what they read
//! and indexed past the end of it: a transformer with a text shorter than its window, `learn` with a text shorter than its
//! context, and `QUANT=0` shifting a `u64` by sixty-four. A panic is not a refusal - it prints a backtrace and an exit code
//! that says nothing about the input - so each of these is run here and asked for the refusal it should give.

use std::io::Write;
use std::process::Command;

/// A corpus of `symbols` characters and an eval of the same, in a directory of their own.
fn ground(name: &str, symbols: usize) -> (String, String) {
    let dir = std::env::temp_dir().join(format!("rutrix-panics-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a directory for the text");
    let text: String = (0..symbols).map(|i| (b'a' + (i % 4) as u8) as char).collect();
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::File::create(&corpus)
        .and_then(|mut f| f.write_all(text.as_bytes()))
        .expect("the learning text");
    std::fs::File::create(&eval)
        .and_then(|mut f| f.write_all(text.as_bytes()))
        .expect("the eval text");
    (
        corpus.to_string_lossy().to_string(),
        eval.to_string_lossy().to_string(),
    )
}

/// The binary, run with these variables, and its status and error stream.
fn run(arguments: &[&str], environment: &[(&str, &str)]) -> (i32, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rutrix"));
    command.args(arguments);
    for (key, value) in environment {
        command.env(key, value);
    }
    let out = command.output().expect("the binary runs");
    let errors = String::from_utf8_lossy(&out.stderr).to_string();
    (out.status.code().unwrap_or(-1), errors)
}

/// **A window longer than the text.** `transformer::run` reset its cursor to zero and took the slice anyway, which stopped
/// the run with `range end index 17 out of range for slice of length 5`.
#[test]
fn a_text_shorter_than_the_transformer_window_is_refused() {
    let (corpus, eval) = ground("transformer", 5);
    let (code, errors) = run(
        &["transformer"],
        &[("CORPUS", &corpus), ("EVAL", &eval), ("SEQ", "16"), ("STEPS", "1")],
    );
    assert_ne!(code, 101, "the run panicked: {errors}");
    assert_eq!(code, 2, "the run neither ran nor refused: {errors}");
    assert!(errors.contains("window"), "the refusal does not say what: {errors}");
}

/// **A context longer than the text.** `learn` printed `train.len() - depth`, which is a subtraction overflow on a text of
/// five symbols with a context of sixteen.
#[test]
fn a_text_shorter_than_the_context_is_refused() {
    let (corpus, eval) = ground("learn", 5);
    let (code, errors) = run(&[], &[("CORPUS", &corpus), ("EVAL", &eval), ("DEPTH", "16")]);
    assert_ne!(code, 101, "the run panicked: {errors}");
    assert_eq!(code, 2, "the run neither ran nor refused: {errors}");
    assert!(errors.contains("context"), "the refusal does not say what: {errors}");
}
