//! **A walk cut in two is the same walk.** `RESUME` starts a run from a saved walk and `SAVE` writes one, with the
//! optimiser's moments and its step beside it as `<path>.opt`. That is what makes a walk longer than one session possible,
//! and it is a claim about the arithmetic: four steps in one session and two steps twice must land on the same numbers, or
//! the second chunk is a different run that happens to share a name.
//!
//! The check is the walk's own bytes and the optimiser's own bytes. A price would not be enough - it is printed to four
//! decimals, so two different states can print one price - and the weights are the state the next chunk starts from.

use std::process::Command;

/// One run of the two-level walk, with the two paths this file is about.
fn run(corpus: &std::path::Path, eval: &std::path::Path, steps: &str, save: Option<&std::path::Path>, resume: Option<&std::path::Path>) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hier"));
    command
        .env("CORPUS", corpus)
        .env("EVAL", eval)
        .env("STEPS", steps)
        .env("D", "8")
        .env("FF", "8")
        .env("MAXLEN", "8")
        .env("WINDOW", "2")
        .env("TRAIN_CHARS", "48")
        .env("EVAL_CHARS", "64")
        .env("SEED", "11");
    if let Some(path) = save {
        command.env("SAVE", path);
    }
    if let Some(path) = resume {
        command.env("RESUME", path);
    }
    let out = command.output().expect("the binary runs");
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).to_string()
}

#[test]
fn a_walk_cut_in_two_is_the_same_walk() {
    let dir = std::env::temp_dir().join("labeed-resume");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::write(&corpus, "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd").expect("the learning text");
    std::fs::write(&eval, "abcdabcdabcdabcd").expect("the price text");
    let whole = dir.join("whole.bin");
    let chunked = dir.join("chunked.bin");
    let whole_opt = dir.join("whole.bin.opt");
    let chunked_opt = dir.join("chunked.bin.opt");
    for path in [&whole, &chunked, &whole_opt, &chunked_opt] {
        let _ = std::fs::remove_file(path);
    }
    // Four steps in one session.
    let one = run(&corpus, &eval, "4", Some(&whole), None);
    // Two steps, saved; then two more from the saved walk, saved over it.
    let first = run(&corpus, &eval, "2", Some(&chunked), None);
    let second = run(&corpus, &eval, "2", Some(&chunked), Some(&chunked));
    // **The walk is the same numbers.** A weight that differs by one bit is a chunk that restarted something.
    assert_eq!(
        std::fs::read(&whole).expect("the whole run's walk"),
        std::fs::read(&chunked).expect("the chunked run's walk"),
        "the walk four steps built is not the walk two and two built"
    );
    // **And so is the optimiser's state**: the moments, the step and the cursor the next chunk would read.
    assert_eq!(
        std::fs::read(&whole_opt).expect("the whole run's optimiser"),
        std::fs::read(&chunked_opt).expect("the chunked run's optimiser"),
        "the optimiser's state of a whole run is not the state of a chunked one"
    );
    // The line says which shard it was and what the walk has taken, and the two are different numbers on purpose.
    assert!(one.contains("|steps 4|"), "{one}");
    assert!(first.contains("|steps 2|") && first.contains("|this shard 2|"), "{first}");
    assert!(second.contains("|steps 4|") && second.contains("|this shard 2|"), "{second}");
}
