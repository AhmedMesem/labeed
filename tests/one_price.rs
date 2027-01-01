//! **The number that trains is the number that prints.**
//!
//! A step is trained on the bits of one call, over one slice. The line that reports the step used to price 400 words of the
//! *held-out* text, so a run's own number was about a different text than the one the gradient came from, and once `SPAN`
//! passed the training window it was a different function as well: two runs saved byte-identical weights and printed
//! different prices, because the line was the only reader of `SPAN` in a training run.
//!
//! Three claims, each on a real run of the binary:
//!
//! 1. The step's price does not read the evaluation text: two runs that differ only in `EVAL` print the same step price.
//! 2. It reads the slice it trained on: a run whose `WINDOW` changes prints a different one.
//! 3. The positions it counts are its own slice's: on a text one window long, the step's `positions` is the same number the
//!    whole text prices to.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

/// **One field of a measured line, by its name.** The names are one, two or three words (`positions`, `bits per symbol`,
/// `the step's own slice`), and the value is everything after the name up to the next `|`.
fn field(line: &str, name: &str) -> Option<String> {
    for cell in line.split('|').skip(1) {
        if let Some(rest) = cell.strip_prefix(name)
            && let Some(value) = rest.strip_prefix(' ')
        {
            return Some(value.to_string());
        }
    }
    None
}

/// The `AT` line of one run, as its cells.
fn step_price(corpus: &Path, eval: &Path, window: &str, steps: &str) -> BTreeMap<String, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_hier"))
        .env("CORPUS", corpus)
        .env("EVAL", eval)
        .env("STEPS", steps)
        .env("WINDOW", window)
        .env("D", "8")
        .env("FF", "8")
        .env("MAXLEN", "8")
        .env("SEED", "11")
        .output()
        .expect("the model runs");
    assert_eq!(out.status.code(), Some(0), "the run comes back zero: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).expect("the run prints text");
    let line = text
        .lines()
        .find(|line| line.starts_with("AT|step 1000|"))
        .unwrap_or_else(|| panic!("no `AT` line at step 1000 in:\n{text}"))
        .to_string();
    let mut cells = BTreeMap::new();
    for name in ["bits per symbol", "positions"] {
        let value = field(&line, name).unwrap_or_else(|| panic!("`{name}` is not on the line: {line}"));
        cells.insert(name.to_string(), value);
    }
    cells
}

/// The positions a whole text prices to, from the `J` line of a run that only reads it.
fn text_positions(eval: &Path) -> u64 {
    let out = Command::new(env!("CARGO_BIN_EXE_hier"))
        .env("CORPUS", eval)
        .env("EVAL", eval)
        .env("STEPS", "0")
        .env("D", "8")
        .env("FF", "8")
        .env("MAXLEN", "8")
        .env("SEED", "11")
        .output()
        .expect("the model runs");
    let text = String::from_utf8(out.stdout).expect("the run prints text");
    let line = text.lines().find(|line| line.starts_with("J|")).expect("a `J` line");
    field(line, "N").expect("`N` on the `J` line").parse().expect("a count")
}

/// One text of `n` words, and a different text of the same length.
const TRAIN: &str = "the cat sat on the mat and the dog ran to the door";
const OTHER: &str = "a bird flew over the hill while the sun went down and the wind rose";

fn write(dir: &str, name: &str, text: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(dir).join(name);
    std::fs::create_dir_all(dir).expect("the directory");
    std::fs::write(&path, text).expect("the text");
    path
}

#[test]
fn the_step_price_does_not_read_the_eval_text() {
    let dir = "/tmp/labeed-one-price-eval";
    let corpus = write(dir, "train.txt", TRAIN);
    let one = write(dir, "eval-one.txt", TRAIN);
    let other = write(dir, "eval-other.txt", OTHER);
    let a = step_price(&corpus, &one, "3", "1001");
    let b = step_price(&corpus, &other, "3", "1001");
    assert_eq!(a, b, "the step's number is about the training slice, not about the eval text");
}

#[test]
fn the_step_price_moves_with_the_slice() {
    let dir = "/tmp/labeed-one-price-window";
    let corpus = write(dir, "train.txt", TRAIN);
    let eval = write(dir, "eval.txt", OTHER);
    let three = step_price(&corpus, &eval, "3", "1001");
    let six = step_price(&corpus, &eval, "6", "1001");
    assert_ne!(
        three["positions"], six["positions"],
        "a three-word slice and a six-word slice do not hold the same positions: {three:?} {six:?}"
    );
    assert_ne!(three["bits per symbol"], six["bits per symbol"], "a different slice is a different price: {three:?} {six:?}");
}

#[test]
fn the_step_price_counts_its_own_slice() {
    // A text one window long, so the step's slice is the whole text and the two counts are the same count - and an eval
    // text of another length, so a line that counted the eval text would print that length instead.
    let dir = "/tmp/labeed-one-price-slice";
    let corpus = write(dir, "train.txt", "the cat sat on the mat");
    let other = write(dir, "eval.txt", OTHER);
    let whole = text_positions(&corpus);
    let step = step_price(&corpus, &other, "6", "1001");
    assert_eq!(
        step["positions"].parse::<u64>().expect("a count"),
        whole,
        "the step counted the positions of a slice that is not its own: {step:?}"
    );
}
