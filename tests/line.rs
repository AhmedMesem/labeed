//! **The line task, run and read back.** `MODE=line` lives in the binary, so the only thing that can hold its numbers is
//! a run of it: this spawns the built `net` on `tests/line/text.txt`, which is in the tree and not a corpus, with the
//! seed, the window, the units, the epochs and the rate pinned, and reads the lines it prints.
//!
//! Two kinds of check are here and they fail on different things. The pinned numbers fail when the arithmetic moves; the
//! relations between lines fail when a label stops naming the variable it prints - a number read off the wrong arm, a
//! "better than" that is not a difference of the two numbers printed beside it, a count that is not the product it says.
//! The text is small, so the prices below are about the arithmetic and not about the model: nothing here is a result.

use std::process::{Command, Output};

const SEED: &str = "24301";
const OTHER_SEED: &str = "7";
const WINDOW: &str = "8";
const UNITS: &str = "8";
const EPOCHS: &str = "6";
const RATE: &str = "0.05";

/// **The resolution of the print and nothing finer.** Every price is printed to four decimals, so `1e-4` is the smallest
/// difference a line can show, and a tolerance under it would be comparing digits the line never prints. It is also far
/// below anything that moves the price: the order the place term was summed in, which this tree once said moved the
/// taught price by `0.14`, was measured at zero on `4193d3e`, so what fails here is a change and not the noise.
const TOLERANCE: f64 = 1e-4;

fn text() -> String {
    format!("{}/tests/line/text.txt", env!("CARGO_MANIFEST_DIR"))
}

fn spawn(text: &str, seed: &str, rate: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_net"))
        .env("MODE", "line")
        .env("TEXT", text)
        .env("SEED", seed)
        .env("LINE", WINDOW)
        .env("UNITS", UNITS)
        .env("EPOCHS", EPOCHS)
        .env("RATE", rate)
        .output()
        .expect("the line task starts")
}

fn run(seed: &str) -> String {
    let out = spawn(&text(), seed, RATE);
    assert!(out.status.success(), "the line task exited {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("the line task prints utf-8")
}

/// The line that starts with `name|`.
fn line<'a>(out: &'a str, name: &str) -> &'a str {
    let head = format!("{name}|");
    out.lines().find(|row| row.starts_with(&head)).unwrap_or_else(|| panic!("no {name} line in:\n{out}"))
}

/// The text after the field whose text starts with `key`, which is how a line is read: `name value` fields on `|`.
fn field<'a>(row: &'a str, key: &str) -> &'a str {
    row.split('|').filter_map(|part| part.strip_prefix(key)).next().unwrap_or_else(|| panic!("no field '{key}' in:\n{row}"))
}

/// The number a field carries, which is its first word.
fn number(row: &str, key: &str) -> f64 {
    let rest = field(row, key);
    rest.split_whitespace().next().and_then(|word| word.parse().ok()).unwrap_or_else(|| panic!("'{key}' carries no number in:\n{row}"))
}

/// **What the run printed when this test was written**, for the text in `tests/line/text.txt` at the seed, the window and
/// the rate above. Every one of these has to move for the task to be wrong, and a change to any line of the arithmetic
/// moves at least one of them.
#[test]
fn the_line_task_prints_the_prices_it_printed_when_this_test_was_written() {
    let out = run(SEED);
    let row = line(&out, "LINE");
    let pinned = [
        ("the blind arm", number(line(&out, "LINE-BLIND"), "price"), 3.5648),
        ("the held-out's own rates", number(line(&out, "LINE-ORACLE"), "price"), 3.5467),
        ("the Markov", number(line(&out, "LINE-BIGRAM"), "price"), 3.2340),
        ("the taught price", number(row, "taught price"), 3.0984),
        ("the held price", number(row, "held price"), 3.3106),
        ("the mix on the whole held-out", number(line(&out, "LINE-MIX-ALL"), "price"), 3.2235),
        ("the mix on the test cells", number(line(&out, "LINE-TEST"), "price"), 3.3048),
    ];
    for (name, got, want) in pinned {
        assert!((got - want).abs() < TOLERANCE, "{name} is {got:.4} and this test was written on {want:.4}");
    }
    // The work is the windows taught times the epochs, and the store is the units and the filter: both are products of
    // numbers the same run prints, so a change to either without the other is a line that does not add up. A filter is
    // `PATCH * PIXEL` numbers on one axis, so a unit is eighteen and the head is the rest.
    assert_eq!(number(row, "work"), 899.0 * 6.0, "the taught windows times the epochs");
    assert_eq!(number(row, "V"), 8.0 * 18.0 + 8.0 + 8.0 * 6.0 + 6.0 + 6.0 * 2.0 + 6.0, "the store in bytes");
    assert_eq!(number(row, "units"), 8.0, "the units this test asked for");
}

/// **The set line is what makes a price runnable again**: the text it read, the seed the model started from, the window,
/// the cell and the rate. A price with none of these is a number nobody can reproduce.
#[test]
fn the_set_line_names_the_text_the_seed_the_rate_the_window_and_the_cell() {
    let out = run(SEED);
    let set = line(&out, "LINE-SET");
    assert_eq!(field(set, "set").trim(), text(), "the text this run read");
    assert_eq!(field(set, "seed").trim(), SEED, "the seed the model started from");
    assert_eq!(field(set, "rate").trim(), RATE, "the rate the model was taught at");
    assert_eq!(field(set, "a window is").trim(), "8 cells on one axis", "the window this test asked for");
    assert_eq!(field(set, "a cell is").trim(), "6 bits, a byte's top six", "what a cell is");
    assert_eq!(number(set, "cells"), 1361.0, "the cells of the text in the tree");
    // Every line that carries a price carries the seed, and the ones whose price was learned carry the rate too.
    for name in ["LINE", "LINE-BLIND", "LINE-ORACLE", "LINE-BIGRAM", "LINE-MIX-ALL", "LINE-TEST"] {
        assert_eq!(field(line(&out, name), "seed").trim(), SEED, "the {name} line carries the seed");
    }
    for name in ["LINE", "LINE-MIX-ALL", "LINE-TEST"] {
        assert_eq!(field(line(&out, name), "rate").trim(), RATE, "the {name} line carries the rate");
    }
}

/// **Every number is read off the arm its label names.** These are the relations the lines claim about each other, so a
/// label that prints another variable's value fails here even when both numbers are stable and the print is unchanged.
#[test]
fn every_line_is_read_off_the_arm_it_names() {
    let out = run(SEED);
    let blind = number(line(&out, "LINE-BLIND"), "price");
    let gram = number(line(&out, "LINE-BIGRAM"), "price");
    let oracle = number(line(&out, "LINE-ORACLE"), "price");
    let row = line(&out, "LINE");
    let held = number(row, "held price");
    assert!((number(row, "blind") - blind).abs() < TOLERANCE, "the blind number on the LINE line is the blind arm's price");
    assert!((number(row, "bigram") - gram).abs() < TOLERANCE, "the bigram number on the LINE line is the Markov's price");
    assert!(
        (number(row, "better than blind on the held") - (blind - held)).abs() < 2.0 * TOLERANCE,
        "the gain over the blind arm is the blind price minus the held price"
    );
    assert!(
        (number(row, "better than the bigram") - (gram - held)).abs() < 2.0 * TOLERANCE,
        "the gain over the Markov is the Markov's price minus the held price"
    );
    let mix_row = line(&out, "LINE-MIX-ALL");
    let mix = number(mix_row, "price");
    assert!((number(mix_row, "blind") - blind).abs() < TOLERANCE, "the mix line quotes the blind arm's price");
    assert!((number(mix_row, "Markov") - gram).abs() < TOLERANCE, "the mix line quotes the Markov's price");
    assert!((number(mix_row, "better than the blind") - (blind - mix)).abs() < 2.0 * TOLERANCE);
    assert!((number(mix_row, "better than the Markov") - (gram - mix)).abs() < 2.0 * TOLERANCE);
    let test_row = line(&out, "LINE-TEST");
    let test = number(test_row, "price");
    let test_blind = number(test_row, "blind on the test cells");
    assert!(
        (number(test_row, "better than the blind arm on the test cells") - (test_blind - test)).abs() < 2.0 * TOLERANCE,
        "the gain on the test cells is the blind price on those cells minus the price there"
    );
    // The held-out cells' own rates are the cheapest a rate read off the same cells can be, so no arm priced on those
    // cells can beat them: an oracle that is worse than the blind arm is a blind arm read off the wrong rows.
    assert!(oracle <= blind + TOLERANCE, "the oracle is {oracle:.4} and the blind arm is {blind:.4}");
}

/// **The seed reaches the training.** A line that prints a seed it did not use is the same failure as a line that prints
/// none, and this is the check that separates the two: the seed is the model's start and the order the windows are shown
/// in, so two seeds over one text cannot land on the same held price.
#[test]
fn another_seed_is_printed_and_prices_differently() {
    let first = run(SEED);
    let second = run(OTHER_SEED);
    assert_eq!(field(line(&second, "LINE-SET"), "seed").trim(), OTHER_SEED);
    assert_eq!(field(line(&second, "LINE"), "seed").trim(), OTHER_SEED);
    let a = number(line(&first, "LINE"), "held price");
    let b = number(line(&second, "LINE"), "held price");
    assert!((a - b).abs() > TOLERANCE, "two seeds, the same text, the same held price: {a:.4} and {b:.4}");
}

/// **The rate reaches the training too**, and it is the input the tree's own block quoted without printing. A line that
/// says `rate 0.05` because the constant sits in the format string passes every check above and fails here.
#[test]
fn another_rate_is_printed_and_prices_differently() {
    let base = run(SEED);
    let other = spawn(&text(), SEED, "0.2");
    assert!(other.status.success(), "the line task exited {:?}", other.status);
    let printed = String::from_utf8(other.stdout).expect("the line task prints utf-8");
    assert_eq!(field(line(&printed, "LINE-SET"), "rate").trim(), "0.2", "the set line names the rate it was given");
    assert_eq!(field(line(&printed, "LINE"), "rate").trim(), "0.2", "the LINE line names the rate it was given");
    let a = number(line(&base, "LINE"), "held price");
    let b = number(line(&printed, "LINE"), "held price");
    assert!((a - b).abs() > TOLERANCE, "two rates, the same text, the same held price: {a:.4} and {b:.4}");
}

/// **The clock is the one field two runs are allowed to differ in.** `seconds` is the wall time the run took, so it is
/// taken out before two runs are compared: a test that compares it is a test of how busy the machine was, and one that
/// fails once in ten runs teaches everyone to ignore it.
fn without_the_clock(out: &str) -> String {
    out.lines()
        .map(|row| row.split('|').filter(|field| !field.starts_with("seconds ")).collect::<Vec<_>>().join("|"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// **Nothing but the seed is a source of chance**, so the same text at the same seed prints the same lines, to the byte,
/// once the clock is out of them.
#[test]
fn the_same_seed_and_the_same_text_print_the_same_lines() {
    assert_eq!(
        without_the_clock(&run(SEED)),
        without_the_clock(&run(SEED)),
        "two runs of the same text at the same seed, with the clock taken out"
    );
}

/// A text that is not there is a failed run that names the file, and not an empty success.
#[test]
fn a_text_that_is_not_there_is_a_failure_that_names_it() {
    let out = spawn("/nonexistent/line.txt", SEED, RATE);
    assert!(!out.status.success(), "a missing text is a failed run");
    let printed = String::from_utf8(out.stdout).expect("the line task prints utf-8");
    assert!(
        printed.contains("LINE|nothing to read|/nonexistent/line.txt|"),
        "the line names the file it could not read:\n{printed}"
    );
    assert!(printed.contains(&format!("|seed {SEED}|")), "the failure carries the seed too:\n{printed}");
}
