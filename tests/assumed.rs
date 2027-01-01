//! **Every named constant in the tree is priced or assumed.** A value that carries neither label reads as if it were
//! measured, which is the one thing a number in this tree is not allowed to do quietly - and the one thing `J` charges
//! for: a constant a run picked and nobody priced makes `J` say the model is cheaper than it is.
//!
//! The rule is on the tree and not on one file: every `.rs` under `src/` is read, and every `const` at its top level has
//! to be in exactly one of the four lists below.
//!
//! - **`CLAIMS`** - a value with a declared grid. It costs `log2(range / step)` bits, which is the grid it was chosen
//!   from and not a guess about its shape: the shape's own integers are on `1..=v` at a step of `1`, so `4` costs `2`
//!   and `15` costs `4`, and that is the `16` bits `tests/shape.rs` prices.
//! - **`DERIVED`** - a formula of counted values. The formula is the program, carried once and not once a model, and
//!   `tests/shape.rs` checks each one against the value it is said to derive.
//! - **`ASSUMED`** - a value with no declared grid, with the run that would pick it written beside it. It is not priced
//!   at zero and it is not priced by a guess.
//! - **`REGISTRY`** - not a value a run reads: a key, a magic, a list of names, a grid itself.
//!
//! A constant in two lists fails as well: a value cannot be known and believed at the same time.

use std::collections::BTreeSet;
use std::path::Path;

/// A value with a declared grid, and the grid.
const CLAIMS: [(&str, &str); 12] = [
    ("src/net.rs::VARS", "1..=4, step 1"),
    ("src/net.rs::STEPS", "1..=6, step 1"),
    ("src/net.rs::HIDDEN", "1..=2, step 1"),
    ("src/net.rs::BITS", "1..=8, step 1"),
    ("src/net.rs::REPEATS", "1..=3, step 1"),
    ("src/net.rs::ANSWERS", "1..=2, step 1"),
    ("src/net.rs::SIDE", "1..=15, step 1"),
    ("src/net.rs::CHANNELS", "1..=3, step 1"),
    ("src/net.rs::LEVELS", "1..=2, step 1"),
    ("src/net.rs::PATCH", "1..=3, step 1"),
    // The sharpness is one of the two in `SHARP`, so the grid is declared: `log2(2/1)` is one bit.
    ("src/lib.rs::SHARPNESS", "the two in `SHARP`, step 1"),
    // The pyramid is three shapes and a run picks one: `log2(3)` bits.
    ("src/bin/net.rs::PYRAMID", "the three in `PYRAMID`"),
];

/// A value a formula fixes, and the formula - and the formula is a test, so the label comes out by a command and not by
/// reading. The two the scorer carries (`STATE_IN`, `MOVE_IN`) are not checked anywhere, so they are not here.
const DERIVED: [(&str, &str); 6] = [
    ("src/net.rs::IN", "2*VARS + 1"),
    ("src/net.rs::DIRS", "2*VARS"),
    ("src/net.rs::OUT", "DIRS + REPEATS"),
    ("src/net.rs::PIXEL", "CHANNELS * LEVELS"),
    ("src/net.rs::FILTER", "PATCH * PATCH * PIXEL"),
    ("src/net.rs::LEVELS_AT", "the thirds of the range"),
];

/// A value with no declared grid, and the run that would pick it.
const ASSUMED: [(&str, &str); 19] = [
    ("src/net.rs::GRAIN", "the step a weight is written at; the run that would pick it sweeps the grain against the held-out price"),
    ("src/net.rs::NORM_CEILING", "the length the weights are held to; the run that would pick it sweeps the ceiling against the held-out price"),
    ("src/net.rs::SHARE_CEILING", "how much of the prior one move may hold; the run that would pick it sweeps the share"),
    ("src/net.rs::MOVE_FLOOR", "the floor under a move's prior; the run that would pick it sweeps the floor"),
    ("src/net.rs::POSITION", "the numbers a painter's filter reads beside a point; the run that would pick it compares the two-place and one-place filters"),
    ("src/scorer.rs::IN", "STATE_IN + MOVE_IN; the sum reads as a formula and no test checks it, so it is assumed until one does"),
    ("src/scorer.rs::STATE_IN", "2*VARS + 1; the formula reads as one and no test checks it, so it is assumed until one does"),
    ("src/scorer.rs::MOVE_IN", "DIRS + REPEATS; the formula reads as one and no test checks it, so it is assumed until one does"),
    ("src/scorer.rs::HIDDEN", "the width the plain MLP reached the ceiling with; the run that would pick it sweeps the width"),
    ("src/scorer.rs::OUT", "twenty-four outputs over nine inputs; the run that would pick it sweeps the head's width"),
    ("src/scorer.rs::VALUE_HIDDEN", "the value head's width; the run that would pick it sweeps it"),
    ("src/bin/flip.rs::DEPTH", "how far below the state a round looks; the run that would pick it sweeps the depth"),
    ("src/bin/flip.rs::C", "the exploration weight of UCT; the run that would pick it sweeps the weight"),
    ("src/bin/net.rs::BEAM", "how many actions the search follows; the run that would pick it sweeps the beam"),
    ("src/bin/net.rs::EXPLORE", "the prior's weight against what a node has shown; the run that would pick it sweeps the weight"),
    ("src/bin/net.rs::SHIFT", "how far the shift moves the numbers; the run that would pick it sweeps the shift"),
    ("src/bin/rep.rs::PIXEL", "a copy of the cell, six; the run checks it against the cell the run prints"),
    ("src/lib.rs::BITS", "the bits in a symbol, the byte; the machine's and not a choice"),
    ("src/lib.rs::SHARP", "the two sharpnesses a run may pick; the grid itself, priced where it is picked"),
];

/// Not a value a run reads: a key, a magic, a list of names.
const REGISTRY: [&str; 34] = [
    "src/net.rs::MAGIC",
    "src/net.rs::SECTION",
    "src/net.rs::LAYER_STRIDE",
    "src/net.rs::OUT_STRIDE",
    "src/net.rs::W1_AT",
    "src/net.rs::B1_AT",
    "src/net.rs::W2_AT",
    "src/net.rs::B2_AT",
    "src/net.rs::S_W1_AT",
    "src/net.rs::S_B1_AT",
    "src/net.rs::S_W2_AT",
    "src/net.rs::S_B2_AT",
    "src/net.rs::GATE_AT",
    "src/net.rs::V_W1_AT",
    "src/net.rs::V_B1_AT",
    "src/net.rs::V_W2_AT",
    "src/net.rs::V_B2_AT",
    "src/net.rs::WIN_AT",
    "src/net.rs::WIN_B_AT",
    "src/net.rs::WIN_W2_AT",
    "src/net.rs::WIN_B2_AT",
    "src/net.rs::PYR_AT",
    "src/net.rs::PYR_B_AT",
    "src/net.rs::PYR_W2_AT",
    "src/net.rs::PYR_B2_AT",
    "src/net.rs::PAINT_AT",
    "src/net.rs::PAINT_B_AT",
    "src/net.rs::PAINT_W2_AT",
    "src/net.rs::PAINT_B2_AT",
    "src/net.rs::PAINT_WPOS_AT",
    "src/scorer.rs::SECTION",
    "src/lib.rs::OPS",
    "src/bin/net.rs::READS",
    "src/bin/rep.rs::PROBLEMS",
];

/// Every `.rs` file under a directory, in a fixed order.
fn sources(at: &Path, into: &mut Vec<std::path::PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(at)
        .unwrap_or_else(|error| panic!("{}: {error}", at.display()))
        .map(|entry| entry.expect("an entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            sources(&path, into);
        } else if path.extension().is_some_and(|e| e == "rs") {
            into.push(path);
        }
    }
}

#[test]
fn every_named_constant_is_priced_or_assumed() {
    let mut files = Vec::new();
    sources(Path::new("src"), &mut files);
    assert!(files.len() >= 4, "the tree was not walked: {} files", files.len());
    let mut labelled: Vec<String> = Vec::new();
    for (name, _) in CLAIMS {
        labelled.push(name.to_string());
    }
    for (name, _) in DERIVED {
        labelled.push(name.to_string());
    }
    for (name, _) in ASSUMED {
        labelled.push(name.to_string());
    }
    for name in REGISTRY {
        labelled.push(name.to_string());
    }
    let counts: BTreeSet<String> = labelled.iter().cloned().collect();
    assert_eq!(counts.len(), labelled.len(), "a constant is in two lists");
    let mut unlabelled = Vec::new();
    let mut seen = 0usize;
    for path in &files {
        let source = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let file = path.to_string_lossy().replace('\\', "/");
        for line in source.lines() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("pub const ").or_else(|| trimmed.strip_prefix("const ")) else {
                continue;
            };
            let Some(name) = rest.split(':').next() else { continue };
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            seen += 1;
            let key = format!("{file}::{name}");
            if !counts.contains(&key) {
                unlabelled.push(key);
            }
        }
    }
    unlabelled.sort();
    unlabelled.dedup();
    assert!(seen >= 40, "the tree was not read: {seen} constants");
    assert!(unlabelled.is_empty(), "constants with no label: {unlabelled:?}");
}
