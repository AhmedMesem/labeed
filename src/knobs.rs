//! **The two ways a run reads its environment.** `number` and `real` were written out in `transformer/mod.rs`, `geom.rs`,
//! `stats.rs` and `state.rs`, the same four lines each time: a key, a fallback, and a parse that falls back when the value is
//! missing or is not the type asked for. They are one reader here, so a run that reads `STEPS=2000` reads it the same way
//! from every binary in the tree.
//!
//! **What is not here.** `spark`, the seeded random, looks like the same duplication and is not: the transformer's takes the
//! salt times `0xC2B2AE3D27D4EB4F` and the two-level model's takes it times `0xD1B5_4A32_D192_ED03`, so the two draw
//! different weights from the same seed. Moving either onto the other's constant would move every weight in that model, which
//! is a change to the numbers and not to the spelling; the two stay where they are until someone measures the move.

/// **A count from the environment, or the fallback.** A key that is missing, or that does not parse as a `usize`, reads as
/// the fallback and never as an error: a run's shape is a knob and not an input file.
pub fn number(name: &str, fallback: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(fallback)
}

/// **A real from the environment, or the fallback**, on the same rule as `number`.
pub fn real(name: &str, fallback: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(fallback)
}

/// **A switch from the environment, read by value.** Empty and `0` are off, anything else is on. The reader exists because
/// the other spelling - `env::var("X").is_ok()` - is `true` for `X=0`, so a key that says off turned the path on: `HALLUC=0`
/// built the whole hallucination pass and held 1.35 GB while it said `0`. `tests/contradictions.rs` refuses that spelling
/// anywhere under `src/`.
pub fn flag(name: &str) -> bool {
    std::env::var(name).map(|value| !value.is_empty() && value != "0").unwrap_or(false)
}

/// **A path from the environment, or the path the tree uses when it is not named.** One key has one fallback: `CORPUS`
/// defaulted to `corpus/train.txt` in four readers and to the empty string in two, so a run that named no corpus read the
/// real file in the price and nothing at all in the pass that prints the mixture - one key, two answers, and no line that
/// compares them. Empty and `0` are not a path.
pub fn path_of(name: &str, fallback: &str) -> String {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() && value != "0" => value,
        _ => fallback.to_string(),
    }
}
