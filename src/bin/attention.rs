//! The attention run, on a command line.
//!
//! The transformer in `hex.rs`, trained and measured. Every number it prints is the run's own,
//! and the two that matter are on the same line: bits a character on the positions it trained
//! on, and bits a character on text it never saw.
//!
//! ```text
//! cargo run --release --bin attention                     # the crate's own corpus, 20,000 positions
//! STEPS=300000 cargo run --release --bin attention        # the same, trained
//! TRAIN=... TEST=... STEPS=300000 cargo run --release --bin attention
//! ```
//!
//! `STEPS=0` is the run before any learning: the two numbers it prints are the ones the
//! trained run has to beat.

fn main() {
    rutrix::hex::attention_run();
}
