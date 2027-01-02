//! **The tree's coders, one byte stream in and one out**, so a check written in another language can run them.
//!
//! The compressors in `src/int8.rs` are the ones the store is actually written with, and a compressor battery
//! that compares a different implementation to a provable floor is a check on that implementation and not on
//! this tree. This binary is the seam: `coder <name>` reads standard input, writes standard output, and exits
//! non-zero with a message on standard error when the name is not one it has.
//!
//! `store` is the identity, and it is here on purpose: a battery needs a null coder that passes every
//! incompressible source and fails every compressible one, so that a check which has stopped biting is visible.

use std::io::{Read, Write};
use std::process::ExitCode;

use labeed::int8;

fn main() -> ExitCode {
    let name = std::env::args().nth(1).unwrap_or_default();
    let mut input = Vec::new();
    if let Err(error) = std::io::stdin().read_to_end(&mut input) {
        eprintln!("standard input: {error}");
        return ExitCode::from(2);
    }
    let out = match name.as_str() {
        "store" => input,
        "lz77" => int8::lz77(&input),
        "huffman" => int8::huffman_encode(&input),
        other => {
            eprintln!("{other}: not a coder here; the coders are store, lz77, huffman");
            return ExitCode::from(2);
        }
    };
    match std::io::stdout().write_all(&out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("standard output: {error}");
            ExitCode::from(2)
        }
    }
}
