//! **Every mode the binary has, run once on a file small enough to keep.**
//!
//! The suite passed while `MODE=tree` and `BITSEARCH` with a beam of no bits both fell over: the tests built the pieces
//! and nothing ever ran the binary's own paths, so a crash in the assembly of them was green. Each test here runs the
//! binary and fails on its exit code, which is the only thing that would have caught either of them.

use std::io::Write;
use std::process::Command;

/// The binary this test is about, as cargo built it for this test run.
fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_net")
}

/// A directory of its own per test, so two runs of the suite do not share a file.
fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("labeed-modes-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

/// A text long enough for a window and a held-out part, and not a byte longer than it needs to be.
fn text(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("t.txt");
    let mut file = std::fs::File::create(&path).expect("a text file");
    let bytes: Vec<u8> = (0..8000).map(|i| b'a' + (i * 7 % 26) as u8).collect();
    file.write_all(&bytes).expect("the text's bytes");
    path
}

/// A binary PPM: `P6`, three bytes a pixel, and every pixel different from its neighbour.
fn image(dir: &std::path::Path, side: usize) -> std::path::PathBuf {
    let path = dir.join("oak.ppm");
    let mut out = format!("P6\n{side} {side}\n255\n").into_bytes();
    for row in 0..side {
        for col in 0..side {
            out.push(((row * 3) % 256) as u8);
            out.push(((col * 5) % 256) as u8);
            out.push(((row + col) % 256) as u8);
        }
    }
    std::fs::write(&path, out).expect("an image");
    path
}

#[test]
fn the_line_mode_runs_and_says_so() {
    let dir = scratch("line");
    let text = text(&dir);
    let run = Command::new(binary())
        .env("MODE", "line")
        .env("TEXT", &text)
        .env("LINE", "15")
        .output()
        .expect("the binary runs");
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "the line mode exited {:?}: {said}", run.status.code());
    assert!(said.contains("LINE|set"), "the line mode printed no result: {said}");
}

#[test]
fn a_beam_of_no_bits_is_a_beam_of_one() {
    // **The crash this test exists for.** `BEAM_BITS=0` emptied the beam and the best-prefix `remove(0)` panicked on it;
    // the run has to come back with a prefix to take, and the line says the width it used.
    let dir = scratch("beam");
    let text = text(&dir);
    let run = Command::new(binary())
        .env("MODE", "line")
        .env("TEXT", &text)
        .env("LINE", "15")
        .env("BITSEARCH", "4")
        .env("BEAM_BITS", "0")
        .output()
        .expect("the binary runs");
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "a beam of no bits exited {:?}: {said}", run.status.code());
    assert!(said.contains("beam 1 bits wide"), "the beam was not raised to one: {said}");
}

#[test]
fn the_tree_mode_runs_on_an_image() {
    let dir = scratch("tree");
    let image = image(&dir, 200);
    let run = Command::new(binary())
        .env("MODE", "tree")
        .env("TREE", &image)
        .env("PAINT", dir.join("made.ppm"))
        .env("EPOCHS", "1")
        .output()
        .expect("the binary runs");
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "the tree mode exited {:?}: {said}", run.status.code());
    assert!(said.contains("TREE|set"), "the tree mode printed no result: {said}");
}
