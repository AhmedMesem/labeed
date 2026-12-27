//! The two things every command needs: a file, and a line on standard output that does not panic
//! when the reader has gone.

use std::io::Write;

/// Print one line, and ignore a closed pipe so a command piped into `head` is not a panic.
pub fn say(line: std::fmt::Arguments) {
    let _ = writeln!(std::io::stdout().lock(), "{line}");
}

pub fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{path}: {error}"))
}
