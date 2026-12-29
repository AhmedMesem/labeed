//! **The two things a measurement needs, done inside the tree.**
//!
//! A corpus built from books and a weight decision judged by a break-even were both worked out
//! outside the tree, and a number that cannot be rebuilt from this file is a number nobody can check.
//!
//! `squeeze` turns texts into the alphabet the walk speaks - lower case, every character that is not
//! `a`..`z` becomes a space, runs of spaces become one - writes the result, and prints the length and
//! the sha of what it wrote.
//!
//! ```text
//! cargo run --release --bin ledger -- squeeze OUT.txt IN1.txt IN2.txt
//! ```
//!
//! `table` is the arithmetic every weight decision is judged by: a weight costs eight bits, so
//! `dL = N*dH + 8*dV` and the decision changes sign at `N = 8*|dV|/|dH|`. It prints the break-even and
//! `dL` at each length a run is measured at, with the sign read out, so "it wins" is never said
//! without the number that says at what length.
//!
//! ```text
//! cargo run --release --bin ledger -- table "FF 128->32" -3936 0.0647 199999 1192559
//! ```

use rutrix::model::sha256;

/// The text as the walk reads it: lower case, and anything that is not a letter of the alphabet is one
/// space between words.
fn squeeze(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut gap = false;
    for character in text.chars() {
        let lower = character.to_ascii_lowercase();
        if lower.is_ascii_lowercase() {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(lower);
        } else {
            gap = true;
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("squeeze") => {
            let Some(out_path) = args.get(1) else {
                eprintln!("squeeze needs an output path and at least one input");
                std::process::exit(2);
            };
            let mut joined = String::new();
            for path in &args[2..] {
                let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                    eprintln!("{path}: {e}");
                    std::process::exit(2);
                });
                let squeezed = squeeze(&text);
                println!(
                    "BOOK|{path}|{} characters in|{} in the alphabet|sha {}|measured",
                    text.chars().count(),
                    squeezed.chars().count(),
                    sha256(squeezed.as_bytes())
                );
                if !joined.is_empty() {
                    joined.push(' ');
                }
                joined.push_str(&squeezed);
            }
            std::fs::write(out_path, &joined).unwrap_or_else(|e| {
                eprintln!("{out_path}: {e}");
                std::process::exit(2);
            });
            println!(
                "SQUEEZE|{out_path}|{} characters|sha {}|measured",
                joined.chars().count(),
                sha256(joined.as_bytes())
            );
        }
        Some("table") => {
            let Some(name) = args.get(1) else {
                eprintln!("table needs a name, a dV, a dH and at least one length");
                std::process::exit(2);
            };
            let d_v: f64 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let d_h: f64 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            if d_h == 0.0 {
                println!("TABLE|{name}|dV {d_v}|dH 0|the weight term is the whole of it: 8*dV = {} bits at every length|measured", 8.0 * d_v);
                return;
            }
            let break_even = 8.0 * d_v.abs() / d_h.abs();
            // **The one line every weight decision has to print.** A change of `dV` weights costs `8*dV` bits and buys
            // `dH` bits per position, so the two cancel at `N = 8*|dV|/|dH|`; below that the cut pays and above it it does not.
            println!("BREAKEVEN|dV {d_v}|dH {d_h}|N {break_even:.0}|measured");
            println!(
                "TABLE|{name}|dV {d_v}|dH {d_h}|break even {break_even:.0} positions|measured"
            );
            for length in &args[4..] {
                let Ok(n) = length.parse::<f64>() else { continue };
                let d_l = n * d_h + 8.0 * d_v;
                let verdict = if d_l < 0.0 { "wins" } else { "loses" };
                println!(
                    "ROW|{name}|positions {n:.0}|dL {d_l:.0} bits|{verdict}|measured"
                );
            }
        }
        _ => {
            eprintln!("ledger squeeze OUT.txt IN1.txt [IN2.txt ...]");
            eprintln!("ledger table NAME dV dH N1 [N2 ...]");
            std::process::exit(2);
        }
    }
}
