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
/// **Which letters the walk speaks.** `latin` is the alphabet every number in the log was measured on and it must stay
/// byte for byte what it was; `arabic` adds the Arabic letters with the hamza forms folded onto alef and the diacritics
/// dropped; `both` keeps either. Everything that is not a letter of the chosen alphabet becomes one space, so a digit,
/// a punctuation mark and an Arabic-Indic digit all say the same thing: a boundary between words.
#[derive(Clone, Copy, PartialEq)]
enum Alphabet {
    Latin,
    Arabic,
    Both,
}

impl Alphabet {
    fn named(name: &str) -> Alphabet {
        match name {
            "arabic" => Alphabet::Arabic,
            "both" => Alphabet::Both,
            _ => Alphabet::Latin,
        }
    }

    fn says(self, character: char) -> bool {
        if character.is_ascii_lowercase() {
            return self != Alphabet::Arabic;
        }
        if self == Alphabet::Latin {
            return false;
        }
        matches!(character as u32,
            0x0621..=0x063A | 0x0641..=0x064A | 0x066E..=0x06D3)
    }
}

/// **A mark joins its letter, it does not separate words.** A vowel mark above or below a letter is dropped from the
/// alphabet, and dropping it as "not a letter" would put a space in the middle of a word; it is skipped before the gap
/// rule sees it.
fn is_mark(character: char) -> bool {
    matches!(character as u32, 0x0640 | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED)
}

/// **One character, as the chosen alphabet writes it.** The three hamza forms are one letter for this purpose, and the
/// vowel marks above and below the letters carry no contrast the walk can use at this alphabet, so they are dropped
/// rather than becoming a space: a space there would cut a word in two.
fn fold(character: char, alphabet: Alphabet) -> Option<char> {
    let lower = character.to_lowercase().next().unwrap_or(character);
    match lower {
        '\u{0623}' | '\u{0625}' | '\u{0622}' => alphabet.says('\u{0627}').then_some('\u{0627}'),

        other => alphabet.says(other).then_some(other),
    }
}

/// The text as the walk reads it: lower case, and anything that is not a letter of the alphabet is one space between
/// words.
fn squeeze(text: &str, alphabet: Alphabet) -> String {
    let mut out = String::with_capacity(text.len());
    let mut gap = false;
    for character in text.chars() {
        if is_mark(character) {
            continue;
        }
        match fold(character, alphabet) {
            Some(letter) => {
                if gap && !out.is_empty() {
                    out.push(' ');
                }
                gap = false;
                out.push(letter);
            }
            None => gap = true,
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("squeeze") => {
            let alphabet = Alphabet::named(&std::env::var("ALPHABET").unwrap_or_else(|_| "latin".to_string()));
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
                let squeezed = squeeze(&text, alphabet);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **A mark joins its letter.** A vowel mark is dropped from the alphabet, and dropping it as "not a letter" would
    /// put a space in the middle of a word, so the word would arrive at the walk cut in two. The same text with and
    /// without its marks has to read the same.
    #[test]
    fn a_mark_does_not_separate() {
        assert_eq!(squeeze("الْحَمْدُ", Alphabet::Arabic), squeeze("الحمد", Alphabet::Arabic));
        assert_eq!(squeeze("الْحَمْدُ", Alphabet::Arabic), "الحمد");
        assert_eq!(squeeze("الـحـمـد", Alphabet::Arabic), "الحمد");
    }

    /// **The three hamza forms are one letter.** Alef with hamza above, below and with madda are one symbol at this
    /// alphabet, so a text that spells them three ways is one text and its count of symbols is one count.
    #[test]
    fn the_hamza_forms_are_one_letter() {
        for form in ["أ", "إ", "آ"] {
            assert_eq!(squeeze(form, Alphabet::Arabic), "ا", "{form}");
        }
    }

    /// **`latin` is the alphabet every number in this lane was measured on.** It has to read exactly what the squeeze
    /// read before `ALPHABET` existed: lower-case ASCII letters, one space between words, everything else a gap.
    #[test]
    fn latin_is_the_alphabet_the_numbers_were_measured_on() {
        assert_eq!(squeeze("Hello, World! 42", Alphabet::Latin), "hello world");
        assert_eq!(squeeze("الحمد", Alphabet::Latin), "");
        assert_eq!(squeeze("الحمد abc", Alphabet::Latin), "abc");
        assert_eq!(squeeze("abc", Alphabet::Arabic), "");
        assert_eq!(squeeze("الحمد abc", Alphabet::Both), "الحمد abc");
    }
}
