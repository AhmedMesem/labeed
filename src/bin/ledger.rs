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

/// **A shuffle the seed decides and nothing else does.** xorshift64*, the shifts 12, 25, 27 and the final multiply, with
/// the seed set into the state: the same seed has to give the same ground on every machine and in every run, because the
/// point of the shuffle is that where a sentence sits in the file cannot choose its side of the cut. A clock or a system
/// seed would make the ground a different ground on the next run and no number taken on it comparable to the one before.
///
/// **This one is the identity of the ground already published**, so it stays even though another implementation uses a
/// different generator: the shas on main were taken with it, and changing it would change the ground under numbers that
/// have already been quoted.
struct Draw(u64);

impl Draw {
    fn seeded(seed: u64) -> Draw {
        Draw(seed | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number below `bound`. The modulo's small bias over a range this wide is far under the one line the cut moves by
    /// when the seed changes, so it is not a bias the ground carries.
    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// **The generator another implementation writes the split with**: xorshift on the shifts 13, 7 and 17, no constant
/// multiply, the state is the output, and the seed goes into the state as `seed | 1`. It is kept apart from `Draw`
/// because the two give different orders from the same seed and a ground is its sha, not its seed.
struct Rng(u64);

impl Rng {
    fn seeded(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 13;
        self.0 ^= self.0 << 7;
        self.0 ^= self.0 >> 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// **A ground: the sentences shuffled by a seed, the price cut off the front of the shuffled order, the rest kept for the
/// walk.** Cutting the front of a shuffled list is a sample of sentences and not a sample of the file's order, which is
/// the difference between a price that says how the walk generalises and one that says how well it read the last pages.
fn split(lines: Vec<String>, seed: u64, eval_chars: usize) -> (String, String, usize, usize) {
    let mut lines = lines;
    let mut draw = Draw::seeded(seed);
    for at in (1..lines.len()).rev() {
        let other = draw.below(at + 1);
        lines.swap(at, other);
    }
    let mut train = String::new();
    let mut eval = String::new();
    let mut train_lines = 0;
    let mut eval_lines = 0;
    let mut taken = 0;
    for line in lines {
        if taken < eval_chars {
            taken += line.chars().count();
            eval_lines += 1;
            if !eval.is_empty() {
                eval.push(' ');
            }
            eval.push_str(&line);
        } else {
            train_lines += 1;
            if !train.is_empty() {
                train.push(' ');
            }
            train.push_str(&line);
        }
    }
    (train, eval, train_lines, eval_lines)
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
        Some("sources") => {
            let (Some(out_dir), Some(seed), Some(cut)) = (args.get(1), args.get(2), args.get(3)) else {
                eprintln!("ledger sources OUT_DIR SEED CUT INPUT...");
                std::process::exit(2);
            };
            let seed: u64 = seed.parse().unwrap_or(11);
            let cut: usize = cut.parse().unwrap_or(90);
            for path in &args[4..] {
                let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                    eprintln!("{path}: {e}");
                    std::process::exit(2);
                });
                let mut docs: Vec<&str> = text.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
                let mut draw = Rng::seeded(seed);
                for at in (1..docs.len()).rev() {
                    let other = draw.below(at + 1);
                    docs.swap(at, other);
                }
                let at = docs.len() * cut / 100;
                let (train, eval) = docs.split_at(at);
                let stem = std::path::Path::new(path)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "source".to_string());
                let written = |docs: &[&str]| {
                    let mut out = String::new();
                    for doc in docs {
                        out.push_str(doc);
                        out.push('\n');
                    }
                    out
                };
                let train_text = written(train);
                let eval_text = written(eval);
                for (side, body, count) in [
                    ("train", &train_text, train.len()),
                    ("eval", &eval_text, eval.len()),
                ] {
                    let out_path = format!("{out_dir}/{stem}-{side}.txt");
                    std::fs::write(&out_path, body).unwrap_or_else(|e| {
                        eprintln!("{out_path}: {e}");
                        std::process::exit(2);
                    });
                    println!(
                        "SOURCE|{stem}|{side}|{count} documents|{} characters|sha {}|seed {seed}|cut {cut}|measured",
                        body.chars().count(),
                        sha256(body.as_bytes())
                    );
                }
            }
        }
        Some("ground") => {
            let alphabet = Alphabet::named(&std::env::var("ALPHABET").unwrap_or_else(|_| "latin".to_string()));
            let (Some(train_path), Some(eval_path)) = (args.get(1), args.get(2)) else {
                eprintln!("ledger ground TRAIN_OUT EVAL_OUT SEED EVAL_CHARS INPUT...");
                std::process::exit(2);
            };
            let seed: u64 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(11);
            let eval_chars: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(1_192_560);
            let mut lines: Vec<String> = Vec::new();
            let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
            let mut empty = 0;
            let mut repeat = 0;
            for path in &args[5..] {
                let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                    eprintln!("{path}: {e}");
                    std::process::exit(2);
                });
                for line in text.lines() {
                    let line = squeeze(line, alphabet);
                    if line.is_empty() {
                        empty += 1;
                    } else if seen.insert(line.clone()) {
                        lines.push(line);
                    } else {
                        repeat += 1;
                    }
                }
            }
            let (train, eval, train_lines, eval_lines) = split(lines, seed, eval_chars);
            std::fs::write(train_path, &train).unwrap_or_else(|e| {
                eprintln!("{train_path}: {e}");
                std::process::exit(2);
            });
            std::fs::write(eval_path, &eval).unwrap_or_else(|e| {
                eprintln!("{eval_path}: {e}");
                std::process::exit(2);
            });
            let mut symbols: Vec<char> = Vec::new();
            for character in train.chars().chain(eval.chars()) {
                if !symbols.contains(&character) {
                    symbols.push(character);
                }
            }
            symbols.sort_unstable();
            println!(
                "GROUND|train|{train_path}|{train_lines} lines|{} characters|sha {}|seed {seed}|measured",
                train.chars().count(),
                sha256(train.as_bytes())
            );
            println!(
                "GROUND|eval|{eval_path}|{eval_lines} lines|{} characters|sha {}|seed {seed}|measured",
                eval.chars().count(),
                sha256(eval.as_bytes())
            );
            println!("DROPPED|{empty} lines empty after the squeeze|{repeat} lines a repeat of one already taken");
            println!(
                "ALPHABET|{}|{} symbols|{}|measured",
                match alphabet {
                    Alphabet::Latin => "latin",
                    Alphabet::Arabic => "arabic",
                    Alphabet::Both => "both",
                },
                symbols.len(),
                symbols.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ")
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

    /// **The seed decides the cut.** The same lines and the same seed have to give the same two sides on every run, or
    /// two runs are two grounds and the numbers taken on them are not the same number twice.
    #[test]
    fn the_seed_decides_the_cut() {
        let lines: Vec<String> = (0..500).map(|at| format!("سطر {at} من الارض")).collect();
        let (train, eval, train_lines, eval_lines) = split(lines.clone(), 11, 1000);
        let again = split(lines.clone(), 11, 1000);
        assert_eq!((train.clone(), eval.clone()), (again.0, again.1));
        assert_eq!((train_lines, eval_lines), (again.2, again.3));
        let other = split(lines, 12, 1000);
        assert_ne!(eval, other.1);
    }

    /// **The cut is not the end of the file.** A price taken on the last pages says how well the walk read those pages;
    /// the shuffled cut says how it reads a sentence, so the eval side cannot be a suffix of the input. The lines carry
    /// no space of their own, so the eval side splits back into the lines it was built from.
    #[test]
    fn the_cut_is_not_the_end_of_the_file() {
        let lines: Vec<String> = (0..200).map(|at| format!("l{at:03}")).collect();
        let (_, eval, _, _) = split(lines.clone(), 7, 200);
        let got: Vec<&str> = eval.split(' ').collect();
        assert_eq!(got.len(), 50, "{got:?}");
        let tail: Vec<String> = lines[150..].to_vec();
        assert_ne!(got.iter().map(|l| l.to_string()).collect::<Vec<_>>(), tail);
    }

}
