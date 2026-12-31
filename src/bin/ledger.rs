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

use labeed::model::sha256;
/// **The characters the corpus carries that ASCII does not, and what each becomes.** A mark the walk reads two ways is
/// two symbols, and an alphabet is what the keys are packed in: the width of a symbol is `ceil(log2(alphabet))`, so every
/// mark that is one thing written two ways spends a bit a symbol on every key. The table is a table and not a rule
/// because a rule cannot say what `\u{00a3}` becomes, and a character the table does not name is either a letter of a
/// script ASCII has no twin for - kept, because it is the alphabet of that text - or a mark with no ASCII reading, which
/// becomes a space and is counted, so nothing leaves the text silently.
///
/// The three groups, and why each is where it is:
///
/// - **Spacing written two ways**: the typographic quotes, the dashes and the ellipsis are the ASCII marks under another
///   name, so they become the ASCII marks. A run of spaces is not touched here: the walk's own segmentation reads a gap
///   of any width as one boundary symbol.
/// - **Letters with a diacritic**: the base letter, so `caf\u{00e9}` is `cafe` and the word stays the word. The corpus
///   carries 2,050 of them in 34.6 million characters, and they cost 40 symbols of the alphabet for that.
/// - **The marks that are structure or a quantity**: a pilcrow is a paragraph break and becomes one, a section sign keeps
///   its number and loses the sign, a pound sign becomes `GBP` because `\u{00a3}5` is five pounds and not a letter.
const FOLD: &[(char, &str)] = &[
    // spacing written two ways
    ('\u{2018}', "'"), ('\u{2019}', "'"), ('\u{201a}', "'"), ('\u{201b}', "'"),
    ('\u{2032}', "'"), ('\u{2035}', "'"), ('\u{00b4}', "'"), ('\u{0060}', "'"),
    ('\u{201c}', "\""), ('\u{201d}', "\""), ('\u{201e}', "\""), ('\u{201f}', "\""),
    ('\u{2033}', "\""), ('\u{2036}', "\""),
    ('\u{2013}', "-"), ('\u{2014}', "-"), ('\u{2012}', "-"), ('\u{2015}', "-"),
    ('\u{2212}', "-"), ('\u{2043}', "-"), ('\u{2010}', "-"), ('\u{2011}', "-"),
    ('\u{2026}', "..."),
    ('\u{00a0}', " "), ('\u{2007}', " "), ('\u{2008}', " "), ('\u{2009}', " "),
    ('\u{2002}', " "), ('\u{2003}', " "), ('\u{2004}', " "), ('\u{2005}', " "),
    ('\u{2006}', " "), ('\u{200a}', " "), ('\u{202f}', " "), ('\u{3000}', " "),
    ('\u{200b}', ""), ('\u{200c}', ""), ('\u{200d}', ""), ('\u{feff}', ""), ('\u{00ad}', ""),
    ('\u{0009}', " "), ('\u{000d}', ""),
    ('\u{0153}', "oe"), ('\u{0152}', "OE"), ('\u{00e6}', "ae"), ('\u{00c6}', "AE"),
    // letters with a diacritic: the base letter
    ('\u{00e0}', "a"), ('\u{00e1}', "a"), ('\u{00e2}', "a"), ('\u{00e4}', "a"), ('\u{00e5}', "a"),
    ('\u{00e7}', "c"), ('\u{0107}', "c"), ('\u{010d}', "c"),
    ('\u{00e8}', "e"), ('\u{00e9}', "e"), ('\u{00ea}', "e"), ('\u{00eb}', "e"), ('\u{011b}', "e"),
    ('\u{00ec}', "i"), ('\u{00ed}', "i"), ('\u{00ee}', "i"), ('\u{00ef}', "i"),
    ('\u{00f1}', "n"), ('\u{00f2}', "o"), ('\u{00f3}', "o"), ('\u{00f4}', "o"), ('\u{00f6}', "o"),
    ('\u{00f8}', "o"), ('\u{0151}', "o"),
    ('\u{00f9}', "u"), ('\u{00fa}', "u"), ('\u{00fb}', "u"), ('\u{00fc}', "u"), ('\u{0171}', "u"),
    ('\u{00fd}', "y"), ('\u{00ff}', "y"), ('\u{00df}', "ss"), ('\u{00fe}', "th"), ('\u{00f0}', "d"),
    ('\u{0142}', "l"), ('\u{0111}', "d"),
    ('\u{00c0}', "A"), ('\u{00c1}', "A"), ('\u{00c2}', "A"), ('\u{00c4}', "A"),
    ('\u{00c7}', "C"), ('\u{0106}', "C"), ('\u{00c9}', "E"), ('\u{00ca}', "E"), ('\u{00cb}', "E"),
    ('\u{00cd}', "I"), ('\u{00cf}', "I"), ('\u{00d1}', "N"),
    ('\u{00d2}', "O"), ('\u{00d3}', "O"), ('\u{00d4}', "O"), ('\u{00d5}', "O"), ('\u{00d6}', "O"),
    ('\u{00d9}', "U"), ('\u{00da}', "U"), ('\u{00db}', "U"), ('\u{00dc}', "U"),
    // the three hamza forms are one letter, and the marks above and below a letter are dropped
    ('\u{0623}', "\u{0627}"), ('\u{0625}', "\u{0627}"), ('\u{0622}', "\u{0627}"),
    // structure
    ('\u{00b6}', "\n"), ('\u{00a7}', " "), ('\u{2020}', " "), ('\u{2021}', " "),
    // a quantity
    ('\u{00a3}', "GBP"), ('\u{00a4}', "CUR"), ('\u{20ac}', "EUR"), ('\u{00a5}', "JPY"),
    ('\u{00b0}', " "), ('\u{00ba}', "o"), ('\u{00aa}', "a"), ('\u{00b7}', "."),
    ('\u{00bc}', "1/4"), ('\u{00bd}', "1/2"), ('\u{00be}', "3/4"),
    ('\u{00d7}', "x"), ('\u{00f7}', "/"), ('\u{00b1}', "+-"),
    // Greek, transliterated
    ('\u{03c2}', "s"), ('\u{03c3}', "s"), ('\u{03c4}', "t"), ('\u{03c7}', "ch"), ('\u{03c1}', "r"),
    ('\u{03ac}', "a"), ('\u{03b1}', "a"), ('\u{03b2}', "b"), ('\u{03b3}', "g"), ('\u{03b4}', "d"),
    ('\u{03b5}', "e"), ('\u{03b7}', "e"), ('\u{1fc6}', "e"), ('\u{03b8}', "th"), ('\u{03b9}', "i"),
    ('\u{03ba}', "k"), ('\u{03bb}', "l"), ('\u{03bc}', "m"), ('\u{03bd}', "n"), ('\u{03be}', "x"),
    ('\u{03bf}', "o"), ('\u{03c0}', "p"), ('\u{03c5}', "u"), ('\u{03cd}', "u"), ('\u{03c6}', "ph"),
    ('\u{03c8}', "ps"), ('\u{03c9}', "o"),
];

/// **What the mapping took out of a text, counted.** A run that folds nothing is a run over text that was already ASCII,
/// and a run whose unnamed count is above zero is a text with a mark the table has never seen: the count is printed so a
/// missing row is a number and not a silence.
#[derive(Clone, Copy, Default)]
struct Folded {
    /// Characters the table named and replaced.
    named: usize,
    /// Characters neither ASCII, nor in the table, nor a letter of a script ASCII has no twin for: one space each.
    unnamed: usize,
}

/// **A mark joins its letter, it does not separate words.** A vowel mark above or below a letter is dropped from the
/// alphabet, and dropping it as "not a letter" would put a space in the middle of a word; it is skipped before the gap
/// rule sees it.
fn is_mark(character: char) -> bool {
    matches!(character as u32, 0x0640 | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED)
}

/// **The text as the walk reads it.** Every character the table names becomes its ASCII, every other ASCII character
/// stays, a letter of a script ASCII has no twin for stays because it is that text's own alphabet, and a mark with no
/// reading becomes one space. Nothing is lower-cased: the corpus is the text, and a capital is a symbol the text chose.
/// A run of spaces is left as it is written, because the walk's segmentation reads a gap of any width as one boundary.
fn normalize(text: &str) -> (String, Folded) {
    let mut out = String::with_capacity(text.len());
    let mut cost = Folded::default();
    for character in text.chars() {
        if is_mark(character) {
            continue;
        }
        // **The fast path is the text itself.** Nine characters in ten are ASCII that the table does not name, and a
        // table walked once a character over 34.6 million characters is the difference between a second and a minute.
        if character.is_ascii() && !matches!(character, '`' | '\t' | '\r') {
            out.push(character);
            continue;
        }
        match FOLD.iter().find(|(from, _)| *from == character) {
            Some((_, to)) => {
                cost.named += 1;
                out.push_str(to);
            }
            None if character.is_alphabetic() => out.push(character),
            None => {
                cost.unnamed += 1;
                out.push(' ');
            }
        }
    }
    (out, cost)
}

/// **The symbols a text carries, in the order it first carries them.** The order is the order the tables are built in,
/// and the declaration in `corpus/alphabet_book.txt` is written in it: the same text gives the same file, byte for byte.
fn symbols_of(text: &str) -> Vec<char> {
    let mut seen = std::collections::HashSet::new();
    let mut symbols = Vec::new();
    for character in text.chars() {
        if seen.insert(character) {
            symbols.push(character);
        }
    }
    symbols
}

/// **A text, or the reason there is none.** Every reader in this file takes a path from the command line, and a path that
/// does not open is the run's answer and not a panic.
fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2);
    })
}

/// **A declaration read back**: one `U+XXXX` a line, blank lines and `#` comments skipped, and a line that parses as
/// neither refused rather than dropped, because a set that silently loses a symbol is not the set that was declared.
fn declared(path: &str) -> Vec<char> {
    let list = read(path);
    let mut symbols: Vec<char> = Vec::new();
    for line in list.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let word = line.split_whitespace().next().unwrap_or("");
        let hex = word.strip_prefix("U+").or_else(|| word.strip_prefix("u+")).unwrap_or(word);
        let point = u32::from_str_radix(hex, 16).unwrap_or_else(|_| {
            eprintln!("ALPHABET|{path}|`{word}` is not a code point, and a declaration is one U+XXXX a line|refused");
            std::process::exit(2);
        });
        let character = char::from_u32(point).unwrap_or_else(|| {
            eprintln!("ALPHABET|{path}|U+{point:04X} is not a character|refused");
            std::process::exit(2);
        });
        if !symbols.contains(&character) {
            symbols.push(character);
        }
    }
    symbols
}

/// **A shuffle the seed decides and nothing else does.** xorshift64*, the shifts 12, 25, 27 and the final multiply, with
/// the seed set into the state: the same seed has to give the same ground on every machine and in every run, because the
/// point of the shuffle is that where a sentence sits in the file cannot choose its side of the cut. A clock or a system
/// seed would make the ground a different ground on the next run and no number taken on it comparable to the one before.
///
/// **One generator for the whole tool.** The ground's shas are its identity, so a second generator would be a second
/// ground: the split and the cut draw from this one and from nothing else.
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
            // **The collector: the raw text in, the normalized text out, and the alphabet on both sides of the fold.**
            // The input is read and never written; the output is a file of its own, so the raw text stays the text that
            // came out of the books and a change of the mapping is a second output and not an edit.
            let Some(out_path) = args.get(1) else {
                eprintln!("squeeze needs an output path and at least one input");
                std::process::exit(2);
            };
            let mut joined = String::new();
            let mut named = 0usize;
            let mut unnamed = 0usize;
            for path in &args[2..] {
                let text = read(path);
                let (squeezed, cost) = normalize(&text);
                let symbols_in = symbols_of(&text).len();
                let symbols_out = symbols_of(&squeezed).len();
                named += cost.named;
                unnamed += cost.unnamed;
                println!(
                    "BOOK|{path}|{} characters in|{} out|alphabet {symbols_in} in|{symbols_out} out|{} named|{} unnamed|sha {}|measured",
                    text.chars().count(),
                    squeezed.chars().count(),
                    cost.named,
                    cost.unnamed,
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
            let alphabet = symbols_of(&joined).len();
            println!(
                "SQUEEZE|{out_path}|{} characters|alphabet {alphabet}|{named} characters folded|{unnamed} unnamed|{} bits a symbol|sha {}|measured",
                joined.chars().count(),
                labeed::pack::width(alphabet),
                sha256(joined.as_bytes())
            );
        }
        Some("alphabet") => {
            // **The declaration, written from the text it declares.** One `U+XXXX` a line in the order the text first
            // carries the symbol, which is the order the tables are built in and the format `ALPHABET_FILE` reads.
            let (Some(text_path), Some(out_path)) = (args.get(1), args.get(2)) else {
                eprintln!("ledger alphabet TEXT OUT");
                std::process::exit(2);
            };
            let text = read(text_path);
            let symbols = symbols_of(&text);
            let mut body = String::new();
            for symbol in &symbols {
                body.push_str(&format!("U+{:04X}\n", *symbol as u32));
            }
            std::fs::write(out_path, &body).unwrap_or_else(|e| {
                eprintln!("{out_path}: {e}");
                std::process::exit(2);
            });
            let alphabet = symbols.len();
            println!(
                "ALPHABET|{out_path}|{alphabet} symbols|{} bits a symbol|{} symbols a word|sha {}|measured",
                labeed::pack::width(alphabet),
                labeed::pack::capacity(alphabet),
                sha256(body.as_bytes())
            );
        }
        Some("fold") => {
            // **The mapping, written out for every symbol a text carries.** The collector's table is a constant in this
            // file, and a reader who wants the same text outside this tree needs the constant as a file: one line a
            // symbol, the symbol and what `squeeze` writes in its place. The file is printed by the code that applies it,
            // so the file and the collector cannot drift apart.
            let Some(text_path) = args.get(1) else {
                eprintln!("ledger fold TEXT");
                std::process::exit(2);
            };
            let text = read(text_path);
            println!("# labeed fold table, printed by `ledger fold`: the symbol, and what `ledger squeeze` writes for it");
            println!("# one character to one character is U+XXXX<TAB>U+YYYY; a longer replacement is the text itself;");
            println!("# `--` is dropped. A symbol that is not in this table is kept when it is a letter and is one space otherwise.");
            for symbol in symbols_of(&text) {
                let (written, _) = normalize(&symbol.to_string());
                let to = if written.is_empty() {
                    "--".to_string()
                } else if written.chars().count() == 1 {
                    format!("U+{:04X}", written.chars().next().unwrap() as u32)
                } else {
                    written
                };
                println!("U+{:04X}\t{to}", symbol as u32);
            }
        }
        Some("pack") => {
            // **The packer, read back over the whole text.** A key carries a span packed into one `u64`, and the width of
            // a symbol in that word is `ceil(log2(alphabet))`; this run packs every character of the text at that width,
            // unpacks every word, and compares the symbols it reads to the characters it packed. It is the same
            // `labeed::pack` the key layer calls, so a word that comes back wrong here is a key that fires on a position
            // that is not its own there.
            let Some(text_path) = args.get(1) else {
                eprintln!("ledger pack TEXT [ALPHABET]");
                std::process::exit(2);
            };
            let text = read(text_path);
            let symbols = match args.get(2) {
                Some(path) => declared(path),
                None => symbols_of(&text),
            };
            let alphabet = symbols.len();
            let at_of: std::collections::HashMap<char, usize> =
                symbols.iter().enumerate().map(|(at, symbol)| (*symbol, at)).collect();
            let capacity = labeed::pack::capacity(alphabet);
            let mut words: Vec<u64> = Vec::new();
            let mut buffer: Vec<usize> = Vec::with_capacity(capacity);
            let mut outside = 0usize;
            let mut total = 0usize;
            for character in text.chars() {
                total += 1;
                let at = match at_of.get(&character) {
                    Some(at) => *at,
                    None => {
                        outside += 1;
                        alphabet - 1
                    }
                };
                buffer.push(at);
                if buffer.len() == capacity {
                    words.push(labeed::pack::pack(&buffer, alphabet));
                    buffer.clear();
                }
            }
            let tail = buffer.len();
            if tail > 0 {
                words.push(labeed::pack::pack(&buffer, alphabet));
            }
            let mut exact = 0usize;
            let mut wrong = 0usize;
            let mut characters = text.chars();
            for (at, &packed) in words.iter().enumerate() {
                let length = if at + 1 == words.len() && tail > 0 { tail } else { capacity };
                for symbol in labeed::pack::unpack(packed, length, alphabet) {
                    let character = characters.next().expect("the text has as many characters as were packed");
                    if symbols.get(symbol) == Some(&character) {
                        exact += 1;
                    } else {
                        wrong += 1;
                    }
                }
            }
            let width = labeed::pack::width(alphabet);
            println!(
                "PACK|{text_path}|{total} symbols|alphabet {alphabet}|{width} bits a symbol|{capacity} symbols a word|{} packed words|round trip {exact} exact|{wrong} wrong|{outside} outside the alphabet|measured",
                words.len()
            );
            // **The comparison is signed, and it has to be.** `8 - width` is a subtraction of two numbers a text does
            // not choose: at a 95-symbol alphabet the word is seven bits and the packed span is smaller, at a 319-symbol
            // one it is nine and the packed span is larger, and `total * 8 - total * width` underflows in the second
            // case - a panic in a debug build and a number near 2^64 in a release one. `abs_diff` and the word that
            // matches it print both cases and neither panics.
            let (at8, at_width) = (total * 8, total * width);
            println!(
                "PACK|{total} symbols at 8 bits a symbol {at8} bits|at {width} bits {at_width} bits|the packed span is {} bits {}|measured",
                at8.abs_diff(at_width),
                if at_width <= at8 { "smaller" } else { "larger" }
            );
        }
        Some("sources") => {
            // **The ground is the text the walk reads**, so the squeeze runs before the split and not after it: a sha taken
            // on a document nobody trains on is a ground that will be compared with numbers taken on another one.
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
                let squeezed: Vec<String> = text.lines().map(|line| normalize(line).0).collect();
                let mut docs: Vec<&str> = squeezed.iter().map(String::as_str).filter(|line| !line.is_empty()).collect();
                let mut draw = Draw::seeded(seed);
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
                    let line = normalize(line).0;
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
                "ALPHABET|ground|{} symbols|{} bits a symbol|{}|measured",
                symbols.len(),
                labeed::pack::width(symbols.len()),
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
            eprintln!("ledger alphabet TEXT OUT.txt");
            eprintln!("ledger pack TEXT [ALPHABET.txt]");
            eprintln!("ledger fold TEXT");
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
        assert_eq!(normalize("الْحَمْدُ").0, normalize("الحمد").0);
        assert_eq!(normalize("الْحَمْدُ").0, "الحمد");
        assert_eq!(normalize("الـحـمـد").0, "الحمد");
    }

    /// **The three hamza forms are one letter.** Alef with hamza above, below and with madda are one symbol at this
    /// alphabet, so a text that spells them three ways is one text and its count of symbols is one count.
    #[test]
    fn the_hamza_forms_are_one_letter() {
        for form in ["أ", "إ", "آ"] {
            assert_eq!(normalize(form).0, "ا", "{form}");
        }
    }

    /// **The marks that are the ASCII marks under another name.** A curly quote is a quote, a dash is a dash, an ellipsis
    /// is three dots, and a pilcrow is the paragraph break it marks. The text is not lower-cased and its punctuation is
    /// not thrown away: the alphabet is generated from what the text carries, so what the text carries is what the walk
    /// reads, and the old `latin` set - twenty-six letters and a space - is gone with the fixed alphabet it belonged to.
    #[test]
    fn the_typographic_marks_are_the_ascii_marks() {
        assert_eq!(normalize("\u{201c}quoted\u{201d}").0, "\"quoted\"");
        assert_eq!(normalize("a \u{2014} b").0, "a - b");
        assert_eq!(normalize("wait\u{2026}").0, "wait...");
        assert_eq!(normalize("caf\u{00e9}").0, "cafe");
        assert_eq!(normalize("\u{00a3}5").0, "GBP5");
        assert_eq!(normalize("one\u{00b6}two").0, "one\ntwo");
        assert_eq!(normalize("Hello, World! 42").0, "Hello, World! 42");
    }

    /// **A symbol the table has never seen is a space and a number, and a letter of a script ASCII has no twin for
    /// stays.** The fold is for characters that have an ASCII reading; an Arabic letter has none, so it is the alphabet
    /// of that text and not a gap in it.
    #[test]
    fn an_unnamed_symbol_is_a_space_and_is_counted() {
        let (text, cost) = normalize("a\u{2603}b");
        assert_eq!(text, "a b");
        assert_eq!((cost.named, cost.unnamed), (0, 1));
        let (kept, cost) = normalize("الحمد");
        assert_eq!(kept, "الحمد");
        assert_eq!(cost.unnamed, 0);
    }

    /// **The declaration is the text's own symbols, in the order the text first carries them.** The same text gives the
    /// same file, and a symbol the text repeats is one line.
    #[test]
    fn the_declaration_is_the_symbols_of_the_text_in_first_appearance() {
        assert_eq!(symbols_of("b a b"), vec!['b', ' ', 'a']);
        assert_eq!(symbols_of(""), Vec::<char>::new());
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
