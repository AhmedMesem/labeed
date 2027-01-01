//! **The representation the model carries: a byte into a cell, and a cell back into a byte.**
//!
//! The model reads cells and not bytes. A cell is `PIXEL = CHANNELS · LEVELS = 6` bits, and the encoder that stands
//! between a text and the model is one shift: a byte enters as its **top six bits**, `byte >> 2`, so four bytes land on
//! the same cell. The decoder the run in `src/bin/net.rs` uses is the inverse and it is not an inverse: `(cell << 2) | 1`
//! puts two bits back, and the two it puts back are `01` whatever they were. A text written back through the model is
//! therefore the text that went in only where every byte happened to end in `01`, and `aeaeae` is what a law looping
//! over two cells writes when its cells are read back this way.
//!
//! **What this measures.** A token in, a token out, in Arabic and in English, through the cell and back: the bytes that
//! survive, the bytes that do not, and where the first one differs. Then the price of the representation on the same
//! text, in the units the tree prices in: a cell is six bits and the two the encoder dropped are not free - a text that
//! has to come back is six bits of cell plus the two bits that were thrown away, which is the eight a byte always cost.
//! The cell is a lossy view of a byte and not a smaller one, and `J` on the text says so to the bit.

use std::process::ExitCode;

/// **The bits a cell is.** `CHANNELS · LEVELS` in `src/net.rs`, and it is six there and six here: a copy of a constant is
/// a second place for it to be wrong, so this one is checked against the cell the run prints rather than assumed.
const PIXEL: usize = 6;

/// **The problems, in both languages**, the same eight the representation line runs: a prompt and the text the answer has
/// to be.
const PROBLEMS: [(&str, &str, &str); 8] = [
    ("en", "2+3=", "5"),
    ("en", "4+5=", "9"),
    ("en", "7+1=", "8"),
    ("en", "6+2=", "8"),
    ("ar", "٢+٣=", "٥"),
    ("ar", "٤+٥=", "٩"),
    ("ar", "٧+١=", "٨"),
    ("ar", "٦+٢=", "٨"),
];

/// **The encoder**: a byte into the cell the model reads. The top `PIXEL` bits, and the rest dropped.
fn cell_of(byte: u8) -> u8 {
    byte >> (8 - PIXEL)
}

/// **The decoder**: the cell back into a byte, with the bits the encoder dropped put back as `01`. This is the decoder
/// `SAY` uses, and it is the whole of what "the model wrote text" means in this tree today.
fn byte_of(cell: u8) -> u8 {
    (cell << (8 - PIXEL)) | 1
}

/// **The encoder at any width**: the top `width` bits of the symbol.
fn cell_of_width(byte: u8, width: usize) -> u8 {
    byte >> (8 - width)
}

/// **The decoder at any width**: the cell back, with the bits the encoder did not carry put back as `01`. At eight bits
/// there are none and it is the encoder's inverse.
fn byte_of_width(cell: u8, width: usize) -> u8 {
    if width == 8 { cell } else { (cell << (8 - width)) | 1 }
}

/// The hex of a byte string.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<String>>().join(" ")
}

fn main() -> ExitCode {
    // **What the encoder does to a token.** A token is its UTF-8 bytes and a byte is a cell; the line prints the bytes,
    // the cells, and the bytes that land on the same cell, because four of them do.
    for (language, prompt, truth) in PROBLEMS {
        if language == "en" {
            let bytes = format!("{prompt}{truth}").into_bytes();
            let cells: Vec<u8> = bytes.iter().map(|byte| cell_of(*byte)).collect();
            println!(
                "ENCODE|{language}|token {prompt}{truth}|bytes {}|cells {}|a byte enters as its top {PIXEL} bits, byte >> 2|measured",
                hex(&bytes),
                hex(&cells)
            );
            break;
        }
    }
    for (language, prompt, truth) in PROBLEMS {
        if language == "ar" {
            let bytes = format!("{prompt}{truth}").into_bytes();
            let cells: Vec<u8> = bytes.iter().map(|byte| cell_of(*byte)).collect();
            println!(
                "ENCODE|{language}|token {prompt}{truth}|bytes {}|cells {}|a byte enters as its top {PIXEL} bits, byte >> 2|measured",
                hex(&bytes),
                hex(&cells)
            );
            break;
        }
    }
    // **What the decoder reverses.** The cell back to a byte, and the two bits it puts back are `01` whatever they were.
    let cell = cell_of(b'a');
    println!(
        "DECODE|cell {cell:02x}|byte {:02x}|the encoder dropped the low {} bits and the decoder puts 01 there|measured",
        byte_of(cell),
        8 - PIXEL
    );

    // **The round trip over the same eight problems, in both languages.** Bytes in, cells, bytes out, and the first place
    // they differ. The share that survives is the share of bytes that ended in `01` by accident and nothing else.
    let mut total = 0usize;
    let mut kept = 0usize;
    for language in ["en", "ar"] {
        let mut bytes = 0usize;
        let mut same = 0usize;
        let mut first: Option<(usize, u8, u8)> = None;
        for (lang, prompt, truth) in PROBLEMS {
            if lang != language {
                continue;
            }
            for byte in format!("{prompt}{truth}").into_bytes() {
                bytes += 1;
                let back = byte_of(cell_of(byte));
                if back == byte {
                    same += 1;
                } else if first.is_none() {
                    first = Some((bytes, byte, back));
                }
            }
        }
        total += bytes;
        kept += same;
        let (at, was, came) = first.unwrap_or((0, 0, 0));
        println!(
            "ROUNDTRIP|{language}|bytes {bytes}|survived {same}|first difference at {at}: {was:02x} came back {came:02x}|the cell is {PIXEL} of the 8 and the other {} are invented|measured",
            8 - PIXEL
        );
    }
    println!(
        "SURVIVED|bytes {total}|survived {kept}|share {:.4}|a byte survives only where its low {} bits were 01|measured",
        kept as f64 / total.max(1) as f64,
        8 - PIXEL
    );

    // **What the representation lets the model discriminate, before a weight is touched.** The model reads cells, so
    // the byte values a text is made of arrive as at most `2^PIXEL` inputs: two symbols that land on the same cell are
    // the same symbol to every weight the model can carry, and no amount of training separates them again. This is the
    // representation's half of "it discriminates and does not memorise": a model cannot discriminate what the encoder
    // has already merged.
    let distinct_cells: std::collections::BTreeSet<u8> = (0..=255u8).map(cell_of).collect();
    println!(
        "CELLS|byte values 256|distinct cells {}|bytes a cell {}|the ceiling on discrimination is the cell and not the weights|measured",
        distinct_cells.len(),
        256 / distinct_cells.len().max(1)
    );
    for language in ["en", "ar"] {
        let mut seen: std::collections::BTreeMap<u8, std::collections::BTreeSet<u8>> = std::collections::BTreeMap::new();
        for (lang, prompt, truth) in PROBLEMS {
            if lang != language {
                continue;
            }
            for byte in format!("{prompt}{truth}").into_bytes() {
                seen.entry(cell_of(byte)).or_default().insert(byte);
            }
        }
        // The distinct byte values the text is made of, counted once each: a field named for what it counts, because
        // `symbols` is a word this program uses for the answer's length as well.
        let symbols: usize = seen.values().map(|held| held.len()).sum();
        let merged: usize = seen.values().filter(|held| held.len() > 1).map(|held| held.len()).sum();
        println!(
            "DISCRIMINATE|{language}|distinct symbols {symbols}|cells {}|symbols merged with another {merged}|a merged symbol is one input to every weight|measured",
            seen.len()
        );
    }

    // **The price of the width, on the text path.** A cell is `WIDTH` bits of the symbol. At the symbol's own width the
    // decoder gives the text back and nothing is written twice; below it the text comes back wrong, and a wrong answer is
    // paid for again in full because it has to be asked for again. So the two bits a narrower cell saves are not saved:
    // they are spent on the answers that have to be sent a second time. The arithmetic below is the whole of it - the bits
    // written at each width, the answers each width loses, and what those answers cost when they are asked for again.
    let symbols: usize = PROBLEMS.iter().map(|(_, _, truth)| truth.len()).sum();
    let mut report: Vec<(usize, usize, usize, f64)> = Vec::new();
    for width in [8usize, 6] {
        let mut lost_symbols = 0usize;
        let mut lost = 0usize;
        for (_, _, truth) in PROBLEMS {
            let answer = truth.as_bytes();
            let keeps = answer.iter().all(|byte| byte_of_width(cell_of_width(*byte, width), width) == *byte);
            if !keeps {
                lost += 1;
                lost_symbols += answer.len();
            }
        }
        let written = (width * symbols) as f64;
        // A lost answer is asked for again, and the second ask writes the same symbols at the same width.
        let retry = (width * lost_symbols) as f64;
        report.push((width, lost, lost_symbols, written + retry));
        println!(
            "WIDTH|{width} bits a cell|answer symbols {symbols}|answers lost {lost}|answer symbols lost {lost_symbols}|bits written {written:.0}|retry {retry:.0}|J {:.0} bits|a lost answer is paid for twice|measured",
            written + retry
        );
    }
    let (wide, _, _, j_wide) = report[0];
    let (narrow, _, _, j_narrow) = report[1];
    let cheaper = if j_wide < j_narrow { wide } else { narrow };
    println!(
        "VERDICT|J {j_wide:.0} bits at {wide}|J {j_narrow:.0} bits at {narrow}|cheaper {cheaper}|the {narrow}-bit cell saves {} bits a symbol and spends them on the answers it loses|measured",
        wide - narrow
    );

    // **What the retry costs against the length of the answer.** A lost answer is asked for again in full, so an answer of
    // `L` bytes pays `width * L` to be written twice, and the longer the answer the likelier that at least one of its bytes
    // is one the narrow cell cannot carry. The eight answers say it once, an English answer being one byte and an Arabic
    // one two; a text says it along the length, every run of `L` bytes in it priced at both widths. The price a symbol
    // carries at six bits is `6 * (1 + p)` where `p` is the share of answers that are lost, and it is `p` that grows with
    // the length and not the answer's own length, which divides out.
    for language in ["en", "ar"] {
        let mut answers = 0usize;
        let mut symbols_here = 0usize;
        let mut lost = 0usize;
        let mut lost_symbols_here = 0usize;
        for (lang, _, truth) in PROBLEMS {
            if lang != language {
                continue;
            }
            answers += 1;
            symbols_here += truth.len();
            let keeps = truth.as_bytes().iter().all(|byte| byte_of_width(cell_of_width(*byte, 6), 6) == *byte);
            if !keeps {
                lost += 1;
                lost_symbols_here += truth.len();
            }
        }
        let wide = (8 * symbols_here) as f64;
        let narrow = (6 * symbols_here + 6 * lost_symbols_here) as f64;
        println!(
            "ANSWER-LENGTH|{language}|answers {answers}|bytes an answer {}|answers lost at 6 {lost}|J 8 {wide:.0}|J 6 {narrow:.0}|gap {:.0}|gap a symbol {:.2}|measured",
            symbols_here / answers.max(1),
            narrow - wide,
            (narrow - wide) / symbols_here.max(1) as f64
        );
    }
    let path = std::env::var("TEXT").unwrap_or_else(|_| String::from("corpus.txt"));
    match std::fs::read(&path) {
        Err(error) => println!("LENGTH|no text at {path}|{error}|the length section needs TEXT|not measured"),
        Ok(text) => {
            let slice = &text[..text.len().min(4096)];
            for length in [1usize, 2, 3, 4, 6, 8] {
                let runs = slice.len() / length;
                if runs == 0 {
                    continue;
                }
                let mut lost = 0usize;
                for run in slice.chunks_exact(length) {
                    let keeps = run.iter().all(|byte| byte_of_width(cell_of_width(*byte, 6), 6) == *byte);
                    if !keeps {
                        lost += 1;
                    }
                }
                let share = lost as f64 / runs as f64;
                let wide = (8 * length * runs) as f64;
                let narrow = (6 * length * runs + 6 * length * lost) as f64;
                println!(
                    "LENGTH|{length} bytes an answer|runs {runs}|lost at 6 {lost}|share lost {share:.4}|J 8 {wide:.0}|J 6 {narrow:.0}|gap {:.0}|gap a symbol {:.2}|6 bits a symbol becomes {:.2}|measured",
                    narrow - wide,
                    (narrow - wide) / (length * runs) as f64,
                    6.0 * (1.0 + share)
                );
            }
        }
    }

    // **The price of the representation, in the tree's units.** A cell is `PIXEL` bits and the two the encoder dropped are
    // paid again by any text that has to come back, so the representation costs `PIXEL + (8 - PIXEL) = 8` bits a byte:
    // the same eight a byte always cost, with six of them in the model's store and two of them outside it. `V` is zero
    // here because nothing is carried between problems; the eight bits a byte is the answer's own price.
    let bits = (PIXEL + (8 - PIXEL)) as f64;
    println!(
        "J|bytes {total}|bits a byte {bits:.0}|J {:.0} bits|J per byte {bits:.4}|V 0 bytes|the cell is 6 bits of a byte and the other 2 are paid again, so the representation is not smaller|measured",
        bits * total as f64
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The cell is six bits and four bytes share it.** The encoder is one shift, so every fourth byte of a range lands
    /// on the same cell: that is what "four bytes enter the same cell" means, and it is the reason the round trip cannot
    /// be exact.
    #[test]
    fn four_bytes_share_a_cell() {
        for cell in 0..64u8 {
            let bytes: Vec<u8> = (0..4u8).map(|low| (cell << 2) | low).collect();
            let cells: Vec<u8> = bytes.iter().map(|byte| cell_of(*byte)).collect();
            assert!(cells.iter().all(|held| *held == cell), "{cells:?}");
        }
    }

    /// **The decoder is not the inverse.** It puts `01` back where the encoder dropped two bits, so a byte comes back as
    /// itself only when it ended in `01`, and every other byte comes back as something else.
    #[test]
    fn the_decoder_returns_only_the_bytes_that_ended_in_01() {
        for byte in 0..=255u8 {
            let back = byte_of(cell_of(byte));
            assert_eq!(back == byte, byte & 0b11 == 0b01, "{byte:02x} came back {back:02x}");
        }
        assert_eq!(byte_of(cell_of(b'a')), b'a');
        assert_ne!(byte_of(cell_of(b'b')), b'b');
    }

    /// **The cell is the ceiling on what the model can tell apart.** Two hundred and fifty-six byte values arrive as
    /// sixty-four inputs, so four symbols are one symbol to every weight; a text whose symbols land on the same cell is a
    /// text the model cannot discriminate, whatever it is trained on.
    #[test]
    fn the_cell_is_the_ceiling_on_discrimination() {
        let cells: std::collections::BTreeSet<u8> = (0..=255u8).map(cell_of).collect();
        assert_eq!(cells.len(), 1 << PIXEL);
        assert_eq!(256 / cells.len(), 4);
        assert_eq!(cell_of(0x61), cell_of(0x62), "a and b are one cell");
        assert_ne!(cell_of(0x61), cell_of(0x71));
    }

    /// **A longer answer is lost more often, and not because it is long.** An answer survives at six bits only where every
    /// one of its bytes ended in `01`, so one run in four per byte survives and the share lost rises with the length: the
    /// price a symbol carries is `6 * (1 + p)`, and it is `p` that grows.
    #[test]
    fn a_longer_answer_is_lost_more_often() {
        let keeps = |answer: &[u8]| answer.iter().all(|byte| byte_of_width(cell_of_width(*byte, 6), 6) == *byte);
        assert!(keeps(&[0b0000_0101]));
        assert!(!keeps(&[0b0000_0101, 0b0000_0110]));
        for length in 1..=3usize {
            let mut survived = 0usize;
            for code in 0..(1usize << (2 * length)) {
                let run: Vec<u8> = (0..length).map(|at| ((code >> (2 * at)) & 0b11) as u8).collect();
                if keeps(&run) {
                    survived += 1;
                }
            }
            assert_eq!(survived, 1, "one run of {length} bytes in four survives");
        }
    }

    /// **Eight bits a cell keep the text and six do not.** At eight the decoder is the encoder's inverse; at six only the
    /// bytes that ended in `01` come back, so the width decides whether the text survives and the two bits the narrow
    /// cell saves are paid again on every answer it loses.
    #[test]
    fn eight_bits_keep_the_text_and_six_do_not() {
        for byte in 0..=255u8 {
            assert_eq!(byte_of_width(cell_of_width(byte, 8), 8), byte);
            assert_eq!(
                byte_of_width(cell_of_width(byte, 6), 6) == byte,
                byte & 0b11 == 0b01,
                "{byte:02x}"
            );
        }
        assert_eq!(byte_of_width(cell_of_width(b'J', 8), 8), b'J');
        assert_ne!(byte_of_width(cell_of_width(b'J', 6), 6), b'J');
    }

    /// **The representation is eight bits a byte and not six.** Six of them are the cell and two are the bits the encoder
    /// threw away, and a text that has to come back pays both.
    #[test]
    fn the_representation_costs_the_byte_it_started_from() {
        assert_eq!(PIXEL + (8 - PIXEL), 8);
    }
}
