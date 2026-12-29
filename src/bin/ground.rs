//! **A ground split at the document, after a shuffle that is the same every time.**
//!
//! Cutting a corpus in the order it was written puts the price on the documents that happen to come last, and a corpus
//! ordered by source puts a whole source there. The split here shuffles the lines with a seed first - Fisher-Yates over
//! the indices, driven by a xorshift whose seed is the one named on the command line - and only then cuts, so the
//! evaluation is a sample of the same text the learning is, and two runs with the same seed cut the same way.
//!
//! ```text
//! cargo run --release --bin ground -- OUT_DIR CUT SEED AR1.txt [AR2.txt ...]
//! ```
//!
//! It writes `<out>/ground-train.txt` and `<out>/ground-eval.txt` and prints, for each, the characters, the lines and the
//! sha, so a split can be quoted by the number that identifies it rather than by the command that made it.

use rutrix::model::sha256;

/// The same stream every run: a xorshift whose state is the seed, so the shuffle is a function of the seed and nothing
/// else - no clock, no address, no hash map order.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next() % bound as u64) as usize
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("ground OUT_DIR CUT SEED AR1.txt [AR2.txt ...]");
        std::process::exit(2);
    }
    let out_dir = &args[0];
    let cut: usize = args[1].parse().unwrap_or(90).min(100);
    let seed: u64 = args[2].parse().unwrap_or(11);
    let mut lines: Vec<String> = Vec::new();
    for path in &args[3..] {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("{path}: {e}");
            std::process::exit(2);
        });
        let mut from_file = 0usize;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            lines.push(line.to_string());
            from_file += 1;
        }
        println!(
            "SOURCE|{path}|{} characters|{from_file} documents|sha {}|measured",
            text.chars().count(),
            sha256(text.as_bytes())
        );
    }
    // **The shuffle, before the cut.** The order a corpus was written in is not a fact about the language, and cutting it
    // in that order puts a source's own ordering into the price.
    let mut order: Vec<usize> = (0..lines.len()).collect();
    let mut rng = Rng(seed | 1);
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    let split = order.len() * cut / 100;
    let mut train = String::new();
    let mut eval = String::new();
    for (at, index) in order.iter().enumerate() {
        let out = if at < split { &mut train } else { &mut eval };
        out.push_str(&lines[*index]);
        out.push('\n');
    }
    for (name, body) in [("ground-train.txt", &train), ("ground-eval.txt", &eval)] {
        let path = format!("{out_dir}/{name}");
        std::fs::write(&path, body.as_bytes()).unwrap_or_else(|e| {
            eprintln!("{path}: {e}");
            std::process::exit(2);
        });
        println!(
            "GROUND|{path}|{} characters|{} documents|sha {}|seed {seed}|cut {cut}|measured",
            body.chars().count(),
            body.lines().count(),
            sha256(body.as_bytes())
        );
    }
}
