//! Does accumulating memory keep paying, or does it plateau.
//!
//! ```text
//! TRAIN=... TEST=... WIKI=... cargo run --release --bin memory
//! ```
//!
//! The training text is accumulated in doubling slices and then repeated: 100 KB, 200 KB, 400 KB, the
//! whole 709,942 bytes, then twice and four times. Each accumulated size is read on Arabic Wikipedia
//! and on the clean held-out document, with adaptation on, and three numbers sit beside every point
//! because they are the three walls: the rows and the bytes the table holds, the time a position
//! costs, and for the repeated passes the fraction of positions whose context was already in the table
//! before it was counted.
//!
//! The repeats are the point. A second pass over the same text that still improves says memory can
//! grow beyond the data; a second pass that does not says the table has learned what there is and the
//! rest is remembering.

use std::time::Instant;

use rutrix::hex::{Counter, STREAM_ORDER};

fn main() {
    let path = |name: &str, fallback: &str| std::env::var(name).unwrap_or_else(|_| fallback.to_string());
    let train = std::fs::read(path("TRAIN", "/downloads/arabic_train_clean.txt")).expect("train");
    let test = std::fs::read(path("TEST", "/downloads/arabic_test_clean.txt")).expect("test");
    let wiki = std::fs::read(path("WIKI", "/workspace/wiki_ar.txt")).expect("wiki");
    let order: usize = std::env::var("ORDER").ok().and_then(|value| value.parse().ok()).unwrap_or(STREAM_ORDER);
    println!(
        "NOTE|the deleted model's curve is not recorded here: this note carries the counter line only, so the two are not comparable from memory and I am not inventing one|measured"
    );
    let whole = train.len();
    let points: Vec<(usize, String)> = vec![
        (100_000, "100 KB".to_string()),
        (200_000, "200 KB".to_string()),
        (400_000, "400 KB".to_string()),
        (whole, format!("{whole} bytes, once")),
        (whole * 2, format!("{whole} bytes, twice")),
        (whole * 4, format!("{whole} bytes, four times")),
    ];
    for (size, label) in points.iter() {
        let text: Vec<u8> = train.iter().cycle().take(*size).copied().collect();
        let mut counter = Counter::new(order, 8 << 20);
        for byte in text.iter() {
            counter.observe(*byte);
        }
        let rows = counter.contexts();
        let bytes = counter.held();
        // Wikipedia, adapting: the table counts what it reads, which is what a compressor does.
        let mut across = Counter::new(order, 8 << 20);
        for byte in text.iter() {
            across.observe(*byte);
        }
        let started = Instant::now();
        let mut bits = 0f64;
        for byte in wiki.iter() {
            bits += across.observe(*byte).fine;
        }
        let elapsed = started.elapsed();
        // The clean held-out document, adapting, with the fraction of positions the table already held.
        let mut within = Counter::new(order, 8 << 20);
        for byte in text.iter() {
            within.observe(*byte);
        }
        let started_within = Instant::now();
        let mut within_bits = 0f64;
        let mut held = 0usize;
        for byte in test.iter() {
            if within.holds() {
                held += 1;
            }
            within_bits += within.observe(*byte).fine;
        }
        let within_elapsed = started_within.elapsed();
        println!(
            "POINT|{label}|{rows} rows|{bytes} bytes|wiki {:.4} bits a byte|{:.0} ns a position|clean {:.4}|{:.0} ns a position|{:.1}% of clean positions already held|measured",
            bits / wiki.len() as f64,
            elapsed.as_nanos() as f64 / wiki.len() as f64,
            within_bits / test.len() as f64,
            within_elapsed.as_nanos() as f64 / test.len() as f64,
            100.0 * held as f64 / test.len() as f64
        );
    }
    // The second pass, on its own: build on one pass, then read the same text again and count what was
    // already there. This is the question the repeats exist to answer.
    for pass in 2..=4 {
        let mut counter = Counter::new(order, 8 << 20);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let mut before = counter.contexts();
        for _ in 2..pass {
            for byte in train.iter() {
                counter.observe(*byte);
            }
        }
        let rows_before = before;
        before = counter.contexts();
        let mut bits = 0f64;
        let mut held = 0usize;
        for byte in train.iter() {
            if counter.holds() {
                held += 1;
            }
            bits += counter.observe(*byte).fine;
        }
        println!(
            "PASS|pass {pass} over the same text|{rows_before} rows before it, {} after|{:.1}% of positions already held|{:.4} bits a byte on it|measured",
            counter.contexts(),
            100.0 * held as f64 / train.len() as f64,
            bits / train.len() as f64
        );
    }
}
