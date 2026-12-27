//! The three paths that actually run, timed, so a change can be said to have made
//! something faster instead of to have looked faster.
//!
//! ```text
//! cargo run --release --bin bench
//! cargo run --release --bin bench -- counter 4000000
//! ```
//!
//! Each line is work done over seconds, and the same binary before and after a change
//! is the comparison: the corpus is the crate's own generator, so the bytes are the
//! same on every machine and the numbers are about the code.

use std::time::Instant;

use rutrix::hex::{BinaryAttention, BinaryGrads, BinaryMoments, Counter, Pack, Packed, Scratch};

fn main() {
    let mut args = std::env::args().skip(1);
    let which = args.next().unwrap_or_else(|| "all".to_string());
    let size: usize = args.next().and_then(|value| value.parse().ok()).unwrap_or(2_000_000);
    if which == "all" || which == "counter" {
        counter(size);
    }
    if which == "all" || which == "page" {
        page(size / 4);
    }
    if which == "held" {
        held();
    }
    if which == "all" || which == "transformer" {
        transformer(size.min(20_000));
    }
}

/// The counter over the crawl's own bytes: priced, counted, and the window moved.
fn counter(size: usize) {
    let text = rutrix::train::prose(7, size);
    let mut counter = Counter::new(rutrix::hex::STREAM_ORDER, 4 << 20);
    let started = Instant::now();
    let mut bits = 0f64;
    for byte in text.iter() {
        let costs = counter.observe(*byte);
        bits += costs.fine;
    }
    let elapsed = started.elapsed();
    println!(
        "BENCH|counter|{size} bytes|{} contexts|{} bytes held|{:.4} bits a byte|{} ms|{:.2} MB/s|measured",
        counter.contexts(),
        counter.held(),
        bits / size as f64,
        elapsed.as_millis(),
        size as f64 / elapsed.as_secs_f64() / 1e6
    );
}

/// The counter on a held-out document: trained on one text, priced on another it never
/// counted, which is the only number that says anything about a text the counter has not seen.
///
/// ```text
/// TRAIN=... TEST=... ORDER=6 cargo run --release --bin bench -- held
/// ```
///
/// THIS IS A WITHIN-REGISTER FIGURE AND IT HAS TO BE QUOTED AS ONE. 1.5704 bits a byte is what the
/// counter reads on /downloads/arabic_test_clean-1e7336f0.txt, a document from the same source and
/// the same register as the training text. On 245,945 characters of Arabic Wikipedia the training
/// text never held - a different register, different articles, the same language - the same counter
/// reads 3.8162, and with the safe pack 3.6198 |measured. Both are honest and they are not the same
/// claim: any comparison against published work has to say which one it is quoting, because the
/// second says the counter reads Arabic it has met and the first says it reads Arabic at all.
fn held() {
    let path = |name: &str, fallback: &str| -> String {
        std::env::var(name).unwrap_or_else(|_| fallback.to_string())
    };
    let train_path = path("TRAIN", "/downloads/arabic_train_clean.txt");
    let test_path = path("TEST", "/downloads/arabic_test_clean.txt");
    let order: usize =
        std::env::var("ORDER").ok().and_then(|v| v.parse().ok()).unwrap_or(rutrix::hex::STREAM_ORDER);
    let train = std::fs::read(&train_path).expect("the training bytes");
    let test = std::fs::read(&test_path).expect("the test bytes");
    let mut counter = Counter::new(order, 4 << 20);
    for byte in train.iter() {
        counter.observe(*byte);
    }
    let contexts = counter.contexts();
    let held_bytes = counter.held();
    // The table's stored forms, built before the measurement walks the window: the packed table is
    // what a run keeps, and its bytes and its bits are reported together or not at all. Both are
    // printed, each named for the encoding it is, because they are better on different documents.
    let mut tilt = Packed::build(&counter, Pack::safe());
    let mut counted = Packed::build(&counter, Pack::known_register());
    // Adaptation: a counter that keeps counting on the document it is reading is what a compressor
    // does, and it is the floor for anything that claims to close the gap to one. It is what this
    // bench does with nothing set, because the frozen reading is the one that has to be asked for:
    // on the document from another register it is 3.8162 against 1.7879 |measured.
    // `FROZEN` reads without counting, and `FREEZE_BASE` keeps the level below the rows fixed while
    // the rows count.
    let adapt = std::env::var("FROZEN").is_err();
    let held_base = std::env::var("FREEZE_BASE").is_ok();
    if held_base {
        counter.freeze_base(true);
    }
    let mode = match (adapt, held_base) {
        (false, _) => "frozen",
        (true, false) => "adapt",
        (true, true) => "adapt, base held",
    };
    let mut bits = 0f64;
    // The sum-to-one figure, read beside the bits so the two are never apart: a chain that does
    // not sum to one is not a model, and its bits are not bits. Every hundred and twenty-eighth
    // position is enough to catch it and cheap enough to leave the timing alone.
    let mut worst = 0f64;
    let mut checked = 0usize;
    for (index, byte) in test.iter().enumerate() {
        if index % 128 == 0 {
            let total: f64 = (0..256).map(|symbol| counter.probability(symbol as u8)).sum();
            let off = (total - 1.0).abs();
            if off > worst {
                worst = off;
            }
            checked += 1;
        }
        let costs = if adapt { counter.observe(*byte) } else { counter.read(*byte) };
        bits += costs.fine;
    }
    println!(
        "BENCH|held out, {mode}|{} bytes trained|{} bytes priced|order {order}|{contexts} contexts|{held_bytes} bytes held|{:.4} bits a byte|sums to 1 within {worst:.1e} on {checked} contexts|measured",
        train.len(),
        test.len(),
        bits / test.len() as f64
    );
    let (tilt_bits, tilt_worst, tilt_checked) = tilt.held_out(&test);
    println!(
        "BENCH|held out, tilt|{} contexts|{} entries|{} bytes|{tilt_bits:.4} bits a byte|sums to 1 within {tilt_worst:.1e} on {tilt_checked} contexts|measured",
        tilt.contexts(),
        tilt.entries(),
        tilt.size()
    );
    let (counted_bits, counted_worst, counted_checked) = counted.held_out(&test);
    println!(
        "BENCH|held out, counts|{} contexts|{} entries|{} bytes|{counted_bits:.4} bits a byte|sums to 1 within {counted_worst:.1e} on {counted_checked} contexts|measured",
        counted.contexts(),
        counted.entries(),
        counted.size()
    );
    // The four numbers that belong together and must never be quoted apart: what the table holds,
    // what it reads on the document from its own register, what it reads on one from another, and
    // what an adapting counter reads on that same other document.
    if let Ok(other_path) = std::env::var("OTHER") {
        let other = std::fs::read(&other_path).expect("the other bytes");
        let mut across = Packed::build(&counter, Pack::safe());
        let (across_bits, _, _) = across.held_out(&other);
        let mut adaptive = Counter::new(order, 4 << 20);
        for byte in train.iter() {
            adaptive.observe(*byte);
        }
        let mut adaptive_bits = 0f64;
        for byte in other.iter() {
            adaptive_bits += adaptive.observe(*byte).fine;
        }
        println!(
            "BENCH|summary|{} bytes|{tilt_bits:.4} within register|{across_bits:.4} across registers|{:.4} adaptive across|measured",
            tilt.size(),
            adaptive_bits / other.len() as f64
        );
    }
}

/// The page path: strip a page to text and train on it, with no network in the way.
fn page(size: usize) {
    let words = rutrix::train::prose(11, size);
    let mut page: Vec<u8> = Vec::with_capacity(words.len() * 3);
    page.extend_from_slice(b"<html><body>");
    for (index, word) in words.split(|byte| *byte == b' ').enumerate() {
        page.extend_from_slice(b"<p>");
        page.extend_from_slice(word);
        page.extend_from_slice(b"</p><a href=\"/x");
        page.extend_from_slice(if index % 7 == 0 { b"1" } else { b"2" });
        page.extend_from_slice(b"\">link</a>");
    }
    page.extend_from_slice(b"</body></html>");
    let mut reader = rutrix::html::Reader::new();
    let mut counter = Counter::new(rutrix::hex::STREAM_ORDER, 4 << 20);
    let started = Instant::now();
    let mut sink = 0u64;
    reader.feed(&page, &mut |byte| {
        counter.observe(byte);
        sink += 1;
    });
    let elapsed = started.elapsed();
    println!(
        "BENCH|page|{} bytes of html|{sink} bytes of text|{} links|{} ms|{:.2} MB/s of html|measured",
        page.len(),
        reader.page().links.len(),
        elapsed.as_millis(),
        page.len() as f64 / elapsed.as_secs_f64() / 1e6
    );
}

/// The transformer's step: one window forward and back, and the update.
fn transformer(steps: usize) {
    let text = rutrix::train::prose(13, 200_000);
    let mut alphabet: Vec<u8> = Vec::new();
    for byte in text.iter() {
        if !alphabet.contains(byte) {
            alphabet.push(*byte);
        }
    }
    let codes: Vec<usize> =
        text.iter().map(|byte| alphabet.iter().position(|item| item == byte).unwrap_or(0)).collect();
    let width = 64;
    let window = 32;
    let mut model = BinaryAttention::new(width, window, alphabet.len() + 1, 1, 20261226);
    let mut grads = BinaryGrads {
        embed: vec![0f64; model.embed.len()],
        head: vec![0f64; model.head.len()],
        blocks: (0..1)
            .map(|_| rutrix::hex::BinaryBlockGrads {
                latent_q: vec![0f64; width * width],
                latent_k: vec![0f64; width * width],
                gain: 0.0,
                bias: vec![0f64; window],
            })
            .collect(),
    };
    let mut moments = BinaryMoments::default();
    let mut scratch = Scratch::default();
    let started = Instant::now();
    let mut cost = 0f64;
    for step in 0..steps {
        let at = (step * 7919) % (codes.len() - window);
        let tokens = &codes[at..at + window];
        cost = model.loss_and_grads(tokens, &mut grads, &mut scratch);
        model.step(&grads, 0.001, &mut moments);
    }
    let elapsed = started.elapsed();
    println!(
        "BENCH|transformer|{steps} steps|width {width}|window {window}|{:.4} bits a position|{} ms|{:.1} steps a second|measured",
        cost,
        elapsed.as_millis(),
        steps as f64 / elapsed.as_secs_f64()
    );
}
