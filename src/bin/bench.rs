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

use rutrix::hex::{BinaryAttention, BinaryGrads, BinaryMoments, Counter, Scratch};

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
