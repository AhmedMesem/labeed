//! **Generation: the model reads a prompt and writes what comes next, and the text it writes is priced.**
//!
//! A low `H` on held-out text says the model is surprised by the corpus no more than the corpus surprises
//! itself. It does not say the model can write the corpus. This run answers the second question: it samples
//! forward from a prompt with a temperature and a seed, prints the text verbatim, and then prices the text
//! the model just wrote with the same function that prices held-out text. A sample whose own `H` is far above
//! the held-out `H` is text the model does not believe either, which is the honest reading of a model that
//! fits a mean rather than a language.
//!
//! **Two models, two alphabets.** The transformer reads bytes and gives a distribution over 256 of them, so a
//! step is one sample from that distribution. The map reads bits: its state is `d` bits and its read gives
//! `p(bit = 1)`, so a byte is eight draws and each draw is fed back into the state.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::latent::{self, Map};
use labeed::transformer::{self, Ablate, Net, draw};
use labeed::BITS;

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}


fn main() -> ExitCode {
    let model = std::env::var("MODEL").unwrap_or_else(|_| "transformer".to_string());
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "The ".to_string()).into_bytes();
    let temperature: f64 = env_number("TEMP", 0.8);
    let seed: u64 = env_number("SEED", 11);
    let length: usize = env_number("LEN", 200);
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());

    if model == "map" {
        return map_sample(&prompt, temperature, seed, length);
    }

    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let ctx = net.cfg.ctx;
    let mut tokens: Vec<u16> = prompt.iter().map(|byte| *byte as u16).collect();
    let mut out = prompt.clone();
    for at in 0..length {
        let start = tokens.len().saturating_sub(ctx);
        let window = &tokens[start..];
        let trace = transformer::forward_with(&net, window, Ablate::None);
        let p = &trace.p[window.len() - 1];
        let next = draw(p, temperature, seed, at as u64);
        tokens.push(next as u16);
        out.push(next as u8);
    }
    let held = read(&held_path);
    let (h_held, _) = transformer::price_text(&net, &held, Ablate::None);
    let (h_sample, n_sample) = transformer::price_text(&net, &out, Ablate::None);
    let (h_prompt, n_prompt) = transformer::price_text(&net, &prompt, Ablate::None);
    println!(
        "SAMPLE|model transformer|checkpoint {load}|step {step}|temp {temperature}|seed {seed}|prompt {:?}|bytes {length}|d {}|layers {}|heads {}|ctx {ctx}|measured",
        String::from_utf8_lossy(&prompt),
        net.cfg.d,
        net.cfg.layers,
        net.cfg.heads,
    );
    println!("TEXT|{}", String::from_utf8_lossy(&out).escape_debug());
    println!(
        "PRICE|H held {h_held:.6}|H prompt {}|H sample {h_sample:.6}|N {n_sample}|bits a bit|measured",
        // A prompt shorter than a window has no positions to price, and `price_text` says so with a count of
        // zero rather than a number that would be the sentinel dressed as a measurement.
        if n_prompt == 0 { "none (shorter than a window)".to_string() } else { format!("{h_prompt:.6}") }
    );
    println!(
        "VERDICT|sample {}|measured",
        if h_sample <= h_held * 1.2 { "within a fifth of the held-out H" } else { "far above the held-out H" }
    );
    ExitCode::SUCCESS
}

/// The map's sample: a byte is eight draws, and every draw goes back into the state it was drawn from.
fn map_sample(prompt: &[u8], temperature: f64, seed: u64, length: usize) -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let text = read(&text_path);
    let d: usize = env_number("D", 16);
    let map_bytes: usize = env_number("MAP_BYTES", 120_000);
    let epochs: usize = env_number("EPOCHS", 40);
    let rate: f64 = env_number("RATE", 0.5);
    let cap: usize = env_number("CAP", 2048);
    let mut map = Map::new(11, d);
    map.quantize();
    let steps = latent::depth(d);
    latent::train(&mut map, &text[..map_bytes.min(text.len())], epochs, rate, steps, cap, 1.0);
    map.quantize();

    // The state is the last `d` bits of the prompt, and the prompt's own bytes are printed as they are.
    let mut bits: Vec<u8> = Vec::new();
    for byte in prompt.iter() {
        for shift in (0..BITS).rev() {
            bits.push((byte >> shift) & 1);
        }
    }
    while bits.len() < d {
        bits.insert(0, 0);
    }
    let mut out = prompt.to_vec();
    for at in 0..length {
        let mut byte = 0u8;
        for bit in 0..BITS {
            let state: Vec<f64> = bits[bits.len() - d..].iter().map(|b| if *b == 1 { 1.0 } else { -1.0 }).collect();
            let trace = latent::forward(&map, &state, steps, true);
            let p = [1.0 - trace.p, trace.p];
            let drawn = draw(&p, temperature, seed, (at * BITS + bit) as u64) as u8;
            byte = (byte << 1) | drawn;
            bits.push(drawn);
        }
        out.push(byte);
    }
    let held = read(&std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string()));
    let (h_held, _) = latent::bits_per_position(&map, &held, steps, true);
    let (h_sample, n_sample) = latent::bits_per_position(&map, &out, steps, true);
    println!(
        "SAMPLE|model map|text {text_path}|train {map_bytes}|epochs {epochs}|rate {rate}|d {d}|depth {steps}|temp {temperature}|seed {seed}|prompt {:?}|bytes {length}|measured",
        String::from_utf8_lossy(prompt)
    );
    println!("TEXT|{}", String::from_utf8_lossy(&out).escape_debug());
    println!("PRICE|H held {h_held:.6}|H sample {h_sample:.6}|N {n_sample}|bits a bit|measured");
    ExitCode::SUCCESS
}
