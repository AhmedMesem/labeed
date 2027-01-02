//! **The learning curve, with the text at every point on it.**
//!
//! `H` falling says the model is less surprised by the corpus; it does not say the model can write it. This run
//! walks a transformer and, at every checkpoint, prints the step, `H` on held-out text, `J`, and a sample of the
//! same length at the same temperature and seed - so "the text becomes English as `H` falls" is a thing a
//! reader can see or see is false, and a plateau is a step number and a sample rather than an impression.
//!
//! `LOAD` continues a walk and `SAVE` writes one, so a curve longer than a command's clock is a sequence of
//! runs and not a run nobody can repeat. `CHUNK` is the steps between two printed points.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Adam, Config, Net, Schedule};
use labeed::{objective, BITS};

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
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    let eval_cap: usize = env_number("EVAL_CAP", 8_000);
    let eval = &held[..eval_cap.min(held.len())];
    let d: usize = env_number("D", 64);
    let layers: usize = env_number("LAYERS", 2);
    let heads: usize = env_number("HEADS", 4);
    let ff: usize = env_number("FF", 256);
    let ctx: usize = env_number("CTX", 64);
    let batch: usize = env_number("BATCH", 8);
    let rate: f64 = env_number("RATE", 0.0006);
    let warmup: usize = env_number("WARMUP", 200);
    let clip: f64 = env_number("CLIP", 1.0);
    let weight_decay: f64 = env_number("WD", 0.01);
    let seed: u64 = env_number("SEED", 11);
    let chunk: usize = env_number("CHUNK", 400);
    let chunks: usize = env_number("CHUNKS", 3);
    let total: usize = env_number("TOTAL", 20_000);
    let temperature: f64 = env_number("TEMP", 0.8);
    let sample_len: usize = env_number("SAMPLE", 200);
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "The ".to_string()).into_bytes();

    let mut net = Net::new(Config::new(d, layers, heads, ff, ctx), seed);
    let mut adam = Adam::new(&net.tensors());
    let mut step = 0usize;
    if let Ok(path) = std::env::var("LOAD") {
        match Net::load(&path) {
            Ok((loaded, at, moments)) => {
                net = loaded;
                adam = moments;
                step = at;
            }
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::from(2);
            }
        }
    }
    println!(
        "CONFIG|text {text_path}|bytes {}|eval {held_path}|slice {}|d {d}|layers {layers}|heads {heads}|ff {ff}|ctx {ctx}|batch {batch}|rate {rate}|warmup {warmup}|total {total}|seed {seed}|step {step}|V {} bytes|temp {temperature}|measured",
        text.len(),
        eval.len(),
        net.bytes()
    );

    let tokens = Tokenizer.encode(&text);
    let price = |net: &Net, step: usize| {
        let (h, n) = transformer::price_text(net, eval, Ablate::None);
        let n = transformer::positions(n);
        let j = objective(h, n, net.bytes(), net.cfg.vocab);
        let mut window: Vec<u16> = prompt.iter().map(|byte| *byte as u16).collect();
        let mut out = prompt.clone();
        for at in 0..sample_len {
            let start = window.len().saturating_sub(net.cfg.ctx);
            let trace = transformer::forward_with(net, &window[start..], Ablate::None);
            let next = transformer::draw(&trace.p[window.len() - start - 1], temperature, seed, at as u64);
            window.push(next as u16);
            out.push(next as u8);
        }
        println!("CURVE|step {step}|H {h:.6}|N {n}|J {j:.4} bits|J per position {:.6}|measured", j / n as f64);
        println!("TEXT|step {step}|{}", String::from_utf8_lossy(&out).escape_debug());
    };

    price(&net, step);
    for _ in 0..chunks {
        let schedule = Schedule {
            steps: chunk,
            batch,
            rate,
            warmup,
            total,
            start: step,
            seed,
            clip,
            weight_decay,
        };
        transformer::train(&mut net, &tokens, &schedule, &mut adam);
        step += chunk;
        if let Ok(path) = std::env::var("SAVE") {
            match net.save(&path, step, &adam) {
                Ok(bytes) => println!("SAVE|path {path}|step {step}|bytes {bytes}|measured"),
                Err(error) => {
                    eprintln!("{path}: {error}");
                    return ExitCode::from(2);
                }
            }
        }
        price(&net, step);
    }
    let _ = BITS;
    ExitCode::SUCCESS
}
