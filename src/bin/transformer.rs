//! **One text, one transformer, one number.**
//!
//! The run reads a text, builds the shape the environment names, walks it for a bounded number of steps,
//! prices it on a held-out text it never trained on, and prints the balance of every declaration. The
//! checkpoint is a text file: `LOAD` continues a walk and `SAVE` writes one, so a walk longer than a
//! command's clock is a sequence of runs and not a run nobody can repeat.
//!
//! Every line is `KEY|field value|...|measured` or `|computed`, and a computed line is arithmetic on the
//! measured ones, named as such. `H` is bits a bit, which is the cross-entropy in bits divided by the eight
//! bits a token, so it is the same unit the map and the bigram are priced in.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::bigram::Bigram;
use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Adam, Config, Net, Schedule};
use labeed::{byte_per_position, objective};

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
    let text_path = std::env::var("TEXT")
        .or_else(|_| std::env::var("CORPUS"))
        .unwrap_or_else(|_| "tests/line/text.txt".to_string());
    let text = read(&text_path);
    if text.len() < 2 {
        eprintln!("{text_path}: a text of {} bytes has no position to price", text.len());
        return ExitCode::from(2);
    }

    let d: usize = env_number("D", 64);
    let layers: usize = env_number("LAYERS", 2);
    let heads: usize = env_number("HEADS", 4);
    let ff: usize = env_number("FF", 256);
    let ctx: usize = env_number("CTX", 64);
    let batch: usize = env_number("BATCH", 8);
    let steps: usize = env_number("STEPS", 0);
    let rate: f64 = env_number("RATE", 0.0003);
    let warmup: usize = env_number("WARMUP", 100);
    let seed: u64 = env_number("SEED", 11);
    let clip: f64 = env_number("CLIP", 1.0);
    let weight_decay: f64 = env_number("WD", 0.01);
    let eval_cap: usize = env_number("EVAL_CAP", 2048);
    let total: usize = env_number("TOTAL", 0);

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
    let cfg = net.cfg;
    println!(
        "CONFIG|head {}|dirty {}|d {}|layers {}|heads {}|ff {}|ctx {}|vocab {}|value bits {}|V {} bytes|step {step}|seed {seed}|batch {batch}|rate {rate}|warmup {warmup}|clip {clip}|wd {weight_decay}|text {text_path}|bytes {}|measured",
        env!("LABEED_HEAD"),
        env!("LABEED_DIRTY"),
        cfg.d,
        cfg.layers,
        cfg.heads,
        cfg.ff,
        cfg.ctx,
        cfg.vocab,
        labeed::BITS,
        net.bytes(),
        text.len(),
    );
    println!(
        "TOKEN|vocab {}|table {} bytes|round trip yes|measured",
        Tokenizer.vocab(),
        Tokenizer.bytes(),
    );

    let tokens = Tokenizer.encode(&text);
    if steps > 0 {
        let schedule = Schedule {
            steps,
            batch,
            rate,
            warmup,
            total: if total > 0 { total } else { step + steps },
            start: step,
            seed,
            clip,
            weight_decay,
        };
        let report = transformer::train(&mut net, &tokens, &schedule, &mut adam);
        step += steps;
        println!(
            "TRAIN|steps {steps}|batch {batch}|ctx {}|rate {rate}|warmup {warmup}|clip {clip}|wd {weight_decay}|loss first {:.6}|loss last {:.6}|bits a token|measured",
            cfg.ctx, report.first, report.last,
        );
    }

    if let Ok(path) = std::env::var("SAVE") {
        match net.save(&path, step, &adam) {
            Ok(bytes) => println!("SAVE|path {path}|step {step}|bytes {bytes}|measured"),
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::from(2);
            }
        }
    }

    println!(
        "STORE|weights {}|tensors {}|scales {} bytes|V {} bytes|8V {:.4} bits|log2M {:.4} bits|computed",
        cfg.weights(),
        cfg.tensors(),
        transformer::SCALE * cfg.tensors(),
        net.bytes(),
        net.store_bits(),
        (cfg.vocab as f64).log2(),
    );

    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| text_path.clone());
    let eval = read(&eval_path);
    let held = eval_path != text_path;
    let (trained, n_eval) = transformer::price_text(&net, &eval, Ablate::None);
    let mut stored = net.clone();
    stored.quantize();
    let (after, _) = transformer::price_text(&stored, &eval, Ablate::None);
    let positions = transformer::positions(n_eval);
    println!(
        "EVAL|text {eval_path}|held out {}|bytes {}|positions {positions}|H trained {trained:.6}|H after {after:.6}|bits a bit|measured",
        if held { "yes" } else { "no" },
        eval.len(),
    );

    let cap = eval_cap.min(eval.len());
    let slice = &eval[..cap];
    println!(
        "STEPS|text {eval_path}|bytes {cap}|positions {}|measured",
        transformer::positions(Tokenizer.encode(slice).len()),
    );
    for line in transformer::lines(&stored, slice) {
        println!("{line}");
    }

    let j = objective(after, positions, net.bytes(), cfg.vocab);
    let byte = byte_per_position(positions);
    println!(
        "PRICE|H {after:.6}|N {positions}|8V {:.4}|log2M {:.4}|J {j:.4} bits|J per position {:.6}|one byte {byte:.10} bits a position|computed",
        net.store_bits(),
        (cfg.vocab as f64).log2(),
        j / positions as f64,
    );

    let bigram = {
        let mut b = Bigram::new(0.1);
        b.train(&text);
        b
    };
    let (h_bigram, n_bigram) = bigram.bits_per_bit(&eval);
    println!(
        "BASE|bigram|H {h_bigram:.6}|positions {}|table {} bytes|not priced|measured",
        n_bigram * labeed::BITS,
        bigram.bytes(),
    );
    println!(
        "GAIN|bigram H {h_bigram:.6}|this H {after:.6}|gain {:.6}|bits a bit|computed",
        h_bigram - after,
    );
    ExitCode::SUCCESS
}
