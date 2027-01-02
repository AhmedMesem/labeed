//! **The predictor: the next byte from a pyramid's latents, or from the raw window.**
//!
//! `MEM` names a pyramid checkpoint. With it, a window of `CTX` bytes is encoded into the pyramid's top
//! level, the next `K` bytes are read raw, and the model predicts the byte after them. Without it, the same
//! model reads `CTX` raw bytes and predicts the next, which is the transformer of `src/bin/transformer.rs`.
//!
//! The two runs are the comparison: same weights to start from, same steps, same data, same seed, and the
//! only difference is whether the context arrives as `sizes[top]` latents or as `CTX` positions. `H` is bits
//! a bit on a held-out text neither run trained on.

#![allow(clippy::needless_range_loop)]

use std::process::ExitCode;
use std::str::FromStr;

use labeed::pyramid::Pyramid;
use labeed::transformer::{self, Ablate, Adam, Config, Net, Schedule};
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

/// One training or pricing window: the memory rows (empty when there is no pyramid), the tokens the model
/// reads, and the byte each of them has to predict.
struct Window {
    mem: Vec<Vec<f64>>,
    tokens: Vec<u16>,
    targets: Vec<u16>,
}

fn window(pyr: Option<&Pyramid>, text: &[u8], at: usize, ctx: usize, k: usize) -> Option<Window> {
    match pyr {
        Some(pyr) => {
            if at + ctx + k + 1 > text.len() {
                return None;
            }
            let mem = pyramid_latents(pyr, &text[at..at + ctx]);
            let tokens: Vec<u16> = text[at + ctx..at + ctx + k].iter().map(|b| *b as u16).collect();
            let targets: Vec<u16> = text[at + ctx + 1..at + ctx + k + 1].iter().map(|b| *b as u16).collect();
            Some(Window { mem, tokens, targets })
        }
        None => {
            if at + ctx + 1 > text.len() {
                return None;
            }
            let tokens: Vec<u16> = text[at..at + ctx].iter().map(|b| *b as u16).collect();
            let targets: Vec<u16> = text[at + 1..at + ctx + 1].iter().map(|b| *b as u16).collect();
            Some(Window { mem: Vec::new(), tokens, targets })
        }
    }
}

fn pyramid_latents(pyr: &Pyramid, bytes: &[u8]) -> Vec<Vec<f64>> {
    labeed::pyramid::latents(pyr, bytes)
}

/// The bits a window costs, in bits a token.
fn bits(net: &Net, w: &Window) -> f64 {
    let trace = transformer::forward_seq(net, &w.mem, &w.tokens, Ablate::None);
    let m = w.mem.len();
    let mut total = 0.0;
    for t in 0..w.tokens.len() {
        total += transformer::bits_at(&trace, m + t, w.targets[t]);
    }
    total / w.tokens.len() as f64
}

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let text = read(&text_path);
    let d: usize = env_number("D", 64);
    let layers: usize = env_number("LAYERS", 2);
    let heads: usize = env_number("HEADS", 4);
    let ff: usize = env_number("FF", 256);
    let ctx: usize = env_number("CTX", 64);
    let k: usize = env_number("K", 8);
    let batch: usize = env_number("BATCH", 8);
    let steps: usize = env_number("STEPS", 0);
    let rate: f64 = env_number("RATE", 0.0006);
    let warmup: usize = env_number("WARMUP", 100);
    let total: usize = env_number("TOTAL", 0);
    let seed: u64 = env_number("SEED", 11);
    let clip: f64 = env_number("CLIP", 1.0);
    let weight_decay: f64 = env_number("WD", 0.01);

    let pyr = match std::env::var("MEM") {
        Ok(path) => match Pyramid::load(&path) {
            Ok((pyr, _, _)) => Some(pyr),
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::from(2);
            }
        },
        Err(_) => None,
    };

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
        "CONFIG|head {}|dirty {}|memory {}|d {}|layers {}|heads {}|ff {}|ctx {}|k {k}|step {step}|seed {seed}|batch {batch}|rate {rate}|warmup {warmup}|clip {clip}|wd {weight_decay}|text {text_path}|bytes {}|measured",
        env!("LABEED_HEAD"),
        env!("LABEED_DIRTY"),
        match &pyr { Some(p) => format!("pyramid sizes {:?}", p.cfg.sizes()), None => "none".to_string() },
        cfg.d,
        cfg.layers,
        cfg.heads,
        cfg.ff,
        cfg.ctx,
        text.len(),
    );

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
        let mut first = 0.0;
        let mut last = 0.0;
        for at in 0..steps {
            let mut grad = transformer::Grad::zeroed(&net);
            let mut loss = 0.0;
            for b in 0..batch {
                let span = text.len().saturating_sub(cfg.ctx + k + 1).max(1);
                let offset = (labeed::latent::splitmix64(seed, ((step + at) as u64) * 0x1_0000 + b as u64) % span as u64) as usize;
                let w = window(pyr.as_ref(), &text, offset, cfg.ctx, k).expect("a window inside the text");
                let (g, _) = transformer::backward_seq(&net, &w.mem, &w.tokens, &w.targets);
                grad.add(&g);
                loss += g.loss;
            }
            grad.scale(batch as f64);
            loss /= batch as f64;
            adam.apply(net.tensors_mut(), &grad.tensors(), schedule.rate_at(step + at), weight_decay, clip);
            if at < 20 {
                first += loss;
            }
            if at + 20 >= steps {
                last += loss;
            }
        }
        step += steps;
        let head = 20.min(steps) as f64;
        println!(
            "TRAIN|steps {steps}|batch {batch}|rate {rate}|warmup {warmup}|loss first {:.6}|loss last {:.6}|bits a token|measured",
            first / head,
            last / head,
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

    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| text_path.clone());
    let eval = read(&eval_path);
    let held = eval_path != text_path;
    let stride = cfg.ctx + k + 1;
    let mut total_bits = 0.0;
    let mut count = 0usize;
    let mut at = 0usize;
    while at + stride <= eval.len() {
        if let Some(w) = window(pyr.as_ref(), &eval, at, cfg.ctx, k) {
            total_bits += bits(&net, &w) * w.tokens.len() as f64;
            count += w.tokens.len();
        }
        at += stride;
    }
    let h = if count > 0 { total_bits / (count as f64 * BITS as f64) } else { 1.0 };
    println!(
        "EVAL|text {eval_path}|held out {}|bytes {}|tokens {count}|H {h:.6}|bits a bit|measured",
        if held { "yes" } else { "no" },
        eval.len(),
    );
    let positions = count * BITS;
    println!(
        "PRICE|H {h:.6}|N {positions}|V {} bytes|8V {:.4}|log2M {:.4}|computed",
        net.bytes(),
        net.store_bits(),
        (cfg.vocab as f64).log2(),
    );
    ExitCode::SUCCESS
}
