//! **Is the collapse zeros?** Four measurements of one checkpoint, and none of them an argument.
//!
//! The model writes text that is not English, and the first suspect is the grain: a weight written at
//! `max|w|/127` that is smaller than half that step is written as zero, and a tensor that loses most of its
//! small weights is a tensor that has lost the thing that makes it a function. This run counts what the
//! grain throws away, per tensor; counts the units that are dead - a hidden unit whose row is all zero, a
//! feed-forward unit that answers the same number everywhere; and measures the next-byte distribution's own
//! entropy on held-out text and on the model's own sample, with the number of bytes it ever puts above one
//! per cent. A small count there says the collapse is in the output, not in the weights.
//!
//! The four numbers answer four different questions and the lines say which is which:
//!   GRAIN   what the quantisation keeps, per tensor, before and after
//!   DEAD    how many units answer nothing
//!   OUTPUT  how wide the model's next-byte distribution is, on the corpus and on its own text
//!   SAMPLE  the text, when the run asks for it

use std::process::ExitCode;
use std::str::FromStr;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Net};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

/// The entropy of a distribution, in bits.
fn entropy(p: &[f64]) -> f64 {
    -p.iter().filter(|chance| **chance > 0.0).map(|chance| chance * chance.log2()).sum::<f64>()
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let sample_len: usize = env_number("SAMPLE", 400);
    let threshold: f64 = env_number("THRESHOLD", 0.01);
    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let held = read(&held_path);
    println!(
        "CONFIG|checkpoint {load}|step {step}|d {}|layers {}|heads {}|ff {}|ctx {}|V {} bytes|eval {held_path}|bytes {}|measured",
        net.cfg.d,
        net.cfg.layers,
        net.cfg.heads,
        net.cfg.ff,
        net.cfg.ctx,
        net.bytes(),
        held.len()
    );

    // **The grain.** One byte a weight at `scale = max|w|/127`, so a weight smaller than `scale/2` rounds to
    // zero. The count is taken on a quantised copy and compared with the same tensor before it.
    let names = transformer::tensor_names(net.cfg.layers);
    let mut quantised = net.clone();
    quantised.quantize();
    let mut total = 0usize;
    let mut zero = 0usize;
    let mut within = 0usize;
    for (id, tensor) in net.tensors().iter().enumerate() {
        let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let grain = if high == 0.0 { 0.0 } else { high / 127.0 };
        let zeros = quantised.tensors()[id].iter().filter(|value| **value == 0.0).count();
        let close = tensor.iter().filter(|value| grain > 0.0 && value.abs() < grain).count();
        total += tensor.len();
        zero += zeros;
        within += close;
        println!(
            "GRAIN|tensor {}|values {}|max {high:.6}|grain {grain:.8}|zero after {}|{:.4}|within one grain {}|{:.4}|measured",
            names[id],
            tensor.len(),
            zeros,
            zeros as f64 / tensor.len() as f64,
            close,
            close as f64 / tensor.len() as f64,
        );
    }
    println!(
        "GRAIN|all|values {total}|zero after {zero}|{:.6}|within one grain {within}|{:.6}|measured",
        zero as f64 / total as f64,
        within as f64 / total as f64
    );

    // **Dead units.** A feed-forward row whose weights are all zero after the grain is a unit that answers its
    // bias and nothing else; a row whose weights are all zero and whose bias is zero answers nothing at all.
    let mut dead_rows = 0usize;
    let mut dead_bias = 0usize;
    for block in quantised.blocks.iter() {
        for row in 0..net.cfg.ff {
            let at = row * net.cfg.d;
            let all_zero = block.w1[at..at + net.cfg.d].iter().all(|value| *value == 0.0);
            if all_zero {
                dead_rows += 1;
                if block.b1[row] == 0.0 {
                    dead_bias += 1;
                }
            }
        }
    }
    let rows = net.cfg.ff * net.cfg.layers;
    println!(
        "DEAD|feed-forward rows {rows}|weights all zero {dead_rows}|{:.4}|bias also zero {dead_bias}|{:.4}|measured",
        dead_rows as f64 / rows as f64,
        dead_bias as f64 / rows as f64
    );

    // **The output.** The entropy of the next-byte distribution on held-out text and on the model's own text,
    // and how many bytes it ever gives more than `threshold` to.
    let tokens = Tokenizer.encode(&held);
    let ctx = net.cfg.ctx;
    let mut bits_held = 0.0;
    let mut count = 0usize;
    let mut wide_held = 0.0;
    let mut top_held = 0.0;
    let mut at = 0usize;
    while at + ctx < tokens.len() {
        let trace = transformer::forward_with(&net, &tokens[at..at + ctx], Ablate::None);
        for p in trace.p.iter().take(ctx) {
            bits_held += entropy(p);
            wide_held += p.iter().filter(|chance| **chance > threshold).count() as f64;
            top_held += p.iter().cloned().fold(0.0f64, f64::max);
            count += 1;
        }
        at += ctx;
    }
    println!(
        "OUTPUT|text held|N {count}|entropy {:.4} bits a byte|bytes over {threshold} {:.4}|top chance {:.4}|measured",
        bits_held / count as f64,
        wide_held / count as f64,
        top_held / count as f64
    );

    // The same measurement on the model's own sample, drawn with the run's own sampler.
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "The ".to_string()).into_bytes();
    let temperature: f64 = env_number("TEMP", 0.8);
    let seed: u64 = env_number("SEED", 7);
    let mut generated: Vec<u16> = prompt.iter().map(|byte| *byte as u16).collect();
    let mut text = prompt.clone();
    for step in 0..sample_len {
        let start = generated.len().saturating_sub(ctx);
        let window = &generated[start..];
        let trace = transformer::forward_with(&net, window, Ablate::None);
        let next = transformer::draw(&trace.p[window.len() - 1], temperature, seed, step as u64);
        generated.push(next as u16);
        text.push(next as u8);
    }
    let mut bits_sample = 0.0;
    let mut wide_sample = 0.0;
    let mut top_sample = 0.0;
    let mut sample_count = 0usize;
    let mut at = 0usize;
    let tokens = Tokenizer.encode(&text);
    while at + ctx < tokens.len() {
        let trace = transformer::forward_with(&net, &tokens[at..at + ctx], Ablate::None);
        for p in trace.p.iter().take(ctx) {
            bits_sample += entropy(p);
            wide_sample += p.iter().filter(|chance| **chance > threshold).count() as f64;
            top_sample += p.iter().cloned().fold(0.0f64, f64::max);
            sample_count += 1;
        }
        at += ctx;
    }
    println!(
        "OUTPUT|text sample|N {sample_count}|entropy {:.4} bits a byte|bytes over {threshold} {:.4}|top chance {:.4}|measured",
        bits_sample / sample_count.max(1) as f64,
        wide_sample / sample_count.max(1) as f64,
        top_sample / sample_count.max(1) as f64
    );
    println!("SAMPLE|{}", String::from_utf8_lossy(&text).escape_debug());
    ExitCode::SUCCESS
}
