//! **One text, one pyramid, one number.**
//!
//! The run reads a text, builds the pyramid the environment names, walks it on windows of the text, and
//! prices the reconstruction on a held-out text it never trained on. `LOAD` continues a walk and `SAVE`
//! writes one, so a walk longer than a command's clock is a sequence of runs.
//!
//! `SIZES` is derived from `ctx`, `shrink` and `levels` and printed, because the whole claim of the pyramid
//! is that list: the top level is what a transformer reads, and it is shorter than the window by the product
//! of the shrinks.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::pyramid::{self, Ablate, Config, Pool, Pyramid};
use labeed::transformer::{Adam, Schedule};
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
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "tests/line/text.txt".to_string());
    let text = read(&text_path);
    if text.len() < 2 {
        eprintln!("{text_path}: a text of {} bytes has no window", text.len());
        return ExitCode::from(2);
    }
    let d: usize = env_number("D", 64);
    let heads: usize = env_number("HEADS", 4);
    let ff: usize = env_number("FF", 256);
    let ctx: usize = env_number("CTX", 64);
    let shrink: usize = env_number("SHRINK", 4);
    let levels: usize = env_number("LEVELS", 3);
    let batch: usize = env_number("BATCH", 8);
    let steps: usize = env_number("STEPS", 0);
    let rate: f64 = env_number("RATE", 0.0006);
    let warmup: usize = env_number("WARMUP", 100);
    let total: usize = env_number("TOTAL", 0);
    let seed: u64 = env_number("SEED", 11);
    let clip: f64 = env_number("CLIP", 1.0);
    let weight_decay: f64 = env_number("WD", 0.01);
    let eval_cap: usize = env_number("EVAL_CAP", 2048);
    let skip = std::env::var("SKIP").map(|v| v != "0").unwrap_or(true);
    let route = std::env::var("ROUTE").map(|v| v != "0").unwrap_or(false);
    let pool = match std::env::var("POOL").unwrap_or_else(|_| "mean".to_string()).as_str() {
        "attention" => Pool::Attention,
        _ => Pool::Mean,
    };

    let mut pyr = Pyramid::new(Config::new(d, heads, ff, ctx, shrink, levels, pool, skip, route), seed);
    let mut adam = Adam::new(&pyr.tensors());
    let mut step = 0usize;
    if let Ok(path) = std::env::var("LOAD") {
        match Pyramid::load(&path) {
            Ok((loaded, at, moments)) => {
                pyr = loaded;
                adam = moments;
                step = at;
            }
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::from(2);
            }
        }
    }
    let cfg = pyr.cfg;
    let sizes = cfg.sizes();
    println!(
        "CONFIG|head {}|dirty {}|d {}|heads {}|ff {}|ctx {}|shrink {}|levels {}|pool {:?}|skip {}|route {}|sizes {:?}|steps {}|vocab {}|V {} bytes|step {step}|seed {seed}|batch {batch}|rate {rate}|warmup {warmup}|clip {clip}|wd {weight_decay}|text {text_path}|bytes {}|measured",
        env!("LABEED_HEAD"),
        env!("LABEED_DIRTY"),
        cfg.d,
        cfg.heads,
        cfg.ff,
        cfg.ctx,
        cfg.shrink,
        cfg.levels,
        cfg.pool,
        cfg.skip,
        cfg.route,
        sizes,
        cfg.steps(),
        cfg.vocab,
        pyr.bytes(),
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
        let report = pyramid::train(&mut pyr, &text, &schedule, &mut adam);
        step += steps;
        println!(
            "TRAIN|steps {steps}|batch {batch}|ctx {}|rate {rate}|warmup {warmup}|clip {clip}|wd {weight_decay}|loss first {:.6}|loss last {:.6}|bits a byte|measured",
            cfg.ctx, report.first, report.last,
        );
    }
    if let Ok(path) = std::env::var("SAVE") {
        match pyr.save(&path, step, &adam) {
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
        pyramid::SCALE * cfg.tensors(),
        pyr.bytes(),
        pyr.store_bits(),
        (cfg.vocab as f64).log2(),
    );

    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| text_path.clone());
    let eval = read(&eval_path);
    let held = eval_path != text_path;
    let (trained, n_eval) = pyramid::bits_per_bit(&pyr, &eval, Ablate::None);
    let mut stored = pyr.clone();
    stored.quantize();
    let (after, _) = pyramid::bits_per_bit(&stored, &eval, Ablate::None);
    let positions = pyramid::positions(n_eval);
    println!(
        "EVAL|text {eval_path}|held out {}|bytes {}|positions {positions}|H trained {trained:.6}|H after {after:.6}|bits a bit|measured",
        if held { "yes" } else { "no" },
        eval.len(),
    );

    // The claim in one line: the top level is what a transformer reads, and it is shorter than the window.
    let flat_pairs: usize = sizes[0] * sizes[0];
    let mut pyramid_pairs = 0usize;
    for l in 1..sizes.len() {
        pyramid_pairs += sizes[l] * sizes[l - 1];
    }
    println!(
        "CONTEXT|window {} positions|top {} positions|shrink {}|levels {}|flat pairs {flat_pairs}|pyramid pairs {pyramid_pairs}|computed",
        sizes[0],
        *sizes.last().expect("a level"),
        sizes[0] / sizes.last().expect("a level"),
        sizes.len() - 1,
    );

    let cap = eval_cap.min(eval.len());
    let slice = &eval[..cap];
    println!(
        "STEPS|text {eval_path}|bytes {cap}|positions {}|measured",
        pyramid::positions(slice.len()),
    );
    for line in pyramid::lines(&stored, slice) {
        println!("{line}");
    }

    let j = objective(after, positions, pyr.bytes(), cfg.vocab);
    let byte = byte_per_position(positions);
    println!(
        "PRICE|H {after:.6}|N {positions}|8V {:.4}|log2M {:.4}|J {j:.4} bits|J per position {:.6}|one byte {byte:.10} bits a position|computed",
        pyr.store_bits(),
        (cfg.vocab as f64).log2(),
        j / positions as f64,
    );
    ExitCode::SUCCESS
}
