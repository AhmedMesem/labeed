//! **A learned position table against a generated one, priced.**
//!
//! The transformer's position table is `ctx·d` weights the walk fits - 4096 of 120576 at the shape this tree
//! publishes. A table both ends can compute costs nothing to store: the entry for position `p` and dimension
//! pair `j` is `omega^((j+1)·p)` with `omega` a sixth root of unity, so the two ends agree without a byte of
//! `V`. The question is whether the model still learns without it, and the only honest way to ask is to train
//! both arms the same way, on the same text, with the same seed and the same budget, and price both on the same
//! held-out text.
//!
//! `V` is the store's own length, the smaller of its file and its packed form, so the saving is measured rather
//! than counted. The table's bits are stated separately as the learned arm's `ctx·d` weights against the
//! generated arm's zero.

use std::process::ExitCode;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Adam, Config, Net, Pos, Schedule};

fn env_number<T: std::str::FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn arm(pos: Pos, text: &[u8], eval: &[u8], steps: usize, seed: u64) -> (f64, f64, usize, usize, f64) {
    let d: usize = env_number("D", 64);
    let layers: usize = env_number("LAYERS", 2);
    let heads: usize = env_number("HEADS", 4);
    let ff: usize = env_number("FF", 256);
    let ctx: usize = env_number("CTX", 64);
    let batch: usize = env_number("BATCH", 8);
    let rate: f64 = env_number("RATE", 0.0006);
    let warmup: usize = env_number("WARMUP", 100);
    let clip: f64 = env_number("CLIP", 1.0);
    let weight_decay: f64 = env_number("WD", 0.01);

    let mut cfg = Config::new(d, layers, heads, ff, ctx);
    cfg.pos = pos;
    let mut net = Net::new(cfg, seed);
    let mut adam = Adam::new(&net.tensors());
    let tokens = Tokenizer.encode(text);
    let schedule = Schedule {
        steps,
        batch,
        rate,
        warmup,
        total: steps,
        start: 0,
        seed,
        clip,
        weight_decay,
    };
    transformer::train(&mut net, &tokens, &schedule, &mut adam);
    let (h, n) = transformer::price_text(&net, eval, Ablate::None);
    let n = transformer::positions(n);
    let v = net.bytes();
    let j = h * n as f64 + 8.0 * v as f64 + (cfg.vocab as f64).log2();
    let table = if pos == Pos::Learned { cfg.ctx * cfg.d } else { 0 };
    // **What the table costs, isolated.** The same trained model, written twice: once with its table and once
    // with the table left out, which is what the generated arm's store is. The difference is the table's own
    // stored bytes - measured on this model rather than counted from its weights.
    let table_bytes = if pos == Pos::Learned {
        let mut bare = net.clone();
        bare.cfg.pos = Pos::SixthRoot;
        let without = labeed::int8::Int8Store::from_net(&bare);
        let with = labeed::int8::Int8Store::from_net(&net);
        let packed_with = labeed::int8::huffman_encode(&with.encode()).len();
        let packed_without = labeed::int8::huffman_encode(&without.encode()).len();
        Some((with.encode().len(), packed_with, without.encode().len(), packed_without))
    } else {
        None
    };
    if let Some((file_with, packed_with, file_without, packed_without)) = table_bytes {
        println!(
            "TABLE|file with {file_with} bytes|file without {file_without} bytes|packed with {packed_with}|packed without {packed_without}|stored {} bytes|packed {} bytes|measured",
            file_with - file_without,
            packed_with as i64 - packed_without as i64
        );
    }
    println!(
        "ARM|pos {}|steps {steps}|seed {seed}|V {v} bytes|table weights {table}|table bits {}|H {h:.6}|N {n}|J {j:.4}|measured",
        pos.name(),
        table * labeed::BITS
    );
    (h, j, v, n, table as f64 * labeed::BITS as f64)
}

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let steps: usize = env_number("STEPS", 400);
    let seed: u64 = env_number("SEED", 11);
    let eval_cap: usize = env_number("EVAL_CAP", 20_000);
    let train_cap: usize = env_number("TRAIN_CAP", 200_000);

    let text = std::fs::read(&text_path).unwrap_or_default();
    let eval = std::fs::read(&eval_path).unwrap_or_default();
    if text.len() < 2 || eval.len() < 2 {
        eprintln!("a text is needed for both arms");
        return ExitCode::FAILURE;
    }
    let text = &text[..train_cap.min(text.len())];
    let eval = &eval[..eval_cap.min(eval.len())];
    println!(
        "CONFIG|text {text_path}|bytes {}|eval {eval_path}|bytes {}|steps {steps}|seed {seed}|measured",
        text.len(),
        eval.len()
    );

    // One arm at a time when `POS` names it, so a budget too long for one command runs in two and the two lines
    // are compared afterwards. Both arms read the same text, seed, budget and schedule.
    let only = std::env::var("POS").ok();
    if only.as_deref() == Some("learned") {
        arm(Pos::Learned, text, eval, steps, seed);
        return ExitCode::SUCCESS;
    }
    if only.as_deref() == Some("sixth") {
        arm(Pos::SixthRoot, text, eval, steps, seed);
        return ExitCode::SUCCESS;
    }
    let (h_learned, j_learned, v_learned, n_learned, bits_learned) = arm(Pos::Learned, text, eval, steps, seed);
    let (h_generated, j_generated, v_generated, n_generated, bits_generated) = arm(Pos::SixthRoot, text, eval, steps, seed);
    println!(
        "COMPARE|learned V {v_learned}|generated V {v_generated}|dV {} bytes|table bits {bits_learned} -> {bits_generated}|H {h_learned:.6} -> {h_generated:.6}|dH {:+.6}|J {j_learned:.4} -> {j_generated:.4}|dJ {:+.4}|N {n_learned} vs {n_generated}|measured",
        v_learned as i64 - v_generated as i64,
        h_generated - h_learned,
        j_generated - j_learned
    );
    ExitCode::SUCCESS
}
