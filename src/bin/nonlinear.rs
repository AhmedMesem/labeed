//! **How much of the learned function lives in the nonlinear parts.**
//!
//! The nonlinearities cost no bits to describe: a `gelu` and a `softmax` are functions, not a store, and `H` and
//! `J` price the linear part the store carries. This run removes each of them in turn and prices the result on
//! the same held text, so the share of the read that the free parts were carrying is a number.
//!
//! **Two ablations, reported separately and never summed.** `ActIdentity` replaces the feed-forward's `gelu`
//! with the identity, so the block is linear. `FrozenAttention` computes the attention's shares once, from the
//! input the first layer reads, and holds them for every layer, so the layer is exactly linear in `V`. They
//! remove different nonlinearities and a single number for both would be a number about neither.
//!
//! **The top-1 column is a diagnostic and not the repo's metric.** `H` is a smooth scalar: a model that has
//! collapsed to the unigram distribution can still show a tolerable `H` while predicting nothing in particular.
//! Top-1 next-byte accuracy is computed here, in this binary only, to catch that case. It is new, it is not used
//! by any other figure in the tree, and no conclusion here is drawn from it against an existing number.

use std::process::ExitCode;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Net};
use labeed::{objective, BITS};

/// One arm: its bits a bit, the positions they were measured over, and the top-1 diagnostic.
struct Arm {
    name: &'static str,
    h: f64,
    n: usize,
    top1: f64,
}

/// **One pass, both numbers.** `H` and the top-1 count come from the same forward passes, so the two columns
/// cannot disagree about which model they measured.
fn measure(net: &Net, tokens: &[u16], ablate: Ablate) -> (f64, usize, f64) {
    let ctx = net.cfg.ctx;
    let mut bits = 0.0;
    let mut count = 0usize;
    let mut hits = 0usize;
    let mut at = 0usize;
    while at + ctx < tokens.len() {
        let trace = transformer::forward_with(net, &tokens[at..at + ctx], ablate);
        for t in 0..ctx {
            let target = tokens[at + t + 1];
            bits += transformer::bits_at(&trace, t, target);
            let mut best = 0usize;
            let mut high = f64::NEG_INFINITY;
            for (token, value) in trace.logits[t].iter().enumerate() {
                if *value > high {
                    high = *value;
                    best = token;
                }
            }
            if best as u16 == target {
                hits += 1;
            }
            count += 1;
        }
        at += ctx;
    }
    let positions = count * BITS;
    (bits / (count as f64 * BITS as f64), positions, hits as f64 / count as f64)
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let (net, step, _adam) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let eval = match std::fs::read("corpus/held.txt") {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("corpus/held.txt: {error}");
            return ExitCode::from(2);
        }
    };
    let tokens = Tokenizer.encode(&eval);
    let v = net.bytes();

    println!(
        "NONLINEAR|checkpoint {load}|step {step}|V {v}|held corpus/held.txt|bytes {}|diagnostic top-1 is new to this binary and is not a repo metric|measured",
        eval.len()
    );

    let mut arms: Vec<Arm> = Vec::new();
    for (name, ablate) in [
        ("baseline", Ablate::None),
        ("activation identity", Ablate::ActIdentity),
        ("softmax frozen", Ablate::FrozenAttention),
        ("both off", Ablate::Both),
        ("both off and no norm", Ablate::Linear),
        ("norm off, both nonlinearities live", Ablate::Norm),
    ] {
        let (h, n, top1) = measure(&net, &tokens, ablate);
        println!(
            "ARM|{name}|H {h:.6}|N {n}|V {v}|J {j:.4}|top1 {top1:.6}|bits a bit|measured",
            j = objective(h, n, v, 256)
        );
        arms.push(Arm { name, h, n, top1 });
    }

    // **The deltas, each labelled with the arm it belongs to.** Two ablations, two deltas, and they are not
    // added: the sum would be a statement about a model neither arm measured.
    let base = &arms[0];
    for arm in arms.iter().skip(1) {
        println!(
            "DELTA|{}|dH {:.6}|dJ {:.4}|dtop1 {:.6}|against baseline|measured",
            arm.name,
            arm.h - base.h,
            objective(arm.h, arm.n, v, 256) - objective(base.h, base.n, v, 256),
            arm.top1 - base.top1
        );
    }
    ExitCode::SUCCESS
}
