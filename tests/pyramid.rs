//! **The pyramid, measured against its own gradient and against the bits it is priced in.**
//!
//! The cross-attention block's gradient is checked on every parameter in both directions - a level's error
//! walks down to the level below it, so a backward pass that forgets the source is a pyramid that is a stack
//! of unrelated blocks - and the route is checked as a route: a decoder row reads the one row above it that
//! covers it and nothing else. The rest is the shape: the sizes are derived from `ctx`, `shrink` and `levels`,
//! the pays are the model term of `J`, a checkpoint reads back as the model that wrote it, and the walk lowers
//! the reconstruction.

#![allow(clippy::needless_range_loop)]

use labeed::pyramid::{self, Ablate, Config, Pool, Pyramid, SCALE, backward, bits_at, forward};
use labeed::transformer::{Adam, Schedule};

const TEXT: &str = "tests/line/text.txt";

fn text() -> Vec<u8> {
    std::fs::read(TEXT).expect("the fixture is in the tree")
}

/// **Every parameter's gradient against the difference it claims to be**, routed and unrouted: the route is a
/// mask on the attention, and a mask that is not in the backward is a gradient off by the rows it dropped.
#[test]
fn the_gradient_is_the_difference() {
    for route in [false, true] {
        let cfg = Config::new(8, 2, 8, 6, 2, 2, Pool::Mean, false, route);
        let mut pyr = Pyramid::new(cfg, 7);
        let bytes = vec![3u8, 14, 15, 92, 65, 35];
        let analytic = backward(&pyr, &bytes);
        let loss = |pyr: &Pyramid| {
            let trace = forward(pyr, &bytes);
            let mut bits = 0.0;
            for t in 0..bytes.len() {
                bits += bits_at(&trace, t, bytes[t]);
            }
            bits / bytes.len() as f64
        };
        assert!((loss(&pyr) - analytic.loss).abs() < 1e-12);
        let names = pyramid::tensor_names(&cfg);
        let count = pyr.tensors().len();
        assert_eq!(count, names.len());
        assert_eq!(analytic.tensors().len(), count);
        let h = 1e-6;
        let mut worst = 0.0f64;
        let mut worst_at = String::new();
        for at in 0..count {
            let len = pyr.tensors()[at].len();
            for i in 0..len {
                let old = pyr.tensors_mut()[at][i];
                pyr.tensors_mut()[at][i] = old + h;
                let plus = loss(&pyr);
                pyr.tensors_mut()[at][i] = old - h;
                let minus = loss(&pyr);
                pyr.tensors_mut()[at][i] = old;
                let difference = (plus - minus) / (2.0 * h);
                let g = analytic.tensors()[at][i];
                if (difference - g).abs() > worst {
                    worst = (difference - g).abs();
                    worst_at = format!("{}[{i}]: {difference} and {g}", names[at]);
                }
            }
        }
        assert!(worst < 2e-6, "route {route}: the largest disagreement is {worst} at {worst_at}");
    }
}

/// **The sizes are derived, and the derivation is the claim.** Level zero is the window; each level above it
/// is the one below divided by the shrink and rounded up; the walk stops at one position.
#[test]
fn the_sizes_are_derived() {
    let a = Config::new(16, 4, 32, 64, 4, 3, Pool::Mean, false, false);
    assert_eq!(a.sizes(), vec![64, 16, 4, 1]);
    assert_eq!(a.steps(), 3);
    let b = Config::new(16, 4, 32, 64, 2, 2, Pool::Mean, false, false);
    assert_eq!(b.sizes(), vec![64, 32, 16]);
    // The flat configuration is the shrink of one: one level, the same positions, and it is the comparison.
    let flat = Config::new(16, 4, 32, 64, 1, 1, Pool::Mean, false, false);
    assert_eq!(flat.sizes(), vec![64, 64]);
    // A pyramid that reaches one position stops there rather than stacking one-row levels.
    let long = Config::new(16, 4, 32, 64, 4, 6, Pool::Mean, false, false);
    assert_eq!(long.sizes(), vec![64, 16, 4, 1]);
    for cfg in [a, b, flat, long] {
        assert_eq!(cfg.sizes().len(), cfg.steps() + 1);
        assert!(cfg.bytes() > 0);
    }
}

/// **The pays are the model term of `J`**, with the pool's tables counted only when the pool has them.
#[test]
fn the_pays_are_the_model_term() {
    for pool in [Pool::Mean, Pool::Attention] {
        for route in [false, true] {
            let cfg = Config::new(16, 2, 4, 32, 8, 4, pool, true, route);
            let pyr = Pyramid::new(cfg, 3);
            let total = pyramid::pays_embed(&pyr, cfg.ctx)
                + pyramid::pays_encode(&pyr, cfg.ctx)
                + pyramid::pays_decode(&pyr, cfg.ctx)
                + pyramid::pays_norm(&pyr, cfg.ctx)
                + pyramid::pays_readout(&pyr, cfg.ctx);
            let expected = pyr.store_bits() + (cfg.vocab as f64).log2();
            assert!((total - expected).abs() < 1e-9, "{pool:?} {route}: {total} against {expected}");
            let counted: usize = pyr.tensors().iter().map(|t| t.len() + SCALE).sum();
            assert_eq!(counted, pyr.bytes());
            assert_eq!(pyr.tensors().len(), cfg.tensors());
        }
    }
}

/// **A routed row reads its own group and nothing else.** The shares outside the group are zero, and the row
/// still sums to one: a route that dropped a row without renormalising would be a row that predicts nothing.
#[test]
fn the_route_reads_only_its_group() {
    let cfg = Config::new(8, 2, 8, 6, 2, 1, Pool::Mean, false, true);
    let pyr = Pyramid::new(cfg, 5);
    let trace = forward(&pyr, &[1, 2, 3, 4, 5, 6]);
    let block = &trace.dec_blocks[0];
    let tq = block.attn.len();
    let tk = block.attn[0][0].len();
    let span = tq.div_ceil(tk).max(1);
    for t in 0..tq {
        let group = (t / span).min(tk - 1);
        let total: f64 = block.attn[t][0].iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "row {t} sums to {total}");
        for s in 0..tk {
            if s == group {
                assert!(block.attn[t][0][s] > 0.0, "row {t} did not read its group");
            } else {
                assert_eq!(block.attn[t][0][s], 0.0, "row {t} read {s} outside its group");
            }
        }
    }
}

/// **A checkpoint is the model that wrote it**, moments included.
#[test]
fn the_checkpoint_round_trips() {
    let cfg = Config::new(8, 2, 8, 6, 2, 2, Pool::Mean, false, true);
    let mut pyr = Pyramid::new(cfg, 13);
    let mut adam = Adam::new(&pyr.tensors());
    let bytes = &text()[..64];
    let schedule = Schedule { steps: 3, batch: 2, rate: 0.003, warmup: 1, total: 3, start: 0, seed: 13, clip: 1.0, weight_decay: 0.0 };
    pyramid::train(&mut pyr, bytes, &schedule, &mut adam);
    let path = "/tmp/labeed-pyramid-round-trip.txt";
    let written = pyr.save(path, 3, &adam).expect("a checkpoint is written");
    assert!(written > 0);
    let (loaded, step, moments) = Pyramid::load(path).expect("the checkpoint reads back");
    assert_eq!(step, 3);
    assert_eq!(loaded.cfg, cfg);
    assert_eq!(moments.t, adam.t);
    for (a, b) in pyr.tensors().iter().zip(loaded.tensors().iter()) {
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "a weight did not read back");
        }
    }
    let _ = std::fs::remove_file(path);
}

/// **The walk lowers the reconstruction**, on the fixture, with the route on and the skip off: the skip would
/// make the loss fall without the latents doing anything.
#[test]
fn training_lowers_the_reconstruction() {
    let cfg = Config::new(16, 2, 32, 32, 2, 1, Pool::Mean, false, true);
    let mut pyr = Pyramid::new(cfg, 11);
    let mut adam = Adam::new(&pyr.tensors());
    let bytes = text();
    let (before, n) = pyramid::bits_per_bit(&pyr, &bytes, Ablate::None);
    assert!(n > 0);
    let schedule = Schedule { steps: 60, batch: 2, rate: 0.003, warmup: 10, total: 60, start: 0, seed: 11, clip: 1.0, weight_decay: 0.0 };
    let report = pyramid::train(&mut pyr, &bytes, &schedule, &mut adam);
    let (after, _) = pyramid::bits_per_bit(&pyr, &bytes, Ablate::None);
    assert!(report.last < report.first, "the loss went from {} to {}", report.first, report.last);
    assert!(after < before, "the reconstruction went from {before} to {after} bits a bit");
}

/// **One window rule.** A window longer than the context is refused by the pyramid in the same words the
/// transformer refuses it, instead of being silently cut to fit.
#[test]
fn a_window_longer_than_the_context_is_refused() {
    let cfg = Config::new(8, 2, 16, 16, 4, 1, Pool::Mean, true, false);
    let pyr = Pyramid::new(cfg, 3);
    let long = vec![7u8; cfg.ctx + 1];
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pyramid::forward(&pyr, &long)));
    assert!(caught.is_err(), "a window of {} bytes against a context of {}", long.len(), cfg.ctx);
    // And a window of no bytes is refused for the same reason, in the same words.
    let nothing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pyramid::forward(&pyr, &[])));
    assert!(nothing.is_err());
}
