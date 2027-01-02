//! **The transformer, measured against its own gradient and against the bits it is priced in.**
//!
//! Every layer is checked in isolation - the tokenizer's round trip, the gelu's derivative, the layer
//! norm's backward, the attention's mask - and then the whole stack's gradient is checked against central
//! differences on every parameter of a small shape, because a backward pass that is only asserted is a
//! number nothing measures. The rest is the shape: the pays add up to the model term of `J`, the store is
//! the tensors and their scales, a checkpoint reads back as the model that wrote it, and training lowers the
//! loss on the fixture.

#![allow(clippy::needless_range_loop)]

use labeed::token::Tokenizer;
use labeed::BITS;
use labeed::transformer::{
    self, Ablate, Adam, Config, Net, SCALE, Schedule, backward, bits_at, forward, gelu, gelu_grad, norm,
    norm_back, positions,
};

const TEXT: &str = "tests/line/text.txt";

fn text() -> Vec<u8> {
    std::fs::read(TEXT).expect("the fixture is in the tree")
}

/// **The tokenizer is the identity in both directions.** Every byte value, in an order that is not sorted,
/// and the fixture the suite reads: a round trip that fails on one value is a model that cannot read that
/// value, and a vocabulary that is the range is a vocabulary nothing can be missing from.
#[test]
fn the_tokenizer_is_the_identity() {
    let mut bytes: Vec<u8> = (0..=255u8).collect();
    bytes.reverse();
    for chunk in bytes.chunks(17) {
        let tokens = Tokenizer.encode(chunk);
        assert_eq!(tokens.len(), chunk.len());
        assert_eq!(Tokenizer.decode(&tokens), chunk.to_vec());
    }
    let fixture = text();
    assert_eq!(Tokenizer.decode(&Tokenizer.encode(&fixture)), fixture);
    assert_eq!(Tokenizer.vocab(), 256);
    assert_eq!(Tokenizer.bytes(), 0, "the vocabulary is the range and carries no table");
}

/// **The gelu and its derivative are one function.** The derivative is compared with the difference of the
/// function it claims to be the derivative of, at the points a feed-forward actually visits.
#[test]
fn the_gelu_derivative_is_the_difference() {
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for at in -60..60 {
        let x = at as f64 * 0.1;
        let difference = (gelu(x + h) - gelu(x - h)) / (2.0 * h);
        worst = worst.max((difference - gelu_grad(x)).abs());
    }
    assert!(worst < 1e-6, "the largest disagreement is {worst}");
    assert!((gelu(0.0)).abs() < 1e-12);
}

/// **The layer norm is a direction.** Its output has mean zero and variance one before the gain, and its
/// backward pass is the derivative of the same arithmetic.
#[test]
fn the_norm_is_a_direction() {
    let x = vec![0.3, -1.2, 0.7, 2.0, -0.1, 0.9, 0.2, -0.8];
    let g = vec![1.0; x.len()];
    let b = vec![0.0; x.len()];
    let (y, hat, inv) = norm(&x, &g, &b);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let var = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / y.len() as f64;
    assert!(mean.abs() < 1e-12, "the mean is {mean}");
    assert!((var - 1.0).abs() < 1e-4, "the variance is {var}");
    assert!(inv > 0.0);

    let dy: Vec<f64> = (0..x.len()).map(|i| 0.1 * (i as f64 + 1.0) - 0.4).collect();
    let mut dg = vec![0.0; x.len()];
    let mut db = vec![0.0; x.len()];
    let mut dx = vec![0.0; x.len()];
    norm_back(&dy, &hat, inv, &g, &mut dg, &mut db, &mut dx);
    let h = 1e-6;
    for at in 0..x.len() {
        let mut plus = x.clone();
        plus[at] += h;
        let mut minus = x.clone();
        minus[at] -= h;
        let up: f64 = norm(&plus, &g, &b).0.iter().zip(dy.iter()).map(|(a, b)| a * b).sum();
        let down: f64 = norm(&minus, &g, &b).0.iter().zip(dy.iter()).map(|(a, b)| a * b).sum();
        let difference = (up - down) / (2.0 * h);
        assert!((difference - dx[at]).abs() < 1e-6, "at {at}: {difference} and {}", dx[at]);
    }
}

/// **The attention is causal.** A token that comes later cannot change the logits of a token that comes
/// before it, because the mask is the whole of the order the model reads.
#[test]
fn the_attention_is_causal() {
    let cfg = Config::new(8, 1, 2, 16, 4);
    let net = Net::new(cfg, 5);
    let mut tokens = vec![10u16, 20, 30, 40];
    let before = forward(&net, &tokens);
    tokens[3] = 41;
    let after = forward(&net, &tokens);
    for t in 0..3 {
        for v in 0..cfg.vocab {
            assert!(
                (before.logits[t][v] - after.logits[t][v]).abs() < 1e-12,
                "position {t} moved when position 3 changed: {} and {}",
                before.logits[t][v],
                after.logits[t][v]
            );
        }
    }
    // The last position is the one that may move, and it does.
    let moved: f64 = (0..cfg.vocab).map(|v| (before.logits[3][v] - after.logits[3][v]).abs()).sum();
    assert!(moved > 1e-9, "the last position did not read the token that changed");
}

/// **The attention's shares are a distribution over the positions it may read.** Every row is non-negative,
/// sums to one, and is zero where the mask is.
#[test]
fn the_attention_shares_are_a_distribution() {
    let cfg = Config::new(8, 1, 2, 16, 4);
    let net = Net::new(cfg, 3);
    let trace = forward(&net, &[1, 2, 3, 4]);
    let layer = &trace.layers[0];
    for t in 0..4 {
        for h in 0..cfg.heads {
            let total: f64 = layer.attn[t][h].iter().sum();
            assert!((total - 1.0).abs() < 1e-12, "row {t} head {h} sums to {total}");
            for s in 0..4 {
                assert!(layer.attn[t][h][s] >= 0.0);
                if s > t {
                    assert_eq!(layer.attn[t][h][s], 0.0, "the mask let position {t} read {s}");
                }
            }
        }
    }
}

/// **Every parameter's gradient against the difference it claims to be.** Central differences on a small
/// shape - two tables, one block, the last norm - with the loss in bits a token, which is the number the
/// backward pass is written for.
#[test]
fn the_gradient_is_the_difference() {
    let cfg = Config::new(8, 1, 2, 8, 5);
    let mut net = Net::new(cfg, 7);
    let tokens = vec![3u16, 14, 15, 92, 65];
    let targets = vec![14u16, 15, 92, 65, 35];
    let analytic = backward(&net, &tokens, &targets);
    let loss = |net: &Net| {
        let trace = forward(net, &tokens);
        let mut bits = 0.0;
        for t in 0..tokens.len() {
            bits += bits_at(&trace, t, targets[t]);
        }
        bits / tokens.len() as f64
    };
    assert!((loss(&net) - analytic.loss).abs() < 1e-12, "the loss and the line are one number");

    let h = 1e-6;
    let mut worst: f64 = 0.0;
    let mut worst_at = String::new();
    let names = transformer::tensor_names(cfg.layers);
    let tensors = net.tensors().len();
    for at in 0..tensors {
        let len = net.tensors()[at].len();
        for i in 0..len {
            let old = net.tensors_mut()[at][i];
            net.tensors_mut()[at][i] = old + h;
            let plus = loss(&net);
            net.tensors_mut()[at][i] = old - h;
            let minus = loss(&net);
            net.tensors_mut()[at][i] = old;
            let difference = (plus - minus) / (2.0 * h);
            let g = analytic.tensors()[at][i];
            if (difference - g).abs() > worst {
                worst = (difference - g).abs();
                worst_at = format!("{}[{i}]: {difference} and {g}", names[at]);
            }
        }
    }
    assert!(worst < 2e-6, "the largest disagreement is {worst} at {worst_at}");
}

/// **The pays are the model term of `J`, to the bit.** The five declarations' pays are `8V + log2(256)`, and
/// a tensor that is priced twice or not at all is a red build.
#[test]
fn the_pays_are_the_model_term() {
    let cfg = Config::new(16, 2, 4, 32, 8);
    let net = Net::new(cfg, 3);
    let total = transformer::pays_embed(&net, cfg.ctx)
        + transformer::pays_attention(&net, cfg.ctx)
        + transformer::pays_ffn(&net, cfg.ctx)
        + transformer::pays_norm(&net, cfg.ctx)
        + transformer::pays_readout(&net, cfg.ctx);
    // The declarations pay the tensors and their scales; the store also carries the header its file spends, so
    // the model term is the payload plus that header, and the two are added here rather than inside a tensor.
    let expected = (net.payload() * BITS) as f64 + (cfg.vocab as f64).log2();
    assert!((total - expected).abs() < 1e-9, "the declarations pay {total} and the model term is {expected}");
    assert_eq!(net.store_bits(), (net.bytes() * BITS) as f64, "the store is eight bits a byte of what ships");
    // The store is the tensors and their scales, and the shape's own count is the same number.
    let counted: usize = net.tensors().iter().map(|t| t.len() + SCALE).sum();
    assert_eq!(counted, net.payload());
    // `V` is the container and the smaller of the store's file and its packed form, so it is at most the
    // uncompressed container and at least the container's own header.
    assert!(net.bytes() <= counted + transformer::STORE_HEADER + transformer::CONTAINER_HEADER);
    let store = labeed::int8::Int8Store::from_net(&net);
    let file = store.encode();
    let packed = labeed::int8::huffman_encode(&file);
    assert_eq!(net.bytes(), transformer::CONTAINER_HEADER + file.len().min(packed.len()), "V is what ships");
    // The shape's own count is the uncompressed container; what ships is that or its packed form, whichever is
    // smaller, so `V` is at most the shape's count and never above it.
    assert!(net.bytes() <= cfg.bytes(), "V {} against the uncompressed container {}", net.bytes(), cfg.bytes());
    assert_eq!(net.tensors().len(), cfg.tensors());
    for (name, tensor) in transformer::tensor_names(cfg.layers).iter().zip(net.tensors().iter()) {
        assert!(!name.is_empty() && !tensor.is_empty(), "{name}");
    }
}

/// **The model at init is a coin.** A fresh readout has small logits, so `H` starts near one bit a bit, and
/// a model that starts far from the coin is a model whose initialisation is already a claim.
#[test]
fn the_fresh_model_is_a_coin() {
    let net = Net::new(Config::new(32, 1, 2, 64, 16), 11);
    let (h, n) = transformer::price_text(&net, &text(), Ablate::None);
    assert!(n > 0);
    assert!((h - 1.0).abs() < 0.1, "a fresh model prices at {h} bits a bit");
    assert_eq!(positions(n), n * labeed::BITS);
}

/// **Training lowers the loss**, which is the only thing the model is for. The shape is small and the walk
/// is short: what is held is the direction and not a number that depends on a corpus.
#[test]
fn training_lowers_the_loss() {
    let mut net = Net::new(Config::new(32, 1, 2, 64, 16), 11);
    let tokens = Tokenizer.encode(&text());
    let mut adam = Adam::new(&net.tensors());
    let schedule = Schedule {
        steps: 60,
        batch: 2,
        rate: 0.003,
        warmup: 10,
        total: 60,
        start: 0,
        seed: 11,
        clip: 1.0,
        weight_decay: 0.01,
    };
    let report = transformer::train(&mut net, &tokens, &schedule, &mut adam);
    assert!(report.last < report.first, "the loss went from {} to {}", report.first, report.last);
    assert!(report.last < 0.9 * report.first, "the loss barely moved: {} to {}", report.first, report.last);
}

/// **A checkpoint is the model that wrote it.** Every tensor reads back the same `f64`, the step comes back
/// with it, and the optimiser's moments come back so a resumed walk is the same walk.
#[test]
fn the_checkpoint_round_trips() {
    let cfg = Config::new(8, 2, 2, 16, 4);
    let mut net = Net::new(cfg, 13);
    let mut adam = Adam::new(&net.tensors());
    let tokens = Tokenizer.encode(&text()[..64]);
    let schedule = Schedule {
        steps: 3,
        batch: 2,
        rate: 0.003,
        warmup: 1,
        total: 3,
        start: 0,
        seed: 13,
        clip: 1.0,
        weight_decay: 0.0,
    };
    transformer::train(&mut net, &tokens, &schedule, &mut adam);
    let path = "/tmp/labeed-transformer-round-trip.txt";
    let bytes = net.save(path, 3, &adam).expect("a checkpoint is written");
    assert!(bytes > 0);
    let (loaded, step, moments) = Net::load(path).expect("the checkpoint reads back");
    assert_eq!(step, 3);
    assert_eq!(loaded.cfg, cfg);
    assert_eq!(moments.t, adam.t);
    for (a, b) in net.tensors().iter().zip(loaded.tensors().iter()) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "a weight did not read back");
        }
    }
    for (a, b) in adam.m.iter().zip(moments.m.iter()) {
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "a moment did not read back");
        }
    }
    let _ = std::fs::remove_file(path);
}

/// **The grain costs little.** The store is one byte a weight at the tensor's scale, so the model the price
/// is taken on reads nearly as well as the model training left.
#[test]
fn the_grain_costs_little() {
    let mut net = Net::new(Config::new(16, 1, 2, 32, 8), 11);
    let tokens = Tokenizer.encode(&text());
    let mut adam = Adam::new(&net.tensors());
    let schedule = Schedule {
        steps: 20,
        batch: 2,
        rate: 0.003,
        warmup: 5,
        total: 20,
        start: 0,
        seed: 11,
        clip: 1.0,
        weight_decay: 0.0,
    };
    transformer::train(&mut net, &tokens, &schedule, &mut adam);
    let (before, _) = transformer::price_text(&net, &text(), Ablate::None);
    net.quantize();
    let (after, _) = transformer::price_text(&net, &text(), Ablate::None);
    assert!(after < before + 0.05, "the grain cost {:.4} bits a bit: {before} to {after}", after - before);
}

/// **The same seed is the same model and the same walk.** A run that is not reproducible is a number that
/// cannot be attributed to the code that printed it.
#[test]
fn the_seed_is_the_model() {
    let cfg = Config::new(16, 1, 2, 32, 8);
    let a = Net::new(cfg, 17);
    let b = Net::new(cfg, 17);
    let c = Net::new(cfg, 18);
    for (x, y) in a.tensors().iter().zip(b.tensors().iter()) {
        for (u, v) in x.iter().zip(y.iter()) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
    }
    let differs = a.tensors()[0].iter().zip(c.tensors()[0].iter()).any(|(u, v)| u.to_bits() != v.to_bits());
    assert!(differs, "two seeds gave the same table");
    let tokens = Tokenizer.encode(&text()[..64]);
    let mut left = a;
    let mut right = b;
    let mut adam_left = Adam::new(&left.tensors());
    let mut adam_right = Adam::new(&right.tensors());
    let schedule = Schedule {
        steps: 3,
        batch: 2,
        rate: 0.003,
        warmup: 1,
        total: 3,
        start: 0,
        seed: 17,
        clip: 1.0,
        weight_decay: 0.0,
    };
    let first = transformer::train(&mut left, &tokens, &schedule, &mut adam_left);
    let second = transformer::train(&mut right, &tokens, &schedule, &mut adam_right);
    assert_eq!(first.last.to_bits(), second.last.to_bits());
}

/// **The declarations are measured**, and a balance that is not a number is not a balance.
#[test]
fn every_declaration_is_measured() {
    let mut net = Net::new(Config::new(16, 1, 2, 32, 8), 11);
    let tokens = Tokenizer.encode(&text());
    let mut adam = Adam::new(&net.tensors());
    let schedule = Schedule {
        steps: 10,
        batch: 2,
        rate: 0.003,
        warmup: 2,
        total: 10,
        start: 0,
        seed: 11,
        clip: 1.0,
        weight_decay: 0.0,
    };
    transformer::train(&mut net, &tokens, &schedule, &mut adam);
    let slice = &text()[..512];
    let lines = transformer::lines(&net, slice);
    assert_eq!(lines.len(), 5);
    for line in &lines {
        assert!(line.starts_with("STEP|"), "{line}");
        assert!(line.contains("|measured"), "{line}");
        let pays: f64 = line
            .split('|')
            .find(|f| f.starts_with("pays "))
            .map(|f| f[5..].parse().expect("a number"))
            .expect("a pays field");
        assert!(pays.is_finite() && pays > 0.0, "{line}");
    }
    let balances = transformer::checks(&net, slice);
    assert_eq!(balances.len(), 5);
    for balance in &balances {
        assert!(balance.pays.is_finite() && balance.earns.is_finite());
    }
}

/// **The memory path's gradient.** A memory row is read by the tokens and carries no target, so its gradient
/// comes only through the attention; the parameters' gradients must be the same difference they are without a
/// memory, or a model that reads a pyramid is a model whose backward pass is unchecked.
#[test]
fn the_memory_path_is_the_difference() {
    let cfg = Config::new(8, 1, 2, 8, 5);
    let mut net = Net::new(cfg, 19);
    let mem = vec![vec![0.3, -0.2, 0.1, 0.0, 0.4, -0.5, 0.2, 0.1], vec![-0.1, 0.2, 0.3, -0.4, 0.0, 0.1, -0.2, 0.5]];
    let tokens = vec![7u16, 8, 9];
    let targets = vec![8u16, 9, 10];
    let (analytic, dmem) = transformer::backward_seq(&net, &mem, &tokens, &targets);
    assert_eq!(dmem.len(), mem.len());
    let loss = |net: &Net| {
        let trace = transformer::forward_seq(net, &mem, &tokens, Ablate::None);
        let mut bits = 0.0;
        for t in 0..tokens.len() {
            bits += transformer::bits_at(&trace, mem.len() + t, targets[t]);
        }
        bits / tokens.len() as f64
    };
    assert!((loss(&net) - analytic.loss).abs() < 1e-12);
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    let tensors = net.tensors().len();
    for at in 0..tensors {
        let len = net.tensors()[at].len();
        for i in 0..len {
            let old = net.tensors_mut()[at][i];
            net.tensors_mut()[at][i] = old + h;
            let plus = loss(&net);
            net.tensors_mut()[at][i] = old - h;
            let minus = loss(&net);
            net.tensors_mut()[at][i] = old;
            worst = worst.max(((plus - minus) / (2.0 * h) - analytic.tensors()[at][i]).abs());
        }
    }
    assert!(worst < 2e-6, "the largest disagreement on the memory path is {worst}");
}

/// **A draw is a draw**: at temperature zero it is the argmax, the same seed is the same sample, and the
/// frequencies it makes over many draws are the weights it was given. A sampler that quietly ignored the
/// temperature would pass the first two and fail the third.
#[test]
fn the_draw_follows_the_weights() {
    let p = [0.5, 0.25, 0.15, 0.10];
    for at in 0..8 {
        assert_eq!(transformer::draw(&p, 0.0, 11, at), 0, "the argmax at {at}");
    }
    for at in 0..8 {
        assert_eq!(transformer::draw(&p, 0.8, 11, at), transformer::draw(&p, 0.8, 11, at));
    }
    let mut counts = [0usize; 4];
    for at in 0..4000 {
        counts[transformer::draw(&p, 1.0, 3, at)] += 1;
    }
    for (id, chance) in p.iter().enumerate() {
        let share = counts[id] as f64 / 4000.0;
        assert!((share - chance).abs() < 0.03, "value {id}: {share} against {chance}");
    }
    // A sharpened distribution draws the likely value more often than a flattened one.
    let sharp = (0..400).filter(|at| transformer::draw(&p, 0.2, 5, *at) == 0).count();
    let flat = (0..400).filter(|at| transformer::draw(&p, 4.0, 5, *at) == 0).count();
    assert!(sharp > flat, "sharp {sharp} flat {flat}");
}

/// **Two bits a weight is four values, the extremes are kept, and the store is a quarter.** The grain is a
/// declared number of levels, so the check is that the levels are what the number says and that the byte
/// price follows the bits.
#[test]
fn four_levels_are_two_bits_and_the_store_follows() {
    let cfg = Config::new(16, 2, 4, 32, 8);
    let net = Net::new(cfg, 5);
    let mut two_bit = net.clone();
    two_bit.quantize_levels(4);
    for (id, (before, after)) in net.tensors().iter().zip(two_bit.tensors().iter()).enumerate() {
        let mut values: Vec<u64> = after.iter().map(|value| value.to_bits()).collect();
        values.sort_unstable();
        values.dedup();
        assert!(values.len() <= 4, "tensor {id} holds {} values at two bits", values.len());
        let high = before.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let kept = after.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!((high - kept).abs() < 1e-9, "tensor {id}: the extreme went from {high} to {kept}");
    }
    let values: usize = net.tensors().iter().map(|tensor| tensor.len()).sum();
    assert_eq!(
        two_bit.bytes_at(4),
        transformer::CONTAINER_HEADER
            + transformer::STORE_HEADER
            + (values * 2).div_ceil(8)
            + transformer::SCALE * net.tensors().len(),
        "a store at two bits is its header, its two bits a weight, and its scales"
    );
    // The byte grain is the one this tree wrote before the compander, and its own count is the uncompressed
    // store; what ships is that or its packed form, so it is never larger.
    let mut eight = net.clone();
    eight.quantize_levels(256);
    assert!(
        eight.bytes() <= eight.bytes_at(256),
        "the shipped store {} against the eight-bit count {}",
        eight.bytes(),
        eight.bytes_at(256)
    );
    // And the map's own grain, as a number of levels: four values over its own range.
    let mut map = labeed::latent::Map::new(3, 8);
    map.quantize_levels(4);
    let mut seen: Vec<u64> = map.w.iter().map(|value| value.to_bits()).collect();
    seen.sort_unstable();
    seen.dedup();
    assert!(seen.len() <= 4, "the map holds {} values at two bits", seen.len());
    assert_eq!(map.bytes_at(4), ((map.w.len() + map.b.len() + map.out.len() + 1) * 2).div_ceil(8));
}
