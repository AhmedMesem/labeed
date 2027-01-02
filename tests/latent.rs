//! **The map, measured against its own gradient and against the bits it is priced in.**
//!
//! The gradient is checked against finite differences on every parameter of a small map, because a
//! backward pass that is only asserted is a number nothing measures. The rest is the shape: the depth is
//! `8V/n`, training lowers `H`, and the orbit the store can hold is the orbit the law prices.

use labeed::latent::{self, Map, backward, bits_per_position, depth, forward, positions};

const TEXT: &str = "tests/line/text.txt";

fn text() -> Vec<u8> {
    std::fs::read(TEXT).expect("the fixture is in the tree")
}

/// **The backward pass against the difference it claims to be.** Central differences on every weight of a
/// `d = 4` map at two applications, to `1e-6` on the loss: a gradient with a wrong term is off by far
/// more than that, and a gradient that is right is off only by the difference's own truncation.
#[test]
fn the_gradient_is_the_difference() {
    let text = text();
    let mut map = Map::new(7, 4);
    map.quantize();
    let (x, bit) = positions(&text, map.d).remove(0);
    let steps = 2;
    let analytic = backward(&map, &x, bit, steps, true);
    let loss = |m: &Map| {
        let trace = forward(m, &x, steps, true);
        let p = if bit == 1 { trace.p } else { 1.0 - trace.p };
        -p.max(1e-12).log2()
    };
    assert!((loss(&map) - analytic.loss).abs() < 1e-12, "the loss and the line are one number");

    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for at in 0..map.d * map.d {
        let old = map.w[at];
        map.w[at] = old + h;
        let plus = loss(&map);
        map.w[at] = old - h;
        let minus = loss(&map);
        map.w[at] = old;
        worst = worst.max(((plus - minus) / (2.0 * h) - analytic.w[at]).abs());
    }
    for at in 0..map.d {
        let old = map.b[at];
        map.b[at] = old + h;
        let plus = loss(&map);
        map.b[at] = old - h;
        let minus = loss(&map);
        map.b[at] = old;
        worst = worst.max(((plus - minus) / (2.0 * h) - analytic.b[at]).abs());
    }
    for at in 0..map.d {
        let old = map.out[at];
        map.out[at] = old + h;
        let plus = loss(&map);
        map.out[at] = old - h;
        let minus = loss(&map);
        map.out[at] = old;
        worst = worst.max(((plus - minus) / (2.0 * h) - analytic.out[at]).abs());
    }

    assert!(worst < 1e-6, "the largest disagreement between the gradient and the difference is {worst}");
}

/// The depth is the store divided by the state, and the two widths the run knows both land on an integer.
#[test]
fn the_depth_is_the_store_over_the_state() {
    for d in [8usize, 16] {
        let steps = depth(d);
        let n_bits = latent::state_bits(d);
        let m = steps + 1;
        let derived = labeed::depth_bits(latent::bytes(d), n_bits, m);
        assert!(
            (derived.floor() as usize) == steps,
            "d {d}: the fixed point is {steps} and the division says {derived}"
        );
        assert!(steps > 0);
    }
    assert!(latent::bytes(16) == 16 * 16 + 16 + 16 + 1);
    assert!(latent::state_bits(16) == 16 * 8);
}

/// Training lowers `H` on the fixture, which is the only thing the map is for.
#[test]
fn training_lowers_h() {
    let text = text();
    let mut map = Map::new(11, 16);
    map.quantize();
    let steps = depth(16);
    let (before, n) = bits_per_position(&map, &text, steps, true);
    latent::train(&mut map, &text, 40, 0.5, steps, 512, 1.0);
    map.quantize();
    let (after, _) = bits_per_position(&map, &text, steps, true);
    assert!(n > 0);
    assert!(before > 0.0 && after > 0.0);
    assert!(after < before, "H went from {before} to {after}");
}

/// The forward pass is deterministic, and a state that repeats is a state the chain has closed on.
#[test]
fn the_chain_is_a_map() {
    let text = text();
    let map = Map::new(3, 8);
    let x = latent::first_state(&text, map.d).expect("a first state");
    let a = forward(&map, &x, 5, true);
    let b = forward(&map, &x, 5, true);
    assert_eq!(a.p, b.p, "the same state and the same map are the same chance");
    assert_eq!(a.h.len(), 6);
    let (mu, c, closed) = latent::orbit(&map, &x, 64);
    if closed {
        assert!(c >= 1, "a closed orbit has a cycle of at least one state");
        assert!(mu + c <= 64);
    }
}

/// **The sample covers every bit offset.** The positions are bits, so a stride that is a multiple of four
/// samples one residue of a byte: at `CAP = 4096` on a 600,000-byte text the stride is 1172, every sampled
/// position is 0 mod 4, and two of the eight bit positions are the only ones a pass ever reads. The stride is
/// odd for that reason, and an odd stride is coprime with eight, so the sample walks through all of them.
#[test]
fn the_sample_covers_every_bit_offset() {
    let rows = 4_800_000;
    for cap in [1usize, 7, 100, 4093, 4096, 10_000, 600_000] {
        let stride = latent::sample_stride(rows, cap);
        assert!(stride % 2 == 1, "cap {cap}: stride {stride} is even, so half the offsets are never read");
        let mut seen = [false; labeed::BITS];
        for k in 0..labeed::BITS {
            seen[(k * stride) % labeed::BITS] = true;
        }
        assert!(seen.iter().all(|s| *s), "cap {cap}: stride {stride} misses a bit offset");
    }
    // The stride a full pass takes is one: no sampling, every position read.
    assert_eq!(latent::sample_stride(1000, 4096), 1);
    // And the one that aliased is now odd.
    assert_eq!(latent::sample_stride(4_800_000, 4096) % 2, 1);
}
