//! **The three reads are one model with one step ablated at a time.** A uniform share is `1/(T+1)` for every
//! state, the last read is the state the chain ended on, and the softmax read is the one the walk trains - so
//! the difference between the prices is the step and not the model.

use labeed::latent::{self, Map, Shares, forward, forward_shares};

const TEXT: &str = "tests/line/text.txt";

fn map() -> Map {
    let mut map = Map::new(11, 8);
    map.quantize();
    map
}

/// **Uniform shares are equal and they sum to one**, and the read still sees every state.
#[test]
fn the_uniform_share_is_one_over_the_states() {
    let map = map();
    let text = std::fs::read(TEXT).expect("the fixture is in the tree");
    let x = latent::first_state(&text, map.d).expect("a text of more than d bits");
    let steps = 4;
    let trace = forward_shares(&map, &x, steps, Shares::Uniform);
    assert_eq!(trace.attn.len(), steps + 1);
    for share in trace.attn.iter() {
        assert!((share - 1.0 / (steps + 1) as f64).abs() < 1e-12, "{share}");
    }
    let total: f64 = trace.attn.iter().sum();
    assert!((total - 1.0).abs() < 1e-12);
}

/// **The named reads are the ones the boolean already chose**, to the bit: `Last` is `attention = false` and
/// `Softmax` is `attention = true`.
#[test]
fn the_named_reads_are_the_old_ones() {
    let map = map();
    let text = std::fs::read(TEXT).expect("the fixture is in the tree");
    let x = latent::first_state(&text, map.d).expect("a text of more than d bits");
    for steps in [1usize, 5, 9] {
        let off = forward(&map, &x, steps, false);
        let last = forward_shares(&map, &x, steps, Shares::Last);
        assert_eq!(off.p.to_bits(), last.p.to_bits(), "steps {steps}");
        let on = forward(&map, &x, steps, true);
        let softmax = forward_shares(&map, &x, steps, Shares::Softmax);
        assert_eq!(on.p.to_bits(), softmax.p.to_bits(), "steps {steps}");
        // And the uniform read is a different number on the same weights.
        let uniform = forward_shares(&map, &x, steps, Shares::Uniform);
        assert_ne!(uniform.p.to_bits(), softmax.p.to_bits(), "steps {steps}");
    }
}

/// **The price is a number for every read**, and the three are measured on the same positions.
#[test]
fn every_read_has_a_price() {
    let map = map();
    let text = std::fs::read(TEXT).expect("the fixture is in the tree");
    let steps = latent::depth(map.d);
    let mut seen = Vec::new();
    for shares in [Shares::Softmax, Shares::Uniform, Shares::Last] {
        let (h, n) = latent::bits_per_position_shares(&map, &text, steps, shares);
        assert!(h.is_finite() && h > 0.0, "{}: {h}", shares.name());
        assert!(n > 0);
        seen.push((n, h));
    }
    assert_eq!(seen[0].0, seen[1].0);
    assert_eq!(seen[1].0, seen[2].0);
    // The old entry point is the softmax read.
    let (h, n) = latent::bits_per_position(&map, &text, steps, true);
    assert_eq!(h.to_bits(), seen[0].1.to_bits());
    assert_eq!(n, seen[0].0);
}
