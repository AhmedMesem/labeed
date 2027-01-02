//! **The growth, measured against the law it is priced by.**
//!
//! The gate is checked against `objective` itself, because a gate that is not the difference of the price is a
//! decision nothing measures. The adapter's own gradient is checked against finite differences the way the
//! map's is, and the rest is the shape: `2·d·r` bytes, a value written at the adapter's own step, a rank of
//! zero that changes nothing, and a sample whose stride is odd.

use labeed::adapter::{self, Adapter};
use labeed::latent::{self, Map, backward, forward, positions};
use labeed::objective;

const TEXT: &str = "tests/line/text.txt";

fn text() -> Vec<u8> {
    std::fs::read(TEXT).expect("the fixture is in the tree")
}

fn drawn(seed: u64, d: usize, rank: usize, scale: f64) -> Adapter {
    let mut adapter = Adapter::new(seed, d, rank);
    for (at, value) in adapter.left.iter_mut().chain(adapter.right.iter_mut()).enumerate() {
        *value = latent::draw(seed, 0x0600_0000_0000_0000 + at as u64) * scale;
    }
    adapter
}

/// **A rank-`r` adapter is `2·d·r` bytes**, and a rank of zero is no bytes at all: "no growth" is the same
/// shape as growth and not a branch.
#[test]
fn a_rank_r_adapter_costs_two_d_r_bytes() {
    for d in [4usize, 16] {
        for rank in 0..=8usize {
            let adapter = Adapter::new(11, d, rank);
            assert_eq!(adapter.bytes(), 2 * d * rank, "d {d} rank {rank}");
        }
    }
    assert_eq!(Adapter::new(11, 16, 0).bytes(), 0, "a rank of zero costs nothing");
}

/// **The gate is the objective's own difference**, to the last bit the arithmetic can hold: a growth priced by
/// anything but `J(after) − J(before)` is a decision that would not survive being written as `J`.
#[test]
fn the_gate_is_the_objective_difference() {
    let (n_old, n_new) = (12_345usize, 6_789usize);
    let (v, m) = (289usize, 19usize);
    for d_v in [0usize, 64, 128, 256] {
        let before = (0.856194_f64, 1.104321_f64);
        let after = (0.855001_f64, 1.090012_f64);
        let gate = adapter::gate(before, after, n_old, n_new, v, d_v, m);
        let n = n_old + n_new;
        let combined = |pair: (f64, f64)| (pair.0 * n_old as f64 + pair.1 * n_new as f64) / n as f64;
        let expected = objective(combined(after), n, v + d_v, m) - objective(combined(before), n, v, m);
        assert!((gate.d_j - expected).abs() < 1e-9, "dV {d_v}: {} against {expected}", gate.d_j);
        assert_eq!(gate.d_v, d_v);
        assert!((gate.d_h_old - (after.0 - before.0)).abs() < 1e-12);
        assert!((gate.d_h_new - (after.1 - before.1)).abs() < 1e-12);
    }
}

/// **A correction that reads no better is refused**, and a correction that reads worse is refused more
/// loudly: the bytes are paid whether or not the text improves, so `ΔJ` of zero is already a loss.
#[test]
fn an_adapter_that_reads_no_better_does_not_grow() {
    let (n_old, n_new, v, m) = (100_000usize, 100_000usize, 289usize, 19usize);
    let flat = adapter::gate((0.9, 0.9), (0.9, 0.9), n_old, n_new, v, 128, m);
    assert!(flat.d_j > 0.0, "128 bytes that read the same are dearer");
    assert!(!flat.grows());
    let worse = adapter::gate((0.9, 0.9), (0.91, 0.9), n_old, n_new, v, 128, m);
    assert!(worse.d_j > flat.d_j, "reading worse is worse than reading the same");
    // The same gain, with no bytes: the map at rank zero changes nothing and is not a growth either.
    let nothing = adapter::gate((0.9, 0.9), (0.9, 0.9), n_old, n_new, v, 0, m);
    assert_eq!(nothing.d_j, 0.0);
    assert!(!nothing.grows());
}

/// **The grown map is the store plus the product and nothing else**: `b`, `out` and `η` are the old text's.
#[test]
fn the_grown_map_is_the_store_plus_the_product() {
    let mut map = Map::new(11, 16);
    map.quantize();
    let adapter = drawn(3, 16, 4, 0.2);
    let grown = adapter.grown(&map);
    let delta = adapter.delta();
    for at in 0..map.d * map.d {
        assert!((grown.w[at] - (map.w[at] + delta[at])).abs() < 1e-12, "W at {at}");
    }
    assert_eq!(grown.b, map.b);
    assert_eq!(grown.out, map.out);
    assert_eq!(grown.eta, map.eta);
    assert_eq!(grown.bytes(), map.bytes(), "the map's own rows are not what grew");
}

/// **A value is written at the adapter's own step**, and a value past the limit is clipped and counted rather
/// than rounded quietly.
#[test]
fn a_value_is_written_at_its_own_step_and_a_clipped_one_is_counted() {
    let mut adapter = Adapter::new(11, 4, 2);
    adapter.left[0] = 0.001;
    adapter.left[1] = 5.0;
    adapter.left[2] = -5.0;
    adapter.left[3] = 0.0;
    let clipped = adapter.quantize();
    assert_eq!(clipped, 2, "two values past the limit");
    assert_eq!(adapter.left[0], 0.0, "0.001 is under half a step and is written as zero");
    assert!((adapter.left[1] - adapter::LIMIT).abs() < 1e-12);
    assert!((adapter.left[2] + adapter::LIMIT).abs() < 1e-12);
    for value in adapter.left.iter().chain(adapter.right.iter()) {
        let steps = value / adapter::STEP;
        assert!((steps - steps.round()).abs() < 1e-9, "{value} is not a whole number of steps");
    }
}

/// **The adapter's gradient against the difference it claims to be.** Central differences on every value of a
/// `d = 4`, rank-2 adapter at two applications: the map's own test, one matrix further out.
#[test]
fn the_adapter_gradient_is_the_difference() {
    let text = text();
    let mut map = Map::new(7, 4);
    map.quantize();
    let (x, bit) = positions(&text, map.d).remove(0);
    let steps = 2;
    let mut adapter = drawn(5, 4, 2, 0.3);
    let loss = |adapter: &Adapter| {
        let grown = adapter.grown(&map);
        let trace = forward(&grown, &x, steps, true);
        let p = if bit == 1 { trace.p } else { 1.0 - trace.p };
        -p.max(1e-12).log2()
    };
    let grad = backward(&adapter.grown(&map), &x, bit, steps, true);
    let (dleft, dright) = adapter.backward(&grad.w);

    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for at in 0..adapter.left.len() {
        let old = adapter.left[at];
        adapter.left[at] = old + h;
        let plus = loss(&adapter);
        adapter.left[at] = old - h;
        let minus = loss(&adapter);
        adapter.left[at] = old;
        let difference = (plus - minus) / (2.0 * h);
        worst = worst.max((difference - dleft[at]).abs());
    }
    for at in 0..adapter.right.len() {
        let old = adapter.right[at];
        adapter.right[at] = old + h;
        let plus = loss(&adapter);
        adapter.right[at] = old - h;
        let minus = loss(&adapter);
        adapter.right[at] = old;
        let difference = (plus - minus) / (2.0 * h);
        worst = worst.max((difference - dright[at]).abs());
    }
    assert!(worst < 1e-5, "the worst value is off by {worst}");
}

/// **The code length is a floor under the bytes, and never above them**: an entropy code of the adapter's own
/// bytes cannot cost more than eight bits a byte.
#[test]
fn the_code_length_is_under_the_bytes_it_costs() {
    let adapter = drawn(9, 16, 8, 0.2);
    let code = adapter.code_bytes();
    assert!(code <= adapter.bytes() as f64 + 1e-9, "{code} against {} bytes", adapter.bytes());
    assert!(code >= 0.0);
    let empty = Adapter::new(9, 16, 0);
    assert_eq!(empty.code_bytes(), 0.0);
}

/// **The gate's sample has an odd stride**, because an even one reads the same bit offsets of every byte and
/// prices one bit position of the text instead of the text. This is the map trainer's aliasing, caught at the
/// gate before it can be believed.
#[test]
fn the_gate_sample_has_an_odd_stride() {
    let text = text();
    for want in [1usize, 7, 100, 500, 1_000_000] {
        let (rows, stride) = adapter::sample(&text, 16, want);
        assert_eq!(stride % 2, 1, "want {want} gave stride {stride}");
        assert!(!rows.is_empty(), "want {want} read no rows");
    }
}
