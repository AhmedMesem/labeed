//! **The laws as arithmetic.** Every number here is a bit, and every claim is one the functions in
//! `src/lib.rs` make, so a change to a law is a red build and not a rereading.

use labeed::{Balance, byte_per_position, depth_bits, map_bits, map_is_cheaper, objective, orbit_bits, threshold};

/// `J = N·H + 8·V + log2(M)`, and the three terms are the three terms.
#[test]
fn the_objective_is_the_three_terms() {
    let j = objective(2.5, 1000, 10, 4);
    assert!((j - (2500.0 + 80.0 + 2.0)).abs() < 1e-9, "J was {j}");
    // The selection term is inside the function: a caller that added it would be charging twice.
    assert!((objective(1.0, 1, 0, 8) - (1.0 + 3.0)).abs() < 1e-9);
    // One alternative is no choice at all, and `log2(1)` is zero and not an error.
    assert!((objective(1.0, 1, 0, 1) - 1.0).abs() < 1e-9);
}

/// The threshold is `8·ΔV/|ΔH|`, it is linear in the bytes, and a change that reads no better has none.
#[test]
fn the_threshold_is_one_boundary() {
    let four_bytes = threshold(4, 0.5).expect("a gain has a threshold");
    assert!((four_bytes - 64.0).abs() < 1e-9, "was {four_bytes}");
    let eight_bytes = threshold(8, 0.5).expect("a gain has a threshold");
    assert!((eight_bytes - 2.0 * four_bytes).abs() < 1e-9, "the threshold is linear in the bytes");
    assert!(threshold(1, 0.0).is_none(), "no gain, no threshold");
    assert!(threshold(1, -0.25).is_none(), "a loss is dearer at every N");
    // A byte is `8/N` of a position, so at N positions a byte has to buy that much.
    let n = 1_175_999;
    let byte = byte_per_position(n);
    assert!((byte - 8.0 / n as f64).abs() < 1e-15);
    // The same statement twice: a change of one byte and a gain of `byte` has the threshold `N`.
    let at_n = threshold(1, byte).expect("a gain has a threshold");
    assert!((at_n - n as f64).abs() < 1e-3, "was {at_n}");
}

/// The destiny law: the map is the cheaper description exactly when the orbit is dearer.
#[test]
fn the_destiny_law_compares_an_orbit_with_a_map() {
    let n_bits = 128;
    let v = 289;
    let m = 19;
    // A map of 289 bytes is 2312 bits plus log2(19) of choice, and an orbit of 128 states of 128 bits is
    // 16384 bits: the map is cheaper, which is the case the tree is built on.
    assert!(map_is_cheaper(0, 128, n_bits, v, m));
    // The same map against an orbit of three states is the other verdict.
    assert!(!map_is_cheaper(0, 3, n_bits, v, m));
    assert!((orbit_bits(0, 128, n_bits) - 16384.0).abs() < 1e-9);
    assert!((map_bits(v, m) - (2312.0 + 19f64.log2())).abs() < 1e-9);
}

/// The depth is a division of bits by bits, and it is the same number the map's own store buys.
#[test]
fn the_depth_is_bits_over_bits() {
    let n_bits = 128;
    let v = 289;
    let m = 19;
    let depth = depth_bits(v, n_bits, m);
    assert!((depth - (2312.0 + 19f64.log2()) / 128.0).abs() < 1e-9);
    assert!((depth.floor() - 18.0).abs() < 1e-9, "was {depth}");
}

/// A balance is a number in bits: it holds when it is positive and not when it is not.
#[test]
fn a_balance_is_bits() {
    let holds = Balance::new(100.0, 140.0);
    assert!(holds.holds());
    assert!((holds.net() - 40.0).abs() < 1e-12);
    assert!(!Balance::new(100.0, 100.0).holds(), "a step that exactly pays for itself buys nothing");
    assert!(!Balance::new(100.0, 99.0).holds());
}
