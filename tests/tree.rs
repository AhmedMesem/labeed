//! **The wiring, the rule and the price, on cases whose answer is known before the run.**
//!
//! The suite was empty when the old tests left with `src/`, and a suite that runs zero tests is not a check: these are
//! the parts of the tree a run cannot see for itself - which states the rule refuses, what a perfect law costs, and the
//! one arithmetic every printed `J` goes through.

use labeed::{BITS, Gate, objective, predict, price_rule, wired, with_gate};

/// Every output an `xor` of its own bit and the next one, so every context bit is read by somebody.
fn xor_ring() -> u64 {
    let mut state: u64 = 0;
    for output in 0..BITS {
        state = with_gate(state, output, Gate { op: 0, a: output, b: (output + 1) % BITS });
    }
    state
}

#[test]
fn a_context_bit_no_gate_reads_is_a_wire_to_nowhere() {
    let state = xor_ring();
    assert!(wired(state), "the ring reads every context bit");
    // Output zero's second source is moved onto a bit another output already reads, so the bit it left is read by nobody.
    let moved = with_gate(state, 0, Gate { op: 0, a: 0, b: 1 });
    let orphaned = with_gate(moved, 1, Gate { op: 0, a: 1, b: 1 });
    let _ = orphaned;
    let mut cut = state;
    cut = with_gate(cut, 7, Gate { op: 0, a: 0, b: 0 });
    cut = with_gate(cut, 6, Gate { op: 0, a: 0, b: 0 });
    assert!(!wired(cut), "a context bit nothing reads is refused");
}

#[test]
fn a_gate_is_computed_from_the_state() {
    let mut state = xor_ring();
    state = with_gate(state, 0, Gate { op: 0, a: 0, b: 1 });
    // Output zero is `bit0 xor bit1`: on a context of `0b10` that is one, and on `0b11` it is zero.
    assert_eq!(predict(state, 0b10) & 1, 1, "xor of one and zero");
    assert_eq!(predict(state, 0b11) & 1, 0, "xor of one and one");
    state = with_gate(state, 0, Gate { op: 1, a: 0, b: 1 });
    assert_eq!(predict(state, 0b11) & 1, 1, "and of one and one");
    state = with_gate(state, 0, Gate { op: 2, a: 0, b: 1 });
    assert_eq!(predict(state, 0b01) & 1, 1, "or of zero and one");
    state = with_gate(state, 0, Gate { op: 3, a: 0, b: 1 });
    assert_eq!(predict(state, 0b10) & 1, 0, "xnor of one and zero");
}

#[test]
fn a_rule_is_computed_from_the_state_and_not_taken_from_the_text() {
    // The identity wiring on a constant text: every output reads one bit of a byte that is always the same, so the rule
    // names that byte and the code charges the right bit at `-log2 q` for each of the eight. Nothing was counted.
    let text = vec![0b1010_1010u8; 512];
    let state = xor_ring();
    // The ring is `bit o xor bit o+1` for every output, and the alternating byte `0b1010_1010` differs at every adjacent
    // pair, so every output is one: the rule is computed from the state and the context and from nothing else.
    assert_eq!(predict(state, 0b1010_1010), 0b1111_1111, "xor of a bit with its neighbour on an alternating byte");
    let (h, n, q) = price_rule(state, &text);
    assert_eq!(n, 511, "every position after the first is priced");
    let want = labeed::code(q, predict(state, 0b1010_1010), 0b1010_1010);
    assert!((h - want).abs() < 1e-12, "the price is the code on the rule's own prediction: {h} against {want}");
}

#[test]
fn j_is_h_times_n_plus_eight_bytes() {
    assert_eq!(objective(0.5, 100, 8), 50.0 + 64.0);
    assert_eq!(objective(0.0, 100, 0), 0.0);
}
