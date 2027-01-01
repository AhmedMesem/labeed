//! **The wiring, the rule and the price, on cases whose answer is known before the run.**
//!
//! The suite was empty when the old tests left with `src/`, and a suite that runs zero tests is not a check: these are
//! the parts of the tree a run cannot see for itself - which states the rule refuses, what a perfect law costs, and the
//! one arithmetic every printed `J` goes through.

use labeed::{BITS, objective, predict, price_rule, reads, wired};

fn identity() -> u64 {
    let mut state: u64 = 0;
    for output in 0..BITS {
        state |= 1u64 << (output * BITS + output);
    }
    state
}

#[test]
fn an_output_that_reads_nothing_is_not_a_wiring() {
    let state = identity();
    assert!(wired(state), "the identity wiring reads something in every output and every input");
    let cut = state & !(1u64 << (3 * BITS + 3));
    assert!(!wired(cut), "an output with no read is refused");
    // The rule is about the state a flip lands on: restoring the wire is offered from the cut state, and cutting the last
    // read of an output is not offered from a whole one.
    assert!(
        labeed::legal(cut).contains(&((3 * BITS + 3) as u8)),
        "the flip that restores the wire lands on a wiring and is offered"
    );
    assert!(
        !labeed::legal(identity()).contains(&((3 * BITS + 3) as u8)),
        "the flip that would leave output three with no read is refused"
    );
}

#[test]
fn a_context_bit_no_output_reads_is_a_wire_to_nowhere() {
    let mut state: u64 = 0;
    for output in 0..BITS {
        let source = if output == 7 { 6 } else { output };
        state |= 1u64 << (output * BITS + source);
    }
    assert!(!wired(state), "an input nothing reads is refused");
}

#[test]
fn a_rule_is_computed_from_the_state_and_not_taken_from_the_text() {
    // The identity wiring on a constant text: every output reads one bit of a byte that is always the same, so the rule
    // names that byte and the code charges the right bit at `-log2 q` for each of the eight. Nothing was counted.
    let text = vec![0b1010_1010u8; 512];
    let state = identity();
    assert_eq!(predict(state, 0b1010_1010), 0b1010_1010, "the rule gives the bit it reads");
    let (h, n) = price_rule(state, &text);
    assert_eq!(n, 511, "every position after the first is priced");
    assert!((h - 8.0 * -(labeed::Q.log2())).abs() < 1e-12, "eight bits at the code's chance: {h}");
    assert_eq!(reads(state, 0), vec![0], "output zero reads input zero");
}

#[test]
fn j_is_h_times_n_plus_eight_bytes() {
    assert_eq!(objective(0.5, 100, 8), 50.0 + 64.0);
    assert_eq!(objective(0.0, 100, 0), 0.0);
}
