//! **The wiring, the rule, the code and the price, on cases whose answer is known before the run.**
//!
//! Every number a run prints goes through one of these: `code` is what a bit costs, `objective` is the whole of `J`,
//! `rule_bytes` is the store, `legal` is the rule the search moves under, and `bigram` is the model everything is
//! compared against. Each test below fails on the distortion it covers, and the arithmetic is written out here instead of
//! being compared against the function it is testing.

use labeed::{BITS, Gate, accuracy, bigram, code, legal, objective, predict, price_rule, rule_bytes, wired, with_gate};

/// Every output an `xor` of its own bit and the next one, so every context bit is read by somebody.
fn xor_ring() -> u64 {
    let mut state: u64 = 0;
    for output in 0..BITS {
        state = with_gate(state, output, Gate { op: 0, a: output, b: (output + 1) % BITS });
    }
    state
}

#[test]
fn the_code_charges_the_self_information_of_the_model_s_own_chance() {
    // **The numbers are written out, not taken from the function.** `-log2(0.75) = 0.4150374992788438` and
    // `-log2(0.25) = 2`: eight bits right at a quarter of a chance each is `3.3202999942307504`, and seven right and one
    // wrong is `7 * 0.4150374992788438 + 2 = 4.905262494951907`. A swap of `q` and `1-q` moves both of these.
    let right = code(0.75, 0b1010_1010, 0b1010_1010);
    assert!((right - 3.320_299_994_230_750_4).abs() < 1e-12, "eight right bits at q = 0.75: {right}");
    let one_wrong = code(0.75, 0b1010_1010, 0b1010_1011);
    assert!((one_wrong - 4.905_262_494_951_907).abs() < 1e-12, "seven right and one wrong: {one_wrong}");
    // At a half the code is one bit a bit, whatever the model said.
    assert!((code(0.5, 0, 0) - 8.0).abs() < 1e-12, "a coin costs eight bits a byte");
    assert!((code(0.5, 0, 0xff) - 8.0).abs() < 1e-12, "and eight bits when it is wrong every time");
}

#[test]
fn the_accuracy_is_the_model_s_own_and_is_smoothed() {
    // `(right + 0.5) / (bits + 1)`: a model that is never wrong is not a division by zero, and a model that is right half
    // the time reads a half.
    assert!((accuracy(800, 800) - (800.5 / 801.0)).abs() < 1e-12, "a perfect model is just under one");
    assert!((accuracy(400, 800) - (400.5 / 801.0)).abs() < 1e-12, "half right reads a half");
}

#[test]
fn j_carries_the_selection_term() {
    // **`log2(M)` is in `objective` and not added by a caller.** Eight states cost exactly three bits, and the same model
    // measured as one of sixteen costs one bit more.
    assert!((objective(0.0, 0, 0, 8) - 3.0).abs() < 1e-12, "log2(8) is three bits");
    assert!((objective(0.0, 0, 0, 16) - 4.0).abs() < 1e-12, "log2(16) is four bits");
    assert!(objective(1.0, 100, 8, 16) > objective(1.0, 100, 8, 8), "a search that looked at more states pays more");
    // And a `J` that dropped the term would be `H·N + 8·V`, which is `objective(.., 1)`.
    assert!((objective(0.5, 100, 8, 1) - (50.0 + 64.0)).abs() < 1e-12, "H·N + 8·V with one state");
}

#[test]
fn the_store_is_the_wires_and_nothing_else() {
    // **`rule_bytes()` and not a literal.** The model is sixty-four wires and the price is what the function says it is.
    assert_eq!(rule_bytes(), 8, "sixty-four wires are eight bytes");
    assert!((objective(0.0, 0, rule_bytes(), 1) - 64.0).abs() < 1e-12, "eight bytes are sixty-four bits");
}

#[test]
fn the_rule_refuses_a_flip_that_leaves_a_context_bit_unread() {
    // **A state where every context bit is read exactly once**: each output reads its own bit with both sources, so moving
    // either source away from a bit leaves that bit read by nobody. The ring is doubly covered and no single flip breaks
    // it, which is why the state here is not the ring.
    let mut state: u64 = 0;
    for output in 0..BITS {
        // Output seven reads bit seven once and bit six with its second source; every other output reads its own bit
        // twice. Bit seven is then read by exactly one wire, and moving that wire orphans it.
        let b = if output == 7 { 6 } else { output };
        state = with_gate(state, output, Gate { op: 0, a: output, b });
    }
    assert!(wired(state), "every context bit is read at least once");
    let refused = (0..(BITS * BITS) as u8).find(|bit| !wired(state ^ (1u64 << bit)));
    let bit = refused.expect("a singly covered state has a flip that leaves a context bit unread");
    assert!(!legal(state).contains(&bit), "flip {bit} lands on a state that is not a model and is not offered");
    assert!(!legal(state).is_empty(), "a state in the middle of the space has moves");
    // The ring is doubly covered: every bit is read by two outputs, so no single flip can orphan one.
    let ring = xor_ring();
    assert!((0..(BITS * BITS) as u8).all(|bit| wired(ring ^ (1u64 << bit))), "the ring survives every single flip");
}

#[test]
fn a_gate_is_computed_from_the_state() {
    let mut state = xor_ring();
    state = with_gate(state, 0, Gate { op: 0, a: 0, b: 1 });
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
fn the_price_is_the_code_on_the_rule_s_own_prediction() {
    let text = vec![0b1010_1010u8; 512];
    let state = xor_ring();
    let (h, n, q) = price_rule(state, &text);
    assert_eq!(n, 511, "every position after the first is priced");
    // The ring is `bit o xor bit o+1`, and the alternating byte differs at every adjacent pair, so every output is one
    // and the byte is `0b1111_1111` against an actual `0b1010_1010`: four bits wrong of eight, so the accuracy is a half
    // and a position costs eight bits. Both numbers are computed here, not read back from the function.
    assert!((q - 0.5).abs() < 0.01, "four of eight bits wrong reads a half: {q}");
    assert!((h - 8.0).abs() < 0.05, "a half-chance code costs eight bits a byte: {h}");
}

#[test]
fn the_bigram_everything_is_compared_against_predicts_a_constant_text() {
    // **The model the comparison rests on.** On one repeated byte the follower of that byte is that byte, so the bigram is
    // never wrong: its accuracy is a smoothed one and its `H` is the code at that accuracy, near zero.
    let text = vec![0b0101_0101u8; 1024];
    let (h, n, v, q) = bigram(&text);
    assert_eq!(n, 1023, "every position after the first is priced");
    assert_eq!(v, 256 * 256, "the table is the store");
    assert!(q > 0.99, "a constant text is predicted every time: {q}");
    assert!(h < 0.1, "and costs almost nothing: {h}");
    // **A text with no rule in it.** A deterministic stream of bytes: a byte is followed by many different bytes, so the
    // bigram's single guess is wrong about as often as a coin and it pays eight bits a byte for it.
    let mut held: u64 = 0x9E37_79B9_7F4A_7C15;
    let noise: Vec<u8> = (0..1024)
        .map(|_| {
            held = held.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (held >> 33) as u8
        })
        .collect();
    let (h, _, _, q) = bigram(&noise);
    assert!(q < 0.7, "a text with no rule in it is not predicted: {q}");
    assert!(h > 6.5, "and every bit costs: {h}");
}
