//! **The gates, the chances, the price and the store, on cases whose answer is known before the run.**
//!
//! Every number a run prints goes through one of these: `chance` is what a gate says about a bit, `bit_cost` is what that
//! bit costs when it comes, `objective` is the whole of `J`, `rule_bytes` is the store, `legal` is the rule the search
//! moves under, and `bigram` is the model everything is compared against. Each test below fails on the distortion it
//! covers, and the arithmetic is written out here instead of being compared against the function it is testing.

use labeed::{
    BITS, Gate, bigram, bit_cost, chance, gate, legal, objective, predict, price_rule, rule_bytes, wired, with_gate,
};

/// A gate with the sharpness the class starts at.
fn plain(op: u8, a: usize, b: usize) -> Gate {
    Gate { op, a, b, sharp: false }
}

/// Every output an `xor` of its own bit and the next one, so every context bit is read by somebody.
fn xor_ring() -> u128 {
    let mut state: u128 = 0;
    for output in 0..BITS {
        state = with_gate(state, output, plain(0, output, (output + 1) % BITS));
    }
    state
}

#[test]
fn a_gate_gives_the_bit_it_names_a_chance_above_a_half() {
    // `sigmoid(2) = 0.8807970779778823` and `sigmoid(8) = 0.9996646498695336`; a `coin` is exactly a half. These are the
    // three numbers every price below is built from, written out and not read back.
    let mut state = xor_ring();
    state = with_gate(state, 0, plain(0, 0, 1));
    // `xor` of one and zero is one, so the gate names one on that context.
    assert!((chance(gate(state, 0), 0b10) - 0.880_797_077_977_882_3).abs() < 1e-12, "a plain gate on a one");
    assert!((chance(gate(state, 0), 0b11) - (1.0 - 0.880_797_077_977_882_3)).abs() < 1e-12, "a plain gate on a zero");
    state = with_gate(state, 0, Gate { op: 0, a: 0, b: 1, sharp: true });
    assert!((chance(gate(state, 0), 0b10) - 0.999_664_649_869_533_6).abs() < 1e-12, "a sharp gate on a one");
    state = with_gate(state, 0, plain(3, 0, 1));
    assert!((chance(gate(state, 0), 0b10) - 0.5).abs() < 1e-12, "a coin is a half on every context");
}

#[test]
fn being_wrong_costs_more_than_being_right() {
    // `-log2(0.8807970779778823) = 0.1831184120815962` and `-log2(0.11920292202211766) = 3.0685084938595213`.
    let mut state = xor_ring();
    state = with_gate(state, 0, plain(0, 0, 1));
    // The gate names one on the context `0b10`, so the bit that came is the one on `0b01` and the one that did not is on
    // `0b00`.
    let right = bit_cost(gate(state, 0), 0b10, 0, 0b01);
    let wrong = bit_cost(gate(state, 0), 0b10, 0, 0b00);
    assert!((right - 0.183_118_412_081_596_2).abs() < 1e-12, "a bit named correctly: {right}");
    assert!((wrong - 3.068_508_493_859_521_3).abs() < 1e-12, "a bit named wrongly: {wrong}");
    assert!(wrong > right * 10.0, "being wrong is not the same as being right: {wrong} against {right}");
}

#[test]
fn an_always_wrong_model_costs_more_than_an_always_right_one() {
    // One model names `0x00` on every context (`xor` of a bit with itself) and the other names `0xff` (`xor` with itself,
    // then the bit inverted by the `coin`... no: by `xnor`-free arithmetic, a `coin` names nothing). The first is right on
    // a text of zeros and wrong on a text of ones, and the two prices are what say the price is about the bit that came.
    let mut names_zero: u128 = 0;
    for output in 0..BITS {
        names_zero = with_gate(names_zero, output, plain(0, 0, 0));
    }
    let text_zeros = vec![0u8; 512];
    let text_ones = vec![0xffu8; 512];
    let (h_right, _) = price_rule(names_zero, &text_zeros);
    let (h_wrong, _) = price_rule(names_zero, &text_ones);
    assert!(h_right < 1.5, "naming zero on a text of zeros is cheap: {h_right}");
    assert!(h_wrong > 24.0, "naming zero on a text of ones is not: {h_wrong}");
    assert!(h_wrong > h_right * 10.0, "always wrong costs more than always right: {h_wrong} against {h_right}");
}

#[test]
fn a_model_that_knows_nothing_costs_exactly_eight_bits_a_byte() {
    // **The uniform model.** Eight coins, a half a bit, `-log2(0.5) = 1` for each of the eight: eight bits a byte on any
    // text at all. A price that drifts from this is a price with something in it that is not the text.
    let mut coins: u128 = 0;
    for output in 0..BITS {
        coins = with_gate(coins, output, plain(3, output, (output + 1) % BITS));
    }
    for text in [vec![0u8; 256], (0..256).map(|byte| byte as u8).collect::<Vec<u8>>(), vec![0x5au8; 999]] {
        let (h, _) = price_rule(coins, &text);
        assert!((h - 8.0).abs() < 1e-12, "a coin a bit is eight bits a byte on any text: {h}");
    }
}

#[test]
fn a_confident_mistake_costs_more_than_a_plain_one_and_is_not_free() {
    // A sharp gate that names the wrong bit pays `-log2(1 - 0.9996646498695336) = 11.542044216223022` bits, which is the cap the class
    // carries: a confident mistake is expensive and finite, and it is never cheaper than the plain one.
    let mut state = xor_ring();
    state = with_gate(state, 0, plain(0, 0, 0));
    let plain_wrong = bit_cost(gate(state, 0), 0b00, 0, 0b01);
    state = with_gate(state, 0, Gate { op: 0, a: 0, b: 0, sharp: true });
    let sharp_wrong = bit_cost(gate(state, 0), 0b00, 0, 0b01);
    assert!((plain_wrong - 3.068_508_493_859_521_3).abs() < 1e-12, "a plain mistake: {plain_wrong}");
    assert!((sharp_wrong - 11.542_044_216_223_022).abs() < 1e-9, "a confident mistake: {sharp_wrong}");
    assert!(sharp_wrong > plain_wrong, "a confident mistake is not cheaper than a plain one");
}

#[test]
fn j_carries_the_selection_term() {
    assert!((objective(0.0, 0, 0, 8) - 3.0).abs() < 1e-12, "log2(8) is three bits");
    assert!((objective(0.0, 0, 0, 16) - 4.0).abs() < 1e-12, "log2(16) is four bits");
    assert!(objective(1.0, 100, 8, 16) > objective(1.0, 100, 8, 8), "a search that looked at more states pays more");
    assert!((objective(0.5, 100, 8, 1) - (50.0 + 64.0)).abs() < 1e-12, "H·N + 8·V with one state");
}

#[test]
fn the_store_is_the_wires_the_confidences_and_nothing_else() {
    // **`rule_bytes()` and not a literal.** Sixty-four bits of gates, eight of confidence, nine bytes.
    assert_eq!(rule_bytes(), 9, "seventy-two wires are nine bytes");
    assert!((objective(0.0, 0, rule_bytes(), 1) - 72.0).abs() < 1e-12, "nine bytes are seventy-two bits");
}

#[test]
fn the_rule_refuses_a_flip_that_leaves_a_context_bit_unread() {
    // A state where every context bit is read exactly once: output seven reads bit seven once and bit six with its second
    // source, every other output reads its own bit twice. Moving that wire orphans bit seven.
    let mut state: u128 = 0;
    for output in 0..BITS {
        let b = if output == 7 { 6 } else { output };
        state = with_gate(state, output, plain(0, output, b));
    }
    assert!(wired(state), "every context bit is read at least once");
    let refused = (0..(BITS * BITS) as u8).find(|bit| !wired(state ^ (1u128 << bit)));
    let bit = refused.expect("a singly covered state has a flip that leaves a context bit unread");
    assert!(!legal(state).contains(&bit), "flip {bit} lands on a state that is not a model and is not offered");
    assert!(!legal(state).is_empty(), "a state in the middle of the space has moves");
    // The ring is doubly covered: every bit is read by two outputs, so no single gate flip can orphan one.
    let ring = xor_ring();
    assert!((0..(BITS * BITS) as u8).all(|bit| wired(ring ^ (1u128 << bit))), "the ring survives every gate flip");
}

#[test]
fn the_byte_the_gates_name_is_the_one_above_a_half() {
    let mut state = xor_ring();
    state = with_gate(state, 0, plain(0, 0, 1));
    // Output zero is `bit0 xor bit1`: on `0b10` that is one and on `0b11` it is zero.
    assert_eq!(predict(state, 0b10) & 1, 1, "xor of one and zero");
    assert_eq!(predict(state, 0b11) & 1, 0, "xor of one and one");
    state = with_gate(state, 0, plain(3, 0, 1));
    assert_eq!(predict(state, 0b10) & 1, 0, "a coin names zero");
}

#[test]
fn the_bigram_everything_is_compared_against_predicts_a_constant_text() {
    let text = vec![0b0101_0101u8; 1024];
    let (h, n, v) = bigram(&text);
    assert_eq!(n, 1023, "every position after the first is priced");
    assert_eq!(v, 256 * 256, "the table is the store");
    assert!(h < 0.5, "a constant text is predicted every time and costs almost nothing: {h}");
    // A text with no rule in it: a byte is followed by many different bytes, so the bigram's table pays for it.
    let mut held: u64 = 0x9E37_79B9_7F4A_7C15;
    let noise: Vec<u8> = (0..1024)
        .map(|_| {
            held = held.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (held >> 33) as u8
        })
        .collect();
    let (h, _, _) = bigram(&noise);
    assert!(h > 7.0, "a text with no rule in it costs about eight bits a byte: {h}");
}

#[test]
fn the_run_prints_the_selection_term_it_paid() {
    // **The binary itself, and not the function.** `select` on the `BEST` line has to be `log2(M)` for the `M` printed
    // beside it, and it has to be something: a `J` that drops the term reads the same `M` with `select 0.0000`, which is
    // what this line is here to refuse.
    // A text of the test's own, because the corpus is not in this repository: a stream of bytes with no rule in it.
    let mut held: u64 = 0x9E37_79B9_7F4A_7C15;
    let text: Vec<u8> = (0..4096)
        .map(|_| {
            held = held.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (held >> 33) as u8
        })
        .collect();
    let path = std::env::temp_dir().join(format!("flip-{}.bin", std::process::id()));
    std::fs::write(&path, &text).expect("the text is written");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_flip"))
        .env("CORPUS", &path)
        .env("BYTES", "4096")
        .env("ITERS", "8")
        .output()
        .expect("the run");
    assert_eq!(out.status.code(), Some(0), "the run comes back zero");
    let text = String::from_utf8(out.stdout).expect("the run prints text");
    let best = text.lines().find(|line| line.starts_with("BEST|")).expect("a BEST line");
    let cell = |name: &str| -> Option<String> {
        best.split('|')
            .find_map(|cell| cell.strip_prefix(name).and_then(|rest| rest.strip_prefix(' ')).map(|value| value.to_string()))
    };
    let m: f64 = cell("M").expect("M on the line").parse().expect("M is a number");
    let select: f64 = cell("select").expect("select on the line").parse().expect("select is a number");
    assert!(select > 0.0, "the selection term is paid: {best}");
    assert!((select - m.log2()).abs() < 1e-3, "select {select} is log2({m}) = {}: {best}", m.log2());
    // **And it is in the `J` and not only on the line.** `J` has to be the prediction plus the selection term; a term that
    // is printed and not added reads the same line with `J` equal to `predict`.
    let j: f64 = cell("J").expect("J on the line").parse().expect("J is a number");
    let predict: f64 = cell("predict").expect("predict on the line").parse().expect("predict is a number");
    assert!((j - (predict + select)).abs() < 1e-2, "J {j} is predict {predict} plus select {select}: {best}");
}
