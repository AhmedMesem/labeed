//! **The shape is `16` bits, `3` and `2` sit beside it, and the source that writes it is not its price.**
//!
//! `J = price + 8V + log2 M` charges the model's bytes and the answer's chain. The architecture - the variables, the
//! steps, the hidden units, the bits a weight, the repeats, the answers, the window, the channels, the levels and the
//! patch - is `const` declarations in `src/net.rs`, and `J` charges none of them.
//!
//! **The counting method, once.** `J` asks for the shortest description, so a value is priced by the bits its own number
//! needs and not by the syntax that writes it:
//!
//! 1. A value counts if the model's behaviour depends on it and no other counted value fixes it.
//! 2. It costs `ceil(log2 v)` bits - the length of `v` written in binary: `4` costs `2`, `6` costs `3`, `8` costs `3`,
//!    `15` costs `4`.
//! 3. A derived value costs **nothing**: `IN = 2*VARS + 1`, `DIRS = 2*VARS`, `OUT = DIRS + REPEATS`,
//!    `PIXEL = CHANNELS * LEVELS`, `FILTER = PATCH * PATCH * PIXEL` and `LEVELS_AT = [255/3, 2*255/3]` are formulas, and
//!    a formula is part of the program, which is carried once and not once a model. The test checks each formula against
//!    the value it is said to derive, so "derived" is a fact here and not a label.
//! 4. The four rates - `GRAIN`, `NORM_CEILING`, `SHARE_CEILING`, `MOVE_FLOOR` - are not the shape: they are values a run
//!    picked and they are priced with the program that picked them, not with the model's architecture;
//! 5. `BITS` is the machine's byte and `VARS` is the problem's width, so both are printed beside the shape and neither is
//!    charged to it: two models on the same problem share the four variables.
//!
//! The source size is recorded beside the price and is not the price: `694` bytes of code write the shape, and a byte of
//! `pub const` is syntax.

use labeed::net::{
    ANSWERS, BITS, CHANNELS, DIRS, FILTER, HIDDEN, IN, LEVELS, LEVELS_AT, OUT, PATCH, PIXEL, REPEATS, SIDE, STEPS, VARS,
};

/// The bits a value costs: `ceil(log2 v)`, the length of `v` in binary.
fn bits(value: usize) -> usize {
    if value <= 1 { 0 } else { (value - 1).ilog2() as usize + 1 }
}

/// The code of a source: every line that is not prose and not blank, with its newline.
fn code_bytes(text: &str) -> usize {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() + 1)
        .sum()
}

#[test]
fn every_derived_value_is_the_formula_it_is_called() {
    assert_eq!(IN, 2 * VARS + 1, "IN");
    assert_eq!(DIRS, 2 * VARS, "DIRS");
    assert_eq!(OUT, DIRS + REPEATS, "OUT");
    assert_eq!(PIXEL, CHANNELS * LEVELS, "PIXEL");
    assert_eq!(FILTER, PATCH * PATCH * PIXEL, "FILTER");
    assert_eq!(LEVELS_AT.to_vec(), vec![85u8, 170u8], "LEVELS_AT: the thirds of the range");
}

#[test]
fn the_shape_is_sixteen_bits() {
    // **The model's shape**: the chain, the hidden units, the repeats, the answers, the window, the channels, the levels
    // and the patch. Each is a constant of the model, none is derived from another, and all of them have to be written.
    let shape = [
        ("STEPS", STEPS),
        ("HIDDEN", HIDDEN),
        ("REPEATS", REPEATS),
        ("ANSWERS", ANSWERS),
        ("SIDE", SIDE),
        ("CHANNELS", CHANNELS),
        ("LEVELS", LEVELS),
        ("PATCH", PATCH),
    ];
    let total: usize = shape.iter().map(|(_, value)| bits(*value)).sum();
    assert_eq!(total, 16, "the model's shape");
    // **Beside it and not in it**: the byte is the machine's width and the four variables are the problem's, shared by two
    // models on the same problem. They are printed next to the shape so the sum is visible and neither is charged to it.
    assert_eq!(bits(BITS), 3, "the byte, the machine's");
    assert_eq!(bits(VARS), 2, "the four variables, the task's");
    assert_eq!(total + bits(BITS) + bits(VARS), 21, "the shape and what sits beside it");
}

#[test]
fn the_source_size_is_recorded_and_is_not_the_price() {
    let net = include_str!("../src/net.rs");
    let names = [
        "VARS", "STEPS", "HIDDEN", "BITS", "REPEATS", "ANSWERS", "SIDE", "CHANNELS", "LEVELS", "LEVELS_AT", "PATCH",
        "PIXEL", "FILTER", "IN", "DIRS", "OUT",
    ];
    let mut consts = 0usize;
    for line in net.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("pub const ")
            && names.contains(&rest.split(':').next().unwrap_or_default())
        {
            consts += line.len() + 1;
        }
    }
    let open = net.find("pub fn bits(shape").expect("bits()");
    let words = net.find("pub fn words(shape").expect("words()");
    let close = net[words..].find("div_ceil(64)").expect("the words' division") + words;
    let end = net[close..].find('}').expect("the end of words()") + close + 1;
    let functions = code_bytes(&net[open..end]);
    assert_eq!(consts + functions, 694, "the bytes that write the shape");
    assert_eq!(8 * (consts + functions), 5_552, "the same bytes in bits, recorded and not charged");
}

#[test]
fn the_store_is_the_weights_and_not_the_shape() {
    // `bytes()` is what `8V` charges: a header, the weights and the biases. Not one name of the shape is in it.
    let net = include_str!("../src/net.rs");
    let names = ["VARS", "STEPS", "HIDDEN", "BITS", "REPEATS", "ANSWERS", "SIDE", "CHANNELS", "LEVELS", "PATCH", "PIXEL", "FILTER", "IN", "DIRS", "OUT"];
    for (at, _) in net.match_indices("pub fn bytes(&self)") {
        let body = &net[at..(at + 400).min(net.len())];
        let end = body.find("\n    }").unwrap_or(body.len());
        let body = &body[..end];
        for name in names {
            assert!(!body.contains(name), "`bytes()` reads `{name}`, so the shape would be charged");
        }
    }
}
