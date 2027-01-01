//! **The shape is code, and `J` charges none of it.** `J = price + 8V + log2 M` with `V` the model's bytes - one byte a
//! weight and a byte a bias (`Model::bytes`, `WindowNet::bytes`). The architecture is not in `V`: the variables, the steps,
//! the hidden units, the bits a level, the window, the patch and the filter are `const` declarations in `src/net.rs`, and
//! a `const` is not a byte in the store.
//!
//! This holds the two numbers apart, so that the free part is never read as the charged one:
//!
//! - the shape's code is `SHAPE_BYTES` bytes, `8` bits a byte, and `bytes()` reads none of the names in it;
//! - the tree arm's `V` is `512` bytes, so `8V` is `4,096` bits - the shape is the larger of the two and the one that is
//!   charged nothing.

use labeed::net::{ANSWERS, BITS, CHANNELS, DIRS, FILTER, HIDDEN, IN, LEVELS, LEVELS_AT, OUT, PATCH, PIXEL, REPEATS, SIDE, STEPS, VARS};

/// **The bits a value costs**: `ceil(log2 v)`, the bits it takes to name one value out of `v` - `4` costs `2`, `6` costs
/// `3`, `8` costs `3`, `15` costs `4`. Not the length of `v` in binary: `8` is `1000` there and it is `3` bits to name,
/// because `3` bits name `8` values and the eighth is the one that was meant.
fn bits(value: usize) -> usize {
    if value <= 1 { 0 } else { (value - 1).ilog2() as usize + 1 }
}

/// The declarations that are the model's shape: the state, the chain, the hidden units, the bits a level, the window, the
/// patch, the filter and the answers. A name added to the architecture and not added here is a shape the price does not
/// see, which is what this test is for.
const SHAPE_NAMES: [&str; 20] = [
    "VARS",
    "STEPS",
    "HIDDEN",
    "BITS",
    "GRAIN",
    "IN",
    "DIRS",
    "REPEATS",
    "OUT",
    "NORM_CEILING",
    "SHARE_CEILING",
    "MOVE_FLOOR",
    "SIDE",
    "CHANNELS",
    "LEVELS",
    "LEVELS_AT",
    "PIXEL",
    "PATCH",
    "FILTER",
    "ANSWERS",
];

/// The code of a source: every line that is not prose and not blank, with its newline.
fn code_bytes(text: &str) -> usize {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() + 1)
        .sum()
}

/// The `const` lines of the shape, and the two functions a window's size is read through.
fn shape(net: &str) -> (String, String) {
    let mut consts = String::new();
    for line in net.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("pub const ")
            && let Some(name) = rest.split(':').next()
            && SHAPE_NAMES.contains(&name)
        {
            consts.push_str(line);
            consts.push('\n');
        }
    }
    let open = net.find("pub fn bits(shape").expect("bits()");
    let words = net.find("pub fn words(shape").expect("words()");
    let close = net[words..].find("div_ceil(64)").expect("the words' division") + words;
    let end = net[close..].find('}').expect("the end of words()") + close + 1;
    (consts, net[open..end].to_string())
}

#[test]
fn the_shape_is_the_code_the_price_does_not_charge() {
    let net = include_str!("../src/net.rs");
    let (consts, functions) = shape(net);
    let const_bytes = code_bytes(&consts);
    let function_bytes = code_bytes(&functions);
    // **The declarations grew by `159` bytes with the `bits` feature**: the `#[cfg]` pairs on `SIDE`, `CHANNELS`,
    // `LEVELS`, `LEVELS_AT` and `PATCH`, which is the same shape written twice so a build can choose it. The shape's
    // own price did not move; the code that declares it did.
    assert_eq!(const_bytes, 828, "the shape's declarations");
    assert_eq!(function_bytes, 158, "bits() and words()");
    assert_eq!(const_bytes + function_bytes, 986, "the shape's code");
    assert_eq!(8 * (const_bytes + function_bytes), 7_888, "the shape in bits");
}

#[test]
fn the_store_is_the_weights_and_not_the_shape() {
    // `bytes()` is what `8V` charges: a header, the weights and the biases. Not one name of the shape is in it.
    let net = include_str!("../src/net.rs");
    for (at, _) in net.match_indices("pub fn bytes(&self)") {
        let body = &net[at..(at + 400).min(net.len())];
        let end = body.find("\n    }").unwrap_or(body.len());
        let body = &body[..end];
        for name in SHAPE_NAMES {
            assert!(
                !body.contains(name),
                "`bytes()` reads `{name}`, so the shape would be charged and this test is wrong"
            );
        }
    }
}

#[test]
fn every_derived_value_is_the_formula_it_is_called() {
    assert_eq!(IN, 2 * VARS + 1, "IN");
    assert_eq!(DIRS, 2 * VARS, "DIRS");
    assert_eq!(OUT, DIRS + REPEATS, "OUT");
    assert_eq!(PIXEL, CHANNELS * LEVELS, "PIXEL");
    assert_eq!(FILTER, PATCH * PATCH * PIXEL, "FILTER");
    // The levels are pinned at the thirds of a byte's range, written out: `85` and `170`, which is `255/3` and `2*255/3`.
    // They are not a second choice of value - the thirds are the thirds - and they are not a function of `LEVELS`
    // either: two levels are the two thirds, and six levels would sit at six other places and would need their own line.
    // Under `bits` the one level is the one bit, at `1`.
    #[cfg(not(feature = "bits"))]
    assert_eq!(LEVELS_AT.to_vec(), vec![85u8, 170u8], "LEVELS_AT: the thirds of the range");
    #[cfg(feature = "bits")]
    assert_eq!(LEVELS_AT.to_vec(), vec![1u8], "LEVELS_AT: the one bit");
}

/// **The shape's own price, by one written rule**, and it is not the source that writes it. `J` asks for the shortest
/// description, so a value is priced by the bits its number needs and not by the syntax that declares it:
///
/// 1. a value counts if the model's behaviour depends on it and no other counted value fixes it;
/// 2. it costs `ceil(log2 v)` bits - the bits it takes to name one value out of `v`;
/// 3. a derived value costs nothing - `IN`, `DIRS`, `OUT`, `PIXEL`, `FILTER` and `LEVELS_AT` are formulas, and a formula
///    is part of the program, which is carried once and not once a model;
/// 4. the four rates (`GRAIN`, `NORM_CEILING`, `SHARE_CEILING`, `MOVE_FLOOR`) are values a run picked, not the shape;
/// 5. `BITS` is the machine's byte and `VARS` is the problem's width: printed beside the shape, charged to neither.
#[test]
fn the_shape_is_sixteen_bits_and_nineteen_under_bits() {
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
    // The default build: the six-bit cell, a window of fifteen pixels and a three-by-three patch.
    #[cfg(not(feature = "bits"))]
    assert_eq!(total, 16, "the shape's own bits");
    // Under `bits`: a window of a hundred and twenty bits and a patch of twenty-four, one channel and one level - the
    // bit cell costs three more bits of shape and is the same fifteen bytes of context.
    #[cfg(feature = "bits")]
    assert_eq!(total, 19, "the shape's own bits under the bit cell");
    // Beside it and not in it: the byte is the machine's width, the four variables are the problem's.
    assert_eq!(bits(BITS), 3, "the byte, the machine's");
    assert_eq!(bits(VARS), 2, "the four variables, the task's");
    #[cfg(not(feature = "bits"))]
    assert_eq!(total + bits(BITS) + bits(VARS), 21, "the shape and what sits beside it");
    #[cfg(feature = "bits")]
    assert_eq!(total + bits(BITS) + bits(VARS), 24, "the shape and what sits beside it");
}
