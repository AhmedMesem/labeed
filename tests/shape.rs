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
