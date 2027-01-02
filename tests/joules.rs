//! **The joule column is the bit column in the other unit, and it never disagrees with it.**
//!
//! The softmax is the Boltzmann distribution, so a bit count is an energy once a temperature is named, and
//! `8V` has a floor of `k·T·ln2` a bit. The test is two-sided: the column is exactly `bits · k·T·ln2`, and the
//! bit numbers on the line are the ones the tree printed before the column existed.

use labeed::latent::{self, Map};
use labeed::step;
use labeed::{BIT_JOULE, BOLTZMANN, LN2, REFERENCE_KELVIN, joules, kelvin};

/// **One bit at the reference temperature is `k·T·ln2` joules**, and the function is that product and nothing
/// else: linear in bits, zero at zero, and the same constant the tree declares.
#[test]
fn a_bit_has_a_floor() {
    assert!((BIT_JOULE - BOLTZMANN * REFERENCE_KELVIN * LN2).abs() < 1e-40);
    assert_eq!(joules(0.0), 0.0);
    for bits in [1.0, 8.0, 2312.0, 1_271_801.271] {
        let want = bits * BOLTZMANN * REFERENCE_KELVIN * LN2;
        assert!((joules(bits) - want).abs() <= want.abs() * 1e-12, "{bits}");
    }
    // The floor at room temperature, in joules: 2.87e-21, which is Landauer's number to two digits.
    assert!((BIT_JOULE - 2.87e-21).abs() < 1e-23, "{BIT_JOULE}");
}

/// **A sampling temperature is a temperature in kelvin**, under the declared unit of one logit = one bit of
/// energy at the reference temperature.
#[test]
fn a_temperature_is_a_temperature() {
    assert_eq!(kelvin(0.0), 0.0);
    assert!((kelvin(1.0) - REFERENCE_KELVIN * LN2).abs() < 1e-9);
    assert!((kelvin(0.8) - 0.8 * REFERENCE_KELVIN * LN2).abs() < 1e-9);
    // And the two units are the same unit: a temperature of T bits is T·k·T_ref·ln2 joules over k.
    assert!((kelvin(1.0) * BOLTZMANN - joules(1.0)).abs() <= joules(1.0) * 1e-12);
}

/// **The line carries both columns and they agree.** The `STEP` line's bit numbers are the declaration's own,
/// and its joule numbers are those bits at the reference temperature.
#[test]
fn the_line_carries_both_columns() {
    let text = std::fs::read("tests/line/text.txt").expect("the fixture is in the tree");
    let mut map = Map::new(11, 16);
    let steps = latent::depth(map.d);
    latent::train(&mut map, &text, 2, 0.5, steps, 256, 1.0);
    map.quantize();
    let line = step::chain::line(&map, &text, steps);
    let field = |name: &str| -> f64 {
        line.split('|')
            .find(|part| part.starts_with(&format!("{name} ")))
            .map(|part| part[name.len() + 1..].trim_end_matches(" J").parse().expect("a number"))
            .unwrap_or_else(|| panic!("no {name} field in {line}"))
    };
    let pays = field("pays");
    let balance = field("balance");
    assert!((pays - step::chain::pays(&map, steps)).abs() < 1e-3, "{line}");
    // `pays` appears twice and `balance` once, so the joule fields are the second and the only one.
    let joules_on_line: Vec<f64> = line
        .split('|')
        .filter(|part| part.ends_with(" J"))
        .map(|part| {
            part.split_whitespace()
                .find_map(|word| word.parse::<f64>().ok())
                .unwrap_or_else(|| panic!("no number in {part}"))
        })
        .collect();
    assert_eq!(joules_on_line.len(), 2, "{line}");
    // The line prints six decimals of an exponent, so the check is at that width and not at the last bit.
    assert!((joules_on_line[0] - joules(pays)).abs() <= joules(pays).abs() * 1e-5, "{line}");
    assert!((joules_on_line[1] - joules(balance)).abs() <= joules(balance).abs() * 1e-5, "{line}");
}
