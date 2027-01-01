//! **The declarations, and the sum that makes them one price.**
//!
//! The macro derives three `STEP` lines and three checks. What is held here is the claim the tree makes
//! about them: their pays add up to `8V + log2 M`, which is `J`'s model term and not a fourth number, so
//! a step that quietly costs more than it declares is a red build. The balances themselves are measured on
//! the fixture after a short pass, and each one is a number in bits that the run prints with its verdict.

use labeed::latent::{self, Map};
use labeed::step;

fn text() -> Vec<u8> {
    std::fs::read("tests/line/text.txt").expect("the fixture is in the tree")
}

/// The three pays are the model term of `J`, to the bit, and the lines carry the same numbers.
#[test]
fn the_pays_are_the_model_term() {
    let map = Map::new(11, 16);
    let steps = latent::depth(map.d);
    let m = steps + 1;
    let total = step::chain::pays(&map, steps) + step::attention::pays(&map, steps) + step::readout::pays(&map, steps);
    let expected = map.store_bits() + (m as f64).log2();
    assert!(
        (total - expected).abs() < 1e-9,
        "the declarations pay {total} and the model term is {expected}"
    );
    // The line prints the same number, to the four decimals the line carries.
    let line = step::chain::line(&map, &text(), steps);
    let pays: f64 = line
        .split('|')
        .find(|f| f.starts_with("pays "))
        .map(|f| f[5..].parse().expect("a number"))
        .expect("a pays field");
    assert!((pays - step::chain::pays(&map, steps)).abs() < 1e-3, "{line}");
}

/// Every declaration is measured, and the lines say what each one is for.
#[test]
fn every_declaration_is_measured() {
    let text = text();
    let mut map = Map::new(11, 16);
    let steps = latent::depth(map.d);
    latent::train(&mut map, &text, 40, 0.5, steps, 512, 1.0);
    map.quantize();
    let lines = step::lines(&map, &text, steps);
    assert_eq!(lines.len(), 3);
    for line in &lines {
        assert!(line.starts_with("STEP|"), "{line}");
        assert!(line.contains("|measured"), "{line}");
        let pays: f64 = line
            .split('|')
            .find(|f| f.starts_with("pays "))
            .map(|f| f[5..].parse().expect("a number"))
            .expect("a pays field");
        let earns: f64 = line
            .split('|')
            .find(|f| f.starts_with("earns "))
            .map(|f| f[6..].parse().expect("a number"))
            .expect("an earns field");
        assert!(pays.is_finite() && earns.is_finite(), "{line}");
        assert!(pays > 0.0, "a declaration that costs nothing is a declaration that does nothing: {line}");
    }
}

/// The three balances are numbers in bits, and the checks are what measure them.
#[test]
fn the_balances_are_measured() {
    let text = text();
    let mut map = Map::new(11, 16);
    let steps = latent::depth(map.d);
    latent::train(&mut map, &text, 40, 0.5, steps, 512, 1.0);
    map.quantize();
    let balances = step::checks(&map, &text, steps);
    assert_eq!(balances.len(), 3);
    for (at, balance) in balances.iter().enumerate() {
        assert!(balance.pays.is_finite() && balance.earns.is_finite(), "declaration {at}");
        assert!((balance.net() - (balance.earns - balance.pays)).abs() < 1e-12);
    }
}
