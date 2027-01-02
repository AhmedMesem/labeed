//! **The code length, and the direction it moves.** A store on a small grid is over-charged at eight bits a
//! byte and a store of continuous numbers is not compressible by naming its values at all. Both directions are
//! the claim, so both are here.

use labeed::code::{Price, bits_bytes, code, code_bytes, objective};

/// **A store on a grid codes shorter than its bytes when the grid is used enough times**: ten distinct values
/// over four hundred places is a table of ten at eight bytes each and references at under four bits, which is
/// shorter than the places it replaces. At a hundred places the table is dearer than the store and the line
/// says so, which is why the run charges the smaller of the two.
#[test]
fn a_grid_codes_shorter() {
    let mut values = Vec::new();
    for at in 0..400 {
        values.push(((at % 10) as f64) * 0.125);
    }
    let coded = code(&values);
    assert_eq!(coded.values, 400);
    assert_eq!(coded.distinct, 10);
    assert_eq!(coded.ref_bits, 4);
    assert!(coded.bits() < coded.bits_fixed(), "the entropy is not the uniform width");
    assert!(coded.bytes() < coded.flat_bytes(), "{} against {}", coded.bytes(), coded.flat_bytes());
    // And the same grid used a hundred times is dearer: the table is what has to be earned.
    let small = code(&values[..100]);
    assert!(small.bytes() > small.flat_bytes(), "{} against {}", small.bytes(), small.flat_bytes());
}

/// **A store of numbers nobody quantised is dearer under the code than at its bytes**, and the line that says
/// so is the reason the tree does not simply code every store.
#[test]
fn a_continuous_store_codes_dearer() {
    let values: Vec<f64> = (0..256).map(|at| at as f64 * 0.001 + 0.0001).collect();
    let coded = code(&values);
    assert_eq!(coded.distinct, 256);
    assert!(coded.bytes() > coded.flat_bytes(), "{} against {}", coded.bytes(), coded.flat_bytes());
}

/// **The entropy of a uniform store is its table's width**: sixteen values, each as likely as every other,
/// costs four bits a value and the table on top.
#[test]
fn the_entropy_is_the_width() {
    let mut values = Vec::new();
    for at in 0..160 {
        values.push((at % 16) as f64);
    }
    let coded = code(&values);
    assert_eq!(coded.distinct, 16);
    assert!((coded.entropy - 4.0).abs() < 1e-12, "{}", coded.entropy);
    assert!((coded.bits() - (16.0 * 64.0 + 160.0 * 4.0)).abs() < 1e-9, "{}", coded.bits());
}

/// **A byte store codes by its bytes**: the fact table's rows are bytes, and a table of them is a byte an entry.
#[test]
fn a_byte_store_codes_by_its_bytes() {
    let rows: Vec<u8> = b"labeed the labeed the labeed".to_vec();
    let coded = code_bytes(&rows);
    assert_eq!(coded.values, rows.len());
    assert!(coded.distinct < rows.len());
    assert!(bits_bytes(&coded) < (rows.len() * 8) as f64, "{} against {}", bits_bytes(&coded), rows.len() * 8);
    // One value only: no reference is needed, and the store is the table.
    let one = code_bytes(&[7u8; 32]);
    assert_eq!(one.ref_bits, 0);
    assert!((bits_bytes(&one) - 8.0).abs() < 1e-12, "{}", bits_bytes(&one));
}

/// **The switch is the law at two prices, and the default is the price the tree already charged.** `Flat` is
/// `N·H + 8·V + log2(M)` to the bit, `Coded` is the same with the store's code length, and a store whose code
/// is dearer than its bytes is charged its bytes under both.
#[test]
fn the_switch_is_two_prices_of_one_law() {
    let values: Vec<f64> = (0..400).map(|at| ((at % 10) as f64) * 0.125).collect();
    let coded = code(&values);
    let (h, n, m) = (0.5, 1600usize, 256usize);
    let flat = objective(Price::Flat, h, n, &coded, coded.flat_bytes(), m);
    let want = labeed::objective(h, n, coded.flat_bytes(), m);
    assert!((flat - want).abs() < 1e-9, "{flat} against {want}");
    let priced = objective(Price::Coded, h, n, &coded, coded.flat_bytes(), m);
    assert!(priced < flat, "the code is shorter and the price is not: {priced} against {flat}");
    assert!((flat - priced - (8.0 * 400.0 - coded.bits())).abs() < 1e-9);
    // A store of numbers nobody quantised is charged its bytes under the coded price too.
    let continuous: Vec<f64> = (0..256).map(|at| at as f64 * 0.001 + 0.0001).collect();
    let dear = code(&continuous);
    assert_eq!(Price::Coded.bits(&dear, 256), 8.0 * 256.0);
    assert_eq!(Price::Coded.bytes(&dear, 256), 256);
}

/// **The dictionary form is a file, and it comes back.** What `code_bytes` prices, `encode_bytes` writes: the
/// table and the references as bytes, decodable to the values they name, and no longer than the flat store.
#[test]
fn the_dictionary_form_round_trips() {
    let values: Vec<u8> = (0..5000u32).map(|i| ((i * 37) % 7) as u8).collect();
    let coded = labeed::code::encode_bytes(&values);
    assert_eq!(labeed::code::decode_bytes(&coded).expect("the file this build wrote"), values);
    assert!(coded.len() < values.len(), "coded {} against flat {}", coded.len(), values.len());
    // One distinct value is a table and no references at all.
    let same = vec![9u8; 100];
    let coded = labeed::code::encode_bytes(&same);
    assert_eq!(labeed::code::decode_bytes(&coded).expect("one value"), same);
    assert_eq!(coded.len(), 13, "a header, a table of one value and no bits");
}
