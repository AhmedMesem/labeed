//! **The vector path and the scalar path are the same answer.** int8 by int8 accumulated in int32 is exact, so
//! there is no rounding to tolerate: any difference is a bug. The lengths include ones that are not a multiple
//! of the vector width, and the values include the extremes, so saturation would show up if it were there.

use labeed::simd::{dot, dot_i8, vector_path};

fn draw(seed: u64, len: usize) -> Vec<i8> {
    (0..len)
        .map(|at| {
            let word = labeed::latent::splitmix64(seed, at as u64);
            (word >> 33) as i8
        })
        .collect()
}

/// **Every length, both paths, the same bits.** Including 0, 1, 31, 32, 33 and lengths past the vector width.
#[test]
fn the_two_paths_agree_on_every_length() {
    for len in [0usize, 1, 2, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 100, 257] {
        let a = draw(11, len);
        let b = draw(12, len);
        assert_eq!(dot(&a, &b), dot_i8(&a, &b), "length {len}");
    }
}

/// **The extremes.** `-128` and `127` in both operands, where a wider intermediate that saturated would differ.
#[test]
fn the_extremes_agree() {
    let patterns: [i8; 6] = [i8::MIN, i8::MAX, -1, 0, 1, i8::MAX];
    for len in [1usize, 31, 32, 33, 64, 65] {
        let a: Vec<i8> = (0..len).map(|at| patterns[at % patterns.len()]).collect();
        let b: Vec<i8> = (0..len).map(|at| patterns[(at + 3) % patterns.len()]).collect();
        assert_eq!(dot(&a, &b), dot_i8(&a, &b), "length {len} on the extremes");
    }
}

/// **The shape the tree would use.** A row of `d = 64` against a column of 64, and a `4·d²` row against a
/// `4·d²` column - the two sizes a quantised attention or feed-forward row would be, and the reason the path
/// exists at all.
#[test]
fn the_shapes_the_tree_uses_agree() {
    for len in [64usize, 4 * 64 * 64] {
        let a = draw(21, len);
        let b = draw(22, len);
        assert_eq!(dot(&a, &b), dot_i8(&a, &b), "length {len}");
    }
}

/// The path this machine took, printed so a run says which one it measured.
#[test]
fn the_path_is_named() {
    let _ = vector_path();
}
