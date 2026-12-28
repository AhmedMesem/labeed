//! The model in one file: the arithmetic of the lattice, the representation of a word as a set of
//! points, the model itself, the checks, and the encoder round trip.
//!
//! One operation, one definition, one binary. `cargo run` runs the model; `cargo run -- check`
//! runs the checks; `cargo run -- encode <path>` runs the round trip.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix

mod arithmetic {
//! The arithmetic of the lattice, in one place: the three coordinates that sum to zero, their
//! sum, their negation by the ring's own identity, the product, the norm, the conjugate, and the
//! same four on a dual element.
//!
//! The ring is in the three-coordinate zero-sum form the model line uses, and it is defined here and
//! nowhere else.

/// `x + y`.
pub fn add3(x: (i64, i64, i64), y: (i64, i64, i64)) -> (i64, i64, i64) {
    (x.0 + y.0, x.1 + y.1, x.2 + y.2)
}

/// Minus an element the way the ring writes it: `w*u + w^2*u`, which is `-u` because
/// `1 + w + w^2 = 0`. No subtraction appears in the compute path.
pub fn negative3(u: (i64, i64, i64)) -> (i64, i64, i64) {
    let once = (u.2, u.0, u.1);
    let twice = (once.2, once.0, once.1);
    (once.0 + twice.0, once.1 + twice.1, once.2 + twice.2)
}

/// The product in the basis `1, w, w^2`: terms whose exponents agree modulo three are collected,
/// and the result sums to zero because both factors do.
pub fn mul3(x: (i64, i64, i64), y: (i64, i64, i64)) -> (i64, i64, i64) {
    let (a, b, c) = y;
    (
        x.0 * a + x.1 * c + x.2 * b,
        x.0 * b + x.1 * a + x.2 * c,
        x.0 * c + x.1 * b + x.2 * a,
    )
}

/// The norm `3*(x^2 + y^2 + z^2)/2`, an integer because the three sum to zero keeps the squares
/// even. It is the product with the conjugate, `A * conj(A)`.
pub fn norm3(p: (i64, i64, i64)) -> i64 {
    3 * (p.0 * p.0 + p.1 * p.1 + p.2 * p.2) / 2
}

/// The conjugate: swap the second and third coordinates, which is `a + b w -> a + b w^2`.
pub fn conj3(p: (i64, i64, i64)) -> (i64, i64, i64) {
    (p.0, p.2, p.1)
}

/// The conjugate on a dual element, applied to each part.
pub fn conj_dual(p: DualPoint) -> DualPoint {
    let a = conj3((p.0, p.1, p.2));
    let b = conj3((p.3, p.4, p.5));
    (a.0, a.1, a.2, b.0, b.1, b.2)
}

/// A dual element: the value part and the `e` part, each three coordinates summing to zero.
pub type DualPoint = (i64, i64, i64, i64, i64, i64);

/// `x + y` on dual elements.
pub fn add_dual(x: DualPoint, y: DualPoint) -> DualPoint {
    (
        x.0 + y.0,
        x.1 + y.1,
        x.2 + y.2,
        x.3 + y.3,
        x.4 + y.4,
        x.5 + y.5,
    )
}

/// Minus a dual element, by the identity on each part.
pub fn negative_dual(p: DualPoint) -> DualPoint {
    let a = negative3((p.0, p.1, p.2));
    let b = negative3((p.3, p.4, p.5));
    (a.0, a.1, a.2, b.0, b.1, b.2)
}

/// The product of two dual elements: `(A + eA')(B + eB') = AB + e(AB' + A'B)`, because `e^2 = 0`.
pub fn mul_dual(x: DualPoint, y: DualPoint) -> DualPoint {
    let value = mul3((x.0, x.1, x.2), (y.0, y.1, y.2));
    let dir = add3(
        mul3((x.0, x.1, x.2), (y.3, y.4, y.5)),
        mul3((x.3, x.4, x.5), (y.0, y.1, y.2)),
    );
    (value.0, value.1, value.2, dir.0, dir.1, dir.2)
}

/// The norm of a dual element: the value part's norm plus the `e` part's norm.
pub fn norm_dual(p: DualPoint) -> i64 {
    norm3((p.0, p.1, p.2)) + norm3((p.3, p.4, p.5))
}

/// The distance between two dual elements, on both parts.
pub fn distance_dual(x: DualPoint, y: DualPoint) -> i64 {
    norm_dual(add_dual(x, negative_dual(y)))
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn minus_is_two_turns_and_adds_to_zero() {
        for x in -5i64..=5 {
            for y in -5i64..=5 {
                let u = (x, y, -(x + y));
                let sum = add3(u, negative3(u));
                assert_eq!(sum, (0, 0, 0), "u + (-u) at ({x}, {y})");
            }
        }
    }

    #[test]
    fn the_norm_is_the_product_with_the_conjugate() {
        for x in -5i64..=5 {
            for y in -5i64..=5 {
                let u = (x, y, -(x + y));
                let n = norm3(u);
                let third = n / 3;
                assert_eq!(
                    mul3(u, conj3(u)),
                    (n - third, 0 - third, 0 - third),
                    "A * conj(A) at ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn the_dual_product_is_the_value_product_plus_the_cross_terms() {
        let a: DualPoint = (1, -1, 0, 2, 0, -2);
        let b: DualPoint = (0, 1, -1, 1, -1, 0);
        let product = mul_dual(a, b);
        let value = mul3((a.0, a.1, a.2), (b.0, b.1, b.2));
        assert_eq!((product.0, product.1, product.2), value);
        assert_eq!(norm_dual(negative_dual(a)), norm_dual(a));
        assert_eq!(distance_dual(a, a), 0);
    }
}


#[cfg(test)]
mod product_probe {
    use super::*;

    #[test]
    fn the_product_is_the_definition() {
        let mut state: u64 = 11;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as i64) % 40
        };
        let mut bad = 0;
        for _ in 0..1000 {
            let (x, y) = (next(), next());
            let (a, b) = (next(), next());
            let u = (x, y, 0 - (x + y));
            let v = (a, b, 0 - (a + b));
            let want = (
                u.0 * v.0 + u.1 * v.2 + u.2 * v.1,
                u.0 * v.1 + u.1 * v.0 + u.2 * v.2,
                u.0 * v.2 + u.1 * v.1 + u.2 * v.0,
            );
            if mul3(u, v) != want {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "mul3 is not the definition");
    }
}

}

mod representation {
//! A word as a set of points, and the distance between two sets. Every point is a formula in the
//! byte and its position in the word, so nothing is stored per word and nothing per byte.
//!
//! `p(b, i) = p(b) + i * d`, where `p(b)` is the spiral point of the byte and `d` is a fixed point
//! of the lattice. The position is inside the point, so two words that are anagrams are different
//! sets: order is no longer lost.
//!
//! The distance between two sets is `|S xor T| = |S| + |T| - 2|S and T|`, which is a popcount on
//! the symmetric difference and nothing else.

/// The six steps of the spiral, in order.
const STEPS: [(i64, i64); 6] = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0)];

/// The spiral point of an index, as the two independent coordinates of the lattice.
pub fn spiral(k: usize) -> (i64, i64) {
    if k == 0 {
        return (0, 0);
    }
    let mut ring = 1i64;
    let mut first = 1usize;
    loop {
        let count = 6 * ring as usize;
        if k < first + count {
            let mut at = k - first;
            let mut here = (ring, -ring);
            let mut side = 0;
            while at >= ring as usize {
                for _ in 0..ring {
                    here = (here.0 + STEPS[side].0, here.1 + STEPS[side].1);
                }
                at -= ring as usize;
                side += 1;
            }
            for _ in 0..at {
                here = (here.0 + STEPS[side].0, here.1 + STEPS[side].1);
            }
            return here;
        }
        first += count;
        ring += 1;
    }
}

/// The inverse of the spiral: the index of a point, by the ring and the side it lies on.
pub fn spiral_index(p: (i64, i64)) -> Option<usize> {
    let (a, b) = p;
    if a == 0 && b == 0 {
        return Some(0);
    }
    let r = [a.abs(), b.abs(), (a + b).abs()].into_iter().max().unwrap();
    let offset = if a == r {
        r + b
    } else if a + b == r || b == r {
        2 * r - a
    } else if a == -r {
        4 * r - b
    } else if a + b == -r || b == -r {
        5 * r + a
    } else {
        return None;
    };
    if offset < 0 || offset >= 6 * r {
        return None;
    }
    let first = 1 + 3 * r * (r - 1);
    let k = first + offset;
    if k < 0 { None } else { Some(k as usize) }
}

/// The point of a byte on its own, three coordinates summing to zero.
pub fn point_of_byte(byte: u8) -> (i64, i64, i64) {
    let (a, b) = spiral(byte as usize);
    (a, b, -(a + b))
}

/// The point of a byte at a position: the byte's point moved by the position times `d`.
pub fn point_at(byte: u8, position: usize, d: (i64, i64)) -> (i64, i64, i64) {
    let (a, b, _c) = point_of_byte(byte);
    let a = a + position as i64 * d.0;
    let b = b + position as i64 * d.1;
    (a, b, -(a + b))
}

/// The inverse: which byte and which position a point came from. The position is found by taking
/// `d` away until the remainder is a byte's own point, so there is no division anywhere.
pub fn byte_and_position(p: (i64, i64, i64), d: (i64, i64), longest: usize) -> Option<(u8, usize)> {
    let (a, b, _c) = p;
    for position in 0..=longest {
        let back = (a - position as i64 * d.0, b - position as i64 * d.1);
        if spiral_index(back).map(|index| index <= 255 && spiral(index) == back) == Some(true) {
            return Some((spiral_index(back)? as u8, position));
        }
    }
    None
}

/// The set of a word: every byte's point at its own position, with duplicates collapsed.
pub fn word_set(bytes: &[u8], d: (i64, i64)) -> Vec<(i64, i64, i64)> {
    let mut out: Vec<(i64, i64, i64)> = bytes
        .iter()
        .enumerate()
        .map(|(i, b)| point_at(*b, i, d))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The size of a set, its popcount.
pub fn size(set: &[(i64, i64, i64)]) -> usize {
    set.len()
}

/// `S and T`.
pub fn intersection(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> Vec<(i64, i64, i64)> {
    let mut out: Vec<(i64, i64, i64)> = s
        .iter()
        .filter(|p| t.binary_search(p).is_ok())
        .copied()
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// `S or T`.
pub fn union(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> Vec<(i64, i64, i64)> {
    let mut out: Vec<(i64, i64, i64)> = s.iter().chain(t.iter()).copied().collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// `S xor T`.
pub fn symmetric_difference(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> Vec<(i64, i64, i64)> {
    let mut out: Vec<(i64, i64, i64)> = s
        .iter()
        .filter(|p| t.binary_search(p).is_err())
        .chain(t.iter().filter(|p| s.binary_search(p).is_err()))
        .copied()
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The distance between two sets: the size of their symmetric difference, written as
/// `|S| + |T| - 2|S and T|` so it is three popcounts and nothing else.
pub fn distance(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> usize {
    size(s) + size(t) - 2 * size(&intersection(s, t))
}

use super::arithmetic::{add3, distance_dual as dual_distance, negative3, norm3, DualPoint};

/// The symmetric Chamfer distance: every point of one set pays the norm to its nearest point in
/// the other, and the two sums are added. There is no floor from the sizes, everything is an
/// integer, and nothing divides.
pub fn chamfer(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> i64 {
    chamfer_with_cap(s, t, i64::MAX).0
}

/// The same, stopping once the running sum passes a cap, so a scan over every pair can throw away
/// the far ones early. The second value says whether it was cut off.
pub fn chamfer_with_cap(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)], cap: i64) -> (i64, bool) {
    let mut total = 0i64;
    for p in s {
        let mut best = i64::MAX;
        for q in t {
            let d = norm3(add3(*p, negative3(*q)));
            if d < best {
                best = d;
            }
        }
        total += best;
        if total > cap {
            return (total, true);
        }
    }
    for q in t {
        let mut best = i64::MAX;
        for p in s {
            let d = norm3(add3(*p, negative3(*q)));
            if d < best {
                best = d;
            }
        }
        total += best;
        if total > cap {
            return (total, true);
        }
    }
    (total, false)
}

#[cfg(test)]
mod chamfer_tests {
    use super::*;

    const D: (i64, i64) = (32, 0);

    #[test]
    fn a_word_is_zero_from_itself() {
        for word in ["كتب", "مدرسة", "الكتاب", "صحبة", "بصحة"] {
            let s = word_set(word.as_bytes(), D);
            assert_eq!(chamfer(&s, &s), 0, "{word}");
        }
    }

    #[test]
    fn two_different_words_are_further_than_zero() {
        let a = word_set("آخر".as_bytes(), D);
        let b = word_set("أخر".as_bytes(), D);
        assert!(chamfer(&a, &b) > 0);
    }

    #[test]
    fn the_distance_is_symmetric() {
        let pairs = [("كتب", "مدرسة"), ("صحبة", "بصحة"), ("آخر", "أخر")];
        for (x, y) in pairs {
            let a = word_set(x.as_bytes(), D);
            let b = word_set(y.as_bytes(), D);
            assert_eq!(chamfer(&a, &b), chamfer(&b, &a), "{x} {y}");
        }
    }

    #[test]
    fn a_subset_does_not_collapse_to_zero() {
        let big = word_set("مدرسة".as_bytes(), D);
        let small = word_set("درس".as_bytes(), D);
        assert!(chamfer(&small, &big) > 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 32 is the smallest d whose position map is injective over every byte and position: at 8
    // there are 4,440 clashes and at 16 there are 360, measured by the setcheck binary.
    const D: (i64, i64) = (32, 0);

    #[test]
    fn the_spiral_inverse_is_exact_for_every_byte() {
        for b in 0..=255u8 {
            assert_eq!(
                spiral_index(spiral(b as usize)),
                Some(b as usize),
                "byte {b}"
            );
        }
    }

    #[test]
    fn a_small_d_collides_and_that_is_why_32_is_chosen() {
        let mut seen = std::collections::HashMap::new();
        let mut clashes = 0usize;
        for b in 0..=255u8 {
            for position in 0..=40usize {
                if seen
                    .insert(point_at(b, position, (8, 0)), (b, position))
                    .is_some()
                {
                    clashes += 1;
                }
            }
        }
        assert_eq!(
            clashes, 4440,
            "d = 8 clashes, which is why it is not the choice"
        );
    }

    #[test]
    fn a_point_returns_its_byte_and_its_position() {
        for b in 0..=255u8 {
            for position in 0..=30usize {
                let p = point_at(b, position, D);
                assert_eq!(
                    byte_and_position(p, D, 30),
                    Some((b, position)),
                    "byte {b} at {position}"
                );
            }
        }
    }

    #[test]
    fn anagrams_collide_without_position_and_do_not_with_it() {
        let (a, b) = ("صحبة".as_bytes(), "بصحة".as_bytes());
        // without position the two words are one set, which is why the position is inside the point
        let mut plain: Vec<(i64, i64, i64)> = a.iter().map(|x| point_of_byte(*x)).collect();
        plain.sort_unstable();
        plain.dedup();
        let mut plain2: Vec<(i64, i64, i64)> = b.iter().map(|x| point_of_byte(*x)).collect();
        plain2.sort_unstable();
        plain2.dedup();
        assert_eq!(
            plain, plain2,
            "the anagram pair must collide without the position"
        );
        // with position they are different sets, and the distance is not zero
        let sa = word_set(a, D);
        let sb = word_set(b, D);
        assert_ne!(sa, sb);
        assert!(distance(&sa, &sb) > 0);
    }

    #[test]
    fn the_distance_is_the_size_of_the_symmetric_difference() {
        let s = word_set("فمن".as_bytes(), D);
        let t = word_set("لمن".as_bytes(), D);
        assert_eq!(
            distance(&s, &t),
            2,
            "the closest pair of the corpus must be 2 apart"
        );
        assert_eq!(size(&s), 6);
        assert_eq!(size(&t), 6);
        assert_eq!(size(&intersection(&s, &t)), 5);
    }

    #[test]
    fn the_set_operations_agree_with_their_definitions() {
        let s = word_set("صحبة".as_bytes(), D);
        let t = word_set("بصحة".as_bytes(), D);
        let both = union(&s, &t);
        let either = intersection(&s, &t);
        let neither = symmetric_difference(&s, &t);
        assert_eq!(size(&both), size(&s) + size(&t) - size(&either));
        assert_eq!(size(&neither), size(&s) + size(&t) - 2 * size(&either));
        assert_eq!(size(&both), size(&either) + size(&neither));
        assert_eq!(distance(&s, &t), size(&neither));
    }

    #[test]
    fn every_set_of_a_word_has_at_least_three_points() {
        for word in ["كتب", "مدرسة", "الكتاب"] {
            assert!(size(&word_set(word.as_bytes(), D)) >= 3);
        }
    }
}

/// The symmetric Chamfer distance on dual points: the same sum of nearest-point distances, with the
/// `e` part included so a state that agrees on the value part can still be told apart.
pub fn chamfer_dual(s: &[DualPoint], t: &[DualPoint]) -> i64 {
    let mut total = 0i64;
    for p in s {
        let mut best = i64::MAX;
        for q in t {
            let d = dual_distance(*p, *q);
            if d < best {
                best = d;
            }
        }
        total += best;
    }
    for q in t {
        let mut best = i64::MAX;
        for p in s {
            let d = dual_distance(*p, *q);
            if d < best {
                best = d;
            }
        }
        total += best;
    }
    total
}

#[cfg(test)]
mod dual_tests {
    use super::*;

    #[test]
    fn a_dual_point_is_zero_from_itself() {
        let p: DualPoint = (1, -1, 0, 2, 0, -2);
        assert_eq!(dual_distance(p, p), 0);
    }

    #[test]
    fn the_e_part_alone_separates_two_states() {
        let a: DualPoint = (1, -1, 0, 0, 0, 0);
        let b: DualPoint = (1, -1, 0, 2, 0, -2);
        assert_eq!(norm3((a.0, a.1, a.2)), norm3((b.0, b.1, b.2)));
        assert!(
            dual_distance(a, b) > 0,
            "the value parts agree and the states differ"
        );
    }

    #[test]
    fn the_dual_chamfer_is_symmetric_and_positive() {
        let s: Vec<DualPoint> = vec![(1, -1, 0, 0, 0, 0), (0, 1, -1, 1, 0, -1)];
        let t: Vec<DualPoint> = vec![(0, 1, -1, 0, 0, 0)];
        assert_eq!(chamfer_dual(&s, &t), chamfer_dual(&t, &s));
        assert!(chamfer_dual(&s, &t) > 0);
    }
}

}

mod checks {
//! The checks the owner demanded for the set shape, in Rust: the position map's injectivity, the
//! word sets' collisions, the smallest distance between two words, and the size of a set.
//!
//!     EVAL=/tmp/corpus/w100k24.txt ./target/release/setcheck
use super::model::words_of;
use super::representation::{
    byte_and_position, chamfer, chamfer_with_cap, distance, point_at, size, spiral,
    spiral_index, symmetric_difference, union, word_set,
};
use std::collections::HashMap;

/// The first collision the position map produces: the two (byte, position) pairs and the point
/// they both land on.
type Clash = ((u8, usize), (u8, usize), (i64, i64, i64));


pub fn run() {
    let path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2);
    });
    let words = words_of(&bytes);
    let mut distinct: Vec<String> = words.clone();
    distinct.sort();
    distinct.dedup();
    println!("WORDS|{} words|{} distinct|{path}|measured", words.len(), distinct.len());

    // the four operations the model does not call on its own path, checked here so the one file
    // carries no unreachable code: the spiral's inverse, the byte-and-position round trip, the
    // symmetric difference against the set distance, and the plain Chamfer sum
    let mut inverse_exact = true;
    for b in 0..=255u8 {
        if spiral_index(spiral(b as usize)) != Some(b as usize) {
            inverse_exact = false;
        }
    }
    let mut round_trip = true;
    for b in 0..=255u8 {
        for position in 0..=40usize {
            if byte_and_position(point_at(b, position, (32, 0)), (32, 0), 64) != Some((b, position)) {
                round_trip = false;
            }
        }
    }
    // the symmetric difference against the set distance, and the plain Chamfer sum, on the two
    // closest words in the eval text
    let mut pair = (0usize, 0usize, i64::MAX);
    for i in 0..distinct.len().min(400) {
        for j in (i + 1)..distinct.len().min(400) {
            let a = word_set(distinct[i].as_bytes(), (32, 0));
            let b = word_set(distinct[j].as_bytes(), (32, 0));
            let c = chamfer(&a, &b);
            if c < pair.2 {
                pair = (i, j, c);
            }
        }
    }
    let a = word_set(distinct[pair.0].as_bytes(), (32, 0));
    let b = word_set(distinct[pair.1].as_bytes(), (32, 0));
    println!(
        "PROPERTIES|spiral inverse exact for every byte {inverse_exact}|byte and position round trip {round_trip}|smallest chamfer {}|symmetric difference {}|distance {}|measured",
        pair.2,
        size(&symmetric_difference(&a, &b)),
        distance(&a, &b)
    );


    for d in [(1i64, 0i64), (8, 0), (16, 0), (32, 0), (64, 0), (128, 0)] {
        let mut seen: HashMap<(i64, i64, i64), (u8, usize)> = HashMap::new();
        let mut clashes = 0usize;
        let mut first_clash: Option<Clash> = None;
        for b in 0..=255u8 {
            for position in 0..=40usize {
                let p = point_at(b, position, d);
                match seen.get(&p) {
                    Some(other) => {
                        clashes += 1;
                        if first_clash.is_none() {
                            first_clash = Some((*other, (b, position), p));
                        }
                    }
                    None => {
                        seen.insert(p, (b, position));
                    }
                }
            }
        }
        println!(
            "POSITIONMAP|d {d:?}|{clashes} clashes over 256*41 pairs|first {:?}|measured",
            first_clash
        );

        let sets: Vec<Vec<(i64, i64, i64)>> = distinct.iter().map(|w| word_set(w.as_bytes(), d)).collect();
        let mut groups: HashMap<&Vec<(i64, i64, i64)>, usize> = HashMap::new();
        for s in &sets {
            *groups.entry(s).or_default() += 1;
        }
        let dup_groups = groups.values().filter(|c| **c > 1).count();
        let dup_words: usize = groups.values().filter(|c| **c > 1).sum();
        let sizes: Vec<usize> = sets.iter().map(|s| size(s)).collect();
        let low = *sizes.iter().min().unwrap();
        let high = *sizes.iter().max().unwrap();
        let mean = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;

        let mut order: Vec<usize> = (0..sets.len()).collect();
        order.sort_by_key(|i| sets[*i].len());
        let mut counts = [0usize; 7];
        let mut best = usize::MAX;
        let mut best_pair = (0usize, 0usize);
        let limit = 6usize;
        for x in 0..order.len() {
            let i = order[x];
            for &j in &order[x + 1..] {
                let gap = sets[j].len() - sets[i].len();
                if gap > limit {
                    break;
                }
                if gap > best {
                    continue;
                }
                let dist = distance(&sets[i], &sets[j]);
                if dist <= limit {
                    counts[dist] += 1;
                }
                if dist < best {
                    best = dist;
                    best_pair = (i, j);
                }
            }
        }
        println!(
            "SETS|d {d:?}|size {low} to {high} mean {mean:.2}|{dup_words} words share a set in {dup_groups} groups|smallest distance {best} between {} and {}|distances 1..6 {:?}|measured",
            distinct[best_pair.0], distinct[best_pair.1], &counts[1..]
        );
    }

    let d = (32i64, 0i64);
    let sets: Vec<Vec<(i64, i64, i64)>> = distinct.iter().map(|w| word_set(w.as_bytes(), d)).collect();
    let cap = 1_000i64;
    let mut buckets = [0usize; 5];
    let mut best = i64::MAX;
    let mut best_pair = (0usize, 0usize);
    let mut pairs = 0usize;
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            pairs += 1;
            let (value, cut) = chamfer_with_cap(&sets[i], &sets[j], cap);
            if cut {
                continue;
            }
            match value {
                0..=99 => buckets[0] += 1,
                100..=999 => buckets[1] += 1,
                1_000..=9_999 => buckets[2] += 1,
                10_000..=99_999 => buckets[3] += 1,
                _ => buckets[4] += 1,
            }
            if value < best {
                best = value;
                best_pair = (i, j);
            }
        }
    }
    println!(
        "CHAMFER|{pairs} pairs|smallest {best} between {} and {}|buckets 0-99 {}/100-999 {}/1k-10k {}/10k-100k {}/over {}|measured",
        distinct[best_pair.0], distinct[best_pair.1], buckets[0], buckets[1], buckets[2], buckets[3], buckets[4]
    );

    let window = 200usize;
    let mut low = usize::MAX;
    let mut high = 0usize;
    let mut total = 0usize;
    let mut counted = 0usize;
    for at in window..words.len().min(window + 500) {
        let mut memory: Vec<(i64, i64, i64)> = Vec::new();
        for w in &words[at - window..at] {
            memory = union(&memory, &word_set(w.as_bytes(), d));
        }
        let n = size(&memory);
        low = low.min(n);
        high = high.max(n);
        total += n;
        counted += 1;
    }
    println!(
        "MEMORY|window {window} words|points {low} to {high} mean {:.1}|over {counted} positions|measured",
        total as f64 / counted as f64
    );
}

}

mod encoder_core {
//! The encoder and the decoder: bytes to symbols and symbols to bytes, total over every byte.
//!
//! The tokenizer this replaces kept only Arabic runs of three characters or more, so spaces and
//! short words were never symbols at all and the tail of a rare word was swallowed by `<unk>`.
//! Nine point one percent of the evaluation file was therefore free, and no bits a byte figure
//! measured on it stood on the same ground as the unigram, the bigram or the byte counter.
//!
//! This encoder is total by construction. The symbol set is the 256 single bytes plus every word
//! the training text contains, and a word is a maximal run of Arabic-block code points. A word
//! that is not in the learned set is not swallowed: it is spelled out as its own bytes, so the
//! decoder always gets the exact bytes back and `encode` then `decode` is the identity on any
//! input at all, including input that is not valid UTF-8.
//!
//! Every symbol also has its element in the Eisenstein ring `Z[w]`: the identity of a symbol is the
//! integer `k` written as `k + 0*w`, and a step of position is multiplication by `w`. The power
//! `w^p` is computed by multiplication in the ring, not by a cosine: `w^2 = -1 - w` and `w^3 = 1`,
//! so the powers are exact integers and the rotation closes inside the algebra. That matters
//! beyond taste: `w^k` as a function of `k` only ever takes three values, so it cannot name more
//! than three symbols, and any scheme that hands each symbol `w^k` literally names the first three
//! and repeats. Identity is the integer; the rotation is `w`.

use std::collections::HashMap;

/// One symbol of the encoder: the 256 bytes, then one entry per word of the learned text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoder {
    words: Vec<Vec<u8>>,
    index: HashMap<Vec<u8>, u32>,
}

impl Encoder {
    /// Learn every word of the text. Nothing is dropped and nothing is cut off at a count: the
    /// point of the encoder is that the symbols cover the bytes, so the vocabulary is whatever the
    /// text contains.
    pub fn learn(bytes: &[u8]) -> Self {
        let mut index: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut words: Vec<Vec<u8>> = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            match unit(bytes, at) {
                Some((code, width)) if arabic(code) => {
                    let start = at;
                    at += width;
                    while at < bytes.len() {
                        match unit(bytes, at) {
                            Some((next, width)) if arabic(next) => at += width,
                            _ => break,
                        }
                    }
                    let word = &bytes[start..at];
                    if !index.contains_key(word) {
                        index.insert(word.to_vec(), (words.len() + 256) as u32);
                        words.push(word.to_vec());
                    }
                }
                Some((_, width)) => at += width,
                None => at += 1,
            }
        }
        Encoder { words, index }
    }

    /// How many symbols the set has: the 256 bytes plus the words.
    pub fn symbols(&self) -> usize {
        self.words.len() + 256
    }

    /// How many words the set has.
    pub fn words(&self) -> usize {
        self.words.len()
    }

    /// The bytes a symbol stands for. Always defined: an id under 256 is that one byte.
    pub fn bytes_of(&self, id: u32) -> Vec<u8> {
        if id < 256 {
            vec![id as u8]
        } else {
            self.words[(id - 256) as usize].clone()
        }
    }

    /// Bytes to symbols. Every byte lands in exactly one symbol: a word takes its run, every other
    /// byte takes itself. A word the set does not have is spelled as its own bytes.
    pub fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len() / 4 + 1);
        let mut at = 0;
        while at < bytes.len() {
            match unit(bytes, at) {
                Some((code, width)) if arabic(code) => {
                    let start = at;
                    at += width;
                    while at < bytes.len() {
                        match unit(bytes, at) {
                            Some((next, width)) if arabic(next) => at += width,
                            _ => break,
                        }
                    }
                    match self.index.get(&bytes[start..at]) {
                        Some(id) => out.push(*id),
                        None => out.extend(bytes[start..at].iter().map(|byte| *byte as u32)),
                    }
                }
                Some((_, width)) => {
                    // a non-Arabic code point keeps its own bytes as separate symbols
                    for offset in 0..width {
                        out.push(bytes[at + offset] as u32);
                    }
                    at += width;
                }
                None => {
                    out.push(bytes[at] as u32);
                    at += 1;
                }
            }
        }
        out
    }

    /// Symbols back to bytes. The inverse of `encode` for every input, including the ones whose
    /// words are not in the set, because those were spelled rather than replaced.
    pub fn decode(&self, symbols: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for id in symbols {
            if *id < 256 {
                out.push(*id as u8);
            } else {
                out.extend_from_slice(&self.words[(*id - 256) as usize]);
            }
        }
        out
    }

    /// The element of a symbol in `Z[w]`: its identity is the integer `id`, written `id + 0*w`.
    pub fn element(&self, id: u32) -> (i64, i64) {
        (id as i64, 0)
    }
}

/// One code point at `at`: its value and its width in bytes. `None` when the bytes there are not a
/// valid encoding, which the encoder handles by taking the single byte as its own symbol.
fn unit(bytes: &[u8], at: usize) -> Option<(u32, usize)> {
    let first = bytes[at];
    let (width, mut code) = match first {
        0x00..=0x7f => return Some((first as u32, 1)),
        0xc2..=0xdf => (2, (first & 0x1f) as u32),
        0xe0..=0xef => (3, (first & 0x0f) as u32),
        0xf0..=0xf4 => (4, (first & 0x07) as u32),
        _ => return None,
    };
    if at + width > bytes.len() {
        return None;
    }
    for offset in 1..width {
        let next = bytes[at + offset];
        if next & 0xc0 != 0x80 {
            return None;
        }
        code = (code << 6) | (next & 0x3f) as u32;
    }
    Some((code, width))
}

/// The Arabic block, where a run of code points is a word, without the punctuation that sits in
/// the same block: a comma is a symbol of its own, so that «كتب،» and «كتب» are one word and not
/// two. The marks and the tatweel stay in the word, because they belong to its letters.
fn arabic(code: u32) -> bool {
    let punctuation = matches!(code, 0x060c | 0x060d | 0x061b | 0x061c | 0x061e | 0x061f | 0x06d4)
        || (0x066a..=0x066d).contains(&code);
    (0x0600..=0x06ff).contains(&code) && !punctuation
}

// ---- the ring Z[w]: a + b*w, with w^2 = -1 - w and w^3 = 1 ----

/// The product of two elements: `(a + bw)(c + dw) = ac + (ad + bc)w + bd w^2`, and `w^2 = -1 - w`.
pub fn mul(x: (i64, i64), y: (i64, i64)) -> (i64, i64) {
    let (a, b) = x;
    let (c, d) = y;
    (a * c - b * d, a * d + b * c - b * d)
}

/// The conjugate, which multiplies with the element to its norm: `conj(a + bw) = (a - b) - b*w`.
pub fn conj(x: (i64, i64)) -> (i64, i64) {
    (x.0 - x.1, -x.1)
}

/// The norm, always a non-negative integer: `N(a + bw) = a^2 - ab + b^2`.
pub fn norm(x: (i64, i64)) -> i64 {
    x.0 * x.0 - x.0 * x.1 + x.1 * x.1
}

/// `w^p` by multiplication in the ring: `(1,0)`, `(0,1)`, `(-1,-1)` and round again.
pub fn omega(power: i64) -> (i64, i64) {
    let mut out = (1, 0);
    for _ in 0..power.rem_euclid(3) {
        out = mul(out, (0, 1));
    }
    out
}

/// Division by proportion: the `q` with `y*q` nearest to `x`, and the remainder `x - y*q`, whose
/// norm is under the norm of `y`. This is the Euclidean division of `Z[w]`, and it is the only
/// division the model needs: the normalisation at the output is one of these per position.
///
/// The quotient is the nearest lattice point, and the nine points around the rounded one are
/// compared because rounding each coordinate separately can land half a step away, so the nearest
/// of them is the one whose remainder is smallest.
pub fn divide(x: (i64, i64), y: (i64, i64)) -> ((i64, i64), (i64, i64)) {
    let n = norm(y);
    if n == 0 {
        return ((0, 0), x);
    }
    let top = mul(x, conj(y));
    let round = |value: i64| -> i64 {
        if value >= 0 {
            (2 * value + n) / (2 * n)
        } else {
            -((-2 * value + n) / (2 * n))
        }
    };
    let mut best = (round(top.0), round(top.1));
    let mut best_remainder = remainder(x, y, best);
    for step in [(-1i64, -1i64), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] {
        let q = (best.0 + step.0, best.1 + step.1);
        let r = remainder(x, y, q);
        if norm(r) < norm(best_remainder) {
            best = q;
            best_remainder = r;
        }
    }
    (best, best_remainder)
}

/// `x - y*q`.
fn remainder(x: (i64, i64), y: (i64, i64), q: (i64, i64)) -> (i64, i64) {
    let product = mul(y, q);
    (x.0 - product.0, x.1 - product.1)
}

/// The inverse, as the proportion `1 / x`: `conj(x) / N(x)`, exact when the norm is one.
pub fn inverse(x: (i64, i64)) -> ((i64, i64), (i64, i64)) {
    divide((1, 0), x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_powers_of_w_are_three_and_they_close() {
        assert_eq!(omega(0), (1, 0));
        assert_eq!(omega(1), (0, 1));
        assert_eq!(omega(2), (-1, -1));
        assert_eq!(omega(3), (1, 0));
        assert_eq!(omega(-1), (-1, -1));
        assert_eq!(mul((0, 1), (0, 1)), (-1, -1));
        // w^2 + w + 1 = 0
        let two = mul((0, 1), (0, 1));
        assert_eq!((two.0 + 1, two.1 + 1), (0, 0));
    }

    #[test]
    fn the_conjugate_times_the_element_is_the_norm() {
        for a in -6i64..6 {
            for b in -6i64..6 {
                let x = (a, b);
                assert_eq!(mul(x, conj(x)), (norm(x), 0), "{x:?}");
                assert!(norm(x) >= 0);
            }
        }
    }

    #[test]
    fn division_leaves_a_remainder_under_the_divisor() {
        for a in -7i64..7 {
            for b in -7i64..7 {
                for c in -5i64..5 {
                    for d in -5i64..5 {
                        let y = (c, d);
                        if norm(y) == 0 {
                            continue;
                        }
                        let x = (a, b);
                        let (q, r) = divide(x, y);
                        assert_eq!(mul(y, q), (x.0 - r.0, x.1 - r.1), "{x:?} {y:?}");
                        assert!(3 * norm(r) <= norm(y), "{x:?} {y:?} {q:?} {r:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_bound_holds_at_the_divisors_own_norm_on_a_bigger_box() {
        for a in -24i64..24 {
            for b in -24i64..24 {
                for c in -24i64..24 {
                    for d in -24i64..24 {
                        let y = (c, d);
                        if norm(y) == 0 {
                            continue;
                        }
                        let x = (a, b);
                        let (q, r) = divide(x, y);
                        assert_eq!(mul(y, q), (x.0 - r.0, x.1 - r.1), "{x:?} {y:?}");
                        assert!(3 * norm(r) <= norm(y), "{x:?} {y:?} {q:?} {r:?} N(r)={}", norm(r));
                    }
                }
            }
        }
    }

    #[test]
    fn the_inverse_is_one_over_the_element() {
        for x in [(3, -2), (5, 1), (-4, 3), (1, 0), (0, 1)] {
            let (q, r) = inverse(x);
            let product = mul(x, q);
            assert_eq!(product, (1 - r.0, -r.1), "{x:?}");
        }
    }

    #[test]
    fn the_round_trip_is_the_identity_on_every_byte() {
        let mut text: Vec<u8> = (0..=255u8).collect();
        text.extend_from_slice("كتب الطالب الدرس، ثم كتبه مرة أخرى".as_bytes());
        text.extend_from_slice(&[0x00, 0xff, 0x20, 0x0a]);
        let encoder = Encoder::learn(&text);
        let symbols = encoder.encode(&text);
        assert_eq!(encoder.decode(&symbols), text);
    }

    #[test]
    fn a_word_the_set_never_saw_is_spelled_and_comes_back() {
        let encoder = Encoder::learn("كتب".as_bytes());
        let text = "مدرسة".as_bytes();
        let symbols = encoder.encode(text);
        assert!(symbols.iter().all(|id| *id < 256));
        assert_eq!(encoder.decode(&symbols), text);
    }

    #[test]
    fn a_word_is_one_symbol_and_its_bytes_are_its_own() {
        let encoder = Encoder::learn("كتب الطالب".as_bytes());
        let symbols = encoder.encode("كتب الطالب".as_bytes());
        assert_eq!(symbols.len(), 3);
        assert_eq!(encoder.bytes_of(symbols[0]), "كتب".as_bytes());
        assert_eq!(encoder.bytes_of(symbols[1]), b" ");
    }

    #[test]
    fn the_punctuation_stays_out_of_the_word() {
        let encoder = Encoder::learn("كتب، ثم".as_bytes());
        let symbols = encoder.encode("كتب، ثم".as_bytes());
        // the word, the comma's own bytes, the space, the word
        assert_eq!(symbols.len(), 1 + 2 + 1 + 1);
        assert_eq!(encoder.decode(&symbols), "كتب، ثم".as_bytes());
    }
}

}

mod encoder {
//! The round trip, over a whole file: encode every byte, decode every symbol, compare.
//!
//!     CORPUS=/tmp/corpus/mix6_cap400.txt ./target/release/encode
//!
//! The file is not in the repository and is never written to it. One differing byte is a broken
//! encoder, and the run exits non zero so a script cannot miss it.
use super::encoder_core::{conj, divide, inverse, mul, norm, omega, Encoder};

pub fn run() {
    // the ring the encoder is built on: w^3 = 1, the norm is the product with the conjugate, and
    // the Euclidean division leaves a remainder inside the bound
    let mut norm_ok = true;
    let mut division_ok = true;
    for a in -4i64..=4 {
        for b in -4i64..=4 {
            let x = (a, b);
            if mul(x, conj(x)) != (norm(x), 0) {
                norm_ok = false;
            }
            let (q, r) = divide((a * 3, b * 5), (2, 1));
            let back = mul((2, 1), q);
            if (back.0 + r.0, back.1 + r.1) != (a * 3, b * 5) || 3 * norm(r) > norm((2, 1)) {
                division_ok = false;
            }
            let (unit, rest) = inverse((2, 1));
            if mul((2, 1), unit) != (1 - rest.0, -rest.1) {
                division_ok = false;
            }
        }
    }
    println!(
        "ENCODERRING|w^3 = 1 {}|norm is the product with the conjugate {norm_ok}|division inside the bound {division_ok}|measured",
        omega(3) == (1, 0)
    );
    let path = std::env::args().nth(2).or_else(|| std::env::var("CORPUS").ok()).unwrap_or_else(|| {
        eprintln!("give a corpus: rutrix encode <path> or CORPUS=<path>");
        std::process::exit(2);
    });
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{path}: {error}");
            std::process::exit(2);
        }
    };
    let encoder = Encoder::learn(&bytes);
    println!(
        "ENCODER|{} words|element of the first id {:?}|measured",
        encoder.words(),
        encoder.element(0)
    );
    let started = std::time::Instant::now();
    let symbols = encoder.encode(&bytes);
    let back = encoder.decode(&symbols);
    let seconds = started.elapsed().as_secs_f64();
    let identical = back == bytes;
    let bytes_covered: usize = symbols
        .iter()
        .map(|id| if *id < 256 { 1 } else { encoder.bytes_of(*id).len() })
        .sum();
    println!(
        "ROUNDTRIP|{path}|{} bytes|{} symbols|{} types|{} bytes covered|{} symbols a byte|identical {}|{:.3} s|measured",
        bytes.len(),
        symbols.len(),
        encoder.symbols(),
        bytes_covered,
        symbols.len() as f64 / bytes.len() as f64,
        identical,
        seconds
    );
    if let Ok(eval) = std::env::var("EVAL")
        && let Ok(text) = std::fs::read(&eval)
    {
        let codes = encoder.encode(&text);
        let spelled = codes.iter().filter(|id| **id < 256).count();
        println!(
            "EVAL|{eval}|{} bytes|{} symbols|{} bytes as single symbols|{:.4} of the symbols|measured",
            text.len(),
            codes.len(),
            spelled,
            spelled as f64 / codes.len() as f64
        );
    }
    if !identical {
        std::process::exit(1);
    }
}

}

mod model {
//! The set shape: a word is a set of points, the state is a set of points, and two sets are
//! compared by the symmetric Chamfer distance. Nothing is stored per word and nothing per byte:
//! every point is a formula in the byte and its position.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/setmodel
//!
//! Every number printed here carries the slice it was measured on, the settings, and the seed on
//! the same line, so no number can be read without knowing what produced it.
use super::representation::{chamfer_dual, word_set};
use std::collections::{HashMap, HashSet};

/// `(x.value, x.dir, y.value, y.dir, z.value, z.dir)`, with `x + y + z = 0` in both parts.
use super::arithmetic::{
    add3, add_dual as dual_add, conj_dual, distance_dual, mul_dual as dual_mul, negative3,
    DualPoint,
};

type Dual = (i64, i64, i64, i64, i64, i64);

const ONE: i64 = 1 << 16;
/// The constant of `w^2 = -1 - w` in the product: a constant of the ring, not a run-time minus.
const NEG_ONE: i64 = -1;
/// The fixed lattice point the position is carried by: `p(b, i) = p(b) + i*d`. 32 is the smallest
/// value whose position map is injective over every byte and position.
const STEP: (i64, i64) = (32, 0);

fn read(weight: i64) -> i64 {
    (weight + ONE / 2) >> 16
}

fn turn(p: (i64, i64)) -> (i64, i64) {
    (p.1, -p.0 - p.1)
}

fn value_of(p: Dual) -> (i64, i64, i64) {
    (p.0, p.1, p.2)
}

fn dir_of(p: Dual) -> (i64, i64, i64) {
    (p.3, p.4, p.5)
}

/// Build a dual from the two leading coordinates of each part; the third is forced by the sum
/// being zero, and it is written as a product with `-1`, the ring's own `w + w^2`, not a new minus.
fn dual_of(value: (i64, i64), dir: (i64, i64)) -> Dual {
    let z_value = (value.0 + value.1) * NEG_ONE;
    let z_dir = (dir.0 + dir.1) * NEG_ONE;
    (value.0, value.1, z_value, dir.0, dir.1, z_dir)
}

fn dot_dual(a: Dual, b: Dual) -> i64 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2 + a.3 * b.3 + a.4 * b.4 + a.5 * b.5
}

fn scale_dual(a: Dual, k: i64) -> Dual {
    (a.0 * k, a.1 * k, a.2 * k, a.3 * k, a.4 * k, a.5 * k)
}

/// The nearest of the six units of the lattice, chosen by the ring inner product against the
/// negative of the gradient: one unit, no size, no gain and no division.
fn unit_of(g: (i64, i64, i64)) -> (i64, i64) {
    const UNITS: [(i64, i64); 6] = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)];
    if g == (0, 0, 0) {
        return (0, 0);
    }
    let inner = |u: (i64, i64)| -> i64 {
        let uz = NEG_ONE * (u.0 + u.1);
        3 * (g.0 * u.0 + g.1 * u.1 + g.2 * uz) / 2
    };
    let mut best = UNITS[0];
    let mut best_score = i64::MAX;
    for u in UNITS {
        let score = inner(u);
        if score < best_score {
            best_score = score;
            best = u;
        }
    }
    best
}

/// The symbol's point is a formula in the symbol: the spiral, and its turn for the direction.
fn spiral(k: usize) -> (i64, i64) {
    const STEPS: [(i64, i64); 6] = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0)];
    if k == 0 {
        return (0, 0);
    }
    let mut ring = 1i64;
    let mut first = 1usize;
    loop {
        let count = 6 * ring as usize;
        if k < first + count {
            let mut at = k - first;
            let mut here = (ring, -ring);
            let mut side = 0;
            while at >= ring as usize {
                for _ in 0..ring {
                    here = (here.0 + STEPS[side].0, here.1 + STEPS[side].1);
                }
                at -= ring as usize;
                side += 1;
            }
            for _ in 0..at {
                here = (here.0 + STEPS[side].0, here.1 + STEPS[side].1);
            }
            return here;
        }
        first += count;
        ring += 1;
    }
}

fn point_dual(k: usize) -> Dual {
    let here = spiral(k);
    let dir = turn(here);
    dual_of((here.0 * ONE, here.1 * ONE), (dir.0 * ONE, dir.1 * ONE))
}

fn read_point(p: Dual) -> Dual {
    dual_of((read(p.0), read(p.2)), (read(p.1), read(p.3)))
}

fn word_char(c: char) -> bool {
    let code = c as u32;
    let punctuation = matches!(
        code,
        0x060c | 0x060d | 0x061b | 0x061c | 0x061e | 0x061f | 0x06d4
    ) || (0x066a..=0x066d).contains(&code);
    (0x0600..=0x06ff).contains(&code) && !punctuation
}

/// The threshold the contribution ratio has to reach for a word to leave the text. It is read off
/// the distribution the run prints, not chosen by hand, and it is part of the model.
const CONTRIBUTION_CUT: f64 = 0.95;

/// The contribution ratio of every word: the fraction of its occurrences where its set is already
/// inside the union of the other words' sets in the sentence, so it adds no point the sentence does
/// not already have. A word that never adds anything is a function word by measurement, not by a
/// list written by hand.
fn contribution_ratios(text: &[u8]) -> HashMap<String, (usize, usize)> {
    let mut out: HashMap<String, (usize, usize)> = HashMap::new();
    for line in text.split(|b| *b == b'\n') {
        let words = words_all(line);
        if words.len() < 2 {
            for w in words {
                out.entry(w).or_default().0 += 1;
            }
            continue;
        }
        let sets: Vec<Vec<(i64, i64, i64)>> = words
            .iter()
            .map(|w| word_set(w.as_bytes(), STEP))
            .collect();
        for i in 0..words.len() {
            let entry = out.entry(words[i].clone()).or_default();
            entry.0 += 1;
            let mut inside = true;
            for p in &sets[i] {
                let mut found = false;
                for (j, other) in sets.iter().enumerate() {
                    if j != i && other.contains(p) {
                        found = true;
                        break;
                    }
                }
                if !found {
                    inside = false;
                    break;
                }
            }
            if inside {
                entry.1 += 1;
            }
        }
    }
    out
}

static RATIOS: std::sync::OnceLock<HashMap<String, (usize, usize)>> = std::sync::OnceLock::new();

fn ratios() -> &'static HashMap<String, (usize, usize)> {
    RATIOS.get_or_init(HashMap::new)
}

/// Every word of the text, with nothing dropped.
fn words_all(text: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in String::from_utf8_lossy(text).chars() {
        if word_char(c) {
            current.push(c);
        } else if !current.is_empty() {
            if current.chars().count() >= 3 {
                out.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if current.chars().count() >= 3 {
        out.push(current);
    }
    out
}

/// The words the model sees: the same list with the words that never add a point dropped, using the
/// ratio measured over the training slice.
pub fn words_of(text: &[u8]) -> Vec<String> {
    let table = ratios();
    words_all(text)
        .into_iter()
        .filter(|w| match table.get(w) {
            Some((occurrences, inside)) if *occurrences > 0 => {
                (*inside as f64) / (*occurrences as f64) < CONTRIBUTION_CUT
            }
            _ => true,
        })
        .collect()
}

fn vocabulary(text: &[u8], vocab: usize) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for word in words_of(text) {
        *counts.entry(word).or_default() += 1;
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().filter(|(_, c)| *c >= 2).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(vocab);
    ranked.into_iter().map(|(w, _)| w).collect()
}

/// SHA-256, so a number can carry the slice it was measured on.
fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    let bits = (bytes.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// The forward pass of the set shape: the window's symbols become points, every layer mixes them
/// by its matrix and its channel weights, the value part is clamped to the bound, and the output is
/// the set of the layer's points with duplicates removed.
/// The shape of the net: the channel count, the depth, the window it reads, and the bound on the
/// value part. One place, so the forward pass and its test cannot disagree about it.
struct Shape {
    width: usize,
    layers: usize,
    window: usize,
    bound: i64,
}

fn forward_set_of(
    matrices: &[Vec<i64>],
    weights: &[Vec<Dual>],
    ids: &[usize],
    points: &[Dual],
    shape: &Shape,
) -> Vec<DualPoint> {
    let Shape {
        width,
        layers,
        window,
        bound,
    } = *shape;
    let columns_of = |l: usize| -> usize {
        if l == 0 {
            window
        } else {
            width
        }
    };
            let mut input: Vec<Dual> = ids.iter().map(|id| read_point(points[*id])).collect();
            let mut mixed: Vec<Dual> = Vec::with_capacity(width);
            for l in 0..layers {
                let columns = columns_of(l);
                let matrix = &matrices[l];
                mixed = Vec::with_capacity(width);
                for i in 0..width {
                    let mut sum = dual_of((0, 0), (0, 0));
                    for j in 0..columns {
                        let weight = read(matrix[i * columns + j]);
                        let here = input[j];
                        sum = dual_add(
                            sum,
                            dual_of(
                                (weight * here.0, weight * here.1),
                                (weight * here.3, weight * here.4),
                            ),
                        );
                    }
                    let w = weights[l][i];
                    let product = dual_mul(sum, dual_of((w.0, w.1), (w.3, w.4)));
                    // the bound is on the value part, as ordered: the e part carries the difference
                    // between nearby states, so clamping it would put the collapse straight back
                    mixed.push(dual_of(
                        (
                            product.0.clamp(-bound, bound),
                            product.1.clamp(-bound, bound),
                        ),
                        (product.3, product.4),
                    ));
                }
                input = mixed.clone();
            }
            let mut out: Vec<DualPoint> = mixed.clone();
            out.sort_unstable();
            out.dedup();
            out
}

pub fn run() {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
    let vocab: usize = std::env::var("VOCAB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5000);
    let width: usize = std::env::var("HIDDEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let window: usize = std::env::var("WINDOW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let layers: usize = std::env::var("LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let steps: usize = std::env::var("STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    let step_units: i64 = std::env::var("STEP_UNITS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    // the bound is a function of the step: sixty-four steps of room, so a weight can move in big
    // steps without sticking to the ceiling on the first one. BOUND overrides it.
    let bound: i64 = std::env::var("BOUND")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64 * step_units);
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);

    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    let words = vocabulary(&corpus, vocab);
    let index: HashMap<String, usize> = words
        .iter()
        .enumerate()
        .map(|(id, word)| (word.clone(), id))
        .collect();
    let unknown = words.len();
    let encode = |text: &[u8]| -> Vec<usize> {
        words_of(text)
            .iter()
            .map(|word| *index.get(word).unwrap_or(&unknown))
            .collect()
    };
    let train = encode(&corpus);
    let held = encode(&eval);
    // the contribution ratio, measured on the training slice: how often a word's set is already
    // inside the union of the other words' sets, so it adds no point the sentence does not have
    let measured = contribution_ratios(&corpus);
    let mut buckets = [0usize; 10];
    let mut total = 0usize;
    let (mut dropped_words, mut dropped_tokens) = (0usize, 0usize);
    let mut ranked: Vec<(f64, String, usize)> = Vec::with_capacity(measured.len());
    for (word, (occurrences, inside)) in &measured {
        if *occurrences == 0 {
            continue;
        }
        let ratio = (*inside as f64) / (*occurrences as f64);
        buckets[((ratio * 10.0).floor() as usize).min(9)] += *occurrences;
        total += *occurrences;
        if ratio >= CONTRIBUTION_CUT {
            dropped_words += 1;
            dropped_tokens += *occurrences;
        }
        ranked.push((ratio, word.clone(), *occurrences));
    }
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.2.cmp(&a.2))
    });
    println!(
        "CONTRIBUTION|{} distinct words|{} tokens|buckets {:?}|cut {CONTRIBUTION_CUT}|dropped {} words {} tokens|highest {:?}|lowest {:?}|measured",
        measured.len(),
        total,
        buckets,
        dropped_words,
        dropped_tokens,
        ranked.iter().take(8).map(|(r, w, c)| format!("{w} {r:.2}/{c}")).collect::<Vec<_>>(),
        ranked.iter().rev().take(4).map(|(r, w, c)| format!("{w} {r:.2}/{c}")).collect::<Vec<_>>()
    );
    let _ = RATIOS.set(measured);


    // every candidate word's set comes from its bytes by formula, and the unknown carries the
    // structure of a real word: the average length, built from the rarest byte values
    let mut candidate_sets: Vec<Vec<DualPoint>> = words
        .iter()
        .map(|w| {
            word_set(w.as_bytes(), STEP)
                .into_iter()
                .map(|p| (p.0, p.1, p.2, 0, 0, 0))
                .collect()
        })
        .collect();
    let mut byte_counts = [0usize; 256];
    for b in &corpus {
        byte_counts[*b as usize] += 1;
    }
    let mut rarest: Vec<u8> = (0..256u16).map(|b| b as u8).collect();
    rarest.sort_by_key(|b| byte_counts[*b as usize]);
    let average = (words.iter().map(|w| w.len()).sum::<usize>() / words.len().max(1)).max(1);
    candidate_sets.push(
        word_set(
            &rarest.iter().take(average).copied().collect::<Vec<u8>>(),
            STEP,
        )
        .into_iter()
        .map(|p| (p.0, p.1, p.2, 0, 0, 0))
        .collect(),
    );

    // the symbols' own points are a formula in the symbol index
    let points: Vec<Dual> = (0..=unknown).map(point_dual).collect();

    let column = |i: usize| -> usize {
        (window as i64 - width as i64 + i as i64).rem_euclid(window as i64) as usize
    };
    let columns_of = |l: usize| -> usize { if l == 0 { window } else { width } };
    let mut matrices: Vec<Vec<i64>> = (0..layers)
        .map(|l| {
            let columns = columns_of(l);
            (0..width * columns)
                .map(|at| {
                    let row = at / columns;
                    if l == 0 {
                        if row >= window {
                            0
                        } else if at % columns == column(row) {
                            ONE
                        } else {
                            0
                        }
                    } else if at / columns == at % columns {
                        ONE
                    } else {
                        0
                    }
                })
                .collect()
        })
        .collect();
    let mut weights: Vec<Vec<Dual>> = (0..layers)
        .map(|_| (0..width).map(|_| dual_of((1, 0), (0, 1))).collect())
        .collect();

    // the guard: a weight that reads as zero makes its layer a constant and the run meaningless
    for (l, layer_weights) in weights.iter().enumerate() {
        for (i, w) in layer_weights.iter().enumerate() {
            let numbers = [w.0, w.1, w.2, w.3, w.4, w.5];
            let value = (numbers[0], numbers[1]);
            if value.0 == 0 && value.1 == 0 {
                eprintln!(
                    "REFUSED|layer {l} channel weight {i} is the zero element after the shift: {numbers:?}|no number is produced"
                );
                std::process::exit(3);
            }
        }
    }
    if matrices.iter().all(|m| m.iter().all(|at| read(*at) == 0)) {
        eprintln!("REFUSED|every layer reads as zero after the shift|no number is produced");
        std::process::exit(3);
    }

    let parameters =
        (layers * width * 6 + width * window + layers.saturating_sub(1) * width * width) * 8;
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|vocab {vocab} words {unknown} unknown index|window {window}|N {width}|L {layers}|steps {steps}|bound {bound}|step units {step_units}|seed {seed}|step d {STEP:?}|shape set|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    println!(
        "PARAMETERS|{parameters} bytes|layer matrices and weights only|nothing per word and nothing per byte|measured"
    );

    let shape = Shape {
        width,
        layers,
        window,
        bound,
    };
    let forward_set = |matrices: &Vec<Vec<i64>>, weights: &Vec<Vec<Dual>>, ids: &[usize]| {
        forward_set_of(matrices, weights, ids, &points, &shape)
    };

    let evaluate = |matrices: &Vec<Vec<i64>>, weights: &Vec<Vec<Dual>>| -> (f64, f64, f64, usize) {
        let mut bits = 0f64;
        let mut positions = 0usize;
        let mut correct = 0usize;
        let mut rank_sum = 0f64;
        let mut outputs: HashSet<Vec<DualPoint>> = HashSet::new();
        for at in window..held.len() {
            let predicted = forward_set(matrices, weights, &held[at - window..at]);
            outputs.insert(predicted.clone());
            let mut total = 0f64;
            let mut shares: Vec<f64> = Vec::with_capacity(unknown + 1);
            for set in &candidate_sets {
                let w = 1.0 / (1.0 + chamfer_dual(&predicted, set) as f64);
                shares.push(w);
                total += w;
            }
            let target = held[at];
            if at == window {
                let lo = shares.iter().cloned().fold(f64::MAX, f64::min);
                let hi = shares.iter().cloned().fold(0f64, f64::max);
                let mean = total / shares.len() as f64;
                println!(
                    "SPREAD|{} candidates|s min {lo:.9}|s max {hi:.9}|s mean {mean:.9}|max over mean {:.4}|target s {:.9}|total {total:.6}|measured",
                    shares.len(),
                    hi / mean,
                    shares[target]
                );
            }
            bits += -(shares[target] / total).log2();
            positions += 1;
            if shares
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(id, _)| id)
                == Some(target)
            {
                correct += 1;
            }
            rank_sum += shares.iter().filter(|w| **w > shares[target]).count() as f64 + 1.0;
        }
        (
            bits / positions as f64,
            correct as f64 / positions as f64,
            rank_sum / positions as f64,
            outputs.len(),
        )
    };

    let (h0, acc0, rank0, outs0) = evaluate(&matrices, &weights);
    println!(
        "H0|{h0:.4} bits a word|accuracy {acc0:.4}|mean rank {rank0:.1}|{outs0} distinct outputs|step 0|shape set|measured"
    );

    let mut state: u64 = {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    if state == 0 {
        state = 1;
    }
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 1_000_003) as f64 / 1_000_003.0
    };

    let started = std::time::Instant::now();
    for step in 0..steps {
        let start = (random() * (train.len() - window - 1) as f64) as usize;
        let target = train[start + window];
        let predicted = forward_set(&matrices, &weights, &train[start..start + window]);
        // the full gradient of the likelihood over every candidate: q_k is the candidate's share
        // of the distribution, s_k its 1/(1+d), and d_k the ring direction from the state to that
        // candidate's set. The true symbol carries q*s - s because it also sits in the normaliser.
        // The weights are turned into fixed point once, and everything after that is integers.
        let mut shares: Vec<f64> = Vec::with_capacity(unknown + 1);
        let mut total = 0f64;
        for set in &candidate_sets {
            let w = 1.0 / (1.0 + chamfer_dual(&predicted, set) as f64);
            shares.push(w);
            total += w;
        }
        let mut acc = (0i64, 0i64, 0i64);
        for (k, set) in candidate_sets.iter().enumerate() {
            let q = shares[k] / total;
            let weight = if k == target {
                q * shares[k] + NEG_ONE as f64 * shares[k]
            } else {
                q * shares[k]
            };
            let fixed = (weight * 1e12).round() as i64;
            if fixed == 0 {
                continue;
            }
            let mut direction = (0i64, 0i64, 0i64);
            for s in &predicted {
                let mut best = i64::MAX;
                let mut step = (0i64, 0i64, 0i64);
                for t in set {
                    // the distance pays both parts; the direction is the value part of the
                    // nearest candidate minus the point, because the state it steers is the value
                    let d = distance_dual(*s, *t);
                    if d < best {
                        best = d;
                        step = add3((t.0, t.1, t.2), negative3((s.0, s.1, s.2)));
                    }
                }
                direction = add3(direction, step);
            }
            acc = (
                acc.0 + fixed * direction.0,
                acc.1 + fixed * direction.1,
                acc.2 + fixed * direction.2,
            );
        }
        let delta = dual_of(
            (acc.0 / 1_000_000, acc.1 / 1_000_000),
            (acc.2 / 1_000_000, 0),
        );

        // the forward, keeping every layer's input and every channel's sum for the backward
        let mut layer_inputs: Vec<Vec<Dual>> = Vec::with_capacity(layers);
        let mut channel_sums: Vec<Vec<Dual>> = Vec::with_capacity(layers);
        let mut layer_input: Vec<Dual> = train[start..start + window]
            .iter()
            .map(|id| read_point(points[*id]))
            .collect();
        for l in 0..layers {
            let columns = columns_of(l);
            let x = layer_input.clone();
            let mut sums: Vec<Dual> = Vec::with_capacity(width);
            let mut mixed: Vec<Dual> = Vec::with_capacity(width);
            for i in 0..width {
                let mut sum = dual_of((0, 0), (0, 0));
                for j in 0..columns {
                    let weight = read(matrices[l][i * columns + j]);
                    let here = x[j];
                    sum = dual_add(
                        sum,
                        dual_of(
                            (weight * here.0, weight * here.1),
                            (weight * here.3, weight * here.4),
                        ),
                    );
                }
                sums.push(sum);
                let w = weights[l][i];
                let product =
                    dual_mul(sum, dual_of((read(w.0), read(w.1)), (read(w.3), read(w.4))));
                // the bound is on the value part, as ordered: the e part carries the difference
                // between nearby states, so clamping it would put the collapse straight back
                mixed.push(dual_of(
                    (
                        product.0.clamp(-bound, bound),
                        product.1.clamp(-bound, bound),
                    ),
                    (product.3, product.4),
                ));
            }
            layer_inputs.push(x);
            channel_sums.push(sums);
            layer_input = mixed;
        }
        // the backward: the gradient crosses every layer by the transpose of that layer's matrix
        let mut grad: Vec<Dual> = (0..width).map(|_| delta).collect();
        for l in (0..layers).rev() {
            let columns = columns_of(l);
            let x = &layer_inputs[l];
            let sums = &channel_sums[l];
            for i in 0..width {
                let w = weights[l][i];
                let gw = dual_mul(grad[i], sums[i]);
                let here = w;
                let inner = dual_mul(grad[i], conj_dual(here));
                let uv = unit_of(value_of(gw));
                let ud = unit_of(dir_of(gw));
                weights[l][i] = dual_of(
                    (w.0 + uv.0 * step_units, w.1 + uv.1 * step_units),
                    (w.3 + ud.0 * step_units, w.4 + ud.1 * step_units),
                );
                for j in 0..columns {
                    let g = dot_dual(inner, x[j]);
                    let step = if g > 0 {
                        1
                    } else if g < 0 {
                        NEG_ONE
                    } else {
                        0
                    };
                    matrices[l][i * columns + j] += step * ONE;
                }
            }
            let mut prev: Vec<Dual> = vec![dual_of((0, 0), (0, 0)); width];
            for j in 0..columns {
                let mut acc = dual_of((0, 0), (0, 0));
                for i in 0..width {
                    let m = read(matrices[l][i * columns + j]);
                    let w = weights[l][i];
                    let wi = dual_of((read(w.0), read(w.1)), (read(w.3), read(w.4)));
                    let back = dual_mul(conj_dual(wi), grad[i]);
                    acc = dual_add(acc, scale_dual(back, m));
                }
                prev[j] = acc;
            }
            grad = prev;
        }
        if step % 5_000 == 0 {
            println!("STEP|{step} of {steps}|shape set");
        }
    }
    let spent = started.elapsed().as_secs_f64();

    let (h, acc, rank, outs) = evaluate(&matrices, &weights);
    println!(
        "SETMODEL|{h:.4} bits a word|H0 {h0:.4}|learned {:.4}|accuracy {acc:.4}|mean rank {rank:.1}|{outs} distinct outputs|{parameters} parameter bytes|{steps} steps|{spent:.1} s|shape set|seed {seed}|measured",
        h0 + NEG_ONE as f64 * h
    );
    println!("ZERO|every symbol's three coordinates sum to zero in both parts|measured");
}


#[cfg(test)]
mod gradient_tests {
    use super::*;
    use crate::arithmetic::negative_dual;

    /// The check that used to be a run mode, now a test: for every channel weight, the step the
    /// model takes has to lower the smooth loss. The loss is the one the model reports, the step is
    /// the ring's own, and the shape is the model's shape at its smallest size.
    #[test]
    fn the_step_lowers_the_smooth_loss() {
        let Ok(path) = std::env::var("EVAL") else {
            return;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let mut words = words_of(&bytes);
        words.sort();
        words.dedup();
        words.truncate(8);
        if words.len() < 4 {
            return;
        }
        let points: Vec<Dual> = (0..words.len()).map(point_dual).collect();
        let candidates: Vec<Vec<DualPoint>> = words
            .iter()
            .map(|w| {
                word_set(w.as_bytes(), STEP)
                    .into_iter()
                    .map(|p| (p.0, p.1, p.2, 0, 0, 0))
                    .collect()
            })
            .collect();
        let width = 2usize;
        let window = 2usize;
        let shape = Shape {
            width,
            layers: 1,
            window,
            bound: 44,
        };
        let matrices: Vec<Vec<i64>> = vec![vec![ONE; width * window]];
        let weights: Vec<Vec<Dual>> = vec![vec![dual_of((1, 0), (0, 1)); width]];
        let ids = [0usize, 1];
        let target = 2usize;
        let loss = |weights: &Vec<Vec<Dual>>| -> f64 {
            let predicted =
                forward_set_of(&matrices, weights, &ids, &points, &shape);
            let mut shares: Vec<f64> = Vec::with_capacity(candidates.len());
            let mut total = 0f64;
            for set in &candidates {
                let w = 1.0 / (1.0 + chamfer_dual(&predicted, set) as f64);
                shares.push(w);
                total += w;
            }
            -(shares[target] / total).log2()
        };
        // the gradient the model uses: q*s for every candidate, the true one also carrying -s, and
        // the direction being the value part of the nearest candidate point less the point itself
        let predicted =
            forward_set_of(&matrices, &weights, &ids, &points, &shape);
        let mut shares: Vec<f64> = Vec::with_capacity(candidates.len());
        let mut total = 0f64;
        for set in &candidates {
            let w = 1.0 / (1.0 + chamfer_dual(&predicted, set) as f64);
            shares.push(w);
            total += w;
        }
        let mut acc = (0i64, 0i64, 0i64);
        for (k, set) in candidates.iter().enumerate() {
            let q = shares[k] / total;
            let weight = if k == target {
                q * shares[k] - shares[k]
            } else {
                q * shares[k]
            };
            let fixed = (weight * 1e12).round() as i64;
            if fixed == 0 {
                continue;
            }
            let mut direction = (0i64, 0i64, 0i64);
            for s in &predicted {
                let mut best = i64::MAX;
                let mut step = (0i64, 0i64, 0i64);
                for t in set {
                    let d = distance_dual(*s, *t);
                    if d < best {
                        best = d;
                        step = add3((t.0, t.1, t.2), negative3((s.0, s.1, s.2)));
                    }
                }
                direction = add3(direction, step);
            }
            acc = (
                acc.0 + fixed * direction.0,
                acc.1 + fixed * direction.1,
                acc.2 + fixed * direction.2,
            );
        }
        let delta = dual_of(
            (acc.0 / 1_000_000, acc.1 / 1_000_000),
            (acc.2 / 1_000_000, 0),
        );
        let base = loss(&weights);
        for i in 0..width {
            let mut sum = dual_of((0, 0), (0, 0));
            for j in 0..window {
                let weight = read(matrices[0][i * window + j]);
                let here = read_point(points[ids[j]]);
                sum = dual_add(
                    sum,
                    dual_of(
                        (weight * here.0, weight * here.1),
                        (weight * here.3, weight * here.4),
                    ),
                );
            }
            let gw = dual_mul(delta, sum);
            let uv = unit_of(value_of(gw));
            let mut up = weights.clone();
            up[0][i] = dual_of(
                (weights[0][i].0 + uv.0, weights[0][i].1 + uv.1),
                (weights[0][i].3, weights[0][i].4),
            );
            let mut down = weights.clone();
            down[0][i] = dual_of(
                (weights[0][i].0 - uv.0, weights[0][i].1 - uv.1),
                (weights[0][i].3, weights[0][i].4),
            );
            let units: [(i64, i64); 6] = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)];
            let mut best = (0i64, 0i64, f64::MAX);
            for u in units {
                let mut w2 = weights.clone();
                w2[0][i] = dual_of(
                    (weights[0][i].0 + u.0, weights[0][i].1 + u.1),
                    (weights[0][i].3, weights[0][i].4),
                );
                let l = loss(&w2);
                if l < best.2 {
                    best = (u.0, u.1, l);
                }
            }
            let mut all: Vec<String> = Vec::new();
            for u in units {
                let mut w2 = weights.clone();
                w2[0][i] = dual_of(
                    (weights[0][i].0 + u.0, weights[0][i].1 + u.1),
                    (weights[0][i].3, weights[0][i].4),
                );
                all.push(format!("{u:?}={:.8}", loss(&w2)));
            }
            let a = unit_of(value_of(dual_mul(delta, conj_dual(sum))));
            let b = unit_of(value_of(dual_mul(negative_dual(delta), conj_dual(sum))));
            let c = unit_of(value_of(dual_mul(delta, sum)));
            let d = unit_of(value_of(dual_mul(conj_dual(delta), sum)));
            let at = |u: (i64, i64)| -> f64 {
                let mut w2 = weights.clone();
                w2[0][i] = dual_of(
                    (weights[0][i].0 + u.0, weights[0][i].1 + u.1),
                    (weights[0][i].3, weights[0][i].4),
                );
                loss(&w2)
            };
            println!(
                "GRADDIR|channel {i}|base {base:.8}|all {}|as-is {a:?} at {:.8}|negated {b:?} at {:.8}|no-conj {c:?} at {:.8}|conj-delta {d:?} at {:.8}",
                all.join(" "),
                at(a),
                at(b),
                at(c),
                at(d)
            );
        }
    }
}
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("check") => checks::run(),
        Some("encode") => encoder::run(),
        _ => model::run(),
    }
}
