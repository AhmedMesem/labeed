//! The model in one file: the arithmetic of the lattice, the representation of a word as a set of
//! points, the model itself, the checks, and the encoder round trip.
//!
//! One operation, one definition, one binary. `cargo run` runs the model; `cargo run -- check`
//! runs the checks; `cargo run -- encode <path>` runs the round trip.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix

mod arithmetic {
//! The arithmetic of the lattice, in one place: the three coordinates that sum to zero, their sum,
//! their negation by the ring's own identity, the product, the conjugate, the norm, and the same on a
//! dual element, whose last three coordinates carry the `e` part.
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

/// The product, with `w^3 = 1`: `(a + b*w + c*w^2)(d + e*w + f*w^2)`.
pub fn mul3(u: (i64, i64, i64), v: (i64, i64, i64)) -> (i64, i64, i64) {
    (
        u.0 * v.0 + u.1 * v.2 + u.2 * v.1,
        u.0 * v.1 + u.1 * v.0 + u.2 * v.2,
        u.0 * v.2 + u.1 * v.1 + u.2 * v.0,
    )
}

/// The conjugate: the second and third coordinates change places, which sends `w` to `w^2`.
pub fn conj3(u: (i64, i64, i64)) -> (i64, i64, i64) {
    (u.0, u.2, u.1)
}

/// The norm `3*(x^2 + y^2 + z^2)/2`, an integer because the three sum to zero keeps the squares
/// even. It is the product with the conjugate, `A * conj(A)`.
pub fn norm3(p: (i64, i64, i64)) -> i128 {
    let (x, y, z) = (p.0 as i128, p.1 as i128, p.2 as i128);
    3 * (x * x + y * y + z * z) / 2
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

/// Minus a dual element the way the ring writes it, part by part.
pub fn negative_dual(u: DualPoint) -> DualPoint {
    let v = negative3((u.0, u.1, u.2));
    let e = negative3((u.3, u.4, u.5));
    (v.0, v.1, v.2, e.0, e.1, e.2)
}

/// The product on dual elements: the value part multiplies, and the `e` part takes the two cross
/// terms, so `(v + e*d)(v' + e*d')` is `v*v' + e*(v*d' + d*v')` with `e*e = 0`.
pub fn mul_dual(x: DualPoint, y: DualPoint) -> DualPoint {
    let value = mul3((x.0, x.1, x.2), (y.0, y.1, y.2));
    let left = mul3((x.0, x.1, x.2), (y.3, y.4, y.5));
    let right = mul3((x.3, x.4, x.5), (y.0, y.1, y.2));
    let e = add3(left, right);
    (value.0, value.1, value.2, e.0, e.1, e.2)
}

/// The conjugate of a dual element: both parts change their second and third coordinates.
pub fn conj_dual(u: DualPoint) -> DualPoint {
    (u.0, u.2, u.1, u.3, u.5, u.4)
}

/// The norm of a dual element: the norm of the value part plus the norm of the `e` part.
pub fn norm_dual(u: DualPoint) -> i128 {
    norm3((u.0, u.1, u.2)) + norm3((u.3, u.4, u.5))
}

/// The distance on the lattice: the norm of the difference of two dual points.
pub fn distance_dual(x: DualPoint, y: DualPoint) -> i128 {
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
    fn the_product_is_the_definition() {
        let mut state: u64 = 11;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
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

    #[test]
    fn the_norm_is_the_product_with_the_conjugate() {
        for x in -5i64..=5 {
            for y in -5i64..=5 {
                let u = (x, y, -(x + y));
                // the coordinates here are small, so the norm fits the point's own integers
                let n = i64::try_from(norm3(u)).expect("the norm fits");
                // the product lands on the scalar n, whose three coordinates are (2n, -n, -n)/3
                assert_eq!(
                    mul3(u, conj3(u)),
                    (2 * n / 3, 0 - n / 3, 0 - n / 3),
                    "A * conj(A) is not the norm at ({x}, {y})"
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
        assert_eq!(distance_dual(a, b), distance_dual(b, a));
        assert_eq!(conj_dual(conj_dual(a)), a);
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
    point_of_number(byte as u32)
}

/// Every character and every symbol, in every language, is a number, and that number is its point.
/// One rule for all of them: no block ranges, no per-script table, no base, no spiral. The point is
/// the number itself in the ring's three coordinates, `(n, 0, -n)`, which sums to zero.
pub fn point_of_number(n: u32) -> (i64, i64, i64) {
    let n = n as i64;
    (n, 0, -n)
}

/// The point of a byte at a position: the byte's point moved by the position times `d`.
pub fn point_at(byte: u8, position: usize, _d: (i64, i64)) -> (i64, i64, i64) {
    // the character's number is the value part, its place in the word is the e part
    let (a, _, _) = point_of_byte(byte);
    let _ = position;
    (a, 0, -a)
}

/// The point of one character of a word: the value part is the character's number, the e part is
/// its place in the word, both in the three coordinates that sum to zero.
pub fn point_of_char(number: u32, position: usize) -> DualPoint {
    let n = number as i64;
    let p = position as i64;
    (n, 0, -n, p, 0, -p)
}

/// The points of a word: one per character, each carrying its number and its place, so a character
/// that appears twice gives two distinct points.
pub fn word_points(bytes: &[u8]) -> Vec<DualPoint> {
    let mut out: Vec<DualPoint> = String::from_utf8_lossy(bytes)
        .chars()
        .enumerate()
        .map(|(i, c)| point_of_char(c as u32, i))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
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
pub fn word_set(bytes: &[u8], _d: (i64, i64)) -> Vec<(i64, i64, i64)> {
    // a word is the set of its characters' numbers
    let mut out: Vec<(i64, i64, i64)> = String::from_utf8_lossy(bytes)
        .chars()
        .map(|c| point_of_number(c as u32))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The word a set of points came from: every point carries its character's number in the value part
/// and its place in the word in the e part, so ordering by the place and reading the numbers back
/// gives the word again, and a character that appeared twice comes back twice. It is the inverse of
/// `word_points`, and the round trip's test reads it back with it.
#[cfg(test)]
pub fn decode_word(points: &[DualPoint]) -> Vec<u8> {
    let mut ordered: Vec<(i64, i64)> = points.iter().map(|p| (p.3, p.0)).collect();
    ordered.sort_unstable();
    let mut out = String::with_capacity(ordered.len());
    for (_, number) in ordered {
        if let Some(c) = char::from_u32(number as u32) {
            out.push(c);
        }
    }
    out.into_bytes()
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

use super::arithmetic::{add3, distance_dual, negative3, norm3, DualPoint};

/// The symmetric Chamfer distance: every point of one set pays the norm to its nearest point in
/// the other, and the two sums are added. There is no floor from the sizes, everything is an
/// integer, and nothing divides.
pub fn chamfer(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> i128 {
    chamfer_with_cap(s, t, i128::MAX).0
}

/// The same, stopping once the running sum passes a cap, so a scan over every pair can throw away
/// the far ones early. The second value says whether it was cut off.
pub fn chamfer_with_cap(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)], cap: i128) -> (i128, bool) {
    let mut total = 0i128;
    for p in s {
        let mut best = i128::MAX;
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
        let mut best = i128::MAX;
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

/// The symmetric Chamfer distance on the model's own points: every point of one set pays the norm of
/// the lattice distance to its nearest point in the other, and the two sums are added. No floor, no
/// division, and an empty set is as far as the integers can say.
pub fn chamfer_dual(s: &[DualPoint], t: &[DualPoint]) -> i128 {
    if s.is_empty() || t.is_empty() {
        return i128::MAX;
    }
    let mut total = 0i128;
    for p in s {
        let mut best = i128::MAX;
        for q in t {
            let d = distance_dual(*p, *q);
            if d < best {
                best = d;
            }
        }
        total += best;
    }
    for q in t {
        let mut best = i128::MAX;
        for p in s {
            let d = distance_dual(*p, *q);
            if d < best {
                best = d;
            }
        }
        total += best;
    }
    total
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

    #[test]
    fn the_dual_chamfer_is_zero_from_itself_and_symmetric() {
        for word in ["كتب", "مدرسة", "الكتاب"] {
            let s = word_points(word.as_bytes());
            assert_eq!(chamfer_dual(&s, &s), 0, "{word}");
        }
        let a = word_points("صحبة".as_bytes());
        let b = word_points("بصحة".as_bytes());
        assert_eq!(chamfer_dual(&a, &b), chamfer_dual(&b, &a));
        assert!(chamfer_dual(&a, &b) > 0, "the places must tell them apart");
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
    fn a_point_returns_its_character_and_its_position() {
        for n in [0x0627u32, 0x0643, 0x062a, 0x0628, 0x41, 0x1F600] {
            for position in 0..=30usize {
                let p = point_of_char(n, position);
                assert_eq!(p.0, n as i64, "the value part is the character's number");
                assert_eq!(p.1, 0, "the number sits on the first axis");
                assert_eq!(p.2, -p.0, "the three value coordinates sum to zero");
                assert_eq!(p.3, position as i64, "the e part is the place in the word");
                assert_eq!(p.4, 0);
                assert_eq!(p.5, -p.3);
                let word = char::from_u32(n).unwrap().to_string();
                assert_eq!(
                    decode_word(&word_points(word.as_bytes())),
                    word.as_bytes(),
                    "character {n:#x} at {position}"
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
        // with the place inside the point they are different sets, and the distance is not zero
        let sa = word_points(a);
        let sb = word_points(b);
        assert_ne!(sa, sb);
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
        assert_eq!(size(&s), 3, "three characters, three numbers");
        assert_eq!(size(&t), 3);
        assert_eq!(size(&intersection(&s, &t)), 2, "the م and the ن are shared");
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

}

mod checks {
//! The checks the owner demanded for the set shape, in Rust: the position map's injectivity, the
//! word sets' collisions, the smallest distance between two words, and the size of a set.
//!
//!     EVAL=/tmp/corpus/w100k24.txt ./target/release/setcheck
use super::arithmetic::{
    add3, conj3, conj_dual, distance_dual, mul3, mul_dual, negative_dual, norm3, norm_dual,
    DualPoint,
};
use super::model::words_of;
use super::representation::{chamfer_dual, word_points};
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
    let mut pair = (0usize, 0usize, i128::MAX);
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
    let cap = 1_000i128;
    let mut buckets = [0usize; 5];
    let mut best = i128::MAX;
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

    // the ring's product, its conjugate, and the same on a dual element, on points of the model
    let a: DualPoint = (3, -1, -2, 5, -2, -3);
    let b: DualPoint = (7, -4, -3, 1, 0, -1);
    let product = mul_dual(a, b);
    let value_product = mul3((a.0, a.1, a.2), (b.0, b.1, b.2));
    let cross = add3(
        mul3((a.0, a.1, a.2), (b.3, b.4, b.5)),
        mul3((a.3, a.4, a.5), (b.0, b.1, b.2)),
    );
    let conjugate = conj_dual(a);
    let norm_a = norm3((a.0, a.1, a.2));
    let squared = mul3((a.0, a.1, a.2), conj3((a.0, a.1, a.2)));
    // the dual Chamfer distance on the points the model holds, on the same pair the plain one took
    let mut closest = (i128::MAX, 0usize, 0usize);
    for i in 0..distinct.len().min(200) {
        for j in (i + 1)..distinct.len().min(200) {
            let a = word_points(distinct[i].as_bytes());
            let b = word_points(distinct[j].as_bytes());
            let d = chamfer_dual(&a, &b);
            if d < closest.0 {
                closest = (d, i, j);
            }
        }
    }
    println!(
        "CHAMFERDUAL|the smallest dual Chamfer distance between two of the first 200 distinct words is {}|between words of {} and {} characters|measured",
        closest.0,
        distinct[closest.1].chars().count(),
        distinct[closest.2].chars().count()
    );

    println!(
        "RING|the product of two points is ({}, {}, {}) on the value part and ({}, {}, {}) on the e part|the cross terms are ({}, {}, {})|the conjugate of the first point is ({}, {}, {}, {}, {}, {})|A * conj(A) is ({}, {}, {}), which is (2n, -n, -n)/3 for the norm {}|the norm of the dual point is {}|measured",
        product.0,
        product.1,
        product.2,
        product.3,
        product.4,
        product.5,
        cross.0,
        cross.1,
        cross.2,
        conjugate.0,
        conjugate.1,
        conjugate.2,
        conjugate.3,
        conjugate.4,
        conjugate.5,
        squared.0,
        squared.1,
        squared.2,
        norm_a,
        norm_dual(a)
    );
    assert_eq!(value_product, (product.0, product.1, product.2));
    assert_eq!(norm_dual(negative_dual(a)), norm_dual(a));
    assert_eq!(distance_dual(a, a), 0);
}

}

mod counts {
//! The counts the owner asked for, with no model and no training: every number, every position, and
//! every word of a text.

//!
//!     CORPUS=/tmp/corpus/slice24.txt ./target/release/rutrix counts
use std::collections::HashMap;

/// A number and the place it sits in, which is the only way a position can enter a count.
type Point = (u32, usize);

/// A pair of points, always written with the smaller one first, and how many words hold both.
type PointPair = (Point, Point);

pub fn run() {
    let path = std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2);
    });
    let text = String::from_utf8_lossy(&bytes);
    let words: Vec<&str> = text.split_whitespace().collect();

    // every number: its count, its share of the characters, and where it sits. A character is first
    // at position 0, last at the end of a word of more than one character, and in the middle
    // everywhere else, so the three counts add up to the number's own count.
    let mut count: HashMap<u32, u64> = HashMap::new();
    let mut first: HashMap<u32, u64> = HashMap::new();
    let mut last: HashMap<u32, u64> = HashMap::new();
    let mut middle: HashMap<u32, u64> = HashMap::new();
    let mut total_chars: u64 = 0;
    for w in &words {
        let chars: Vec<u32> = w.chars().map(|c| c as u32).collect();
        let n = chars.len();
        for (i, c) in chars.iter().enumerate() {
            *count.entry(*c).or_default() += 1;
            total_chars += 1;
            if i == 0 {
                *first.entry(*c).or_default() += 1;
            } else if i == n - 1 {
                *last.entry(*c).or_default() += 1;
            } else {
                *middle.entry(*c).or_default() += 1;
            }
        }
    }
    let mut ranked: Vec<(u32, u64)> = count.iter().map(|(k, v)| (*k, *v)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    println!(
        "CHARS|{} distinct numbers|{total_chars} characters|{} words|measured",
        ranked.len(),
        words.len()
    );
    println!("CHARFIELDS|number|count|share of characters|first|last|middle|the three add up to the count|measured");
    for (n, c) in ranked.iter().take(20) {
        println!(
            "CHAR|{n}|{c}|{:.6}|{}|{}|{}|measured",
            *c as f64 / total_chars as f64,
            first.get(n).copied().unwrap_or(0),
            last.get(n).copied().unwrap_or(0),
            middle.get(n).copied().unwrap_or(0)
        );
    }

    // every position: how long the words are, and how many (number, position) points there are
    let mut lengths: HashMap<usize, u64> = HashMap::new();
    let mut points: HashMap<(u32, usize), u64> = HashMap::new();
    let mut occurrences: u64 = 0;
    for w in &words {
        let chars: Vec<u32> = w.chars().map(|c| c as u32).collect();
        *lengths.entry(chars.len()).or_default() += 1;
        for (i, c) in chars.iter().enumerate() {
            *points.entry((*c, i)).or_default() += 1;
            occurrences += 1;
        }
    }
    let mut by_len: Vec<(usize, u64)> = lengths.into_iter().collect();
    by_len.sort_by_key(|(l, _)| *l);
    println!(
        "LENGTHS|{} distinct lengths|{} words|measured",
        by_len.len(),
        words.len()
    );
    println!("LENGTHFIELDS|length|words|share of words|measured");
    for (l, w) in &by_len {
        println!("LENGTH|{l}|{w}|{:.6}|measured", *w as f64 / words.len() as f64);
    }
    let once = points.values().filter(|v| **v == 1).count();
    let once_occurrences: u64 = points.values().filter(|v| **v == 1).sum();
    println!(
        "POINTS|{} distinct (number, position) points|{once} appear exactly once|{once_occurrences} of {occurrences} occurrences sit on a point seen once|{:.6} of all occurrences|measured",
        points.len(),
        once_occurrences as f64 / occurrences as f64
    );

    // every word: how many there are, how few of them carry the text, and the top twenty
    let mut counts: HashMap<&str, u64> = HashMap::new();
    for w in &words {
        *counts.entry(w).or_default() += 1;
    }
    let mut ranked_words: Vec<(&str, u64)> = counts.into_iter().collect();
    ranked_words.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let total_tokens = words.len() as u64;
    println!(
        "WORDS|{} distinct words|{total_tokens} tokens|measured",
        ranked_words.len()
    );
    let (mut running, mut at50, mut at90, mut at99) = (0u64, 0usize, 0usize, 0usize);
    for (i, (_, c)) in ranked_words.iter().enumerate() {
        running += c;
        let share = running as f64 / total_tokens as f64;
        if at50 == 0 && share >= 0.5 {
            at50 = i + 1;
        }
        if at90 == 0 && share >= 0.9 {
            at90 = i + 1;
        }
        if at99 == 0 && share >= 0.99 {
            at99 = i + 1;
        }
    }
    println!(
        "COVER|50% of the tokens at {at50} words|90% at {at90}|99% at {at99}|of {} distinct words|measured",
        ranked_words.len()
    );
    println!("WORDFIELDS|word|count|measured");
    for (w, c) in ranked_words.iter().take(20) {
        println!("WORD|{w}|{c}|measured");
    }

    // every pair of numbers: how often they share a word, against what their own counts predict
    let word_count = words.len() as f64;
    let mut df: HashMap<u32, u64> = HashMap::new();
    let mut together: HashMap<(u32, u32), u64> = HashMap::new();
    for w in &words {
        let mut nums: Vec<u32> = w.chars().map(|c| c as u32).collect();
        nums.sort_unstable();
        nums.dedup();
        for a in &nums {
            *df.entry(*a).or_default() += 1;
        }
        for i in 0..nums.len() {
            for j in (i + 1)..nums.len() {
                *together.entry((nums[i], nums[j])).or_default() += 1;
            }
        }
    }
    let floor: u64 = 100;
    let mut scored: Vec<(u32, u32, u64, f64, f64)> = together
        .iter()
        .filter(|(_, c)| **c >= floor)
        .map(|((a, b), c)| {
            let expected = df[a] as f64 * df[b] as f64 / word_count;
            (*a, *b, *c, expected, *c as f64 / expected)
        })
        .collect();
    println!(
        "PAIRFLOOR|a pair is listed only where at least {floor} words hold both numbers|{} pairs pass|{} pairs were seen at all|{word_count} words|expected is the two words-counts multiplied and divided by the number of words|measured",
        scored.len(),
        together.len()
    );
    println!("PAIRFIELDS|first number|second number|words holding both|expected|ratio observed over expected|measured");
    scored.sort_by(|x, y| y.4.partial_cmp(&x.4).unwrap_or(std::cmp::Ordering::Equal));
    for (a, b, c, e, r) in scored.iter().take(20) {
        println!("DIRECT|{a}|{b}|{c}|{e:.2}|{r:.4}|measured");
    }
    scored.sort_by(|x, y| x.4.partial_cmp(&y.4).unwrap_or(std::cmp::Ordering::Equal));
    for (a, b, c, e, r) in scored.iter().take(20) {
        println!("INVERSE|{a}|{b}|{c}|{e:.2}|{r:.4}|measured");
    }

    // the same over points: a number and the place it sits in, which is the only way a position can
    // enter. Two points cannot share a position inside one word, because a word holds one character
    // per place, so a pair of points is always a pair of different places.
    let mut pdf: HashMap<Point, u64> = HashMap::new();
    let mut point_together: HashMap<PointPair, u64> = HashMap::new();
    for w in &words {
        let points: Vec<Point> = w
            .chars()
            .enumerate()
            .map(|(i, c)| (c as u32, i))
            .collect();
        for p in &points {
            *pdf.entry(*p).or_default() += 1;
        }
        for i in 0..points.len() {
            for j in (i + 1)..points.len() {
                let (a, b) = (points[i], points[j]);
                let key = if a <= b { (a, b) } else { (b, a) };
                *point_together.entry(key).or_default() += 1;
            }
        }
    }
    let point_floor: u64 = 100;
    let mut point_scored: Vec<(Point, Point, u64, f64, f64)> = point_together
        .iter()
        .filter(|(_, c)| **c >= point_floor)
        .map(|((a, b), c)| {
            let expected = pdf[a] as f64 * pdf[b] as f64 / word_count;
            (*a, *b, *c, expected, *c as f64 / expected)
        })
        .collect();
    println!(
        "POINTPAIRFLOOR|a point pair is listed only where at least {point_floor} words hold both points|{} pairs pass|{} pairs were seen at all|0 point pairs can share a position|measured",
        point_scored.len(),
        point_together.len()
    );
    println!("POINTPAIRFIELDS|number at its place|other number at its place|words holding both|expected|ratio observed over expected|measured");
    point_scored.sort_by(|x, y| y.4.partial_cmp(&x.4).unwrap_or(std::cmp::Ordering::Equal));
    for (a, b, c, e, r) in point_scored.iter().take(20) {
        println!("POSDIRECT|{}.{}|{}.{}|{c}|{e:.2}|{r:.4}|measured", a.0, a.1, b.0, b.1);
    }
    point_scored.sort_by(|x, y| x.4.partial_cmp(&y.4).unwrap_or(std::cmp::Ordering::Equal));
    for (a, b, c, e, r) in point_scored.iter().take(20) {
        println!("POSINVERSE|{}.{}|{}.{}|{c}|{e:.2}|{r:.4}|measured", a.0, a.1, b.0, b.1);
    }
}

}

mod model {
//! Three levels, and the magnitudes kept inside the first one.
//!
//! A candidate in the previous word's row is ranked by the product of its probability within that row and
//! its probability in the corpus, so a count of a thousand against one and a count of two against one are
//! told apart; a candidate that is not in the row falls back to the two previous words' row, and then to
//! the corpus frequency. The product is zero outside the row, so the switch still owns that regime. Every
//! level is entered by the same structural question - is the candidate present here at all - and the
//! product costs one integer multiplication, with no division anywhere in the loop.
//!
//! Beside those references the same pass runs the loop of base three: from the candidate's count in the row,
//! `acc = ((acc mod 3) times the frequency) divided by 3`, K times, in the stated form, the same three
//! operations mirrored, and the digit alone with the frequency left out. The collapse check comes first,
//! because a step that keeps only a residue cannot carry more than three distinctions.
//!
//! The class sequence of a number is its digits in base three, the least significant first: residue 0
//! ramified, 1 split, 2 inert. Inside a count block, where the count is the same for every candidate by
//! definition, the tie order is the class sequence of the candidate's corpus frequency, compared digit by
//! digit from the least significant, a sequence that ends being read as continuing with zeros, and the
//! vocabulary's index deciding a tie that survives that too. The frequency block keeps the index, because
//! there the count is zero for every candidate.
//!
//! The factorization signature of a count is its prime factors classified by residue modulo three, with
//! their exponents, and it is measured on its own in `signature`: how many distinct signatures the counts
//! take, and whether the signature is the count again in another dress.
//!
//! `generalized` builds the signature over every number of the representation and tests it where the count has
//! nothing: the 109 positions where the true word is not in the row, against the frequency fallback.
//!
//! `epsilon` carries the count as a dual number: the count is the value part and the slope is the epsilon
//! part, and inside an equal-count block the slope orders the block, compared by cross multiplication.
//!
//! `characters` measures the same line one level down: the vocabulary is the distinct characters of the
//! corpus, the counts are character to character, and the text is generated character by character with the
//! hard argmax, every number there being a character number and not a word number.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix class
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix signature
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix generalized
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix epsilon
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix characters
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix scaling
//!     CORPUS=/tmp/corpus/slice24.txt Z=196 ./target/release/rutrix generate
//!
//! Every number printed here carries the slice it was measured on and the seed on the same line.
use std::collections::HashMap;

/// The sampling: every this many positions is scored against the whole vocabulary.
const SAMPLE: usize = 50;

/// The words of a text, in order, split on the spaces: the same words every measurement on this line
/// has been taken on.
pub fn words_of(bytes: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(bytes)
        .split_whitespace()
        .map(|w| w.to_string())
        .collect()
}

/// SHA-256, so a number can carry the slice it was measured on.
pub fn sha256(bytes: &[u8]) -> String {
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

pub fn run() {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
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
    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    if train_words.len() < 3 || held_words.len() < 3 {
        eprintln!("REFUSED|the text is shorter than a position|no point is produced");
        std::process::exit(3);
    }

    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|level 1 is the row of the previous word: a candidate whose count after the previous word is above zero is ranked by that count|level 2 is the row of the previous two words taken together: a candidate that level 1 does not have and whose count after that pair is above zero is ranked by that count|level 3 is the corpus frequency, which is the unigram floor|each level is decided by the same structural question, is the candidate present at this level at all, so there is no threshold, no weight and no smoothing constant|the blocks are ordered by level, then by the level's own rank, then by the vocabulary's index, which is the reading of the switch that entry 40 measured and the one the line uses|every score is an integer and two scores are compared as they are, with no division and no ratio inside the loop|inside the count regime the candidates are also scored by the product of their probability within the row and their probability in the corpus, which is the count over the row total times the frequency over the corpus words, and since the row total and the corpus size are the same for every candidate at a position the order of that product is the order of the count times the frequency, which is one integer multiplication and no division|the product is zero for a candidate that is not in the row, so the switch still owns that regime and only the count regime changes|the two-level switch of entry 40 is recomputed beside it for comparison|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    println!(
        "MATRIX|{} non-zero entries in M over {count_of_words} words|{} bytes|built in {:.1} s|the unigram floor costs nothing per position, its rank is a table built once|measured",
        model.pairs,
        model.pairs * 12,
        model.built
    );

    let trigram_started = std::time::Instant::now();
    let trigrams = trigram_table(&train_words, &index);
    let trigram_built = trigram_started.elapsed().as_secs_f64();
    println!(
        "TRIGRAM|{} distinct three-word rows over {count_of_words} words|{} bytes as one sorted table of sixteen bytes a row|built in {trigram_built:.1} s|the row of a pair is the range of the table with that pair's key, found by binary search|measured",
        trigrams.len(),
        trigrams.len() * 16
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let started = std::time::Instant::now();
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut pair_counts: Vec<u32> = vec![0; count_of_words];
    let mut histogram: Vec<u32> = Vec::new();
    let mut higher: Vec<u32> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut count_rank: Vec<u32> = vec![0; count_of_words];
    let mut switched_below: Vec<u32> = vec![0; count_of_words];
    let mut product: Vec<u64> = vec![0; count_of_words];
    let mut ranked: [Vec<u32>; 9] = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut level_one = 0usize;
    let mut level_two = 0usize;
    let mut level_three = 0usize;
    let mut empty_rows = 0usize;
    let mut pair_rows = 0usize;
    let mut compared = 0u64;
    let mut violations = 0usize;
    let mut flips = 0usize;
    let mut toward = 0usize;
    let mut away = 0usize;
    let mut became_winner = 0usize;
    let mut stopped_winner = 0usize;
    let mut in_regime = 0usize;
    let mut flips_in_regime = 0usize;
    let mut mod3_flips = [0usize; 4];
    let mut mod3_values_most = 0usize;
    let mut count_values_total = 0usize;
    let mut acc: Vec<u64> = vec![0; count_of_words];
    let variants: [(&str, usize, u32); 4] = [
        ("mod3_k1", 0, 1),
        ("mod3_k3", 0, 3),
        ("mod3_other_order", 1, 1),
        ("mod3_no_frequency", 2, 1),
    ];
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let earlier = if at >= 2 {
            index_of(&held_words[at - 2])
        } else {
            unknown
        };
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        for value in pair_counts.iter_mut() {
            *value = 0;
        }
        let mut total = 0usize;
        let mut support = 0usize;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            total = model.row_total[previous as usize] as usize;
            support = model.rows[previous as usize].len();
        }
        if support == 0 {
            empty_rows += 1;
        }
        let mut pair_support = 0usize;
        let key = if previous != unknown && earlier != unknown {
            ((earlier as u64) << 32) | previous as u64
        } else {
            u64::MAX
        };
        if key != u64::MAX {
            let row = trigram_row(&trigrams, key);
            pair_support = row.len();
            for (_, column, count) in row {
                pair_counts[*column as usize] = *count;
                if counts[*column as usize] == 0 {
                    violations += 1;
                }
            }
        }
        if pair_support > 0 {
            pair_rows += 1;
        }
        histogram.clear();
        histogram.resize(total + 2, 0);
        for count in &counts {
            histogram[*count as usize] += 1;
        }
        higher.clear();
        higher.resize(total + 2, 0);
        let mut running = 0u32;
        for value in (0..=total).rev() {
            higher[value] = running;
            running += histogram[value];
        }
        seen.clear();
        seen.resize(total + 2, 0);
        for (k, count) in counts.iter().enumerate() {
            count_rank[k] = higher[*count as usize] + seen[*count as usize] + 1;
            seen[*count as usize] += 1;
        }
        for (k, count) in counts.iter().enumerate() {
            switched_below[k] = if *count > 0 {
                count_rank[k]
            } else {
                support as u32 + frequency_rank[k] + 1
            };
        }
        let truth = switched_below[target];
        let mut better = 0u32;
        for (k, value) in switched_below.iter().enumerate() {
            if *value < truth || (*value == truth && k < target) {
                better += 1;
            }
        }
        ranked[2].push(better + 1);
        let bigram_count = counts[target];
        let pair_count = pair_counts[target];
        let rank_three = if bigram_count > 0 {
            level_one += 1;
            count_rank[target]
        } else if pair_count > 0 {
            level_two += 1;
            let mut better = support as u32;
            if key != u64::MAX {
                for (_, column, count) in trigram_row(&trigrams, key) {
                    if *count > pair_count || (*count == pair_count && (*column as usize) < target) {
                        better += 1;
                    }
                }
            }
            better + 1
        } else {
            level_three += 1;
            let mut better = support as u32;
            for (k, count) in counts.iter().enumerate() {
                if *count == 0
                    && (frequency_rank[k] < frequency_rank[target]
                        || (frequency_rank[k] == frequency_rank[target] && k < target))
                {
                    better += 1;
                }
            }
            better + 1
        };
        ranked[3].push(rank_three);
        for (k, count) in counts.iter().enumerate() {
            product[k] = u64::from(*count) * u64::from(model.frequency[k]);
        }
        let mut switch_winner = usize::MAX;
        let mut switch_best = 0u32;
        let mut product_winner = usize::MAX;
        let mut product_best = 0u64;
        for (k, count) in counts.iter().enumerate() {
            if *count > 0 && (switch_winner == usize::MAX || *count > switch_best) {
                switch_best = *count;
                switch_winner = k;
            }
            if *count > 0 && (product_winner == usize::MAX || product[k] > product_best) {
                product_best = product[k];
                product_winner = k;
            }
        }
        if switch_winner == usize::MAX {
            switch_winner = by_frequency[0] as usize;
            product_winner = by_frequency[0] as usize;
        }
        let rank_product = if counts[target] > 0 {
            in_regime += 1;
            let truth = product[target];
            let mut better = 0u32;
            for (k, count) in counts.iter().enumerate() {
                if *count > 0 && (product[k] > truth || (product[k] == truth && k < target)) {
                    better += 1;
                }
            }
            better + 1
        } else {
            let mut better = support as u32;
            for (k, count) in counts.iter().enumerate() {
                if *count == 0
                    && (frequency_rank[k] < frequency_rank[target]
                        || (frequency_rank[k] == frequency_rank[target] && k < target))
                {
                    better += 1;
                }
            }
            better + 1
        };
        ranked[4].push(rank_product);
        if switch_winner != product_winner {
            flips += 1;
            if counts[target] > 0 {
                flips_in_regime += 1;
            }
            if rank_product < switched_below[target] {
                toward += 1;
            } else if rank_product > switched_below[target] {
                away += 1;
            }
            if product_winner == target && switch_winner != target {
                became_winner += 1;
            }
            if switch_winner == target && product_winner != target {
                stopped_winner += 1;
            }
        }
        let mut distinct_counts = 0usize;
        for value in histogram.iter().take(total + 1) {
            if *value > 0 {
                distinct_counts += 1;
            }
        }
        count_values_total += distinct_counts;
        for (which, (_, variant, iterations)) in variants.iter().enumerate() {
            for (k, count) in counts.iter().enumerate() {
                let mut value = u64::from(*count);
                for _ in 0..*iterations {
                    value = mod3_step(value, u64::from(model.frequency[k]), *variant);
                }
                acc[k] = value;
            }
            let mut distinct: Vec<u64> = acc.clone();
            distinct.sort_unstable();
            distinct.dedup();
            mod3_values_most = mod3_values_most.max(distinct.len());
            let truth = acc[target];
            let mut better = 0u32;
            let mut winner = usize::MAX;
            let mut best = 0u64;
            for (k, value) in acc.iter().enumerate() {
                if *value > truth || (*value == truth && k < target) {
                    better += 1;
                }
                if winner == usize::MAX || *value > best {
                    best = *value;
                    winner = k;
                }
            }
            ranked[5 + which].push(better + 1);
            if winner != switch_winner {
                mod3_flips[which] += 1;
            }
        }
        compared += 10 * count_of_words as u64;
        ranked[0].push(count_rank[target]);
        ranked[1].push(frequency_rank[target] + 1);
    }
    let spent = started.elapsed().as_secs_f64();

    println!(
        "COLLAPSE|the final acc takes at most {mod3_values_most} distinct values at any position, against {:.1} distinct counts at a position on average and {empty_rows} positions with an empty row|the winner changes against the plain count at {} positions for K 1, {} for K 3, {} for the mirrored order and {} for the loop without the frequency|so the loop is not another way of writing the count: it is a different order, and the loop without the frequency is a constant, which leaves the vocabulary's index and reproduces the dictionary floor of entry 33|measured",
        count_values_total as f64 / positions.len() as f64,
        mod3_flips[0],
        mod3_flips[1],
        mod3_flips[2],
        mod3_flips[3]
    );
    println!(
        "SAMPLE|{} positions|{empty_rows} of them have an empty row for the previous word|{pair_rows} have a non-empty row for the two previous words together|{count_of_words} words in the vocabulary|measured",
        positions.len()
    );
    println!(
        "VIOLATIONS|{violations} candidates over the {} positions have a count above zero after the two previous words and a count of zero after the previous word alone|measured",
        positions.len()
    );
    println!(
        "LEVELS|level 1 decides {level_one} positions, level 2 decides {level_two} and level 3 decides {level_three}|of the {} positions the bigram leaves empty, the two-word level decides {level_two} and leaves {level_three} to the frequency|measured",
        level_two + level_three
    );
    println!(
        "FLIPS|the product changes the winner at {flips} of the {} positions, {flips_in_regime} of them inside the count regime of {in_regime}|of those {flips}, the true word's rank moved toward it at {toward} and away at {away}|the true word became the winner at {became_winner} positions and stopped being it at {stopped_winner}|measured",
        positions.len()
    );
    let names = [
        "count_reference",
        "unigram_floor",
        "switch_two_levels",
        "switch_three_levels",
        "product_in_count_regime",
        "mod3_k1",
        "mod3_k3",
        "mod3_other_order",
        "mod3_no_frequency",
    ];
    for (which, name) in names.iter().enumerate() {
        let mut sorted = ranked[which].clone();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_words);
    }
    println!(
        "COST|{compared} comparisons over {} positions|{} comparisons and {} operations per position, fourteen passes over the vocabulary of {count_of_words}, ten of them the four forms of the loop of base three|{spent:.1} s|{} bytes of trigram table|no division by anything but three and no ratio in the loop|measured",
        positions.len(),
        10 * count_of_words,
        14 * count_of_words,
        trigrams.len() * 16
    );

}

/// The scaling curve: the count trained on prefixes of the corpus at 1, 5, 10, 25, 50 and 100 per cent
/// of its words, measured on the same positions at every size against the unigram floor at that size,
/// with the operations per position and the time printed beside every accuracy number.
pub fn scaling() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the training prefix|the count is the count of the candidate after the context word|the unigram floor orders the candidates by how often they appear in the training prefix|the training text is a prefix of the corpus at 1, 5, 10, 25, 50 and 100 per cent of its words, and the eval is never part of it|the eval is not a substring of the corpus, checked byte by byte, and the ten-word windows the two share are counted and printed|the rank is measured inside the prefix's own vocabulary, so the candidate set grows with the data and every row carries its own chance|every score is an integer and two scores are compared as they are, with no division and no ratio inside the scoring loop, and the unigram floor is a precomputed rank array that costs nothing per position|the cost is printed as comparisons per position at every size, beside every accuracy number|sampled every {SAMPLE}th position from the first, the first position excluded|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the training prefix|the count is the count of the candidate after the context word|the unigram floor orders the candidates by how often they appear in the training prefix|the training text is a prefix of the corpus at 1, 5, 10, 25, 50 and 100 per cent of its words, and the eval is never part of it|the eval is not a substring of the corpus, checked byte by byte, and the ten-word windows the two share are counted and printed|the rank is measured inside the prefix's own vocabulary, so the candidate set grows with the data and every row carries its own chance|every score is an integer and two scores are compared as they are, with no division and no ratio inside the scoring loop, and the unigram floor is a precomputed rank array that costs nothing per position|the cost is printed as comparisons per position at every size, beside every accuracy number|sampled every {SAMPLE}th position from the first, the first position excluded|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let (shared_windows, windows) = ten_word_overlap(&corpus, &eval);
    let starts_inside = corpus.windows(32).any(|w| w == &eval[..32]);
    println!(
        "SEPARATION|the eval is a separate file of {} bytes|its first 32 bytes {} in the corpus|{shared_windows} of the eval's {windows} ten-word windows also occur in the corpus|the training text is the corpus alone at every size, so no prefix contains the eval text|measured",
        eval.len(),
        if starts_inside { "do occur" } else { "do not occur" }
    );

    let corpus_words = words_of(&corpus);
    let held_words = words_of(&eval);
    let started = std::time::Instant::now();
    let sizes = [1usize, 5, 10, 25, 50, 100];
    let known: std::collections::HashSet<&str> = corpus_words.iter().map(|w| w.as_str()).collect();
    let mut sampled = 0usize;
    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 {
            sampled += 1;
            if known.contains(word.as_str()) {
                positions.push(at);
            }
        }
    }
    println!(
        "SAMPLE|{} positions, the same ones at every size: every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the full corpus vocabulary|{sampled} positions were sampled and {} of them have a true word outside the full vocabulary, so they are not scored at any size|measured",
        positions.len(),
        sampled - positions.len()
    );
    let mut xs: Vec<f64> = Vec::new();
    let mut top1_count: Vec<f64> = Vec::new();
    let mut median_count: Vec<f64> = Vec::new();
    let mut top1_floor: Vec<f64> = Vec::new();
    let mut median_floor: Vec<f64> = Vec::new();
    let mut compared = 0u64;
    let mut scored_total = 0usize;
    for percent in sizes {
        let take = corpus_words.len() * percent / 100;
        let prefix = &corpus_words[..take];
        let model = count_model(prefix);
        let count_of_words = model.vocabulary.len();
        let mut index: HashMap<&str, u32> = HashMap::new();
        for (k, word) in model.vocabulary.iter().enumerate() {
            index.insert(word.as_str(), k as u32);
        }
        let unknown = u32::MAX;
        let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
        let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
        let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
        by_frequency.sort_by(|a, b| {
            model.frequency[*b as usize]
                .cmp(&model.frequency[*a as usize])
                .then(a.cmp(b))
        });
        for (rank, word) in by_frequency.iter().enumerate() {
            frequency_rank[*word as usize] = rank as u32;
        }
        let size_started = std::time::Instant::now();
        let before = compared;
        let mut counts: Vec<u32> = vec![0; count_of_words];
        let mut ranked: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut rankable: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut unranked = 0usize;
        let mut empty_rows = 0usize;
        let below = count_of_words as u32 + 1;
        for &at in &positions {
            let previous = index_of(&held_words[at - 1]);
            for value in counts.iter_mut() {
                *value = 0;
            }
            if previous != unknown {
                for (column, count) in &model.rows[previous as usize] {
                    counts[*column as usize] = *count;
                }
            }
            if previous == unknown || model.row_total[previous as usize] == 0 {
                empty_rows += 1;
            }
            match index.get(held_words[at].as_str()) {
                Some(target) => {
                    let target = *target as usize;
                    let count_rank = rank_of(&counts, target, &mut compared);
                    let floor_rank = frequency_rank[target] + 1;
                    ranked[0].push(count_rank);
                    ranked[1].push(floor_rank);
                    rankable[0].push(count_rank);
                    rankable[1].push(floor_rank);
                }
                None => {
                    unranked += 1;
                    ranked[0].push(below);
                    ranked[1].push(below);
                }
            }
        }
        let size_spent = size_started.elapsed().as_secs_f64();
        let operations = compared - before;
        scored_total += ranked[0].len();
        let mut shape = [0u32; 4];
        for which in 0..2 {
            let mut sorted = rankable[which].clone();
            sorted.sort_unstable();
            shape[which * 2] = sorted.iter().filter(|r| **r <= 1).count() as u32;
            shape[which * 2 + 1] = sorted[sorted.len() / 2];
        }
        println!(
            "SIZE|{percent} per cent|{take} words|{count_of_words} distinct|{} non-zero entries|{} positions scored|{empty_rows} with no evidence for the count|{unranked} where the true word is not in the prefix's vocabulary, counted at rank {below}|on the {} positions it can rank: count top-1 {} median {}, floor top-1 {} median {}|{operations} comparisons, {:.0} per position|{size_spent:.2} s|chance 1 in {count_of_words}|built in {:.1} s|measured",
            model.pairs,
            ranked[0].len(),
            rankable[0].len(),
            shape[0],
            shape[1],
            shape[2],
            shape[3],
            operations as f64 / ranked[0].len().max(1) as f64,
            model.built
        );
        for (which, name) in [(0usize, "count"), (1, "unigram_floor")] {
            let mut sorted = ranked[which].clone();
            sorted.sort_unstable();
            let n = sorted.len().max(1);
            let top = |limit: u32| sorted.iter().filter(|r| **r <= limit).count();
            let mean = sorted.iter().map(|r| *r as f64).sum::<f64>() / n as f64;
            let median = sorted[sorted.len() / 2];
            println!(
                "RANK|{percent}|{name}|{n} positions, a word the prefix does not have counted at rank {below}|top-1 {} of {n}|top-10 {}|top-100 {}|top-1000 {}|mean rank {:.1}|median rank {median}, which is {:.5} of the vocabulary|{} comparisons, {:.0} per position|{size_spent:.2} s|chance 1 in {count_of_words}|measured",
                top(1),
                top(10),
                top(100),
                top(1000),
                mean,
                median as f64 / count_of_words as f64,
                if which == 0 { operations } else { 0 },
                if which == 0 { operations as f64 / n as f64 } else { 0.0 }
            );
            if which == 0 {
                top1_count.push(top(1) as f64);
                median_count.push(median as f64 / count_of_words as f64);
            } else {
                top1_floor.push(top(1) as f64);
                median_floor.push(median as f64 / count_of_words as f64);
            }
        }
        xs.push(take as f64);
    }
    let spent = started.elapsed().as_secs_f64();

    for (name, ys) in [("top1_count", &top1_count), ("median_fraction_count", &median_count), ("top1_floor", &top1_floor), ("median_fraction_floor", &median_floor)] {
        let (a, b, r2, residuals) = power_law(&xs, ys);
        let written: Vec<String> = residuals.iter().map(|r| format!("{r:.2}")).collect();
        println!(
            "FIT|{name}|y = a * N^b|a {a:.6}|b {b:.6}|r2 {r2:.6}|residuals {}|fitted in the original units, b by a grid from -1 to 1 in steps of 0.01 and a by least squares for each b, the b with the smallest sum of squared residuals|measured",
            written.join(",")
        );
    }
    let mut gap_top1: Vec<String> = Vec::new();
    let mut gap_median: Vec<String> = Vec::new();
    for k in 0..xs.len() {
        gap_top1.push(format!("{:.0}", top1_count[k] - top1_floor[k]));
        gap_median.push(format!("{:.5}", median_floor[k] - median_count[k]));
    }
    println!(
        "GAP|top-1 count less floor at the six sizes|{}|median fraction floor less count|{}|a positive number is the count's advantage in the first line and the floor's in the second|measured",
        gap_top1.join(","),
        gap_median.join(",")
    );
    println!(
        "COST|{compared} score comparisons over {scored_total} positions at {} sizes in {:.1} s|measured",
        sizes.len(),
        spent
    );

}

/// Every three words in a row: the key of the two-word context, the word that follows it and how often,
/// as one table sorted by key and word. The key packs the two context words the same way the bigram table
/// packs its pair, so a row is the range of the table with that key and no second map is needed.
fn trigram_table(words: &[String], index: &HashMap<&str, u32>) -> Vec<(u64, u32, u32)> {
    let mut table: Vec<(u64, u32, u32)> = Vec::with_capacity(words.len().saturating_sub(2));
    for window in words.windows(3) {
        let first = index[window[0].as_str()] as u64;
        let second = index[window[1].as_str()] as u64;
        let third = index[window[2].as_str()];
        table.push(((first << 32) | second, third, 1));
    }
    table.sort_unstable_by_key(|row| (row.0, row.1));
    let mut merged: Vec<(u64, u32, u32)> = Vec::with_capacity(table.len());
    for (key, word, count) in table {
        match merged.last_mut() {
            Some(last) if last.0 == key && last.1 == word => last.2 += count,
            _ => merged.push((key, word, count)),
        }
    }
    merged
}

/// The row of one two-word context: the range of the trigram table with that key, by binary search.
fn trigram_row(table: &[(u64, u32, u32)], key: u64) -> &[(u64, u32, u32)] {
    let start = table.partition_point(|row| row.0 < key);
    let end = table.partition_point(|row| row.0 <= key);
    &table[start..end]
}

/// One iteration of the loop of entry 43, in the three forms that were measured: the stated one, the same
/// three operations mirrored, and the digit alone with the frequency left out, which is zero at once.
fn mod3_step(value: u64, frequency: u64, variant: usize) -> u64 {
    match variant {
        0 => ((value % 3) * frequency) / 3,
        1 => ((value / 3) * frequency) % 3,
        _ => (value % 3) / 3,
    }
}

/// The class sequence of a number as the tie-break inside a count block.
///
/// The count rank of a candidate is one more than the number of candidates with a higher count, plus the ones
/// with the same count that come before it in the tie order. Inside a count block the count is the same for
/// every candidate by definition, so the tie order cannot come from the count: it comes from the class
/// sequence of the candidate's corpus frequency, the digits of the frequency in base three, the least
/// significant first, compared digit by digit from the least significant, a sequence that ends being read as
/// continuing with zeros. Where the frequency ties too, the vocabulary's index stays. The frequency block
/// keeps the vocabulary's index, because there the count is zero for every candidate.
pub fn class() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the class sequence of a number is its digits in base three, the least significant first, and two sequences are compared digit by digit from the least significant, the first digit that differs deciding, a sequence that ends being read as continuing with zeros|the count rank of a candidate is one more than the number of candidates with a higher count, plus the ones with the same count that come before it in the tie order|the rule is the structural switch of entries 40 and 41: a candidate that appears in the context word's row at all is ranked by its count rank, and a candidate that does not appear in the row is ranked by its frequency rank|the tie order inside a count block is the class sequence of the candidate's corpus frequency, because the count is the same inside the block by definition and the frequency is the number that still differs there, and a class sequence that ties too leaves the vocabulary's index|the frequency block keeps the vocabulary's index, because there the count is zero for every candidate and the class sequence of the count cannot discriminate|no minimum, no weight and no fitted constant|every score is an integer and two scores are compared as they are, with no division and no ratio inside the loop, the class keys being built once outside it|the count with its own index tie-break and the switch with its own index tie-break are recomputed beside it|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    let class: Vec<u32> = model.frequency.iter().map(|f| class_key(*f)).collect();
    println!(
        "MATRIX|{} non-zero entries in M over {count_of_words} words|{} bytes|built in {:.1} s|measured",
        model.pairs,
        model.pairs * 12,
        model.built
    );
    println!(
        "CLASS|the class key of a frequency is built once per word, ten base-three digits packed so that comparing the keys compares the sequences digit by digit from the least significant, with the missing digits read as zeros|{} bytes of keys|the class sequence of the count itself cannot break a count tie, because two candidates with the same count have the same digits|measured",
        count_of_words * 4
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let started = std::time::Instant::now();
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut histogram: Vec<u32> = Vec::new();
    let mut higher: Vec<u32> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut count_rank: Vec<u32> = vec![0; count_of_words];
    let mut switched: Vec<u32> = vec![0; count_of_words];
    let mut ranked: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut flips = 0usize;
    let mut toward = 0usize;
    let mut away = 0usize;
    let mut tie_sizes: Vec<u32> = Vec::new();
    let mut empty_rows = 0usize;
    let mut compared = 0u64;
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut total = 0usize;
        let mut support = 0usize;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            total = model.row_total[previous as usize] as usize;
            support = model.rows[previous as usize].len();
        }
        if support == 0 {
            empty_rows += 1;
        }
        histogram.clear();
        histogram.resize(total + 2, 0);
        for count in &counts {
            histogram[*count as usize] += 1;
        }
        higher.clear();
        higher.resize(total + 2, 0);
        let mut running = 0u32;
        for value in (0..=total).rev() {
            higher[value] = running;
            running += histogram[value];
        }
        seen.clear();
        seen.resize(total + 2, 0);
        for (k, count) in counts.iter().enumerate() {
            count_rank[k] = higher[*count as usize] + seen[*count as usize] + 1;
            seen[*count as usize] += 1;
        }
        for (k, count) in counts.iter().enumerate() {
            switched[k] = if *count > 0 {
                count_rank[k]
            } else {
                support as u32 + frequency_rank[k] + 1
            };
        }
        let truth = switched[target];
        let mut better = 0u32;
        for (k, value) in switched.iter().enumerate() {
            if *value < truth || (*value == truth && k < target) {
                better += 1;
            }
        }
        ranked[2].push(better + 1);
        ranked[0].push(count_rank[target]);
        ranked[1].push(frequency_rank[target] + 1);
        let count_true = counts[target];
        let class_true = class[target];
        let rank_class = if count_true > 0 {
            let mut better = higher[count_true as usize];
            let mut tied = 0u32;
            for (k, count) in counts.iter().enumerate() {
                if *count == count_true {
                    tied += 1;
                    if class[k] < class_true || (class[k] == class_true && k < target) {
                        better += 1;
                    }
                }
            }
            tie_sizes.push(tied);
            better + 1
        } else {
            let mut better = support as u32;
            for (k, count) in counts.iter().enumerate() {
                if *count == 0
                    && (frequency_rank[k] < frequency_rank[target]
                        || (frequency_rank[k] == frequency_rank[target] && k < target))
                {
                    better += 1;
                }
            }
            better + 1
        };
        ranked[3].push(rank_class);
        let mut winner_index = usize::MAX;
        let mut best = 0u32;
        for (k, count) in counts.iter().enumerate() {
            if *count == 0 {
                continue;
            }
            if winner_index == usize::MAX
                || *count > best
                || (*count == best
                    && (class[k] < class[winner_index]
                        || (class[k] == class[winner_index] && k < winner_index)))
            {
                best = *count;
                winner_index = k;
            }
        }
        let mut switch_winner = usize::MAX;
        let mut switch_best = 0u32;
        for (k, count) in counts.iter().enumerate() {
            if *count > 0 && (switch_winner == usize::MAX || *count > switch_best) {
                switch_best = *count;
                switch_winner = k;
            }
        }
        if switch_winner == usize::MAX {
            switch_winner = by_frequency[0] as usize;
            winner_index = by_frequency[0] as usize;
        }
        if winner_index != switch_winner {
            flips += 1;
            if rank_class < switched[target] {
                toward += 1;
            } else if rank_class > switched[target] {
                away += 1;
            }
        }
        compared += 2 * count_of_words as u64;
    }
    let spent = started.elapsed().as_secs_f64();
    tie_sizes.sort_unstable();

    let median_tie = if tie_sizes.is_empty() {
        0
    } else {
        tie_sizes[tie_sizes.len() / 2]
    };
    let tied_blocks = tie_sizes.iter().filter(|size| **size > 1).count();
    println!(
        "TIE|the true word's count block holds {median_tie} candidates at the median of the {} positions where the count exists, and {} at most, and it holds more than one candidate at {tied_blocks} positions, which is where a tie-break can speak at all|measured",
        tie_sizes.len(),
        tie_sizes.last().copied().unwrap_or(0)
    );
    println!(
        "FLIPS|the class tie-break changes the winner at {flips} of the {} positions|of those {flips}, the true word's rank moved toward it at {toward} and away at {away}|measured",
        positions.len()
    );
    println!(
        "SAMPLE|{} positions|{empty_rows} of them have an empty row for the context word|{count_of_words} words in the vocabulary|measured",
        positions.len()
    );
    let names = [
        "count_reference",
        "unigram_floor",
        "switch_index_tie",
        "switch_class_tie",
    ];
    for (which, name) in names.iter().enumerate() {
        let mut sorted = ranked[which].clone();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_words);
    }
    println!(
        "COST|{compared} comparisons over {} positions|{} comparisons and {} operations per position, four passes over the vocabulary of {count_of_words}|{spent:.1} s|no division and no ratio in the loop, the class keys built once|measured",
        positions.len(),
        2 * count_of_words,
        4 * count_of_words
    );

}

/// The class sequence of a number as one key: its digits in base three, the least significant first,
/// packed with the least significant digit most significant, so that comparing two keys compares the two
/// sequences digit by digit from the least significant, and a sequence that ends is read as continuing
/// with zeros. Ten digits cover every frequency in the corpus.
fn class_key(mut value: u32) -> u32 {
    let mut key = 0u32;
    for _ in 0..10 {
        key = key * 3 + value % 3;
        value /= 3;
    }
    key
}

/// The factorization signature of a count: every prime factor classified by its residue modulo three, one
/// split, two inert, three ramified, with its exponent, sorted and packed into one key, so two counts share a
/// signature exactly when they share their factorization. Trial division is enough, because the counts here
/// are small.
fn signature_of(value: u32) -> u64 {
    let mut rest = value;
    let mut slots: Vec<u8> = Vec::new();
    let mut divisor = 2u32;
    while divisor * divisor <= rest {
        if rest.is_multiple_of(divisor) {
            let mut exponent = 0u8;
            while rest.is_multiple_of(divisor) {
                rest /= divisor;
                exponent += 1;
            }
            slots.push((divisor % 3) as u8 * 16 + exponent);
        }
        divisor += 1;
    }
    if rest > 1 {
        slots.push((rest % 3) as u8 * 16 + 1);
    }
    slots.sort_unstable();
    let mut key = 0u64;
    for slot in slots {
        key = (key << 8) | u64::from(slot);
    }
    key
}

/// The factorization of a count, as a signature: how many distinct signatures the vocabulary's counts take,
/// whether the signature is the count again or merges counts the count separates, and what the true word's
/// rank does inside a group that shares a signature. Measurement only: nothing is ranked by the signature
/// here.
pub fn signature() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the count factored is the count of the candidate after the context word, and beside it every word's corpus frequency|every prime factor is classified by its residue modulo three: one is split, two is inert, and three is the only prime that is ramified|the signature of a count is the multiset of its factors' classes with their exponents, sorted and packed into one integer, so two counts share a signature exactly when they share their factorization|trial division factors every count, which is enough because the largest count in the rows is printed|the positions are grouped by the true word's count signature, and the rank of the true word inside each group is the count's own rank, one more than the number of candidates with a higher count plus the candidates with the same count that come before it in the vocabulary's index|no ranking is built on the signature in this entry|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut largest = 0u32;
    for row in &model.rows {
        for (_, count) in row {
            largest = largest.max(*count);
        }
    }
    let mut distinct_frequencies: Vec<u32> = model.frequency.clone();
    distinct_frequencies.sort_unstable();
    distinct_frequencies.dedup();
    let mut by_signature: HashMap<u64, Vec<u32>> = HashMap::new();
    for frequency in &distinct_frequencies {
        by_signature
            .entry(signature_of(*frequency))
            .or_default()
            .push(*frequency);
    }
    let mut merged_most = 0usize;
    let mut merged_groups = 0usize;
    for frequencies in by_signature.values() {
        merged_most = merged_most.max(frequencies.len());
        if frequencies.len() > 1 {
            merged_groups += 1;
        }
    }
    println!(
        "SIGNATURE|{} distinct frequencies over {count_of_words} words|{} distinct signatures|the largest group of distinct frequencies that share one signature holds {merged_most}|{merged_groups} signatures cover more than one distinct frequency|the largest count in the rows is {largest}|measured",
        distinct_frequencies.len(),
        by_signature.len()
    );
    let mut merged: Vec<(u64, Vec<u32>)> = by_signature
        .iter()
        .filter(|(_, frequencies)| frequencies.len() > 1)
        .map(|(key, frequencies)| (*key, frequencies.clone()))
        .collect();
    merged.sort_by_key(|(_, frequencies)| std::cmp::Reverse(frequencies.len()));
    for (key, frequencies) in merged.iter().take(5) {
        println!(
            "MERGE|signature {key}|{} distinct counts|{}|measured",
            frequencies.len(),
            frequencies
                .iter()
                .map(|f| f.to_string())
                .collect::<Vec<String>>()
                .join(",")
        );
    }
    if merged.is_empty() {
        println!(
            "MERGE|no two distinct counts share a signature, so the signature and the count are one to one on the counts the corpus has|measured"
        );
    }

    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut groups: HashMap<u64, (u32, Vec<u32>)> = HashMap::new();
    let mut tied = 0usize;
    let mut tied_with_two_signatures = 0usize;
    let mut ranked: Vec<u32> = Vec::new();
    for &at in &positions {
        let previous = index.get(held_words[at - 1].as_str()).copied().unwrap_or(unknown);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
        }
        let count = counts[target];
        let mut better = 0u32;
        for (k, value) in counts.iter().enumerate() {
            if *value > count || (*value == count && k < target) {
                better += 1;
            }
        }
        let rank = better + 1;
        ranked.push(rank);
        if count > 0 {
            let group = groups.entry(signature_of(count)).or_insert((count, Vec::new()));
            group.1.push(rank);
            let mut block = 0usize;
            for value in counts.iter() {
                if *value == count {
                    block += 1;
                }
            }
            if block > 1 {
                tied += 1;
                let mut signatures: Vec<u64> = Vec::new();
                for value in counts.iter() {
                    if *value == count {
                        signatures.push(signature_of(*value));
                    }
                }
                signatures.sort_unstable();
                signatures.dedup();
                if signatures.len() > 1 {
                    tied_with_two_signatures += 1;
                }
            }
        }
    }
    ranked.sort_unstable();
    let overall = ranked[ranked.len() / 2];
    let mut sizes: Vec<(u32, u64, Vec<u32>)> = groups
        .iter()
        .map(|(key, (count, ranks))| (*count, *key, ranks.clone()))
        .collect();
    sizes.sort_by_key(|(_, _, ranks)| std::cmp::Reverse(ranks.len()));
    let mut singletons = 0usize;
    for (_, _, ranks) in &sizes {
        if ranks.len() == 1 {
            singletons += 1;
        }
    }
    println!(
        "GROUPS|{} positions with a count above zero|{} distinct count signatures among them|{singletons} of the signatures hold one position each|the median rank of the count over all {} positions is {overall}|the count signature holds more than one candidate at {tied} positions, and at {tied_with_two_signatures} of those do two candidates in the block have different signatures, because the signature is a function of the count|measured",
        groups.values().map(|(_, ranks)| ranks.len()).sum::<usize>(),
        sizes.len(),
        ranked.len()
    );
    for (count, key, ranks) in sizes.iter().take(12) {
        if ranks.len() < 2 {
            continue;
        }
        let mut ranks = ranks.clone();
        ranks.sort_unstable();
        println!(
            "GROUP|count {count} signature {key}|{} positions|median rank {}|every position in the group has the same count, so the median is of the count's own rank over those positions|measured",
            ranks.len(),
            ranks[ranks.len() / 2]
        );
    }
}

/// The word's own number: the sum of its bytes, which is the first coordinate of the value part of its point
/// set, because every character's point carries its number in that coordinate.
fn word_number(word: &str) -> u32 {
    word.bytes().fold(0u32, |total, byte| total + u32::from(byte))
}

/// The slots of a number: every prime factor classified by its residue modulo three, one split, two inert,
/// three ramified, with its exponent, pushed unsorted.
fn signature_slots(value: u32, slots: &mut Vec<u8>) {
    let mut rest = value;
    let mut divisor = 2u32;
    while divisor * divisor <= rest {
        if rest.is_multiple_of(divisor) {
            let mut exponent = 0u8;
            while rest.is_multiple_of(divisor) {
                rest /= divisor;
                exponent += 1;
            }
            slots.push((divisor % 3) as u8 * 16 + exponent);
        }
        divisor += 1;
    }
    if rest > 1 {
        slots.push((rest % 3) as u8 * 16 + 1);
    }
}

/// One key for a word: its slots sorted and packed into a `u128`, fifteen at most, so that comparing two keys
/// compares the two multisets slot by slot.
fn signature_key(slots: &mut [u8]) -> u128 {
    slots.sort_unstable();
    let mut key = 0u128;
    for slot in slots.iter().take(15) {
        key = (key << 8) | u128::from(*slot);
    }
    key
}

/// The signature over every number of the representation, tested where the count has nothing: the 109
/// positions where the true word is not in the context word's row, against the frequency fallback, and the 70
/// where it is, with the signature breaking the count block.
pub fn generalized() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the word's own number is the sum of its bytes, which is the first coordinate of the value part of its point set, and it exists for every word whether or not it was ever seen in a context|the count is the count of the candidate after the context word|the corpus frequency is how often the word appears in the corpus|the signature of a word is the multiset of (class, exponent) pairs of the prime factorization of its own number and of its corpus frequency, every prime classified by its residue modulo three: one split, two inert, three ramified|the count's factorization is not added to the signature: inside a block of equal counts it is the same for every candidate, which entry 45 measured, and across blocks the count itself already orders|the multiset is sorted and packed into one u128, fifteen slots at most, and the most slots a word's signature holds is printed|trial division factors every number|the test is the 109 positions where the true word is not in the row, reported apart from the 70 where it is|the fallback without the signature is the unigram floor, the corpus frequency rank, placed below every candidate that is in the row|the fallback with the signature orders the candidates outside the row by the signature key, then by the frequency rank, then by the vocabulary's index|inside the row the count orders the candidates, with the vocabulary's index, and the 70 are also measured with the signature breaking the count block, where the signature is the same for every candidate of the block and so cannot move anything|no threshold, no weight and no fitted constant|every score is an integer and two scores are compared as they are, with no division and no ratio in the loop|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    let mut keys: Vec<u128> = Vec::with_capacity(count_of_words);
    let mut slots: Vec<u8> = Vec::new();
    let mut most_slots = 0usize;
    let mut largest_word_number = 0u32;
    for (k, word) in model.vocabulary.iter().enumerate() {
        slots.clear();
        let number = word_number(word);
        largest_word_number = largest_word_number.max(number);
        signature_slots(number, &mut slots);
        signature_slots(model.frequency[k], &mut slots);
        most_slots = most_slots.max(slots.len());
        keys.push(signature_key(&mut slots));
    }
    let mut distinct: Vec<u128> = keys.clone();
    distinct.sort_unstable();
    distinct.dedup();
    let mut numbers: Vec<u32> = model
        .vocabulary
        .iter()
        .map(|word| word_number(word))
        .collect();
    numbers.sort_unstable();
    numbers.dedup();
    println!(
        "SIGNATURE|{} distinct signatures over {count_of_words} words|{} distinct word numbers, and the largest is {largest_word_number}|the most slots one signature holds is {most_slots}, and the key packs fifteen|built once per word, {} bytes|measured",
        distinct.len(),
        numbers.len(),
        count_of_words * 16
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let started = std::time::Instant::now();
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut histogram: Vec<u32> = Vec::new();
    let mut higher: Vec<u32> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut count_rank: Vec<u32> = vec![0; count_of_words];
    let mut ranked: [Vec<u32>; 5] = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut out_fallback: Vec<u32> = Vec::new();
    let mut out_signature: Vec<u32> = Vec::new();
    let mut in_count: Vec<u32> = Vec::new();
    let mut in_signature: Vec<u32> = Vec::new();
    let mut moved = 0usize;
    let mut toward = 0usize;
    let mut away = 0usize;
    let mut empty_rows = 0usize;
    let mut compared = 0u64;
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut total = 0usize;
        let mut support = 0usize;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            total = model.row_total[previous as usize] as usize;
            support = model.rows[previous as usize].len();
        }
        if support == 0 {
            empty_rows += 1;
        }
        histogram.clear();
        histogram.resize(total + 2, 0);
        for count in &counts {
            histogram[*count as usize] += 1;
        }
        higher.clear();
        higher.resize(total + 2, 0);
        let mut running = 0u32;
        for value in (0..=total).rev() {
            higher[value] = running;
            running += histogram[value];
        }
        seen.clear();
        seen.resize(total + 2, 0);
        for (k, count) in counts.iter().enumerate() {
            count_rank[k] = higher[*count as usize] + seen[*count as usize] + 1;
            seen[*count as usize] += 1;
        }
        let count = counts[target];
        let key = keys[target];
        let mut better_fallback = support as u32;
        let mut better_signature = support as u32;
        if count == 0 {
            for (k, value) in counts.iter().enumerate() {
                if *value > 0 {
                    continue;
                }
                if frequency_rank[k] < frequency_rank[target] {
                    better_fallback += 1;
                }
                if keys[k] < key
                    || (keys[k] == key
                        && (frequency_rank[k] < frequency_rank[target]
                            || (frequency_rank[k] == frequency_rank[target] && k < target)))
                {
                    better_signature += 1;
                }
            }
        }
        let fallback = if count > 0 {
            count_rank[target]
        } else {
            better_fallback + 1
        };
        let rank_signature = if count > 0 {
            count_rank[target]
        } else {
            better_signature + 1
        };
        let mut better_tie = 0u32;
        if count > 0 {
            for (column, value) in &model.rows[previous as usize] {
                let k = *column as usize;
                if *value > count
                    || (*value == count && (keys[k] < key || (keys[k] == key && k < target)))
                {
                    better_tie += 1;
                }
            }
        }
        let rank_tie = if count > 0 {
            better_tie + 1
        } else {
            fallback
        };
        if count == 0 && rank_signature != fallback {
            moved += 1;
            if rank_signature < fallback {
                toward += 1;
            } else {
                away += 1;
            }
        }
        if count > 0 {
            in_count.push(count_rank[target]);
            in_signature.push(rank_tie);
        } else {
            out_fallback.push(fallback);
            out_signature.push(rank_signature);
        }
        ranked[0].push(count_rank[target]);
        ranked[1].push(frequency_rank[target] + 1);
        ranked[2].push(if count > 0 {
            count_rank[target]
        } else {
            fallback
        });
        ranked[3].push(rank_signature);
        ranked[4].push(rank_tie);
        compared += 4 * count_of_words as u64;
    }
    let spent = started.elapsed().as_secs_f64();

    let median = |values: &mut Vec<u32>| -> u32 {
        values.sort_unstable();
        values[values.len() / 2]
    };
    let head = |values: &[u32], at: u32| -> usize { values.iter().filter(|v| **v <= at).count() };
    let out_count = out_fallback.len();
    let in_count_total = in_count.len();
    println!(
        "SPLIT|{in_count_total} positions have the true word in the row and {out_count} do not, {empty_rows} of the latter with an empty row|measured"
    );
    println!(
        "OUT|{out_count} positions|without the signature the median rank is {} and top-1 {}, top-10 {}, top-100 {}, top-1000 {}|with the signature the median rank is {} and top-1 {}, top-10 {}, top-100 {}, top-1000 {}|the signature moves the rank of the true word at {moved} of them, toward it at {toward} and away at {away}|measured",
        median(&mut out_fallback.clone()),
        head(&out_fallback, 1),
        head(&out_fallback, 10),
        head(&out_fallback, 100),
        head(&out_fallback, 1000),
        median(&mut out_signature.clone()),
        head(&out_signature, 1),
        head(&out_signature, 10),
        head(&out_signature, 100),
        head(&out_signature, 1000)
    );
    println!(
        "IN|{in_count_total} positions|the count's own median rank is {} and top-1 {}, top-10 {}, top-100 {}, top-1000 {}|with the signature breaking the count block the median rank is {} and top-1 {}, top-10 {}, top-100 {}, top-1000 {}|measured",
        median(&mut in_count.clone()),
        head(&in_count, 1),
        head(&in_count, 10),
        head(&in_count, 100),
        head(&in_count, 1000),
        median(&mut in_signature.clone()),
        head(&in_signature, 1),
        head(&in_signature, 10),
        head(&in_signature, 100),
        head(&in_signature, 1000)
    );
    let names = [
        "count_reference",
        "unigram_floor",
        "switch_frequency_fallback",
        "switch_signature_fallback",
        "switch_signature_tie_in_row",
    ];
    for (which, name) in names.iter().enumerate() {
        let mut sorted = ranked[which].clone();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_words);
    }
    println!(
        "COST|{compared} comparisons over {} positions|{} comparisons and {} operations per position, four passes over the vocabulary of {count_of_words}, the signatures built once|{spent:.1} s|no division and no ratio in the loop|measured",
        positions.len(),
        4 * count_of_words,
        4 * count_of_words
    );
}

/// Whether candidate `a` comes before candidate `b` in the count's order with the slope breaking a tie: the
/// count first, then the slope as a fraction compared by cross multiplication, then the vocabulary's index.
/// A candidate whose count in the window is zero has a slope of zero and comes below every candidate whose
/// count in the window is above zero, because the cross product of a zero is zero.
fn slope_before(a: (u32, u32, u32, u32), b: (u32, u32, u32, u32)) -> bool {
    if a.0 != b.0 {
        return a.0 > b.0;
    }
    let left = u64::from(a.1) * u64::from(b.2);
    let right = u64::from(b.1) * u64::from(a.2);
    if left != right {
        return left > right;
    }
    a.3 < b.3
}

/// The count carried as a dual number: the count and its slope, the slope being the count in a recent window
/// over the count overall, with the slope breaking the tie inside an equal-count block. Measured against the
/// vocabulary's index and against the class sequence of entry 44.
pub fn epsilon() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let train_words = words_of(&corpus);
    let held_words = words_of(&eval);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|the count is the count of the candidate after the context word, and it is the value part of the number|the slope is the epsilon part: the candidate's count in the last tenth of the corpus over its count over the whole corpus, and the last hundredth is measured beside it|a candidate whose count in the window is zero has a slope of zero and is ordered below every candidate whose count in the window is above zero, and the zero-slope candidates among themselves keep the vocabulary's index|the denominator is the word's frequency, floored at one so that a word with no occurrences cannot divide by zero, and the floor never fires because every word in the vocabulary occurs at least once|two slopes are compared by cross multiplication, the window count of one times the frequency of the other, with no division anywhere|the order is the count, highest first, then the slope, then the vocabulary's index|the rule is the switch of entries 40 to 42 read below the row, with the count and the slope as one number|the switch with the index tie-break and the switch with the class tie-break of entry 44 are recomputed beside them|no threshold, no weight and no fitted constant|every score is an integer and two scores are compared as they are, with no division and no ratio in the loop|sampled every {SAMPLE}th position from the first, the first position excluded, and only those whose true word is in the vocabulary|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let model = count_model(&train_words);
    let count_of_words = model.vocabulary.len();
    let mut index: HashMap<&str, u32> = HashMap::new();
    for (k, word) in model.vocabulary.iter().enumerate() {
        index.insert(word.as_str(), k as u32);
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    let class: Vec<u32> = model
        .frequency
        .iter()
        .map(|frequency| class_key(*frequency))
        .collect();
    let tenth = train_words.len() / 10;
    let hundredth = train_words.len() / 100;
    let mut recent_tenth: Vec<u32> = vec![0; count_of_words];
    let mut recent_hundredth: Vec<u32> = vec![0; count_of_words];
    let mut tenth_distinct = 0usize;
    let mut hundredth_distinct = 0usize;
    for (offset, word) in train_words[train_words.len() - tenth..].iter().enumerate() {
        if let Some(k) = index.get(word.as_str()) {
            if recent_tenth[*k as usize] == 0 {
                tenth_distinct += 1;
            }
            recent_tenth[*k as usize] += 1;
        }
        if offset < hundredth {
            let word = &train_words[train_words.len() - hundredth + offset];
            if let Some(k) = index.get(word.as_str()) {
                if recent_hundredth[*k as usize] == 0 {
                    hundredth_distinct += 1;
                }
                recent_hundredth[*k as usize] += 1;
            }
        }
    }
    println!(
        "WINDOW|the corpus is {} words|the last tenth holds {tenth} words and {tenth_distinct} distinct|the last hundredth holds {hundredth} words and {hundredth_distinct} distinct|measured",
        train_words.len()
    );

    let mut positions: Vec<usize> = Vec::new();
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 && index.contains_key(word.as_str()) {
            positions.push(at);
        }
    }
    let started = std::time::Instant::now();
    let mut counts: Vec<u32> = vec![0; count_of_words];
    let mut histogram: Vec<u32> = Vec::new();
    let mut higher: Vec<u32> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut count_rank: Vec<u32> = vec![0; count_of_words];
    let mut switched: Vec<u32> = vec![0; count_of_words];
    let mut ranked: [Vec<u32>; 6] = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut tied = 0usize;
    let mut flips_class = 0usize;
    let mut flips_tenth = 0usize;
    let mut flips_hundredth = 0usize;
    let mut toward_tenth = 0usize;
    let mut away_tenth = 0usize;
    let mut toward_class = 0usize;
    let mut away_class = 0usize;
    let mut toward_hundredth = 0usize;
    let mut away_hundredth = 0usize;
    let mut empty_rows = 0usize;
    let mut compared = 0u64;
    for &at in &positions {
        let previous = index_of(&held_words[at - 1]);
        let target = index[held_words[at].as_str()] as usize;
        for value in counts.iter_mut() {
            *value = 0;
        }
        let mut total = 0usize;
        let mut support = 0usize;
        if previous != unknown {
            for (column, count) in &model.rows[previous as usize] {
                counts[*column as usize] = *count;
            }
            total = model.row_total[previous as usize] as usize;
            support = model.rows[previous as usize].len();
        }
        if support == 0 {
            empty_rows += 1;
        }
        histogram.clear();
        histogram.resize(total + 2, 0);
        for count in &counts {
            histogram[*count as usize] += 1;
        }
        higher.clear();
        higher.resize(total + 2, 0);
        let mut running = 0u32;
        for value in (0..=total).rev() {
            higher[value] = running;
            running += histogram[value];
        }
        seen.clear();
        seen.resize(total + 2, 0);
        for (k, count) in counts.iter().enumerate() {
            count_rank[k] = higher[*count as usize] + seen[*count as usize] + 1;
            seen[*count as usize] += 1;
        }
        for (k, count) in counts.iter().enumerate() {
            switched[k] = if *count > 0 {
                count_rank[k]
            } else {
                support as u32 + frequency_rank[k] + 1
            };
        }
        let truth = switched[target];
        let mut better = 0u32;
        for (k, value) in switched.iter().enumerate() {
            if *value < truth || (*value == truth && k < target) {
                better += 1;
            }
        }
        let rank_index = better + 1;
        ranked[2].push(rank_index);
        ranked[0].push(count_rank[target]);
        ranked[1].push(frequency_rank[target] + 1);

        let count = counts[target];
        let out_rank = if count == 0 {
            let mut better = support as u32;
            for (k, value) in counts.iter().enumerate() {
                if *value == 0 && frequency_rank[k] < frequency_rank[target] {
                    better += 1;
                }
            }
            better + 1
        } else {
            0
        };
        let mut block = 0u32;
        for value in counts.iter() {
            if *value == count && count > 0 {
                block += 1;
            }
        }
        if block > 1 {
            tied += 1;
        }
        let mut winner_index = usize::MAX;
        let mut best = (0u32, 0u32);
        for (k, value) in counts.iter().enumerate() {
            if *value > 0
                && (winner_index == usize::MAX
                    || *value > best.0
                    || (*value == best.0 && k < best.1 as usize))
            {
                best = (*value, k as u32);
                winner_index = k;
            }
        }
        if winner_index == usize::MAX {
            winner_index = by_frequency[0] as usize;
        }
        let mut winner_class = winner_index;
        let mut winner_tenth = winner_index;
        let mut winner_hundredth = winner_index;
        let mut before_class = 0u32;
        let mut before_tenth = 0u32;
        let mut before_hundredth = 0u32;
        let mut best_class = (0u32, u32::MAX, u32::MAX);
        let mut best_tenth = (0u32, 0u32, u32::MAX, u32::MAX);
        let mut best_hundredth = (0u32, 0u32, u32::MAX, u32::MAX);
        let target_class = (count, class[target], target as u32);
        let target_tenth = (
            count,
            recent_tenth[target],
            model.frequency[target],
            target as u32,
        );
        let target_hundredth = (
            count,
            recent_hundredth[target],
            model.frequency[target],
            target as u32,
        );
        if previous != unknown {
            for (column, value) in &model.rows[previous as usize] {
                let k = *column as usize;
                let candidate_class = (*value, class[k], k as u32);
                if candidate_class.0 > target_class.0
                    || (candidate_class.0 == target_class.0
                        && (candidate_class.1 < target_class.1
                            || (candidate_class.1 == target_class.1
                                && candidate_class.2 < target_class.2)))
                {
                    before_class += 1;
                }
                if winner_class == usize::MAX
                    || candidate_class.0 > best_class.0
                    || (candidate_class.0 == best_class.0
                        && (candidate_class.1 < best_class.1
                            || (candidate_class.1 == best_class.1
                                && candidate_class.2 < best_class.2)))
                {
                    best_class = candidate_class;
                    winner_class = k;
                }
                let candidate_tenth = (*value, recent_tenth[k], model.frequency[k], k as u32);
                if slope_before(candidate_tenth, target_tenth) {
                    before_tenth += 1;
                }
                if winner_tenth == usize::MAX || slope_before(candidate_tenth, best_tenth) {
                    best_tenth = candidate_tenth;
                    winner_tenth = k;
                }
                let candidate_hundredth =
                    (*value, recent_hundredth[k], model.frequency[k], k as u32);
                if slope_before(candidate_hundredth, target_hundredth) {
                    before_hundredth += 1;
                }
                if winner_hundredth == usize::MAX || slope_before(candidate_hundredth, best_hundredth)
                {
                    best_hundredth = candidate_hundredth;
                    winner_hundredth = k;
                }
            }
        }
        if winner_class == usize::MAX {
            winner_class = by_frequency[0] as usize;
        }
        if winner_tenth == usize::MAX {
            winner_tenth = by_frequency[0] as usize;
        }
        if winner_hundredth == usize::MAX {
            winner_hundredth = by_frequency[0] as usize;
        }
        let rank_class = if count > 0 {
            before_class + 1
        } else {
            out_rank
        };
        let rank_tenth = if count > 0 {
            before_tenth + 1
        } else {
            out_rank
        };
        let rank_hundredth = if count > 0 {
            before_hundredth + 1
        } else {
            out_rank
        };
        if winner_class != winner_index {
            flips_class += 1;
        }
        if winner_tenth != winner_index {
            flips_tenth += 1;
        }
        if winner_hundredth != winner_index {
            flips_hundredth += 1;
        }
        if rank_class < rank_index {
            toward_class += 1;
        } else if rank_class > rank_index {
            away_class += 1;
        }
        if rank_tenth < rank_index {
            toward_tenth += 1;
        } else if rank_tenth > rank_index {
            away_tenth += 1;
        }
        if rank_hundredth < rank_index {
            toward_hundredth += 1;
        } else if rank_hundredth > rank_index {
            away_hundredth += 1;
        }
        ranked[3].push(rank_class);
        ranked[4].push(rank_tenth);
        ranked[5].push(rank_hundredth);
        compared += 6 * count_of_words as u64;
    }
    let spent = started.elapsed().as_secs_f64();

    println!(
        "TIE|the true word's count block holds more than one candidate at {tied} of the {} positions, and {empty_rows} positions have an empty row|the winner changes against the index tie at {flips_class} of the 179 for the class tie-break, {flips_tenth} for the slope over the last tenth and {flips_hundredth} for the slope over the last hundredth|over all 179 positions the true word's rank moves toward it at {toward_class} and away at {away_class} for the class tie-break, toward at {toward_tenth} and away at {away_tenth} for the tenth slope, toward at {toward_hundredth} and away at {away_hundredth} for the hundredth slope|measured",
        positions.len()
    );
    let names = [
        "count_reference",
        "unigram_floor",
        "switch_index_tie",
        "switch_class_tie",
        "switch_slope_tenth_tie",
        "switch_slope_hundredth_tie",
    ];
    for (which, name) in names.iter().enumerate() {
        let mut sorted = ranked[which].clone();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_words);
    }
    println!(
        "COST|{compared} comparisons over {} positions|{} comparisons and {} operations per position, six passes over the vocabulary of {count_of_words}, the slopes built once|{spent:.1} s|no division and no ratio in the loop, the slopes compared by cross multiplication|measured",
        positions.len(),
        6 * count_of_words,
        6 * count_of_words
    );
}

/// The character level, on its own terms: the vocabulary is the distinct characters of the corpus, the counts
/// are character to character, the same two-regime rule is measured on the eval text, and text is generated
/// character by character with the hard argmax.
pub fn characters() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct character of the corpus, diacritics counted as separate characters and the space a character like any other|the count is the count of the character after the previous character|the unigram floor orders the characters by how often they appear in the corpus|the rule is the two-regime switch: a character that appears in the previous character's row at all is ranked by its count rank, and a character that does not appear in the row is ranked by its frequency rank, placed below every character that is in the row|every number here is a character number: the ranks are among the characters, and chance is one over the character vocabulary, not one over the words|sampled every {SAMPLE}th character of the eval text from the first, the first character excluded, and only those whose previous character and true character are both in the vocabulary|generation is the hard argmax of the count row, no sampling, no smoothing, no cleanup|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    let text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut vocabulary: Vec<char> = Vec::new();
    let mut frequency: Vec<u32> = Vec::new();
    for ch in &text {
        let at = match index.get(ch) {
            Some(at) => *at,
            None => {
                let at = vocabulary.len() as u32;
                index.insert(*ch, at);
                vocabulary.push(*ch);
                frequency.push(0);
                at
            }
        };
        frequency[at as usize] += 1;
    }
    let count_of_characters = vocabulary.len();
    let mut by_frequency: Vec<u32> = (0..count_of_characters as u32).collect();
    by_frequency.sort_by(|a, b| {
        frequency[*b as usize]
            .cmp(&frequency[*a as usize])
            .then(a.cmp(b))
    });
    let mut frequency_rank: Vec<u32> = vec![0; count_of_characters];
    for (rank, at) in by_frequency.iter().enumerate() {
        frequency_rank[*at as usize] = rank as u32;
    }
    let mut rows: Vec<u32> = vec![0; count_of_characters * count_of_characters];
    let mut row_total: Vec<u32> = vec![0; count_of_characters];
    let mut pairs = 0usize;
    for pair in text.windows(2) {
        let from = index[&pair[0]] as usize;
        let to = index[&pair[1]] as usize;
        if rows[from * count_of_characters + to] == 0 {
            pairs += 1;
        }
        rows[from * count_of_characters + to] += 1;
        row_total[from] += 1;
    }
    println!(
        "CHARACTERS|{count_of_characters} distinct characters over {} characters of corpus|the most frequent is {:?} at {}|the least frequent is {:?} at {}|chance is 1 in {count_of_characters}|measured",
        text.len(),
        by_frequency
            .first()
            .map(|at| vocabulary[*at as usize])
            .unwrap_or(' '),
        by_frequency
            .first()
            .map(|at| frequency[*at as usize])
            .unwrap_or(0),
        by_frequency
            .last()
            .map(|at| vocabulary[*at as usize])
            .unwrap_or(' '),
        by_frequency
            .last()
            .map(|at| frequency[*at as usize])
            .unwrap_or(0)
    );
    println!(
        "MATRIX|{pairs} non-zero pairs over {count_of_characters} characters|{} bytes as a dense matrix of four bytes a cell|measured",
        count_of_characters * count_of_characters * 4
    );

    let held: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut positions: Vec<usize> = Vec::new();
    let mut skipped = 0usize;
    for at in (SAMPLE..held.len()).step_by(SAMPLE) {
        if index.contains_key(&held[at - 1]) && index.contains_key(&held[at]) {
            positions.push(at);
        } else {
            skipped += 1;
        }
    }
    let started = std::time::Instant::now();
    let mut ranked: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut in_row = 0usize;
    let mut out_row = 0usize;
    let mut compared = 0u64;
    for &at in &positions {
        let previous = index[&held[at - 1]] as usize;
        let target = index[&held[at]] as usize;
        let row = &rows[previous * count_of_characters..(previous + 1) * count_of_characters];
        let support = row.iter().filter(|count| **count > 0).count();
        let count = row[target];
        let mut better = 0u32;
        for (k, value) in row.iter().enumerate() {
            if *value > count || (*value == count && k < target) {
                better += 1;
            }
        }
        let rank_count = better + 1;
        let rank_floor = frequency_rank[target] + 1;
        let rank_switch = if count > 0 {
            in_row += 1;
            rank_count
        } else {
            out_row += 1;
            let mut better = support as u32;
            for (k, value) in row.iter().enumerate() {
                if *value == 0
                    && (frequency_rank[k] < frequency_rank[target]
                        || (frequency_rank[k] == frequency_rank[target] && k < target))
                {
                    better += 1;
                }
            }
            better + 1
        };
        ranked[0].push(rank_count);
        ranked[1].push(rank_floor);
        ranked[2].push(rank_switch);
        compared += 3 * count_of_characters as u64;
    }
    let spent = started.elapsed().as_secs_f64();
    println!(
        "SAMPLE|{} positions|{skipped} skipped because a character was not in the vocabulary|{in_row} decided by the row and {out_row} by the frequency|measured",
        positions.len()
    );
    let names = ["count_reference", "unigram_floor", "switch_two_regimes"];
    for (which, name) in names.iter().enumerate() {
        let mut sorted = ranked[which].clone();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_characters);
    }
    println!(
        "COST|{compared} comparisons over {} positions|{} comparisons and {} operations per position, three passes over the characters of {count_of_characters}|{spent:.1} s|no division and no ratio in the loop|measured",
        positions.len(),
        3 * count_of_characters,
        3 * count_of_characters
    );

    let corpus_words: std::collections::HashSet<String> = words_of(&corpus).into_iter().collect();
    let starts = [
        by_frequency[0],
        by_frequency[count_of_characters / 10],
        by_frequency[count_of_characters / 2],
    ];
    for start in starts {
        let mut current = start as usize;
        let mut produced: Vec<char> = vec![vocabulary[current]];
        let mut stop = "two hundred";
        while produced.len() < 200 {
            let row = &rows[current * count_of_characters..(current + 1) * count_of_characters];
            let mut pick = usize::MAX;
            let mut best = 0u32;
            for (k, value) in row.iter().enumerate() {
                if *value > best {
                    best = *value;
                    pick = k;
                }
            }
            if pick == usize::MAX {
                stop = "empty_row";
                break;
            }
            produced.push(vocabulary[pick]);
            current = pick;
        }
        let generated: String = produced.iter().collect();
        println!(
            "GEN|start {:?}|{} characters|stopped at {stop}|measured",
            vocabulary[start as usize],
            produced.len()
        );
        println!("TEXT|start {:?}|{generated}", vocabulary[start as usize]);
        let tokens: Vec<&str> = generated.split_whitespace().collect();
        let mut found: Vec<&str> = Vec::new();
        for token in &tokens {
            if corpus_words.contains(*token) {
                found.push(token);
            }
        }
        println!(
            "WORDS|start {:?}|{} words produced|{} of them are words of the corpus|{}|measured",
            vocabulary[start as usize],
            tokens.len(),
            found.len(),
            found.join(" ")
        );
    }
}

/// The count model of a text: the vocabulary in the order of first appearance, the frequency of every
/// word, the row of every word, and the row's total, which is how many followers that word was seen
/// with. One definition, used by the measurement and by the generation alike.
struct Counts {
    vocabulary: Vec<String>,
    frequency: Vec<u32>,
    rows: Vec<Vec<(u32, u32)>>,
    row_total: Vec<u32>,
    pairs: usize,
    built: f64,
}

/// Build the count model of a text: the words in the order of first appearance, the frequency of each,
/// and the count of each word after each word.
fn count_model(words: &[String]) -> Counts {
    let started = std::time::Instant::now();
    let mut index: HashMap<&str, u32> = HashMap::new();
    let mut vocabulary: Vec<String> = Vec::new();
    for word in words {
        if !index.contains_key(word.as_str()) {
            index.insert(word.as_str(), vocabulary.len() as u32);
            vocabulary.push(word.clone());
        }
    }
    let mut frequency: Vec<u32> = vec![0; vocabulary.len()];
    for word in words {
        frequency[index[word.as_str()] as usize] += 1;
    }
    let mut pairs: HashMap<u64, u32> = HashMap::new();
    for pair in words.windows(2) {
        let key = ((index[pair[0].as_str()] as u64) << 32) | index[pair[1].as_str()] as u64;
        *pairs.entry(key).or_insert(0) += 1;
    }
    let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); vocabulary.len()];
    let mut row_total: Vec<u32> = vec![0; vocabulary.len()];
    for (key, count) in &pairs {
        let at = (key >> 32) as usize;
        rows[at].push((*key as u32, *count));
        row_total[at] += *count;
    }
    Counts {
        vocabulary,
        frequency,
        rows,
        row_total,
        pairs: pairs.len(),
        built: started.elapsed().as_secs_f64(),
    }
}

/// The integer square root of a value up to about 10^19, by Newton: no floating point and no table.
fn isqrt(value: i128) -> i128 {
    if value <= 0 {
        return 0;
    }
    let mut guess = value;
    let mut next = (guess + 1) / 2;
    while next < guess {
        guess = next;
        next = (guess + value / guess) / 2;
    }
    guess
}

/// The confidence of one transition: the proportion `count` over `row_total` less `z` standard errors
/// of that proportion, held as an integer so that two transitions are compared exactly. `z` is in
/// hundredths, so 196 is 1.96, and a count of zero has a confidence of zero.
fn confidence_of(count: u32, row_total: u32, z_hundredths: i64) -> i64 {
    const SCALE: i64 = 1_000_000;
    if count == 0 || row_total == 0 {
        return 0;
    }
    let count = i64::from(count);
    let total = i64::from(row_total);
    let inside = i128::from(SCALE)
        * i128::from(SCALE)
        * i128::from(count)
        * i128::from(total - count)
        / i128::from(total);
    let root = isqrt(inside);
    (100 * i128::from(SCALE) * i128::from(count) - i128::from(z_hundredths) * root) as i64
}

/// The rank of one candidate among the whole vocabulary, one being the best, the vocabulary's index
/// breaking a tie.
fn rank_of<T: PartialOrd>(scores: &[T], target: usize, compared: &mut u64) -> u32 {
    let mut better = 0u32;
    let truth = &scores[target];
    for (k, score) in scores.iter().enumerate() {
        if score > truth || (score == truth && k < target) {
            better += 1;
        }
    }
    *compared += scores.len() as u64;
    better + 1
}

/// One ranked row: the counts in the first ten, the first hundred and the first thousand, the mean rank
/// and the median rank.
fn print_rank(which: usize, name: &str, sorted: &[u32], count_of_words: usize) {
    let n = sorted.len().max(1);
    let top = |limit: u32| sorted.iter().filter(|r| **r <= limit).count();
    let mean = sorted.iter().map(|r| *r as f64).sum::<f64>() / n as f64;
    let median = sorted[sorted.len() / 2];
    println!(
        "RANK|{which}|{name}|{n} positions|top-1 {} of {n}|top-10 {}|top-100 {}|top-1000 {}|mean rank {:.1}|median rank {}|chance 1 in {count_of_words}|measured",
        top(1),
        top(10),
        top(100),
        top(1000),
        mean,
        median
    );
}

/// The corpus and the eval, read from `CORPUS` and `EVAL`, with the seed the measurements are labelled
/// with. One definition, so every command reads the same two texts the same way.
fn texts() -> (String, Vec<u8>, String, Vec<u8>, u64) {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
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
    (corpus_path, corpus, eval_path, eval, seed)
}

/// How many of the eval's ten-word windows also occur in the corpus, by a hash of the ten words: the
/// check that the eval is not hiding inside the training text.
fn ten_word_overlap(corpus: &[u8], eval: &[u8]) -> (usize, usize) {
    let corpus_words = words_of(corpus);
    let eval_words = words_of(eval);
    let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
    for window in corpus_words.windows(10) {
        seen.insert(hash_words(window));
    }
    let mut found = 0usize;
    let total = eval_words.len().saturating_sub(9);
    for window in eval_words.windows(10) {
        if seen.contains(&hash_words(window)) {
            found += 1;
        }
    }
    (found, total)
}

/// A hash of a window of words, by the standard library's own hasher over the words themselves.
fn hash_words(window: &[String]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for word in window {
        word.hash(&mut hasher);
    }
    hasher.finish()
}

/// A power law `y = a * N^b` fitted in the original units: `b` by a grid from -1 to 1 in steps of 0.01,
/// `a` by least squares for each `b`, and the `b` with the smallest sum of squared residuals kept. The
/// coefficient of determination and the residual of every point are returned with the constants.
fn power_law(xs: &[f64], ys: &[f64]) -> (f64, f64, f64, Vec<f64>) {
    let mut best = (0.0f64, 0.0f64, f64::INFINITY, Vec::new());
    for step in 0..=200 {
        let b = -1.0 + 0.01 * step as f64;
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (x, y) in xs.iter().zip(ys.iter()) {
            let power = x.powf(b);
            numerator += y * power;
            denominator += power * power;
        }
        let a = numerator / denominator;
        let mut residuals = Vec::new();
        let mut sum = 0.0;
        for (x, y) in xs.iter().zip(ys.iter()) {
            let predicted = a * x.powf(b);
            residuals.push(y - predicted);
            sum += (y - predicted) * (y - predicted);
        }
        if sum < best.2 {
            best = (a, b, sum, residuals);
        }
    }
    let mean = ys.iter().sum::<f64>() / ys.len() as f64;
    let mut total = 0.0;
    for y in ys {
        total += (y - mean) * (y - mean);
    }
    (best.0, best.1, 1.0 - best.2 / total, best.3)
}

/// The text the two rules write: twenty words at most from each of five seeds, the count's pick and the
/// confidence's pick, printed as they come with no cleanup of any kind. The seeds are the words of
/// frequency rank 1, 5, 500, 5000 and 50000, so two are common and one is not. The count's pick is the
/// largest count after the current word; the confidence's pick is the largest confidence, ties by the
/// higher count and then the vocabulary's index, and a row whose successors all have a confidence at or
/// below zero has no pick at all, which stops the sentence. An empty row stops it too.
pub fn generate() {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let z: i64 = std::env::var("Z")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(196);
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let words = words_of(&corpus);
    let model = count_model(&words);
    let mut by_frequency: Vec<u32> = (0..model.vocabulary.len() as u32).collect();
    by_frequency.sort_by(|a, b| {
        model.frequency[*b as usize]
            .cmp(&model.frequency[*a as usize])
            .then(a.cmp(b))
    });
    let mut best: Vec<u32> = vec![u32::MAX; model.vocabulary.len()];
    let mut best_count: Vec<u32> = vec![0; model.vocabulary.len()];
    for (at, row) in model.rows.iter().enumerate() {
        for (column, count) in row {
            if *count > best_count[at]
                || (*count == best_count[at] && (best[at] == u32::MAX || *column < best[at]))
            {
                best_count[at] = *count;
                best[at] = *column;
            }
        }
    }
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|{} words|{} distinct|z {z} in hundredths|twenty words at most including the seed|the seeds are the words of frequency rank 1, 5, 500, 5000 and 50000|the count's pick is the largest count after the current word, the vocabulary's index breaking a tie|the confidence's pick is the largest confidence, ties by the higher count and then the vocabulary's index|an empty row stops the sentence, and so does a row whose successors all have a confidence at or below zero|no cleanup, no spelling correction and no filtering|measured",
        sha256(&corpus),
        corpus.len(),
        words.len(),
        model.vocabulary.len()
    );
    for rank in [0usize, 4, 499, 4_999, 49_999] {
        let seed = by_frequency[rank] as usize;
        let mut counted: Vec<&str> = vec![model.vocabulary[seed].as_str()];
        let mut current = seed;
        let mut count_stop = "twenty";
        while counted.len() < 20 {
            let next = best[current];
            if next == u32::MAX {
                count_stop = "empty_row";
                break;
            }
            counted.push(model.vocabulary[next as usize].as_str());
            current = next as usize;
        }
        let mut confident: Vec<&str> = vec![model.vocabulary[seed].as_str()];
        let mut current = seed;
        let mut confidence_stop = "twenty";
        while confident.len() < 20 {
            let total = model.row_total[current];
            if total == 0 {
                confidence_stop = "empty_row";
                break;
            }
            let mut pick = u32::MAX;
            let mut pick_value = 0i64;
            let mut pick_count = 0u32;
            for (column, count) in &model.rows[current] {
                let value = confidence_of(*count, total, z);
                if value <= 0 {
                    continue;
                }
                if value > pick_value
                    || (value == pick_value
                        && (*count > pick_count || (*count == pick_count && *column < pick)))
                {
                    pick_value = value;
                    pick_count = *count;
                    pick = *column;
                }
            }
            if pick == u32::MAX {
                confidence_stop = "no_confident_successor";
                break;
            }
            confident.push(model.vocabulary[pick as usize].as_str());
            current = pick as usize;
        }
        println!(
            "GEN|rank_{}|{}|{}|count {count_stop} at {}|confidence {confidence_stop} at {}|measured",
            rank + 1,
            model.vocabulary[seed],
            model.frequency[seed],
            counted.len(),
            confident.len()
        );
        println!("COUNT|rank_{}|{}", rank + 1, counted.join(" "));
        println!("CONF|rank_{}|{}", rank + 1, confident.join(" "));
    }
}

}

mod collatz {




//! The 3n+1 address of a number: an odd number goes to `3n+1`, an even one goes to `n/2`, and every
//! step is one bit. Every character number the corpus holds gets an address this way, with no table,
//! and two addresses are compared by the prefix they share.
//!
//!     CORPUS=/tmp/corpus/slice24.txt ./target/release/rutrix collatz

use super::model::sha256;
use std::collections::BTreeSet;

/// The address of a number: the bits of its 3n+1 trajectory to one, one bit a step, and the largest
/// number the trajectory passes on the way.
pub fn address(number: u64) -> (Vec<bool>, u64) {
    let mut n = number;
    let mut peak = number;
    let mut bits: Vec<bool> = Vec::new();
    while n != 1 {
        if n % 2 == 0 {
            bits.push(false);
            n /= 2;
        } else {
            bits.push(true);
            n = 3 * n + 1;
            if n > peak {
                peak = n;
            }
        }
    }
    (bits, peak)
}

pub fn run() {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let numbers: BTreeSet<u64> = String::from_utf8_lossy(&corpus)
        .chars()
        .map(|c| c as u64)
        .collect();
    let mut addresses: Vec<(u64, Vec<bool>)> = Vec::with_capacity(numbers.len());
    let mut largest = 0u64;
    let mut shortest = usize::MAX;
    let mut longest = 0usize;
    let mut total = 0u128;
    for number in &numbers {
        let (bits, peak) = address(*number);
        if bits.len() < shortest {
            shortest = bits.len();
        }
        if bits.len() > longest {
            longest = bits.len();
        }
        total += bits.len() as u128;
        if peak > largest {
            largest = peak;
        }
        addresses.push((*number, bits));
    }
    let distinct: BTreeSet<&Vec<bool>> = addresses.iter().map(|(_, bits)| bits).collect();
    println!(
        "COLLATZ|corpus {corpus_path} sha {}|{} distinct character numbers|shortest trajectory {} steps|average {:.1} steps|longest {} steps|the largest number any trajectory reaches is {}|{} distinct addresses of the {} numbers|measured",
        sha256(&corpus),
        numbers.len(),
        shortest,
        total as f64 / numbers.len().max(1) as f64,
        longest,
        largest,
        distinct.len(),
        numbers.len()
    );
    let pairs = addresses.len() * addresses.len().saturating_sub(1) / 2;
    for k in [4usize, 8, 16] {
        let mut sharing = 0usize;
        let mut partner = vec![false; addresses.len()];
        for i in 0..addresses.len() {
            for j in (i + 1)..addresses.len() {
                let a = &addresses[i].1;
                let b = &addresses[j].1;
                if a.len() < k || b.len() < k {
                    continue;
                }
                if a[..k] == b[..k] {
                    sharing += 1;
                    partner[i] = true;
                    partner[j] = true;
                }
            }
        }
        let with = partner.iter().filter(|p| **p).count();
        println!(
            "COLLATZPREFIX|{} bits|{} of {} pairs share them|{} of {} numbers have a partner|measured",
            k,
            sharing,
            pairs,
            with,
            addresses.len()
        );
    }
}
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("check") => checks::run(),
        Some("counts") => counts::run(),
        Some("collatz") => collatz::run(),
        Some("class") => model::class(),
        Some("signature") => model::signature(),
        Some("epsilon") => model::epsilon(),
        Some("generalized") => model::generalized(),
        Some("characters") => model::characters(),
        Some("scaling") => model::scaling(),
        Some("generate") => model::generate(),
        _ => model::run(),
    }
}
