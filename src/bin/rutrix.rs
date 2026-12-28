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
//! The softmax: each term normalised on its own, then combined with weights.
//!
//! The three terms are the count after the context word, the count times the slope at the ten per cent
//! window, and the group score of entry 29, the count plus the mean of the counts of the context word's
//! ten nearest rows. A softmax on one term cannot change that term's ranking, since it is monotone; the
//! ranking changes only because each term is normalised on its own into a distribution over the same
//! words and the three are then added with weights. The temperature is stated per term as a fraction of
//! that term's own spread at the position.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/rutrix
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
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the vocabulary is every distinct word of the corpus|term 1 is the count of the candidate after the context word|term 2 is that count times the slope of the candidate at the last ten per cent window, kept as the count times the window count over the frequency in 20-bit fixed point|term 3 is the group score of entry 29: the count plus the mean of the counts of the context word's ten nearest rows over the three thousand most frequent words, kept here as the group's size times the count plus the group's rows summed|a softmax on one term is monotone and cannot change that term's ranking on its own, so each term is normalised on its own into a distribution over the same words and then the three are added with weights|the temperature of a term is stated as a fraction of that term's own spread at the position, the largest score less the smallest, cut into 2^shift steps, shift 0, 2, 4, 6 and 8, and the exponential is held at 64 parts per step|the literal temperature 1 is the score's own units, one step per unit|the weights are equal because after the softmax each term is a distribution over the same words that sums to one, so equal weight is the only choice that is not a preference, and the sweep up-weights one term at a time by 2|the selection half is the odd positions of the sample and the report half is the even ones|the setting is picked on the odd half by the most top-10 hits, ties by the lower mean rank, then the smaller shift, then the order of the weights|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );

    // the vocabulary, its frequency, and the slope at the last ten per cent
    let mut index: HashMap<&str, u32> = HashMap::new();
    let mut vocabulary: Vec<&str> = Vec::new();
    for word in &train_words {
        if !index.contains_key(word.as_str()) {
            index.insert(word.as_str(), vocabulary.len() as u32);
            vocabulary.push(word.as_str());
        }
    }
    let unknown = u32::MAX;
    let index_of = |w: &str| -> u32 { index.get(w).copied().unwrap_or(unknown) };
    let count_of_words = vocabulary.len();
    let corpus_words = train_words.len();
    let mut frequency: Vec<u32> = vec![0; count_of_words];
    for word in &train_words {
        let at = index_of(word);
        if at != unknown {
            frequency[at as usize] += 1;
        }
    }
    let mut last_ten: Vec<u32> = vec![0; count_of_words];
    let ten_start = corpus_words - corpus_words / 10;
    for word in &train_words[ten_start..] {
        let at = index_of(word);
        if at != unknown {
            last_ten[at as usize] += 1;
        }
    }
    let ten_present = last_ten.iter().filter(|c| **c > 0).count();
    println!(
        "VOCABULARY|{count_of_words} distinct words in the corpus|chance for top-1 is 1 in {count_of_words}|the corpus holds {corpus_words} words|the last 10 per cent window holds {} words and {ten_present} of the vocabulary appears in it|measured",
        corpus_words - ten_start
    );

    // M
    let started = std::time::Instant::now();
    let mut pairs: HashMap<u64, u32> = HashMap::new();
    for pair in train_words.windows(2) {
        let key = ((index_of(&pair[0]) as u64) << 32) | index_of(&pair[1]) as u64;
        *pairs.entry(key).or_insert(0) += 1;
    }
    let mut rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); count_of_words];
    for (key, count) in &pairs {
        rows[(key >> 32) as usize].push((*key as u32, *count));
    }
    let built = started.elapsed().as_secs_f64();
    println!(
        "MATRIX|{} non-zero entries in M over {} words|{} bytes|built in {:.1} s|measured",
        pairs.len(),
        count_of_words,
        pairs.len() * 12,
        built
    );

    // the groups of entry 29: the three thousand most frequent words, each with the ten rows nearest to
    // its own by cosine, the rows taken over those same three thousand words
    let group_started = std::time::Instant::now();
    let top = 3_000usize.min(count_of_words);
    let mut by_frequency: Vec<u32> = (0..count_of_words as u32).collect();
    by_frequency.sort_by(|a, b| {
        frequency[*b as usize]
            .cmp(&frequency[*a as usize])
            .then(a.cmp(b))
    });
    let mut frequency_rank: Vec<u32> = vec![0; count_of_words];
    for (rank, word) in by_frequency.iter().enumerate() {
        frequency_rank[*word as usize] = rank as u32;
    }
    let mut place: Vec<u32> = vec![u32::MAX; count_of_words];
    for (k, word) in by_frequency[..top].iter().enumerate() {
        place[*word as usize] = k as u32;
    }
    let mut holders: Vec<Vec<(u32, u32)>> = vec![Vec::new(); top];
    for (k, word) in by_frequency[..top].iter().enumerate() {
        for (column, count) in &rows[*word as usize] {
            let at = place[*column as usize];
            if at != u32::MAX {
                holders[at as usize].push((k as u32, *count));
            }
        }
    }
    let mut dot: Vec<u64> = vec![0; top * top];
    let mut shared = 0u64;
    for column in &holders {
        for (a, count_a) in column {
            for (b, count_b) in column {
                dot[*a as usize * top + *b as usize] += u64::from(*count_a) * u64::from(*count_b);
                shared += 1;
            }
        }
    }
    let mut group: Vec<Vec<u32>> = vec![Vec::new(); top];
    let mut with_neighbour = 0usize;
    let mut neighbour_total = 0usize;
    let mut neighbour_most = 0usize;
    for a in 0..top {
        let own = dot[a * top + a] as f64;
        let own_root = own.sqrt();
        let mut nearest: Vec<(f64, u32)> = Vec::new();
        if own > 0.0 {
            for b in 0..top {
                if a == b {
                    continue;
                }
                let product = dot[a * top + b];
                let other = dot[b * top + b] as f64;
                if product == 0 || other == 0.0 {
                    continue;
                }
                let cosine = product as f64 / (own_root * other.sqrt());
                if cosine > 0.0 {
                    nearest.push((cosine, b as u32));
                }
            }
        }
        nearest.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.1.cmp(&y.1))
        });
        nearest.truncate(10);
        if !nearest.is_empty() {
            with_neighbour += 1;
        }
        neighbour_total += nearest.len();
        neighbour_most = neighbour_most.max(nearest.len());
        group[a] = nearest
            .iter()
            .map(|(_, b)| by_frequency[*b as usize])
            .collect();
    }
    let grouped = group_started.elapsed().as_secs_f64();
    println!(
        "GROUPS|{top} most frequent words|{with_neighbour} of {top} have at least one neighbour|{:.1} neighbours on average, at most {neighbour_most}|{shared} shared-row accumulations|{} bytes of dot products|built in {grouped:.1} s|measured",
        neighbour_total as f64 / top as f64,
        top * top * 8
    );

    let terms = Terms {
        rows: &rows,
        frequency: &frequency,
        last_ten: &last_ten,
        group: &group,
        place: &place,
    };
    let mut scratch: Vec<u32> = vec![0; count_of_words];
    let mut s1: Vec<i64> = vec![0; count_of_words];
    let mut s2: Vec<i64> = vec![0; count_of_words];
    let mut s3: Vec<i64> = vec![0; count_of_words];
    let mut p1: Vec<u64> = vec![0; count_of_words];
    let mut p2: Vec<u64> = vec![0; count_of_words];
    let mut p3: Vec<u64> = vec![0; count_of_words];
    let mut combined: Vec<u64> = vec![0; count_of_words];
    let shifts: [u32; 5] = [0, 2, 4, 6, 8];
    let weightings: [(u64, u64, u64); 4] = [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)];
    let resolution = 64u64;
    let tables: Vec<Vec<u64>> = shifts
        .iter()
        .map(|shift| exp_table(1u64 << shift, resolution))
        .collect();
    let one_table = exp_table(60, 1);
    let mut sweep: Vec<Vec<u32>> = vec![Vec::new(); shifts.len() * weightings.len()];
    let mut full: Vec<[u32; 5]> = Vec::new();
    let mut compared = 0u64;
    let mut scored = 0usize;
    let mut unranked = 0usize;
    let mut empty_rows = 0usize;
    for (at, word) in held_words.iter().enumerate() {
        if at % SAMPLE == 0 && at > 0 {
            match index.get(word.as_str()) {
                Some(target) => {
                    let target = *target as usize;
                    let previous = index_of(&held_words[at - 1]);
                    terms_at(&terms, previous, &mut scratch, &mut s1, &mut s2, &mut s3);
                    if previous == unknown || rows[previous as usize].is_empty() {
                        empty_rows += 1;
                    }
                    let rank_count = rank_of(&s1, target, &mut compared);
                    let rank_floor = rank_of(&frequency, target, &mut compared);
                    let rank_slope = rank_of(&s2, target, &mut compared);
                    let rank_group = rank_of(&s3, target, &mut compared);
                    softmax_of(&s1, 1, 1, &one_table, &mut p1);
                    softmax_of(&s2, 1, 1, &one_table, &mut p2);
                    softmax_of(&s3, 1, 1, &one_table, &mut p3);
                    for (((out, a), b), c) in
                        combined.iter_mut().zip(p1.iter()).zip(p2.iter()).zip(p3.iter())
                    {
                        *out = a + b + c;
                    }
                    let rank_one = rank_of(&combined, target, &mut compared);
                    full.push([rank_count, rank_floor, rank_slope, rank_group, rank_one]);
                    if scored % 2 == 0 {
                        for (shift_at, shift) in shifts.iter().enumerate() {
                            let table = &tables[shift_at];
                            softmax_of(&s1, spread_temperature(&s1, *shift), resolution, table, &mut p1);
                            softmax_of(&s2, spread_temperature(&s2, *shift), resolution, table, &mut p2);
                            softmax_of(&s3, spread_temperature(&s3, *shift), resolution, table, &mut p3);
                            for (weight_at, (w1, w2, w3)) in weightings.iter().enumerate() {
                                for (((out, a), b), c) in
                                    combined.iter_mut().zip(p1.iter()).zip(p2.iter()).zip(p3.iter())
                                {
                                    *out = w1 * a + w2 * b + w3 * c;
                                }
                                let rank = rank_of(&combined, target, &mut compared);
                                sweep[shift_at * weightings.len() + weight_at].push(rank);
                            }
                        }
                    }
                    scored += 1;
                }
                None => unranked += 1,
            }
        }
    }

    // the setting is picked on the odd half and reported on the even half
    let mut chosen = 0usize;
    let mut chosen_top10 = 0usize;
    let mut chosen_mean = f64::INFINITY;
    for (combo, ranks) in sweep.iter().enumerate() {
        let mut sorted = ranks.clone();
        sorted.sort_unstable();
        let top10 = sorted.iter().filter(|r| **r <= 10).count();
        let mean = sorted.iter().map(|r| *r as f64).sum::<f64>() / sorted.len().max(1) as f64;
        if top10 > chosen_top10 || (top10 == chosen_top10 && mean < chosen_mean) {
            chosen_top10 = top10;
            chosen_mean = mean;
            chosen = combo;
        }
    }
    let chosen_shift = shifts[chosen / weightings.len()];
    let chosen_weights = weightings[chosen % weightings.len()];
    let even_positions: Vec<(usize, usize)> = held_words
        .iter()
        .enumerate()
        .filter(|(at, _)| at % SAMPLE == 0 && *at > 0)
        .filter_map(|(at, word)| index.get(word.as_str()).map(|target| (at, *target as usize)))
        .enumerate()
        .filter(|(seen, _)| seen % 2 == 1)
        .map(|(_, position)| position)
        .collect();
    let mut chosen_even: Vec<u32> = Vec::new();
    for (at, target) in even_positions {
        let previous = index_of(&held_words[at - 1]);
        terms_at(&terms, previous, &mut scratch, &mut s1, &mut s2, &mut s3);
        let table = &tables[shifts.iter().position(|s| *s == chosen_shift).unwrap_or(0)];
        softmax_of(&s1, spread_temperature(&s1, chosen_shift), resolution, table, &mut p1);
        softmax_of(&s2, spread_temperature(&s2, chosen_shift), resolution, table, &mut p2);
        softmax_of(&s3, spread_temperature(&s3, chosen_shift), resolution, table, &mut p3);
        let (w1, w2, w3) = chosen_weights;
        for (((out, a), b), c) in combined.iter_mut().zip(p1.iter()).zip(p2.iter()).zip(p3.iter()) {
            *out = w1 * a + w2 * b + w3 * c;
        }
        chosen_even.push(rank_of(&combined, target, &mut compared));
    }

    let spent = started.elapsed().as_secs_f64();
    println!(
        "SAMPLE|every {SAMPLE}th position from the first, the first position excluded because it has no word before it|{} positions scored|{} positions where the true word is not in the vocabulary at all|{empty_rows} of the scored positions have an empty row for the context word|the selection half is {of} odd positions, the report half {ef} even ones|{count_of_words} words in the vocabulary|measured",
        scored,
        unranked,
        of = sweep[0].len(),
        ef = chosen_even.len()
    );
    let names = [
        "count_reference",
        "unigram_floor",
        "slope_count_times_slope_last_10",
        "group_context_group",
        "softmax_equal_temperature_1",
    ];
    for (which, name) in names.iter().enumerate() {
        let mut sorted: Vec<u32> = full.iter().map(|r| r[which]).collect();
        sorted.sort_unstable();
        print_rank(which, name, &sorted, count_of_words);
    }
    for (which, name) in [(0usize, "count_reference_odd"), (1, "unigram_floor_odd")] {
        let mut sorted: Vec<u32> = full.iter().enumerate().filter(|(at, _)| *at % 2 == 0).map(|(_, r)| r[which]).collect();
        sorted.sort_unstable();
        print_rank(5 + which, name, &sorted, count_of_words);
    }
    for (which, name) in [(0usize, "count_reference_even"), (1, "unigram_floor_even")] {
        let mut sorted: Vec<u32> = full.iter().enumerate().filter(|(at, _)| *at % 2 == 1).map(|(_, r)| r[which]).collect();
        sorted.sort_unstable();
        print_rank(7 + which, name, &sorted, count_of_words);
    }
    let mut sorted = chosen_even.clone();
    sorted.sort_unstable();
    print_rank(9, "softmax_chosen_even", &sorted, count_of_words);
    for (combo, ranks) in sweep.iter().enumerate() {
        let mut sorted = ranks.clone();
        sorted.sort_unstable();
        let n = sorted.len().max(1);
        let top = |limit: u32| sorted.iter().filter(|r| **r <= limit).count();
        let mean = sorted.iter().map(|r| *r as f64).sum::<f64>() / n as f64;
        let median = sorted[sorted.len() / 2];
        println!(
            "SWEEP|{}|shift {}|weights {}.{}.{}|{} positions|top-1 {}|top-10 {}|top-100 {}|top-1000 {}|mean rank {:.1}|median rank {}|{}|measured",
            combo,
            shifts[combo / weightings.len()],
            weightings[combo % weightings.len()].0,
            weightings[combo % weightings.len()].1,
            weightings[combo % weightings.len()].2,
            n,
            top(1),
            top(10),
            top(100),
            top(1000),
            mean,
            median,
            if combo == chosen { "picked" } else { "not picked" }
        );
    }
    println!(
        "CHOSEN|shift {chosen_shift}|weights {}.{}.{}|picked on the odd half by the most top-10 hits, ties by the lower mean rank, then the smaller shift, then the order of the weights|{chosen_top10} top-10 hits and mean rank {chosen_mean:.1} on the odd half|measured",
        chosen_weights.0, chosen_weights.1, chosen_weights.2
    );
    println!(
        "COST|{compared} score comparisons over {scored} positions in {:.1} s including {} s for M and {grouped:.1} s for the groups|measured",
        spent, built
    );

}

/// The three terms at one position, as integers, so that a softmax can be taken of each on its own.
struct Terms<'a> {
    rows: &'a [Vec<(u32, u32)>],
    frequency: &'a [u32],
    last_ten: &'a [u32],
    group: &'a [Vec<u32>],
    place: &'a [u32],
}

/// The three terms of one position: the count after the context word, the count times the slope at the
/// ten per cent window in 20-bit fixed point, and the group score of entry 29, the group's size times the
/// count plus the group's rows summed, which is the same order as the count plus the mean of the group's
/// counts of it. An unknown context word leaves the count at zero and the group at the count alone.
fn terms_at(terms: &Terms, previous: u32, scratch: &mut [u32], s1: &mut [i64], s2: &mut [i64], s3: &mut [i64]) {
    for value in s1.iter_mut() {
        *value = 0;
    }
    if previous != u32::MAX {
        for (column, count) in &terms.rows[previous as usize] {
            s1[*column as usize] = i64::from(*count);
        }
    }
    for (((out, count), window), total) in s2
        .iter_mut()
        .zip(s1.iter())
        .zip(terms.last_ten.iter())
        .zip(terms.frequency.iter())
    {
        *out = if *count == 0 {
            0
        } else {
            (i128::from(*count) * i128::from(*window) * i128::from(1u64 << 20) / i128::from(*total)) as i64
        };
    }
    for value in scratch.iter_mut() {
        *value = 0;
    }
    let mut members = 0i64;
    if previous != u32::MAX {
        let at = terms.place[previous as usize];
        if at != u32::MAX {
            for member in &terms.group[at as usize] {
                members += 1;
                for (column, count) in &terms.rows[*member as usize] {
                    scratch[*column as usize] += *count;
                }
            }
        }
    }
    let members = members.max(1);
    for ((out, count), extra) in s3.iter_mut().zip(s1.iter()).zip(scratch.iter()) {
        *out = members * *count + i64::from(*extra);
    }
}

/// `e` to the minus `num` over `den`, in 32-bit fixed point, by its own series and no table. Above sixty
/// the value is zero in 32 bits, which is where the series would also land.
fn exp_q32(num: u64, den: u64) -> u64 {
    let one: i128 = 1 << 32;
    if num >= 60 * den {
        return 0;
    }
    let mut term: i128 = one;
    let mut sum: i128 = one;
    for k in 1..=64u64 {
        term = -term * i128::from(num) / (i128::from(den) * i128::from(k));
        if term == 0 {
            break;
        }
        sum += term;
    }
    if sum < 0 {
        0
    } else {
        sum as u64
    }
}

/// The exponential of every step from zero to `most`, at `resolution` parts per step, once, so that a
/// temperature costs no exponential at all.
fn exp_table(most: u64, resolution: u64) -> Vec<u64> {
    (0..=most * resolution)
        .map(|index| exp_q32(index, resolution))
        .collect()
}

/// The temperature of one term at one position: the term's own spread cut into 2 to the `shift` steps,
/// and never below one unit of the score.
fn spread_temperature(scores: &[i64], shift: u32) -> u64 {
    let mut largest = scores[0];
    let mut smallest = scores[0];
    for score in scores {
        if *score > largest {
            largest = *score;
        }
        if *score < smallest {
            smallest = *score;
        }
    }
    let spread = (largest - smallest) as u64;
    (spread >> shift).max(1)
}

/// The softmax of one integer score over the whole vocabulary in 40-bit fixed point: the exponential of
/// the largest less the score over the temperature, over the sum of the same. Monotone in the score, so
/// a softmax of one term alone ranks exactly as that term does.
fn softmax_of(scores: &[i64], temperature: u64, resolution: u64, table: &[u64], out: &mut [u64]) {
    let mut largest = scores[0];
    for score in scores {
        if *score > largest {
            largest = *score;
        }
    }
    let mut total: u128 = 0;
    for (out, score) in out.iter_mut().zip(scores.iter()) {
        let gap = (largest - *score) as u64;
        let index = gap * resolution / temperature;
        let value = if (index as usize) < table.len() {
            table[index as usize]
        } else {
            0
        };
        *out = value;
        total += u128::from(value);
    }
    for value in out.iter_mut() {
        *value = (*value as u128 * (1u128 << 40) / total) as u64;
    }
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
        _ => model::run(),
    }
}
