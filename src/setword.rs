//! A word as a set of points, and the distance between two sets. Every point is a formula in the
//! byte and its position in the word, so nothing is stored per word and nothing per byte.
//!
//! `p(b, i) = p(b) + i * d`, where `p(b)` is the spiral point of the byte and `d` is a fixed point
//! of the lattice. The position is inside the point, so two words that are anagrams are different
//! sets: order is no longer lost.
//!
//! The distance between two sets is the symmetric Chamfer distance: every point of one set pays
//! the norm to its nearest point in the other, and the two sums are added. `|S xor T|` is kept as
//! a set helper but it is not the distance: it has a floor of `||S| - |T||`, which tracks word
//! length instead of content when the two sets differ in size.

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
    if k < 0 {
        None
    } else {
        Some(k as usize)
    }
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
        if let Some(index) = spiral_index(back)
            && index <= 255
            && spiral(index) == back
        {
            return Some((index as u8, position));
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
    let mut out: Vec<(i64, i64, i64)> = s.iter().filter(|p| t.binary_search(p).is_ok()).copied().collect();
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

/// The size of the symmetric difference, written as `|S| + |T| - 2|S and T|` so it is three
/// popcounts and nothing else. Not the distance: it has a size floor, see `chamfer`.
pub fn distance(s: &[(i64, i64, i64)], t: &[(i64, i64, i64)]) -> usize {
    size(s) + size(t) - 2 * size(&intersection(s, t))
}

/// The norm of a zero-sum triple: `3*(x^2+y^2+z^2)/2`, an integer because the squares of a
/// zero-sum triple are even.
pub fn norm3(p: (i64, i64, i64)) -> i64 {
    3 * (p.0 * p.0 + p.1 * p.1 + p.2 * p.2) / 2
}

/// The negative of a zero-sum triple, by two turns of the ring: `-(x, y, z) = turn(turn(x, y, z))`,
/// because `w + w^2 = -1`. No subtraction is needed anywhere the ring can turn instead.
pub fn negative3(u: (i64, i64, i64)) -> (i64, i64, i64) {
    let once = (u.2, u.0, u.1);
    let twice = (once.2, once.0, once.1);
    (once.0 + twice.0, once.1 + twice.1, once.2 + twice.2)
}

/// The sum of two zero-sum triples.
pub fn add3(x: (i64, i64, i64), y: (i64, i64, i64)) -> (i64, i64, i64) {
    (x.0 + y.0, x.1 + y.1, x.2 + y.2)
}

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
            assert_eq!(spiral_index(spiral(b as usize)), Some(b as usize), "byte {b}");
        }
    }

    #[test]
    fn a_small_d_collides_and_that_is_why_32_is_chosen() {
        let mut seen = std::collections::HashMap::new();
        let mut clashes = 0usize;
        for b in 0..=255u8 {
            for position in 0..=40usize {
                if seen.insert(point_at(b, position, (8, 0)), (b, position)).is_some() {
                    clashes += 1;
                }
            }
        }
        assert_eq!(clashes, 4440, "d = 8 clashes, which is why it is not the choice");
    }

    #[test]
    fn a_point_returns_its_byte_and_its_position() {
        for b in 0..=255u8 {
            for position in 0..=30usize {
                let p = point_at(b, position, D);
                assert_eq!(byte_and_position(p, D, 30), Some((b, position)), "byte {b} at {position}");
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
        assert_eq!(plain, plain2, "the anagram pair must collide without the position");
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
        assert_eq!(distance(&s, &t), 2, "the closest pair of the corpus must be 2 apart");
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
