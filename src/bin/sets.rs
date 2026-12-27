//! A word as the set of its Eisenstein prime factors.
//!
//! Z[w] is a unique factorisation domain, so a word's number has exactly one factorisation into primes.
//! The word is then a set of primes rather than a number, and two words are compared by the Jaccard
//! distance of their sets. A collision is impossible unless the two numbers are equal, so any collision
//! that survives is the encoding wrapping and not the factorisation failing.
//!
//! Usage:
//!   CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/primes

use rutrix::hex::characters;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
struct E {
    a: i128,
    b: i128,
}

fn mul(x: E, y: E) -> Option<E> {
    let a = x.a.checked_mul(y.a)?.checked_sub(x.b.checked_mul(y.b)?)?;
    let b = x.a.checked_mul(y.b)?.checked_add(x.b.checked_mul(y.a)?)?.checked_sub(x.b.checked_mul(y.b)?)?;
    Some(E { a, b })
}

/// The conjugate of a + bw is a + bw^2 = (a - b) - bw.
fn conjugate(x: E) -> E {
    E { a: x.a - x.b, b: -x.b }
}

/// N(a + bw) = a^2 - ab + b^2.
fn norm(x: E) -> i128 {
    x.a * x.a - x.a * x.b + x.b * x.b
}

/// Multiplication by w^turns.
fn turn(x: E, turns: u32) -> E {
    match turns % 3 {
        0 => x,
        1 => E { a: -x.b, b: x.a - x.b },
        _ => E { a: x.b - x.a, b: -x.a },
    }
}

/// The character's number: its own code point, four bits in each of the two parts, with one added to the
/// first so that nothing lands on zero.
fn character_number(code_point: u32) -> E {
    E {
        a: (code_point & 0xF) as i128 + 1,
        b: ((code_point >> 4) & 0xF) as i128,
    }
}

/// The word's number: the product of its characters' numbers, turned by w once for each position so that
/// the order survives the product.
fn word_number(points: &[u32]) -> Option<E> {
    let mut product = E { a: 1, b: 0 };
    for (index, point) in points.iter().enumerate() {
        product = mul(product, character_number(*point))?;
        product = turn(product, index as u32);
    }
    Some(product)
}

fn is_rational_prime(value: i128) -> bool {
    if value < 2 {
        return false;
    }
    let mut divisor = 2i128;
    while divisor * divisor <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 1;
    }
    true
}

/// An Eisenstein integer is prime when its norm is a rational prime, or when it is an associate of a
/// rational prime congruent to two modulo three, whose norm is the square of that prime.
fn is_prime(z: E) -> bool {
    if z.a == 0 && z.b == 0 {
        return false;
    }
    if is_rational_prime(norm(z)) {
        return true;
    }
    z.b == 0 && is_rational_prime(z.a.abs()) && z.a.abs() % 3 == 2
}

/// The same prime up to a unit: of the six associates, the smallest pair.
fn canonical(z: E) -> E {
    let mut best = z;
    let inside = |value: E| value.a > 0 && value.b >= 0 && value.b < value.a;
    for turns in 0..3u32 {
        let turned = turn(z, turns);
        for sign in [1i128, -1] {
            let candidate = E { a: sign * turned.a, b: sign * turned.b };
            let better = match (inside(candidate), inside(best)) {
                (true, false) => true,
                (false, true) => false,
                _ => (candidate.a, candidate.b) < (best.a, best.b),
            };
            if better {
                best = candidate;
            }
        }
    }
    best
}

/// Every Eisenstein prime that can divide a word's number. Every character's number has a norm of at
/// most 721, so the word's norm is a product of such numbers and no prime outside this list can appear.
fn primes() -> Vec<E> {
    let mut out: Vec<E> = Vec::new();
    for a in -40i128..=40 {
        for b in -40i128..=40 {
            let z = E { a, b };
            if !is_prime(z) {
                continue;
            }
            let key = canonical(z);
            if !out.contains(&key) {
                out.push(key);
            }
        }
    }
    out
}

/// Divide out every factor of the prime and of its conjugate, and return how many were taken.
#[allow(dead_code, reason = "the factoring helper of the prime reading; nothing calls it yet")]
fn take(number: &mut E, prime: E) -> usize {
    let mut taken = 0;
    for candidate in [prime, conjugate(prime)] {
        let size = norm(candidate);
        if size <= 1 {
            continue;
        }
        loop {
            let scaled = match mul(*number, conjugate(candidate)) {
                Some(value) => value,
                None => return taken,
            };
            if scaled.a % size != 0 || scaled.b % size != 0 {
                break;
            }
            *number = E { a: scaled.a / size, b: scaled.b / size };
            taken += 1;
        }
    }
    taken
}

/// Divide by one prime class and return how many times it went in.
fn take_one(number: &mut E, prime: E) -> usize {
    let size = norm(prime);
    if size <= 1 {
        return 0;
    }
    let mut taken = 0;
    loop {
        let scaled = match mul(*number, conjugate(prime)) {
            Some(value) => value,
            None => return taken,
        };
        if scaled.a % size != 0 || scaled.b % size != 0 {
            break;
        }
        *number = E { a: scaled.a / size, b: scaled.b / size };
        taken += 1;
    }
    taken
}

fn show(primes: &[E]) -> String {
    let mut line = String::from("{");
    for (index, prime) in primes.iter().enumerate() {
        if index > 0 {
            line.push(',');
        }
        line.push_str(&format!("({},{})", prime.a, prime.b));
    }
    line.push('}');
    line
}

fn share(a: &[E], b: &[E]) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut both = 0usize;
    let mut either = 0usize;
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            both += 1;
            either += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            either += 1;
            i += 1;
        } else {
            either += 1;
            j += 1;
        }
    }
    either += (a.len() - i) + (b.len() - j);
    if either == 0 {
        0.0
    } else {
        both as f64 / either as f64
    }
}

fn factor(word: &[u32], list: &[E]) -> Option<Vec<E>> {
    let mut rest = word_number(word)?;
    let mut out: Vec<E> = Vec::new();
    for prime in list.iter() {
        let taken = take_one(&mut rest, *prime);
        for _ in 0..taken {
            out.push(*prime);
        }
    }
    if norm(rest) != 1 {
        return None;
    }
    out.sort();
    Some(out)
}

fn main() -> Result<(), String> {
    let path = std::env::var("CORPUS").map_err(|_| "CORPUS is the text".to_string())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let chars = characters(&bytes);
    let mut seen: std::collections::HashSet<Vec<u32>> = std::collections::HashSet::new();
    let mut words: Vec<Vec<u32>> = Vec::new();
    let mut current: Vec<u32> = Vec::new();
    for character in chars.iter() {
        if (0x0600..=0x06ff).contains(character) {
            current.push(*character);
        } else if !current.is_empty() {
            if current.len() >= 3 && !seen.contains(&current) {
                seen.insert(current.clone());
                words.push(current.clone());
            }
            current.clear();
        }
    }
    let limit: usize = std::env::var("LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000);
    words.truncate(limit);
    let list = primes();
    let mut multisets: Vec<Vec<E>> = Vec::with_capacity(words.len());
    for word in words.iter() {
        multisets.push(factor(word, &list).ok_or("a word overflowed")?);
    }
    let mut distinct: std::collections::HashSet<Vec<E>> = std::collections::HashSet::new();
    for set in multisets.iter() {
        distinct.insert(set.clone());
    }
    let size = multisets.iter().map(|set| set.len() as f64).sum::<f64>() / multisets.len() as f64;
    println!(
        "PRIMEFORM|{} words|{} primes|{} distinct multisets|{:.2} primes a word|measured",
        words.len(),
        list.len(),
        distinct.len(),
        size
    );
    for word in ["كتب", "بتك", "كتاب", "علم", "عالم", "قال", "الله", "محمد"].iter() {
        let codes = characters(word.as_bytes());
        if let Some(index) = words.iter().position(|candidate| *candidate == codes) {
            println!("EXAMPLE|{word} = {}|measured", show(&multisets[index]));
        }
    }
    let mut checked = 0usize;
    let mut line = String::new();
    for prime in list.iter().take(6) {
        let size = norm(*prime);
        if is_rational_prime(size) {
            checked += 1;
        }
        line.push_str(&format!("({},{}) N {size} | ", prime.a, prime.b));
    }
    println!("PRIMALITY|{line}{checked} of 6 have a rational prime norm|measured");
    let probe = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
    let mut built: Vec<Vec<E>> = Vec::new();
    for word in probe.iter() {
        built.push(factor(&characters(word.as_bytes()), &list).unwrap_or_default());
    }
    let mut line = String::new();
    let mut identical = 0;
    for i in 0..built.len() {
        for j in i + 1..built.len() {
            let value = share(&built[i], &built[j]);
            if value == 1.0 {
                identical += 1;
            }
            line.push_str(&format!("{} {} {value:.3} | ", probe[i], probe[j]));
        }
    }
    println!("PERM|{line}{identical} of 10 pairs identical|measured");
    // the roots against random words of the same lengths
    let groups: Vec<Vec<&str>> = vec![
        vec!["كتب", "كاتب", "مكتوب", "كتابة"],
        vec!["علم", "عالم", "معلم", "تعليم"],
        vec!["درس", "دراسة"],
    ];
    let lookup: HashMap<Vec<u32>, usize> = words.iter().enumerate().map(|(index, word)| (word.clone(), index)).collect();
    let mut state = 11u64;
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    for group in groups.iter() {
        let found: Vec<usize> = group.iter().filter_map(|word| lookup.get(&characters(word.as_bytes())).copied()).collect();
        if found.len() < 2 {
            continue;
        }
        let mut inside = 0f64;
        let mut outside = 0f64;
        let mut count = 0f64;
        let mut pairs = 0f64;
        for i in 0..found.len() {
            for j in 0..found.len() {
                if i >= j {
                    continue;
                }
                inside += share(&multisets[found[i]], &multisets[found[j]]);
                count += 1.0;
                let (left, right) = (words[found[i]].len(), words[found[j]].len());
                let pool_left: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == left).collect();
                let pool_right: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == right).collect();
                for _ in 0..200 {
                    let a = pool_left[draw() % pool_left.len()];
                    let b = pool_right[draw() % pool_right.len()];
                    outside += share(&multisets[a], &multisets[b]);
                    pairs += 1.0;
                }
            }
        }
        println!(
            "ROOT|{}|within {:.3} over {} pairs|same lengths {:.3} over {} pairs|measured",
            group.join("/"),
            inside / count,
            count as usize,
            outside / pairs,
            pairs as usize
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_prime_prints_in_the_positive_real_part_form() {
        for prime in primes() {
            let shown = canonical(prime);
            assert!(shown.a > 0, "{prime:?} printed as {shown:?}");
            assert!(shown.b >= 0 && shown.b < shown.a, "{prime:?} printed as {shown:?}");
            assert_eq!(norm(shown), norm(prime));
            assert_eq!(canonical(shown), shown, "canonical is not idempotent on {prime:?}");
        }
    }

    #[test]
    fn a_repeated_prime_is_counted_twice() {
        let list = primes();
        let first = canonical(list[0]);
        let second = canonical(list[1]);
        let twice = vec![first, first];
        let once = vec![first];
        let mixed = vec![first, second];
        assert_eq!(share(&twice, &twice), 1.0);
        assert!(share(&twice, &once) < 1.0, "a multiset must not read as a set");
        assert!(share(&twice, &once) > 0.0);
        assert!(share(&twice, &mixed) < share(&twice, &once));
    }
}
