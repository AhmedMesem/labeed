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
    for turns in 0..3u32 {
        let turned = turn(z, turns);
        for sign in [1i128, -1] {
            let candidate = E { a: sign * turned.a, b: sign * turned.b };
            if (candidate.a, candidate.b) < (best.a, best.b) {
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

const DIM: usize = 10;
const BLADES: usize = 1 << DIM;

/// e_a e_b = sign e_(a xor b), the sign being the parity of the swaps needed to bring b past a.
fn blade_product(a: usize, b: usize) -> (i128, usize) {
    let mut swaps = 0u32;
    for i in 0..DIM {
        if (b >> i) & 1 == 1 {
            swaps += (a >> (i + 1)).count_ones();
        }
    }
    let sign = if swaps % 2 == 0 { 1 } else { -1 };
    (sign, a ^ b)
}

/// The character's vector: its own basis blade plus one shared direction. The shared direction is what
/// stops the product collapsing to a single blade — a product of two basis blades is one blade and a
/// sign, so 255 blades would give only 255 by 2 states and the words would collide far worse.
fn vector_of(code_point: u32, shared: i128) -> Vec<(usize, i128)> {
    // the blade comes from the character's own code point and not from its place in the alphabet, so it
    // does not change with the corpus. Blade zero is the scalar, so one is added to keep every character
    // on a proper blade.
    let own = (code_point as usize % (BLADES - 1)) + 1;
    vec![(own, 1i128), (1usize, shared)]
}

/// One step of the geometric product: a multivector times a vector.
fn multiply(mv: &[i128; BLADES], vector: &[(usize, i128)], out: &mut [i128; BLADES]) -> bool {
    for value in out.iter_mut() {
        *value = 0;
    }
    for (blade, value) in mv.iter().enumerate() {
        if *value == 0 {
            continue;
        }
        for (basis, coefficient) in vector.iter() {
            let (sign, target) = blade_product(blade, *basis);
            let term = match value.checked_mul(*coefficient) {
                Some(term) => term,
                None => return false,
            };
            match out[target].checked_add(sign * term) {
                Some(sum) => out[target] = sum,
                None => return false,
            }
        }
    }
    true
}

fn word_multivector(codes: &[usize], points: &[u32], shared: i128) -> ([i128; BLADES], usize) {
    let mut current = [0i128; BLADES];
    current[0] = 1;
    let mut next = [0i128; BLADES];
    let mut used = 0usize;
    for code in codes.iter() {
        if !multiply(&current, &vector_of(points[*code], shared), &mut next) {
            break;
        }
        current = next;
        used += 1;
    }
    (current, used)
}


fn blade_set(word: &[u32]) -> Vec<usize> {
    let codes: Vec<usize> = (0..word.len()).collect();
    let number = word_multivector(&codes, word, 1).0;
    let mut out: Vec<usize> = Vec::new();
    for (blade, value) in number.iter().enumerate() {
        if *value != 0 {
            out.push(blade);
        }
    }
    out
}

fn show(set: &[usize]) -> String {
    let mut line = String::from("{");
    for (index, value) in set.iter().enumerate() {
        if index > 0 {
            line.push(',');
        }
        line.push_str(&value.to_string());
    }
    line.push('}');
    line
}

fn share(a: &[usize], b: &[usize]) -> f64 {
    let mut both = 0usize;
    for value in a.iter() {
        if b.contains(value) {
            both += 1;
        }
    }
    let either = a.len() + b.len() - both;
    if either == 0 {
        0.0
    } else {
        both as f64 / either as f64
    }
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
    let at: HashMap<E, usize> = list.iter().enumerate().map(|(index, prime)| (*prime, index)).collect();
    let mut prime_sets: Vec<Vec<usize>> = Vec::with_capacity(words.len());
    let mut blade_sets: Vec<Vec<usize>> = Vec::with_capacity(words.len());
    for word in words.iter() {
        let mut rest = word_number(word).ok_or("a word overflowed the integers")?;
        let mut set: Vec<usize> = Vec::new();
        for prime in list.iter() {
            if take_one(&mut rest, *prime) > 0 {
                set.push(at[prime]);
            }
        }
        prime_sets.push(set);
        blade_sets.push(blade_set(word));
    }
    let mut distinct_prime: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    let mut distinct_blade: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    for set in prime_sets.iter() {
        distinct_prime.insert(set.clone());
    }
    for set in blade_sets.iter() {
        distinct_blade.insert(set.clone());
    }
    let mean = |sets: &Vec<Vec<usize>>| sets.iter().map(|set| set.len() as f64).sum::<f64>() / sets.len() as f64;
    println!(
        "SET|{} words|{} primes|prime sets {} distinct|blade sets {} distinct|{:.2} primes a set|{:.2} blades a set|measured",
        words.len(),
        list.len(),
        distinct_prime.len(),
        distinct_blade.len(),
        mean(&prime_sets),
        mean(&blade_sets)
    );
    for word in ["كتب", "كتاب", "علم", "عالم", "قال", "الله", "عليه", "محمد"].iter() {
        let codes = characters(word.as_bytes());
        if let Some(index) = words.iter().position(|candidate| *candidate == codes) {
            println!(
                "EXAMPLE|{word} = {}|blades {}|measured",
                show(&prime_sets[index]),
                show(&blade_sets[index])
            );
        }
    }
    let probe = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
    let mut built: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for word in probe.iter() {
        let points = characters(word.as_bytes());
        let mut rest = word_number(&points).unwrap_or(E { a: 0, b: 0 });
        let mut set: Vec<usize> = Vec::new();
        for prime in list.iter() {
            if take_one(&mut rest, *prime) > 0 {
                set.push(at[prime]);
            }
        }
        built.push((set, blade_set(&points)));
    }
    let mut line = String::new();
    let mut same_prime = 0;
    let mut same_blade = 0;
    for i in 0..built.len() {
        for j in i + 1..built.len() {
            let p = share(&built[i].0, &built[j].0);
            let b = share(&built[i].1, &built[j].1);
            if p == 1.0 {
                same_prime += 1;
            }
            if b == 1.0 {
                same_blade += 1;
            }
            line.push_str(&format!("{} {} primes {p:.3} blades {b:.3} | ", probe[i], probe[j]));
        }
    }
    println!("PERM|{line}{same_prime} of 10 prime pairs identical|{same_blade} of 10 blade pairs identical|measured");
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
        let mut inside_prime = 0f64;
        let mut inside_blade = 0f64;
        let mut outside_prime = 0f64;
        let mut outside_blade = 0f64;
        let mut count = 0f64;
        let mut pairs = 0f64;
        for i in 0..found.len() {
            for j in 0..found.len() {
                if i >= j {
                    continue;
                }
                inside_prime += share(&prime_sets[found[i]], &prime_sets[found[j]]);
                inside_blade += share(&blade_sets[found[i]], &blade_sets[found[j]]);
                count += 1.0;
                let (left, right) = (words[found[i]].len(), words[found[j]].len());
                let pool_left: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == left).collect();
                let pool_right: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == right).collect();
                for _ in 0..200 {
                    let a = pool_left[draw() % pool_left.len()];
                    let b = pool_right[draw() % pool_right.len()];
                    outside_prime += share(&prime_sets[a], &prime_sets[b]);
                    outside_blade += share(&blade_sets[a], &blade_sets[b]);
                    pairs += 1.0;
                }
            }
        }
        println!(
            "ROOT|{}|primes within {:.3} against {:.3}|blades within {:.3} against {:.3}|measured",
            group.join("/"),
            inside_prime / count,
            outside_prime / pairs,
            inside_blade / count,
            outside_blade / pairs
        );
    }
    Ok(())
}
