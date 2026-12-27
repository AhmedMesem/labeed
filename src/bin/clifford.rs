//! A word as a multivector of Cl(8), in exact integer arithmetic.
//!
//! Every character is a vector: character k gets a one in the blade for k mod 8 and a one in the blade
//! for (k / 8) mod 8. A word is the ordered geometric product of its characters' vectors, which is a
//! multivector of 256 integer components.
//!
//! THE POINT OF THE ALGEBRA IS THAT ONE OBJECT CARRIES BOTH PROPERTIES. The scalar part of a geometric
//! product of vectors is their dot product, which is symmetric and therefore blind to the order; the
//! bivector part is their wedge product, which is antisymmetric and therefore carries the order. So the
//! root should live in the scalar part and the order in the bivector, and the two are measured
//! separately here.
//!
//! Usage:
//!   CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/clifford

use rutrix::hex::characters;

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

/// Three distances: over the whole multivector, over the scalar part alone, over the bivector part alone.
fn distances(a: &[i128; BLADES], b: &[i128; BLADES]) -> (f64, f64, f64) {
    let (mut whole, mut scalar, mut bivector) = (0f64, 0f64, 0f64);
    for blade in 0..BLADES {
        let difference = (a[blade] - b[blade]) as f64;
        whole += difference * difference;
        let grade = (blade as u32).count_ones();
        if grade == 0 {
            scalar += difference * difference;
        } else if grade == 2 {
            bivector += difference * difference;
        }
    }
    (whole.sqrt(), scalar.abs(), bivector.sqrt())
}

fn main() -> Result<(), String> {
    let corpus_path = std::env::var("CORPUS").map_err(|_| "CORPUS is the training text".to_string())?;
    let corpus = std::fs::read(&corpus_path).map_err(|e| format!("{corpus_path}: {e}"))?;
    let chars = characters(&corpus);
    let mut alphabet: Vec<u32> = Vec::new();
    for character in chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let index_of = |character: u32| alphabet.iter().position(|item| *item == character).unwrap_or(0);
    let mut seen: std::collections::HashMap<Vec<usize>, ()> = std::collections::HashMap::new();
    let mut words: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for character in chars.iter() {
        if (0x0600..=0x06ff).contains(character) {
            current.push(index_of(*character));
        } else if !current.is_empty() {
            if current.len() >= 3 && !seen.contains_key(&current) {
                seen.insert(current.clone(), ());
                words.push(current.clone());
            }
            current.clear();
        }
    }
    // the encoding has to be injective, and the product has to spread over the grades
    let shared: i128 = std::env::var("C").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut vectors: Vec<Vec<(usize, i128)>> = Vec::new();
    for code in 0..alphabet.len() {
        let vector = vector_of(alphabet[code], shared);
        if !vectors.contains(&vector) {
            vectors.push(vector);
        }
    }
    // a thousand and twenty-four components times a hundred thousand words is more arithmetic than a
    // run can afford, so the lexicon is capped and the cap is reported with every number
    let limit: usize = std::env::var("LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000);
    words.truncate(limit);
    let numbers: Vec<[i128; BLADES]> = words.iter().map(|word| word_multivector(word, &alphabet, shared).0).collect();
    let spread: f64 = numbers.iter().map(|number| number.iter().filter(|value| **value != 0).count() as f64).sum::<f64>() / numbers.len() as f64;
    let capped = words.iter().filter(|word| word_multivector(word, &alphabet, shared).1 < word.len()).count();
    let show = |word: &Vec<usize>| -> String { word.iter().filter_map(|code| char::from_u32(alphabet[*code])).collect() };
    let mut distinct: std::collections::HashSet<Vec<i128>> = std::collections::HashSet::new();
    for number in numbers.iter() {
        distinct.insert(number.to_vec());
    }
    println!(
        "CLIFFORD|{} characters give {} distinct vectors|{} words|{} distinct multivectors|{:.1} non-zero components in an average word|{capped} words hit the integer ceiling|measured",
        alphabet.len(),
        vectors.len(),
        words.len(),
        distinct.len(),
        spread
    );
    // the permutations
    let probe = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
    let mut probes: Vec<[i128; BLADES]> = Vec::new();
    for word in probe.iter() {
        let codes: Vec<usize> = characters(word.as_bytes()).iter().map(|c| index_of(*c)).collect();
        let number = word_multivector(&codes, &alphabet, shared).0;
        probes.push(number);
        println!(
            "ORDER|{word}|scalar {}|bivector norm {:.1}|measured",
            number[0],
            distances(&number, &[0i128; BLADES]).2
        );
    }
    let mut equal = 0;
    for i in 0..probes.len() {
        for j in i + 1..probes.len() {
            if probes[i] == probes[j] {
                equal += 1;
            }
        }
    }
    println!("ORDERCOLLISIONS|{equal} of 10 permutation pairs equal|measured");
    // the roots, with the scalar and the bivector parts reported apart
    let groups: Vec<Vec<&str>> = vec![
        vec!["كتب", "كاتب", "مكتوب", "كتابة"],
        vec!["علم", "عالم", "معلم", "تعليم"],
        vec!["درس", "دارس", "مدرس", "دراسة"],
    ];
    for group in groups.iter() {
        let found: Vec<Vec<usize>> = group.iter().map(|word| characters(word.as_bytes()).iter().map(|c| index_of(*c)).collect()).collect();
        let mut inside = (0f64, 0f64, 0f64);
        let mut count = 0f64;
        for i in 0..found.len() {
            for j in i + 1..found.len() {
                let (whole, scalar, bivector) = distances(&word_multivector(&found[i], &alphabet, shared).0, &word_multivector(&found[j], &alphabet, shared).0);
                inside.0 += whole;
                inside.1 += scalar;
                inside.2 += bivector;
                count += 1.0;
            }
        }
        let longest = found.iter().map(|word| word.len()).max().unwrap_or(3);
        let pool: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == longest).take(40).collect();
        let mut outside = (0f64, 0f64, 0f64);
        let mut pairs = 0f64;
        for i in 0..pool.len() {
            for j in i + 1..pool.len() {
                let (whole, scalar, bivector) = distances(&numbers[pool[i]], &numbers[pool[j]]);
                outside.0 += whole;
                outside.1 += scalar;
                outside.2 += bivector;
                pairs += 1.0;
            }
        }
        println!(
            "GROUP|{}|within whole {:.3e} scalar {:.3e} bivector {:.3e}|random length {} whole {:.3e} scalar {:.3e} bivector {:.3e}|measured",
            group.join("/"),
            inside.0 / count,
            inside.1 / count,
            inside.2 / count,
            longest,
            outside.0 / pairs,
            outside.1 / pairs,
            outside.2 / pairs
        );
    }
    // the curve: one line with the three numbers the parameter is judged on
    {
        let mut root_scalar = 0f64;
        let mut root_count = 0f64;
        let mut random_scalar = 0f64;
        let mut random_count = 0f64;
        for group in groups.iter() {
            let found: Vec<Vec<usize>> = group.iter().map(|word| characters(word.as_bytes()).iter().map(|c| index_of(*c)).collect()).collect();
            for i in 0..found.len() {
                for j in i + 1..found.len() {
                    root_scalar += distances(&word_multivector(&found[i], &alphabet, shared).0, &word_multivector(&found[j], &alphabet, shared).0).1;
                    root_count += 1.0;
                }
            }
            let longest = found.iter().map(|word| word.len()).max().unwrap_or(3);
            let pool: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == longest).take(40).collect();
            for i in 0..pool.len() {
                for j in i + 1..pool.len() {
                    random_scalar += distances(&numbers[pool[i]], &numbers[pool[j]]).1;
                    random_count += 1.0;
                }
            }
        }
        let mut permutation_bivector = f64::INFINITY;
        for i in 0..probes.len() {
            for j in i + 1..probes.len() {
                permutation_bivector = permutation_bivector.min(distances(&probes[i], &probes[j]).2);
            }
        }
        println!(
            "CURVE|c {shared}|{} distinct of {}|root scalar {:.3e} against random {:.3e}|smallest bivector gap between permutations {:.3e}|{equal} of 10 permutation pairs equal|{capped} capped|measured",
            distinct.len(),
            words.len(),
            root_scalar / root_count,
            random_scalar / random_count,
            permutation_bivector
        );
    }
    // the correlation, on a sample
    let step = (words.len() / 300).max(1);
    let sample: Vec<usize> = (0..words.len()).step_by(step).take(300).collect();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..sample.len() {
        for j in i + 1..sample.len() {
            let (a, b) = (&words[sample[i]], &words[sample[j]]);
            let mut previous: Vec<usize> = (0..=b.len()).collect();
            let mut row = vec![0usize; b.len() + 1];
            for p in 1..=a.len() {
                row[0] = p;
                for q in 1..=b.len() {
                    let substitution = previous[q - 1] + if a[p - 1] == b[q - 1] { 0 } else { 1 };
                    row[q] = (previous[q] + 1).min(row[q - 1] + 1).min(substitution);
                }
                std::mem::swap(&mut previous, &mut row);
            }
            let (whole, _, _) = distances(&numbers[sample[i]], &numbers[sample[j]]);
            xs.push((whole + 1.0).ln());
            ys.push(previous[b.len()] as f64 / a.len().max(b.len()).max(1) as f64);
        }
    }
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64);
    for index in 0..xs.len() {
        sxy += (xs[index] - mx) * (ys[index] - my);
        sxx += (xs[index] - mx).powi(2);
        syy += (ys[index] - my).powi(2);
    }
    println!("PAIRS|{} pairs|log distance against letters correlation {:+.4}|measured", xs.len(), sxy / (sxx * syy).sqrt());
    let _ = show;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(word: &str) -> [i128; BLADES] {
        let points = characters(word.as_bytes());
        let codes: Vec<usize> = (0..points.len()).collect();
        word_multivector(&codes, &points, 1).0
    }

    /// The five orderings of the same three letters must be five different multivectors. This is the
    /// whole claim of the build: the scalar carries the letters and the bivector carries their order.
    /// A change that makes the product blind to the order breaks here.
    #[test]
    fn the_permutations_are_five_different_multivectors() {
        let probes = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
        let built: Vec<[i128; BLADES]> = probes.iter().map(|word| number(word)).collect();
        let mut equal = 0;
        for i in 0..built.len() {
            for j in i + 1..built.len() {
                if built[i] == built[j] {
                    equal += 1;
                }
            }
        }
        assert_eq!(equal, 0, "two orderings gave the same multivector");
    }

    /// A character's vector is its own blade plus one shared direction, so two characters with
    /// different code points below the wrap never share a vector.
    #[test]
    fn a_character_keeps_its_own_blade() {
        let letters = "بتثجحخدذرزسشصضطظعغفقكلمنهويأإآةىءؤئ";
        let mut seen: Vec<Vec<(usize, i128)>> = Vec::new();
        for character in characters(letters.as_bytes()) {
            let vector = vector_of(character, 1);
            assert!(!seen.contains(&vector), "two characters share a vector");
            seen.push(vector);
        }
    }

    /// e_a e_b = -e_b e_a for two different blades, and a blade with itself is the scalar.
    #[test]
    fn two_blades_anticommute() {
        for first in 0..6 {
            for second in 0..6 {
                let a = 1usize << first;
                let b = 1usize << second;
                if a == b {
                    assert_eq!(blade_product(a, b), (1, 0), "e_a e_a is not the scalar");
                } else {
                    assert_eq!(blade_product(a, b).0, -blade_product(b, a).0, "e_a and e_b do not anticommute");
                }
            }
        }
    }
}
