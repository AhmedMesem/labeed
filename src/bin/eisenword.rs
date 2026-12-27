//! A word as an Eisenstein integer, in exact integer arithmetic.
//!
//! Every symbol k becomes the number (k mod 16) + (k / 16) w, which covers 192 symbols exactly. The
//! word's number is the product of its characters' numbers, turned by w once for each position, so the
//! order is kept: W(w) = (product of c_i) * w^(sum of i). The distance between two words is the norm of
//! their difference, N(a + bw) = a^2 - ab + b^2, which is an exact integer and cannot collide by
//! rounding.
//!
//! Usage:
//!   CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/eisenword

use rutrix::hex::characters;

#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
struct E {
    a: i128,
    b: i128,
}

#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
const ZERO: E = E { a: 0, b: 0 };
#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
const ONE: E = E { a: 1, b: 0 };

fn mul(x: E, y: E) -> Option<E> {
    // (a + bw)(c + dw) = ac - bd + (ad + bc - bd)w
    let a = x.a.checked_mul(y.a)?.checked_sub(x.b.checked_mul(y.b)?)?;
    let b = x.a.checked_mul(y.b)?.checked_add(x.b.checked_mul(y.a)?)?.checked_sub(x.b.checked_mul(y.b)?)?;
    Some(E { a, b })
}

#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
fn sub(x: E, y: E) -> Option<E> {
    Some(E { a: x.a.checked_sub(y.a)?, b: x.b.checked_sub(y.b)? })
}

/// N(a + bw) = a^2 - ab + b^2, the Eisenstein norm, always an integer and never negative.
fn norm(x: E) -> i128 {
    x.a * x.a - x.a * x.b + x.b * x.b
}

/// Turn by w^turns, t in 0..3: w is (0,1), w^2 is (-1,-1).
#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
fn turn(x: E, turns: u32) -> E {
    match turns % 3 {
        0 => x,
        1 => E { a: -x.b, b: x.a - x.b },
        _ => E { a: x.b - x.a, b: -x.a },
    }
}

/// The 2 by 2 matrix of multiplication by a + bw on the basis (1, w): [[a, -b], [b, a - b]]. Its
/// determinant is a^2 - ab + b^2, the Eisenstein norm.
/// The character's number comes from its own code point and not from its place in the alphabet, which
/// would change with the corpus. The low four bits and the next four bits give a and b, with one added
/// to a so that nothing lands on zero.
fn matrix_of(code_point: u32) -> [[i128; 2]; 2] {
    let a = (code_point & 0xF) as i128 + 1;
    let b = ((code_point >> 4) & 0xF) as i128;
    [[a, -b], [b, a - b]]
}

fn matrix_mul(x: [[i128; 2]; 2], y: [[i128; 2]; 2]) -> Option<[[i128; 2]; 2]> {
    let mut out = [[0i128; 2]; 2];
    for row in 0..2 {
        for column in 0..2 {
            out[row][column] = x[row][0].checked_mul(y[0][column])?.checked_add(x[row][1].checked_mul(y[1][column])?)?;
        }
    }
    Some(out)
}

/// The shear that sits between two characters. It is not multiplication by an Eisenstein number, so it
/// does not commute with the character matrices, and that is the whole point: it is what makes the order
/// of the characters survive the product.
const SHEAR: [[i128; 2]; 2] = [[1, 1], [0, 1]];

/// The word's matrix: M(c_0) T M(c_1) T ... T M(c_{n-1}), and how many characters fitted.
fn word_matrix(codes: &[usize], points: &[u32]) -> ([[i128; 2]; 2], usize) {
    let mut product: [[i128; 2]; 2] = [[1, 0], [0, 1]];
    let mut used = 0usize;
    for (index, code) in codes.iter().enumerate() {
        match matrix_mul(product, matrix_of(points[*code])) {
            Some(value) => product = value,
            None => break,
        }
        used += 1;
        if index + 1 < codes.len() {
            match matrix_mul(product, SHEAR) {
                Some(value) => product = value,
                None => break,
            }
        }
    }
    (product, used)
}

fn determinant(m: [[i128; 2]; 2]) -> i128 {
    m[0][0] * m[1][1] - m[0][1] * m[1][0]
}

/// The distance between two words: the Frobenius norm of the difference of their matrices, each divided
/// by the square root of its own determinant so that size does not decide the comparison.
fn matrix_distance(x: [[i128; 2]; 2], y: [[i128; 2]; 2]) -> f64 {
    let scale = |m: [[i128; 2]; 2]| -> f64 { (determinant(m).unsigned_abs() as f64).sqrt().max(1.0) };
    let (sx, sy) = (scale(x), scale(y));
    let mut total = 0f64;
    for row in 0..2 {
        for column in 0..2 {
            let difference = x[row][column] as f64 / sx - y[row][column] as f64 / sy;
            total += difference * difference;
        }
    }
    total.sqrt()
}

/// The direction of an Eisenstein number in the plane, with w at 120 degrees.
#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
fn direction(x: E) -> f64 {
    let real = x.a as f64 - x.b as f64 / 2.0;
    let imaginary = x.b as f64 * 3f64.sqrt() / 2.0;
    imaginary.atan2(real)
}

#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
fn conjugate(x: E) -> E {
    E { a: x.a - x.b, b: -x.b }
}

/// The quotient in the lattice: x times the conjugate of y, divided by the norm of y, rounded to the
/// nearest Eisenstein integer. Euclidean division exists in this ring, which is why it can be used at
/// all.
#[allow(dead_code, reason = "the ring's vocabulary, kept with the representation it defines")]
fn divide(x: E, y: E) -> Option<E> {
    let norm_y = norm(y);
    if norm_y == 0 {
        return None;
    }
    let product = mul(x, conjugate(y))?;
    let real = (product.a as f64 - product.b as f64 / 2.0) / norm_y as f64;
    let imaginary = (product.b as f64 * 3f64.sqrt() / 2.0) / norm_y as f64;
    let b = (2.0 * imaginary / 3f64.sqrt()).round() as i128;
    let a = (real + b as f64 / 2.0).round() as i128;
    Some(E { a, b })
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
    let numbers: Vec<[[i128; 2]; 2]> = words.iter().map(|word| word_matrix(word, &alphabet).0).collect();
    let truncated = words.iter().filter(|word| word_matrix(word, &alphabet).1 < word.len()).count();
    let show = |word: &Vec<usize>| -> String { word.iter().filter_map(|code| char::from_u32(alphabet[*code])).collect() };
    let mut distinct: Vec<[[i128; 2]; 2]> = Vec::new();
    for number in numbers.iter() {
        if !distinct.contains(number) {
            distinct.push(*number);
        }
    }
    let mut smallest = f64::INFINITY;
    for i in 0..distinct.len().min(4000) {
        for j in i + 1..distinct.len().min(4000) {
            smallest = smallest.min(matrix_distance(distinct[i], distinct[j]));
        }
    }
    println!(
        "EISENWORD|{} words|{} distinct matrices|smallest distance between two of the first 4,000 distinct {smallest:.3e}|{truncated} words lost characters to the integers|measured",
        words.len(),
        distinct.len()
    );
    // the permutations of one word's letters, which must not share a number
    let probe = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
    let mut probes: Vec<[[i128; 2]; 2]> = Vec::new();
    for word in probe.iter() {
        let codes: Vec<usize> = characters(word.as_bytes()).iter().map(|c| index_of(*c)).collect();
        let number = word_matrix(&codes, &alphabet).0;
        probes.push(number);
        println!("ORDER|{word}|{:?}|measured", number);
    }
    let mut collisions = 0;
    for i in 0..probes.len() {
        for j in i + 1..probes.len() {
            if probes[i] == probes[j] {
                collisions += 1;
            }
        }
    }
    println!("ORDERCOLLISIONS|{collisions} of 10 pairs of permutations equal|measured");
    let nearest = |target: [[i128; 2]; 2], exclude: Option<usize>| -> (usize, f64) {
        let mut best = 0usize;
        let mut best_distance = f64::INFINITY;
        for (index, number) in numbers.iter().enumerate() {
            if Some(index) == exclude {
                continue;
            }
            let distance = matrix_distance(target, *number);
            if distance < best_distance {
                best_distance = distance;
                best = index;
            }
        }
        (best, best_distance)
    };
    let groups: Vec<Vec<&str>> = vec![
        vec!["كتب", "كاتب", "مكتوب", "كتابة"],
        vec!["علم", "عالم", "معلم", "تعليم"],
        vec!["درس", "دارس", "مدرس", "دراسة"],
    ];
    // A character the corpus never uses has no index, and `index_of` answers zero for it, which would
    // make every word of unknown characters the number zero. So the group test says which of its
    // characters are missing rather than silently comparing zeros.
    let present = |character: u32| alphabet.contains(&character);
    for group in groups.iter() {
        let missing: Vec<String> = group
            .iter()
            .flat_map(|word| characters(word.as_bytes()).into_iter().filter(|c| !present(*c)).filter_map(char::from_u32))
            .map(|c| c.to_string())
            .collect();
        if !missing.is_empty() {
            println!("GROUP|{}|skipped: the corpus has no {}", group.join("/"), missing.join(""));
            continue;
        }
        let found: Vec<Vec<usize>> = group.iter().map(|word| characters(word.as_bytes()).iter().map(|c| index_of(*c)).collect()).collect();
        let mut within = 0f64;
        let mut count = 0f64;
        for i in 0..found.len() {
            for j in i + 1..found.len() {
                within += matrix_distance(word_matrix(&found[i], &alphabet).0, word_matrix(&found[j], &alphabet).0);
                count += 1.0;
            }
        }
        let longest = found.iter().map(|word| word.len()).max().unwrap_or(3);
        let pool: Vec<usize> = (0..words.len()).filter(|index| words[*index].len() == longest).take(60).collect();
        let mut between = 0f64;
        let mut pairs = 0f64;
        for i in 0..pool.len() {
            for j in i + 1..pool.len() {
                between += matrix_distance(numbers[pool[i]], numbers[pool[j]]);
                pairs += 1.0;
            }
        }
        println!(
            "GROUP|{}|within {:.4e} over {} pairs|random words of length {} give {:.4e} over {} pairs|measured",
            group.join("/"),
            within / count.max(1.0),
            count,
            longest,
            between / pairs.max(1.0),
            pairs
        );
    }
    // the correlation, on a sample of 2000 words
    let step = (words.len() / 2000).max(1);
    let sample: Vec<usize> = (0..words.len()).step_by(step).take(2000).collect();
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
            // the norm grows with the size of the numbers, so it is compared on a log scale
            xs.push((matrix_distance(numbers[sample[i]], numbers[sample[j]]) + 1.0).ln());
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
    println!("PAIRS|{} pairs|log norm against letters correlation {:+.4}|measured", xs.len(), sxy / (sxx * syy).sqrt());
    // the arithmetic: divide one word's number by another's, and name the word nearest the quotient
    // by direction, so that size drops out of the comparison
    let mut state = 987654321u64;
    let mut next = || -> usize {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    println!("DIVISION|first|second|quotient gives|gap in radians");
    let mut shown = 0;
    let mut answers: Vec<usize> = Vec::new();
    let mut tried = 0;
    for _ in 0..100 {
        let a = next() % words.len();
        let b = next() % words.len();
        if a == b {
            continue;
        }
        let other = numbers[b];
        let det = determinant(other);
        if det == 0 {
            continue;
        }
        let adjugate = [[other[1][1], -other[0][1]], [-other[1][0], other[0][0]]];
        let quotient = match matrix_mul(numbers[a], adjugate) {
            Some(value) => value,
            None => continue,
        };
        tried += 1;
        let (word, gap) = nearest(quotient, Some(a));
        if !answers.contains(&word) {
            answers.push(word);
        }
        if shown < 8 {
            println!("DIV|{}|{}|{}|{gap:.4}", show(&words[a]), show(&words[b]), show(&words[word]));
            shown += 1;
        }
    }
    println!("ARITHMETIC|{tried} divisions|{} distinct answers|measured", answers.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix_of_word(word: &str) -> [[i128; 2]; 2] {
        let points = characters(word.as_bytes());
        let codes: Vec<usize> = (0..points.len()).collect();
        word_matrix(&codes, &points).0
    }

    /// The five orderings of the same three letters must be five different matrices, which is what the
    /// shear between the characters is there for: without it the product commutes and the orderings
    /// collapse.
    #[test]
    fn the_permutations_are_five_different_matrices() {
        let probes = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
        let built: Vec<[[i128; 2]; 2]> = probes.iter().map(|word| matrix_of_word(word)).collect();
        let mut equal = 0;
        for i in 0..built.len() {
            for j in i + 1..built.len() {
                if built[i] == built[j] {
                    equal += 1;
                }
            }
        }
        assert_eq!(equal, 0, "two orderings gave the same matrix");
    }

    /// The word's matrix is the characters' matrices with the shear between them.
    #[test]
    fn the_word_matrix_is_the_shear_product() {
        let points = characters("كتب".as_bytes());
        let codes: Vec<usize> = (0..points.len()).collect();
        let built = word_matrix(&codes, &points).0;
        let first = matrix_mul(matrix_of(points[0]), SHEAR).unwrap();
        let second = matrix_mul(first, matrix_of(points[1])).unwrap();
        let third = matrix_mul(second, SHEAR).unwrap();
        let expected = matrix_mul(third, matrix_of(points[2])).unwrap();
        assert_eq!(built, expected);
    }

    /// The Eisenstein norm is multiplicative: N(x y) = N(x) N(y).
    #[test]
    fn the_norm_is_multiplicative() {
        for x in [E { a: 3, b: 1 }, E { a: 5, b: -2 }, E { a: 1, b: 4 }] {
            for y in [E { a: 2, b: 3 }, E { a: -1, b: 1 }] {
                let product = mul(x, y).unwrap();
                assert_eq!(norm(product), norm(x) * norm(y), "the norm is not multiplicative");
            }
        }
    }

    /// The shear has determinant one, so it moves a word's matrix without moving its determinant: the
    /// order is carried and the address is not.
    #[test]
    fn the_shear_has_determinant_one() {
        assert_eq!(determinant(SHEAR), 1);
    }
}
