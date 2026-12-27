//! The determinant as the filter: det(A B) = det(A) det(B), so the determinant of the next word is fixed
//! by the current word's determinant and the determinant of the transition, before the next word is known.
//!
//! The word is the 2 by 2 integer matrix of the shear build, M(c0) T M(c1) T ..., whose determinant is the
//! product of the characters' Eisenstein norms. The transition is G = W(current)^-1 W(next), kept exactly
//! as a numerator over the current determinant and reduced by their common factor.
//!
//! Usage:
//!   CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/det

use rutrix::hex::characters;
use std::collections::HashMap;
use std::time::Instant;

type Matrix = [[i128; 2]; 2];

fn matrix_of(code_point: u32) -> Matrix {
    let a = (code_point & 0xF) as i128 + 1;
    let b = ((code_point >> 4) & 0xF) as i128;
    [[a, -b], [b, a - b]]
}

const SHEAR: Matrix = [[1, 1], [0, 1]];

fn matrix_mul(x: Matrix, y: Matrix) -> Option<Matrix> {
    let mut out: Matrix = [[0; 2]; 2];
    for row in 0..2 {
        for column in 0..2 {
            out[row][column] = x[row][0].checked_mul(y[0][column])?.checked_add(x[row][1].checked_mul(y[1][column])?)?;
        }
    }
    Some(out)
}

fn determinant(x: Matrix) -> Option<i128> {
    x[0][0].checked_mul(x[1][1])?.checked_sub(x[0][1].checked_mul(x[1][0])?)
}

fn adjacent(x: Matrix) -> Matrix {
    [[x[1][1], -x[0][1]], [-x[1][0], x[0][0]]]
}

fn word_matrix(codes: &[u32]) -> Option<Matrix> {
    let mut product: Matrix = [[1, 0], [0, 1]];
    for (index, code) in codes.iter().enumerate() {
        product = matrix_mul(product, matrix_of(*code))?;
        if index + 1 < codes.len() {
            product = matrix_mul(product, SHEAR)?;
        }
    }
    Some(product)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn is_vowel(code: u32) -> bool {
    matches!(code, 0x064b..=0x065f | 0x0670 | 0x06d6..=0x06ed | 0x0640)
}

fn is_letter(code: u32) -> bool {
    if !(0x0600..=0x06ff).contains(&code) {
        return false;
    }
    !matches!(code, 0x060c | 0x061b | 0x061f | 0x066a..=0x066d | 0x06d4) && !is_vowel(code)
}

/// The transition as a numerator over its denominator, both divided by the common factor of all nine
/// numbers, so two pairs that give the same transition give the same key.
fn transition(current: Matrix, next: Matrix, denominator: i128) -> Option<([i128; 4], i128)> {
    let numerator = matrix_mul(adjacent(current), next)?;
    let mut factor = denominator;
    for row in numerator.iter() {
        for cell in row.iter() {
            factor = gcd(factor, *cell);
        }
    }
    if factor == 0 {
        return None;
    }
    Some((
        [
            numerator[0][0] / factor,
            numerator[0][1] / factor,
            numerator[1][0] / factor,
            numerator[1][1] / factor,
        ],
        denominator / factor,
    ))
}

fn rank(transitions: HashMap<([i128; 4], i128), u32>) -> Vec<(([i128; 4], i128), u32)> {
    let mut ranked: Vec<(([i128; 4], i128), u32)> = transitions.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked
}

fn top_line(ranked: &[(([i128; 4], i128), u32)]) -> String {
    let mut line = String::new();
    for (key, count) in ranked.iter().take(10) {
        line.push_str(&format!("[{} {} {} {}] over {} x{} | ", key.0[0], key.0[1], key.0[2], key.0[3], key.1, count));
    }
    line
}

fn main() -> Result<(), String> {
    let path = std::env::var("CORPUS").map_err(|_| "CORPUS is the text".to_string())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let chars = characters(&bytes);
    let mut flat: Vec<u32> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut open = false;
    let mut start = 0usize;
    for character in chars.iter() {
        if is_vowel(*character) {
            continue;
        }
        if is_letter(*character) {
            if !open {
                start = flat.len();
                open = true;
            }
            flat.push(*character);
        } else if open {
            spans.push((start, flat.len()));
            open = false;
        }
    }
    if open {
        spans.push((start, flat.len()));
    }
    let mut word_of: HashMap<&[u32], u32> = HashMap::new();
    let mut words: Vec<&[u32]> = Vec::new();
    let mut ids: Vec<u32> = Vec::with_capacity(spans.len());
    for span in spans.iter() {
        let word = &flat[span.0..span.1];
        let id = match word_of.get(word) {
            Some(id) => *id,
            None => {
                let id = words.len() as u32;
                words.push(word);
                word_of.insert(word, id);
                id
            }
        };
        ids.push(id);
    }
    let word_count = words.len();
    let mut counts = vec![0u32; word_count];
    for id in ids.iter() {
        counts[*id as usize] += 1;
    }
    let mut most = 0u32;
    for (index, count) in counts.iter().enumerate() {
        if *count > counts[most as usize] {
            most = index as u32;
        }
    }
    let mut matrices: Vec<Option<Matrix>> = Vec::with_capacity(word_count);
    let mut determinants: Vec<Option<i128>> = Vec::with_capacity(word_count);
    let mut overflowed = 0usize;
    for word in words.iter() {
        let mut kept = None;
        if let Some(matrix) = word_matrix(word)
            && determinant(matrix).is_some() {
                kept = Some(matrix);
            }
        match kept {
            Some(matrix) => {
                matrices.push(Some(matrix));
                determinants.push(determinant(matrix));
            }
            None => {
                matrices.push(None);
                determinants.push(None);
                overflowed += 1;
            }
        }
    }
    let mut by_determinant: HashMap<i128, Vec<u32>> = HashMap::new();
    for (id, determinant) in determinants.iter().enumerate() {
        if let Some(value) = *determinant {
            by_determinant.entry(value).or_default().push(id as u32);
        }
    }
    let largest = determinants.iter().filter_map(|value| *value).map(|value| value.abs()).max().unwrap_or(0);
    println!(
        "MATRIX|{word_count} words|{overflowed} overflow the integer ceiling and are left out|{} distinct determinants|the largest determinant is {largest}|measured",
        by_determinant.len()
    );
    let mut transitions: HashMap<([i128; 4], i128), u32> = HashMap::new();
    let mut skipped = 0usize;
    for at in 0..ids.len() - 1 {
        let (current, next) = (ids[at] as usize, ids[at + 1] as usize);
        let (matrix, value) = match (matrices[current], determinants[current]) {
            (Some(matrix), Some(value)) => (matrix, value),
            _ => {
                skipped += 1;
                continue;
            }
        };
        let ahead = match matrices[next] {
            Some(matrix) => matrix,
            None => {
                skipped += 1;
                continue;
            }
        };
        match transition(matrix, ahead, value) {
            Some(key) => *transitions.entry(key).or_insert(0) += 1,
            None => skipped += 1,
        }
    }
    let ranked = rank(transitions);
    println!(
        "TRANSITION|{} distinct transitions over {} pairs|{skipped} pairs skipped|the commonest appears {} times|measured",
        ranked.len(),
        ids.len() - 1 - skipped,
        ranked.first().map(|row| row.1).unwrap_or(0)
    );
    println!("TOP10|{}|measured", top_line(&ranked));

    // the prediction with the commonest transition, over a sample
    let events: usize = std::env::var("EVENTS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let best_transition = ranked.first().map(|row| row.0).unwrap_or(([1, 0, 0, 1], 1));
    let numerator_matrix: Matrix = [
        [best_transition.0[0], best_transition.0[1]],
        [best_transition.0[2], best_transition.0[3]],
    ];
    let denominator = best_transition.1;
    let numerator_determinant = determinant(numerator_matrix).unwrap_or(0);
    let divisor = denominator * denominator;
    let mut candidates = 0f64;
    let mut exact = 0u32;
    let mut covered = 0f64;
    let mut characters = 0f64;
    let mut empty = 0usize;
    let mut used = 0usize;
    let started = Instant::now();
    for step in 0..events {
        let at = step * (ids.len() - 2) / events;
        let (current, truth) = (ids[at] as usize, ids[at + 1] as usize);
        let (matrix, value) = match (matrices[current], determinants[current]) {
            (Some(matrix), Some(value)) => (matrix, value),
            _ => continue,
        };
        let scaled = match value.checked_mul(numerator_determinant) {
            Some(value) => value,
            None => continue,
        };
        if divisor == 0 || scaled % divisor != 0 {
            continue;
        }
        let target = scaled / divisor;
        used += 1;
        let bucket = match by_determinant.get(&target) {
            Some(bucket) => bucket,
            None => {
                empty += 1;
                continue;
            }
        };
        candidates += bucket.len() as f64;
        if bucket.contains(&(truth as u32)) {
            covered += 1.0;
        }
        let product = match matrix_mul(matrix, numerator_matrix) {
            Some(value) => value,
            None => continue,
        };
        let mut pick = most;
        let mut smallest = i128::MAX;
        for id in bucket.iter() {
            let other = match matrices[*id as usize] {
                Some(value) => value,
                None => continue,
            };
            let mut distance = 0i128;
            for row in 0..2 {
                for column in 0..2 {
                    let difference = product[row][column] - denominator * other[row][column];
                    distance += difference * difference;
                }
            }
            if distance < smallest {
                smallest = distance;
                pick = *id;
            }
        }
        if pick as usize == truth {
            exact += 1;
        }
        let span = words[pick as usize].len().max(words[truth].len()).max(1);
        let mut hit = 0usize;
        for index in 0..span {
            if index < words[pick as usize].len() && index < words[truth].len() && words[pick as usize][index] == words[truth][index] {
                hit += 1;
            }
        }
        characters += hit as f64 / span as f64;
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "PREDICT|the commonest transition|{:.1} candidates in the determinant bucket|covered {:.4}|exact word {:.4}|character {:.4}|{empty} of {used} predictions had no word with that determinant|{:.0} ns a prediction|{events} predictions|measured",
        candidates / (used - empty).max(1) as f64,
        covered / (used - empty).max(1) as f64,
        exact as f64 / (used - empty).max(1) as f64,
        characters / (used - empty).max(1) as f64,
        elapsed * 1e9 / events as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The determinant is multiplicative, which is the whole reason the next word's determinant can be
    /// known before the next word is: det(A B) = det(A) det(B).
    #[test]
    fn the_determinant_is_multiplicative() {
        let matrices: Vec<Matrix> = vec![
            SHEAR,
            matrix_of(0x643),
            matrix_of(0x628),
            matrix_of(0x62A),
            matrix_mul(matrix_of(0x643), SHEAR).unwrap(),
        ];
        for a in matrices.iter() {
            for b in matrices.iter() {
                let product = matrix_mul(*a, *b).unwrap();
                assert_eq!(
                    determinant(product).unwrap(),
                    determinant(*a).unwrap() * determinant(*b).unwrap(),
                    "the determinant is not multiplicative"
                );
            }
        }
    }

    /// A word's determinant is the product of its characters' Eisenstein norms, because every character
    /// matrix has the norm as its determinant and the shear has determinant one.
    #[test]
    fn a_word_determinant_is_the_product_of_its_norms() {
        for word in ["كتب", "كتاب", "علم"] {
            let points = characters(word.as_bytes());
            let matrix = word_matrix(&points).unwrap();
            let expected: i128 = points
                .iter()
                .map(|point| {
                    let cell = matrix_of(*point);
                    determinant(cell).unwrap()
                })
                .product();
            assert_eq!(determinant(matrix).unwrap(), expected, "{word} has the wrong determinant");
        }
    }

    /// The transition carries the determinant ratio exactly: det(W(current)^-1 W(next)) is det(next)
    /// over det(current), and the numerator keeps it without a rounding step.
    #[test]
    fn the_transition_carries_the_determinant_ratio() {
        let current = matrix_of(0x643);
        let next = matrix_of(0x628);
        let (numerator, denominator) = transition(current, next, determinant(current).unwrap()).unwrap();
        let matrix: Matrix = [[numerator[0], numerator[1]], [numerator[2], numerator[3]]];
        let ratio = determinant(matrix).unwrap() as f64 / (denominator * denominator) as f64;
        let expected = determinant(next).unwrap() as f64 / determinant(current).unwrap() as f64;
        assert!((ratio - expected).abs() < 1e-9, "the transition lost the ratio");
    }
}

#[cfg(test)]
mod ordering {
    use super::*;

    fn build(counts: &[(([i128; 4], i128), u32)]) -> HashMap<([i128; 4], i128), u32> {
        let mut map: HashMap<([i128; 4], i128), u32> = HashMap::new();
        for (key, count) in counts.iter() {
            *map.entry(*key).or_insert(0) += *count;
        }
        map
    }

    fn counts() -> Vec<(([i128; 4], i128), u32)> {
        let mut out: Vec<(([i128; 4], i128), u32)> = Vec::new();
        for index in 0..40i128 {
            out.push((([index, -index, index + 1, 7], 34398), 1 + (index % 4) as u32));
        }
        out
    }

    /// Two maps built from the same counts in a different insertion order must print the same ten, whatever
    /// order their own hash seeds give. Before the tiebreak the tenth place was decided by that order.
    #[test]
    fn the_top_ten_line_is_the_same_every_run() {
        let counts = counts();
        let mut reversed = counts.clone();
        reversed.reverse();
        let first = top_line(&rank(build(&counts)));
        let second = top_line(&rank(build(&reversed)));
        assert_eq!(first, second, "the top ten moved between two runs on the same counts");
    }

    /// The order stated as a property: count descending, and the key ascending inside a count.
    #[test]
    fn the_ranking_is_by_count_then_by_key() {
        let ranked = rank(build(&counts()));
        for window in ranked.windows(2) {
            let (left, right) = (&window[0], &window[1]);
            assert!(
                left.1 > right.1 || (left.1 == right.1 && left.0 < right.0),
                "the ranking is not count descending then key ascending"
            );
        }
    }
}
