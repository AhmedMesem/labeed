//! A word as a probability distribution over Eisenstein primes, and the next word predicted as a
//! distribution over the shapes that follow.
//!
//! The word's number factors into Eisenstein primes; dividing each count by the total turns the
//! multiset into a distribution, so two words of different lengths become comparable. Distances are
//! L1, Jensen-Shannon and the symmetric Kullback-Leibler (Jeffreys). Two distributions merge as a
//! weighted mixture. The prediction is a distribution over next shapes rather than one shape.
//!
//! Usage:
//!   CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/prob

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

/// The word's number: the product of its characters' numbers, turned by w once for each position.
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

fn is_prime(z: E) -> bool {
    if z.a == 0 && z.b == 0 {
        return false;
    }
    if is_rational_prime(norm(z)) {
        return true;
    }
    z.b == 0 && is_rational_prime(z.a.abs()) && z.a.abs() % 3 == 2
}

/// The same prime up to a unit: of the six associates, the one with a positive real part and
/// 0 <= b < a.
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

/// Every Eisenstein prime that can divide a word's number.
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

/// The word's prime multiset as counts over the prime list, sorted by prime id.
fn counts(word: &[u32], list: &[E]) -> Option<Vec<(u16, u32)>> {
    factor_number(word_number(word)?, list)
}

/// The prime counts of a number in Z[w] itself, so that a unit can be applied before the factorisation.
fn factor_number(mut rest: E, list: &[E]) -> Option<Vec<(u16, u32)>> {
    let mut out: Vec<(u16, u32)> = Vec::new();
    for (index, prime) in list.iter().enumerate() {
        let taken = take_one(&mut rest, *prime);
        if taken > 0 {
            out.push((index as u16, taken as u32));
        }
    }
    if norm(rest) != 1 {
        return None;
    }
    Some(out)
}

/// A distribution over the prime ids, dense over the whole list so that every metric sees the same
/// support and two words of different lengths are on the same scale.
#[derive(Clone)]
struct Dist {
    p: Vec<f64>,
}

impl Dist {
    fn of(counts: &[(u16, u32)], size: usize) -> Dist {
        let total: f64 = counts.iter().map(|(_, count)| *count as f64).sum();
        let mut p = vec![0.0f64; size];
        for (id, count) in counts.iter() {
            p[*id as usize] = *count as f64 / total;
        }
        Dist { p }
    }

    fn mixture(&self, other: &Dist, alpha: f64) -> Dist {
        Dist {
            p: self.p.iter().zip(other.p.iter()).map(|(a, b)| alpha * a + (1.0 - alpha) * b).collect(),
        }
    }
}

/// L1 over the whole list: sum |p - q|.
fn l1(a: &Dist, b: &Dist) -> f64 {
    a.p.iter().zip(b.p.iter()).map(|(x, y)| (x - y).abs()).sum()
}

/// Jensen-Shannon: the symmetric, bounded divergence with the mixture as its midpoint.
fn js(a: &Dist, b: &Dist) -> f64 {
    let mut out = 0.0;
    for (x, y) in a.p.iter().zip(b.p.iter()) {
        let m = 0.5 * (x + y);
        if *x > 0.0 {
            out += 0.5 * x * (x / m).ln();
        }
        if *y > 0.0 {
            out += 0.5 * y * (y / m).ln();
        }
    }
    out
}

/// The symmetric Kullback-Leibler, Jeffreys divergence, with a floor under every prime so that a prime
/// one word has and the other does not does not send the sum to infinity. The floor is the same for
/// every pair, so the numbers stay comparable.
fn jeffreys(a: &Dist, b: &Dist) -> f64 {
    let floor = 1e-4;
    let size = a.p.len() as f64;
    let scale = 1.0 + floor * size;
    let mut out = 0.0;
    for (x, y) in a.p.iter().zip(b.p.iter()) {
        let p = (x + floor) / scale;
        let q = (y + floor) / scale;
        out += (p - q) * (p / q).ln();
    }
    out
}

/// Jaccard over the counts with multiplicity: 1 - shared/union, the unweighted form the weights replace.
fn jaccard(a: &[(u16, u32)], b: &[(u16, u32)]) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut shared = 0u64;
    let mut either = 0u64;
    while i < a.len() && j < b.len() {
        if a[i].0 == b[j].0 {
            shared += a[i].1.min(b[j].1) as u64;
            either += a[i].1.max(b[j].1) as u64;
            i += 1;
            j += 1;
        } else if a[i].0 < b[j].0 {
            either += a[i].1 as u64;
            i += 1;
        } else {
            either += b[j].1 as u64;
            j += 1;
        }
    }
    while i < a.len() {
        either += a[i].1 as u64;
        i += 1;
    }
    while j < b.len() {
        either += b[j].1 as u64;
        j += 1;
    }
    if either == 0 {
        0.0
    } else {
        1.0 - shared as f64 / either as f64
    }
}

fn distance(metric: usize, a: &Dist, b: &Dist) -> f64 {
    match metric {
        0 => l1(a, b),
        1 => js(a, b),
        _ => jeffreys(a, b),
    }
}

/// The words of a text: runs of Arabic characters at least three long, separated by anything else.
fn split(bytes: &[u8]) -> Vec<Vec<u32>> {
    let chars = characters(bytes);
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut current: Vec<u32> = Vec::new();
    for character in chars.iter() {
        if (0x0600..=0x06ff).contains(character) {
            current.push(*character);
        } else if !current.is_empty() {
            if current.len() >= 3 {
                out.push(current.clone());
            }
            current.clear();
        }
    }
    // the text's last word has no character after it to flush it
    if current.len() >= 3 {
        out.push(current);
    }
    out
}

fn main() -> Result<(), String> {
    let path = std::env::var("CORPUS").map_err(|_| "CORPUS is the text".to_string())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    // the stream keeps the repeats, so the prediction sees the text and not the vocabulary
    let mut stream_words: Vec<Vec<u32>> = split(&bytes);
    let limit: usize = std::env::var("LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(120_000);
    stream_words.truncate(limit);
    let list = primes();
    let mut index: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut vocab: Vec<Vec<u32>> = Vec::new();
    let mut stream: Vec<usize> = Vec::with_capacity(stream_words.len());
    for word in stream_words.iter() {
        let id = match index.get(word) {
            Some(id) => *id,
            None => {
                let id = vocab.len();
                index.insert(word.clone(), id);
                vocab.push(word.clone());
                id
            }
        };
        stream.push(id);
    }
    let mut dists: Vec<Dist> = Vec::with_capacity(vocab.len());
    let mut sparse: Vec<Vec<(u16, u32)>> = Vec::with_capacity(vocab.len());
    for word in vocab.iter() {
        let counted = counts(word, &list).ok_or("a word overflowed")?;
        dists.push(Dist::of(&counted, list.len()));
        sparse.push(counted);
    }
    // ---- collision: how many different distributions for how many words
    // two distributions are equal exactly when their count vectors are proportional, so the key is the
    // count vector divided by its greatest common divisor
    let mut keys: std::collections::HashSet<Vec<(u16, u32)>> = std::collections::HashSet::new();
    let mut multisets: std::collections::HashSet<Vec<(u16, u32)>> = std::collections::HashSet::new();
    for word in vocab.iter() {
        let mut counted = counts(word, &list).ok_or("a word overflowed")?;
        multisets.insert(counted.clone());
        let mut common = 0u32;
        for (_, count) in counted.iter() {
            common = gcd(common, *count);
        }
        if common > 1 {
            for (_, count) in counted.iter_mut() {
                *count /= common;
            }
        }
        keys.insert(counted);
    }
    let mean_primes: f64 = dists
        .iter()
        .map(|d| d.p.iter().filter(|value| **value > 0.0).count() as f64)
        .sum::<f64>()
        / dists.len() as f64;
    println!(
        "SHAPE|{} words|{} distinct words|{} distinct multisets|{} distinct distributions|{:.2} distinct primes a word|{} words share a distribution|measured",
        stream.len(),
        vocab.len(),
        multisets.len(),
        keys.len(),
        mean_primes,
        vocab.len() - keys.len()
    );
    // ---- permutations: the same letters in another order
    let probe = ["كتب", "بتك", "تكب", "كتاب", "باتك"];
    let mut built: Vec<Dist> = Vec::new();
    for word in probe.iter() {
        let counted = counts(&characters(word.as_bytes()), &list).unwrap_or_default();
        built.push(Dist::of(&counted, list.len()));
    }
    for (metric, name) in ["L1", "JS", "JEFFREYS"].iter().enumerate() {
        let mut line = String::new();
        let mut zero = 0;
        for i in 0..built.len() {
            for j in i + 1..built.len() {
                let value = distance(metric, &built[i], &built[j]);
                if value < 1e-12 {
                    zero += 1;
                }
                line.push_str(&format!("{} {} {value:.3} | ", probe[i], probe[j]));
            }
        }
        println!("PERM|{name}|{line}{zero} of 10 pairs at zero|measured");
    }
    // ---- roots: within a root against random words, same length and different length
    let groups: Vec<Vec<&str>> = vec![
        vec!["كتب", "كتاب", "كاتب", "مكتوب", "كتابة", "مكتبة"],
        vec!["علم", "عالم", "معلم", "تعليم", "معلوم", "معلومة"],
        vec!["درس", "دراسة", "مدرس", "مدروس"],
        vec!["عمل", "عامل", "معمل", "استعمال", "مستعمل"],
        vec!["نظر", "ناظر", "منظور", "انتظار", "منتظر"],
    ];
    let mut state = 11u64;
    let mut draw = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    let lengths: Vec<usize> = vocab.iter().map(|word| word.len()).collect();
    let mut pool_same: HashMap<usize, Vec<usize>> = HashMap::new();
    for (id, len) in lengths.iter().enumerate() {
        pool_same.entry(*len).or_default().push(id);
    }
    for group in groups.iter() {
        let found: Vec<&str> = group
            .iter()
            .copied()
            .filter(|word| index.contains_key(&characters(word.as_bytes())))
            .collect();
        println!("GROUP|{}|found {} of {}|{}|measured", group.join("/"), found.len(), group.len(), found.join(" "));
    }
    let measure = |metric: usize, i: usize, j: usize| -> f64 {
        if metric == 3 {
            jaccard(&sparse[i], &sparse[j])
        } else {
            distance(metric, &dists[i], &dists[j])
        }
    };
    for metric in 0..4 {
        let mut inside_same = (0.0, 0.0);
        let mut inside_diff = (0.0, 0.0);
        let mut outside_same = (0.0, 0.0);
        let mut outside_diff = (0.0, 0.0);
        for group in groups.iter() {
            let found: Vec<usize> = group
                .iter()
                .filter_map(|word| index.get(&characters(word.as_bytes())).copied())
                .collect();
            for i in 0..found.len() {
                for j in i + 1..found.len() {
                    let value = measure(metric, found[i], found[j]);
                    if lengths[found[i]] == lengths[found[j]] {
                        inside_same.0 += value;
                        inside_same.1 += 1.0;
                    } else {
                        inside_diff.0 += value;
                        inside_diff.1 += 1.0;
                    }
                }
            }
        }
        for _ in 0..600 {
            let a = draw() % vocab.len();
            let pool = &pool_same[&lengths[a]];
            let b = pool[draw() % pool.len()];
            outside_same.0 += measure(metric, a, b);
            outside_same.1 += 1.0;
        }
        for _ in 0..200 {
            let a = draw() % vocab.len();
            let mut b = draw() % vocab.len();
            while lengths[b] == lengths[a] {
                b = draw() % vocab.len();
            }
            outside_diff.0 += measure(metric, a, b);
            outside_diff.1 += 1.0;
        }
        let name = ["L1", "JS", "JEFFREYS", "JACCARD"][metric];
        let same_ratio = if inside_same.1 > 0.0 {
            (inside_same.0 / inside_same.1) / (outside_same.0 / outside_same.1)
        } else {
            f64::NAN
        };
        let diff_ratio = if inside_diff.1 > 0.0 {
            (inside_diff.0 / inside_diff.1) / (outside_diff.0 / outside_diff.1)
        } else {
            f64::NAN
        };
        println!(
            "ROOT|{name}|same length inside {:.4} over {} pairs|random {:.4} over {} pairs|ratio {same_ratio:.3}|different length inside {:.4} over {} pairs|random {:.4} over {} pairs|ratio {diff_ratio:.3}|measured",
            inside_same.0 / inside_same.1,
            inside_same.1 as usize,
            outside_same.0 / outside_same.1,
            outside_same.1 as usize,
            inside_diff.0 / inside_diff.1,
            inside_diff.1 as usize,
            outside_diff.0 / outside_diff.1,
            outside_diff.1 as usize
        );
    }
    // ---- merge: a root group's centroid against its own members and against random words
    for metric in 0..3 {
        let name = ["L1", "JS", "JEFFREYS"][metric];
        let mut line = String::new();
        for group in groups.iter() {
            let found: Vec<usize> = group
                .iter()
                .filter_map(|word| index.get(&characters(word.as_bytes())).copied())
                .collect();
            if found.len() < 2 {
                continue;
            }
            let mut centroid = dists[found[0]].clone();
            for id in found.iter().skip(1) {
                centroid = centroid.mixture(&dists[*id], 1.0 - 1.0 / found.len() as f64);
            }
            let to_members: f64 =
                found.iter().map(|id| distance(metric, &centroid, &dists[*id])).sum::<f64>() / found.len() as f64;
            let mut to_random = 0.0;
            for _ in 0..200 {
                to_random += distance(metric, &centroid, &dists[draw() % vocab.len()]);
            }
            to_random /= 200.0;
            line.push_str(&format!(
                "{} centroid {to_members:.4} to members vs {to_random:.4} to random | ",
                group.join("/")
            ));
        }
        println!("MERGE|{name}|{line}measured");
    }
    // ---- prediction: the next shape as a distribution, then the word inside it
    let split = stream.len() * 4 / 5;
    let mut follower: HashMap<usize, HashMap<usize, u32>> = HashMap::new();
    let mut unigram: Vec<u32> = vec![0; vocab.len()];
    for position in 1..split {
        let previous = stream[position - 1];
        let next = stream[position];
        *follower.entry(previous).or_default().entry(next).or_default() += 1;
        unigram[next] += 1;
    }
    let unigram_total: f64 = unigram.iter().map(|count| *count as f64).sum();
    let rows: Vec<Option<(Vec<usize>, Vec<f64>)>> = (0..vocab.len())
        .map(|id| {
            follower.get(&id).map(|counts| {
                let total: f64 = counts.values().map(|count| *count as f64).sum();
                let mut ids: Vec<usize> = counts.keys().copied().collect();
                ids.sort_unstable();
                let values = ids.iter().map(|next| counts[next] as f64 / total).collect();
                (ids, values)
            })
        })
        .collect();
    let mut shape_of: Vec<usize> = Vec::with_capacity(vocab.len());
    let mut shape_ids: HashMap<Vec<(u16, u32)>, usize> = HashMap::new();
    let mut shape_count: Vec<u32> = Vec::new();
    let mut shape_mass: Vec<f64> = Vec::new();
    for word in vocab.iter() {
        let key = counts(word, &list).ok_or("a word overflowed")?;
        let id = match shape_ids.get(&key) {
            Some(id) => *id,
            None => {
                let id = shape_ids.len();
                shape_ids.insert(key, id);
                shape_count.push(0);
                shape_mass.push(0.0);
                id
            }
        };
        shape_count[id] += 1;
        shape_mass[id] += unigram[id] as f64;
        shape_of.push(id);
    }
    let alphas: [[f64; 2]; 2] = [[0.6, 0.4], [1.0, 0.0]];
    let mut results: Vec<(usize, usize, usize, usize, usize)> = vec![(0, 0, 0, 0, 0); alphas.len()];
    let mut correct_base = 0usize;
    let mut positions = 0usize;
    let mut mass: Vec<f64> = vec![0.0; shape_ids.len()];
    let mut touched: Vec<usize> = Vec::new();
    for position in split..stream.len() {
        let answer = stream[position];
        if position < 2 {
            continue;
        }
        if (stream.len() - position) > 5_000 && position % 20 != 0 {
            continue;
        }
        let context = [stream[position - 1], stream[position - 2]];
        // the adjacency baseline on the same positions
        if let Some((ids, values)) = rows[context[0]].as_ref() {
            let mut best_base = (0usize, f64::NEG_INFINITY);
            for (id, value) in ids.iter().zip(values.iter()) {
                if *value > best_base.1 {
                    best_base = (*id, *value);
                }
            }
            if best_base.0 == answer {
                correct_base += 1;
            }
        }
        positions += 1;
        for (variant, alpha) in alphas.iter().enumerate() {
            // the state is a weighted mixture of the two previous rows
            for id in touched.drain(..) {
                mass[id] = 0.0;
            }
            let mut total_weight = 0.0;
            let mut state: Vec<(usize, f64)> = Vec::new();
            for (index, id) in context.iter().enumerate() {
                if alpha[index] == 0.0 {
                    continue;
                }
                if let Some((ids, values)) = rows[*id].as_ref() {
                    total_weight += alpha[index];
                    for (next, value) in ids.iter().zip(values.iter()) {
                        let share = alpha[index] * value;
                        if mass[shape_of[*next]] == 0.0 {
                            touched.push(shape_of[*next]);
                        }
                        mass[shape_of[*next]] += share;
                        state.push((*next, share));
                    }
                }
            }
            if total_weight == 0.0 {
                continue;
            }
            for id in touched.iter() {
                mass[*id] /= total_weight;
            }
            // (A) the shape-likelihood ranking: the mass of the shape times the word's share of it
            let mut best = (0usize, f64::NEG_INFINITY);
            let mut best5 = [(0usize, f64::NEG_INFINITY); 5];
            for id in 0..vocab.len() {
                let shape = shape_of[id];
                if mass[shape] == 0.0 {
                    continue;
                }
                let score = mass[shape] * unigram[id] as f64 / shape_mass[shape];
                if score > best.1 {
                    best = (id, score);
                }
                if score > best5[4].1 {
                    let mut slot = 4;
                    while slot > 0 && best5[slot - 1].1 < score {
                        best5[slot] = best5[slot - 1];
                        slot -= 1;
                    }
                    best5[slot] = (id, score);
                }
            }
            if best.0 == answer {
                results[variant].0 += 1;
            }
            if best5.iter().any(|(id, _)| *id == answer) {
                results[variant].1 += 1;
            }
            // (B) the distance ranking the instruction describes: the candidates are the words seen after
            // the context, each scored by how close its own follower distribution is to the state
            let mut candidates: Vec<usize> = state.iter().map(|(id, _)| *id).collect();
            candidates.sort_unstable();
            candidates.dedup();
            let mut left: HashMap<usize, f64> = HashMap::new();
            for (next, value) in state.iter() {
                *left.entry(shape_of[*next]).or_default() += value / total_weight;
            }
            let mut ranked: Vec<(f64, usize)> = Vec::new();
            for id in candidates.iter() {
                let row = match rows[*id].as_ref() {
                    Some(row) => row,
                    None => continue,
                };
                let mut right: HashMap<usize, f64> = HashMap::new();
                for (next, value) in row.0.iter().zip(row.1.iter()) {
                    *right.entry(shape_of[*next]).or_default() += value;
                }
                let mut score = 0.0;
                for (shape, value) in left.iter() {
                    score += (value - right.get(shape).copied().unwrap_or(0.0)).abs();
                }
                for (shape, value) in right.iter() {
                    if !left.contains_key(shape) {
                        score += value;
                    }
                }
                ranked.push((score, *id));
            }
            ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if ranked.first().map(|(_, id)| *id) == Some(answer) {
                results[variant].2 += 1;
            }
            if ranked.iter().take(5).any(|(_, id)| *id == answer) {
                results[variant].3 += 1;
            }
        }
    }
    let total = positions as f64;
    for (variant, alpha) in alphas.iter().enumerate() {
        let (a1, a5, b1, b5, _) = results[variant];
        println!(
            "PREDICT|alpha {:.1}/{:.1}|shape likelihood top1 {:.4} top5 {:.4}|distance to candidates top1 {:.4} top5 {:.4}|{positions} positions|measured",
            alpha[0],
            alpha[1],
            a1 as f64 / total,
            a5 as f64 / total,
            b1 as f64 / total,
            b5 as f64 / total
        );
    }
    println!(
        "PREDICT|adjacency top1 {:.4} on the same {} positions|bar 0.2586|measured",
        correct_base as f64 / total,
        positions
    );
    let _ = unigram_total;
    Ok(())
}

fn gcd(a: u32, b: u32) -> u32 {
    if a == 0 {
        return b;
    }
    gcd(b % a, a)
}

#[cfg(test)]
mod tokens {
    use super::split;

    /// A text whose last word has no separator after it keeps that word. The corpora end with a
    /// newline, so this never showed in a measurement; a fixed text in a test was the first text
    /// that did not.
    #[test]
    fn the_last_word_of_a_text_without_a_separator_is_kept() {
        let with = split("كتب كتاب".as_bytes());
        let without = split("كتب كتاب\n".as_bytes());
        assert_eq!(with.len(), 2, "the last word was dropped: {with:?}");
        assert_eq!(with, without, "the trailing separator changed the words");
    }

    /// A text that ends with a separator reads exactly as it did before the flush was added: the
    /// last word was already flushed by the separator, so nothing moves for any corpus that ends
    /// with a newline, which is every corpus a number here came from.
    #[test]
    fn a_text_that_ends_with_a_separator_reads_the_same() {
        assert_eq!(split("كتب كتاب\n".as_bytes()), split("كتب كتاب \n".as_bytes()));
        assert_eq!(split("كتب كتاب\n".as_bytes()).len(), 2);
        assert_eq!(split("كتب كتاب قلم\n".as_bytes()).len(), 3);
        assert_eq!(split("كتب\n".as_bytes()).len(), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list() -> Vec<E> {
        primes()
    }

    fn dist(word: &str) -> Dist {
        let list = list();
        let counted = counts(&characters(word.as_bytes()), &list).expect("the word factors");
        Dist::of(&counted, list.len())
    }

    /// All the mass on one prime, so the ends of every bound are reachable.
    fn point(size: usize, at: usize) -> Dist {
        let mut p = vec![0.0f64; size];
        p[at] = 1.0;
        Dist { p }
    }

    /// The word's primes with their multiplicity, as coordinates, in the order of the prime list.
    fn expanded(word: &str) -> Vec<(i128, i128)> {
        let list = list();
        let counted = counts(&characters(word.as_bytes()), &list).expect("the word factors");
        let mut out = Vec::new();
        for (id, count) in counted.iter() {
            for _ in 0..*count {
                let prime = list[*id as usize];
                out.push((prime.a, prime.b));
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn l1_is_symmetric_and_lives_between_zero_and_two() {
        let size = list().len();
        let (left, right) = (point(size, 0), point(size, 1));
        assert_eq!(l1(&left, &left), 0.0);
        assert!((l1(&left, &right) - 2.0).abs() < 1e-12, "two distributions with nothing in common are 2 apart");
        let other = dist("محمد");
        for word in ["كتب", "كتاب", "علم", "عالم", "قال"].iter() {
            let value = dist(word);
            assert_eq!(l1(&value, &other), l1(&other, &value), "L1 must not care which side it is on");
            let measured = l1(&value, &other);
            assert!((0.0..=2.0).contains(&measured), "L1 left the bound at {measured}");
        }
    }

    #[test]
    fn js_is_symmetric_and_lives_between_zero_and_the_natural_log_of_two() {
        let size = list().len();
        let (left, right) = (point(size, 0), point(size, 1));
        assert_eq!(js(&left, &left), 0.0);
        assert!(
            (js(&left, &right) - std::f64::consts::LN_2).abs() < 1e-12,
            "two distributions with nothing in common sit at ln 2 in nats, which is 1 in bits"
        );
        let other = dist("محمد");
        for word in ["كتب", "كتاب", "علم", "عالم", "قال"].iter() {
            let value = dist(word);
            assert_eq!(js(&value, &other), js(&other, &value), "JS must not care which side it is on");
            let measured = js(&value, &other);
            assert!((0.0..=std::f64::consts::LN_2).contains(&measured), "JS left the bound at {measured}");
        }
        let a = dist("كتب");
        let b = dist("كتاب");
        assert_eq!(jeffreys(&a, &b), jeffreys(&b, &a), "the Jeffreys divergence must not care either");
    }

    #[test]
    fn a_prime_one_word_has_and_the_other_does_not_does_not_break_js() {
        let size = list().len();
        let left = point(size, 0);
        let right = point(size, 1);
        let measured = js(&left, &right);
        assert!(measured.is_finite(), "a zero must not send JS to infinity");
        assert!(!measured.is_nan(), "a zero must not turn JS into a nan");
        // and a real pair, where the supports differ in both directions
        let a = dist("كتب");
        let b = dist("قال");
        assert!(js(&a, &b).is_finite());
        assert!(jeffreys(&a, &b).is_finite(), "the floor under the primes must keep Jeffreys finite");
    }

    #[test]
    fn the_distribution_of_a_word_is_the_same_every_time_it_is_read() {
        let list = list();
        let first = counts(&characters("كتابة".as_bytes()), &list).expect("the word factors");
        let second = counts(&characters("كتابة".as_bytes()), &list).expect("the word factors");
        assert_eq!(first, second, "the factorisation must not depend on anything but the word");
        let left = Dist::of(&first, list.len());
        let right = Dist::of(&second, list.len());
        assert_eq!(left.p, right.p, "the distribution must be the same vector every time");
        let total: f64 = left.p.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "the distribution must sum to one, and summed to {total}");
    }

    #[test]
    fn every_associate_lands_on_one_representative() {
        // the six associates of a prime are one prime, and the one that is printed is the one with a
        // positive real part and 0 <= b < a. If canonical() stops taking a representative out of the
        // six, the same prime would print two ways and this fails.
        for prime in primes() {
            let base = canonical(prime);
            assert!(base.a > 0 && base.b >= 0 && base.b < base.a, "{base:?} is not the printed form");
            for turns in 0..3u32 {
                let turned = turn(prime, turns);
                for sign in [1i128, -1] {
                    let associate = E { a: sign * turned.a, b: sign * turned.b };
                    assert_eq!(canonical(associate), base, "{associate:?} left its class");
                }
            }
        }
    }

    #[test]
    fn a_unit_never_changes_the_shape() {
        // the turn contributes nothing but a unit, and canonical() takes one associate out of the six,
        // so a unit cannot move the factorisation. This is why the blindness below is structural.
        let list = list();
        for word in ["كتب", "كتاب", "قال", "عالم"].iter() {
            let codes = characters(word.as_bytes());
            let number = word_number(&codes).expect("the word has a number");
            let plain = factor_number(number, &list).expect("it factors");
            for turns in 0..3u32 {
                let turned = factor_number(turn(number, turns), &list).expect("a unit still factors");
                assert_eq!(plain, turned, "{word} changed its shape under a unit");
            }
            for sign in [1i128, -1] {
                let flipped = factor_number(E { a: sign * number.a, b: sign * number.b }, &list)
                    .expect("the conjugate still factors");
                assert_eq!(plain, flipped, "{word} changed its shape under a sign");
            }
        }
    }

    #[test]
    fn the_shape_does_not_see_the_order_of_the_letters() {
        // this is the fact the commit states: the turn applied per position sums to n(n-1)/2 for any
        // order, so a permutation reaches the same number and the same multiset. If the representation
        // ever starts to see order, this fails.
        assert_eq!(expanded("كتب"), expanded("بتك"), "كتب and بتك must factor the same way");
        assert_eq!(expanded("كتب"), expanded("تكب"));
        assert_eq!(expanded("كتاب"), expanded("باتك"));
        let a = dist("كتب");
        let b = dist("بتك");
        assert_eq!(a.p, b.p, "the two words must carry the same distribution");
        assert_eq!(js(&a, &b), 0.0);
        assert_eq!(l1(&a, &b), 0.0);
    }
}
