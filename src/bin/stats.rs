//! The counts on a word's prime multiset: the mode, the sum of the norms, the ratio between two words,
//! and whether two words move together across contexts.
//!
//! Everything here is integer arithmetic. A mean is the sum of the norms and is never divided by the
//! count; a ratio is a pair of integers and is compared by cross multiplication; an association is the
//! number of concordant and discordant pairs of contexts, and a margin is checked by cross
//! multiplication. No floating point appears in a measurement.
//!
//! Usage:
//!   CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/stats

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

fn conjugate(x: E) -> E {
    E { a: x.a - x.b, b: -x.b }
}

/// N(a + bw) = a^2 - ab + b^2.
fn norm(x: E) -> i128 {
    x.a * x.a - x.a * x.b + x.b * x.b
}

fn turn(x: E, turns: u32) -> E {
    match turns % 3 {
        0 => x,
        1 => E { a: -x.b, b: x.a - x.b },
        _ => E { a: x.b - x.a, b: -x.a },
    }
}

fn character_number(code_point: u32) -> E {
    E {
        a: (code_point & 0xF) as i128 + 1,
        b: ((code_point >> 4) & 0xF) as i128,
    }
}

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

/// The word's prime counts, sorted by prime id.
fn counts(word: &[u32], list: &[E]) -> Option<Vec<(u16, u32)>> {
    let mut rest = word_number(word)?;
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

/// The sum of the norms of the word's primes, counted with multiplicity: the mean before any division.
fn norm_sum(counted: &[(u16, u32)], list: &[E]) -> i128 {
    counted.iter().map(|(id, count)| norm(list[*id as usize]) * (*count as i128)).sum()
}

/// The mode: the prime that appears most, and the smallest prime id on a tie.
fn mode(counted: &[(u16, u32)]) -> (u16, u32) {
    let mut best = (0u16, 0u32);
    for (id, count) in counted.iter() {
        if *count > best.1 || (*count == best.1 && *id < best.0) {
            best = (*id, *count);
        }
    }
    best
}

/// The words of a text: runs of Arabic characters, three letters or more.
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

/// The count of every word in every block, the blocks of equal size and the last one taking the
/// remainder.
fn block_counts(stream: &[usize], vocab: usize, blocks: usize) -> Vec<Vec<u32>> {
    let size = (stream.len() / blocks).max(1);
    let mut out: Vec<Vec<u32>> = vec![vec![0u32; vocab]; blocks];
    for (position, id) in stream.iter().enumerate() {
        let block = (position / size).min(blocks - 1);
        out[block][*id] += 1;
    }
    out
}

/// The concordant and discordant pairs of blocks for two series of counts: a pair of blocks is
/// concordant when both counts move the same way and discordant when they move apart, and a pair where
/// either series is tied says nothing and is left out.
fn association(a: &[u32], b: &[u32]) -> (i64, i64) {
    let (mut agree, mut disagree) = (0i64, 0i64);
    for x in 0..a.len() {
        for y in (x + 1)..a.len() {
            if a[x] == a[y] || b[x] == b[y] {
                continue;
            }
            if (a[x] > a[y]) == (b[x] > b[y]) {
                agree += 1;
            } else {
                disagree += 1;
            }
        }
    }
    (agree, disagree)
}

fn main() -> Result<(), String> {
    let path = std::env::var("CORPUS").map_err(|_| "CORPUS is the text".to_string())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut tokens = split(&bytes);
    let limit: usize = std::env::var("LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(600_000);
    tokens.truncate(limit);
    let list = primes();
    let mut index: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut vocab: Vec<Vec<u32>> = Vec::new();
    let mut stream: Vec<usize> = Vec::with_capacity(tokens.len());
    for word in tokens.iter() {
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
    let mut counted: Vec<Vec<(u16, u32)>> = Vec::with_capacity(vocab.len());
    for word in vocab.iter() {
        counted.push(counts(word, &list).ok_or("a word overflowed")?);
    }
    let sums: Vec<i128> = counted.iter().map(|value| norm_sum(value, &list)).collect();
    let lengths: Vec<usize> = vocab.iter().map(|word| word.len()).collect();
    let mut frequency: Vec<u32> = vec![0; vocab.len()];
    for id in stream.iter() {
        frequency[*id] += 1;
    }

    // ---- the mode: the prime that appears most often in the word
    let mut modes: HashMap<(u16, u32), usize> = HashMap::new();
    let mut mode_only: std::collections::HashSet<u16> = std::collections::HashSet::new();
    let mut multisets: std::collections::HashSet<Vec<(u16, u32)>> = std::collections::HashSet::new();
    let mut distinct_modes: std::collections::HashSet<(u16, u32)> = std::collections::HashSet::new();
    for value in counted.iter() {
        let top = mode(value);
        modes.insert(top, modes.get(&top).copied().unwrap_or(0) + 1);
        mode_only.insert(top.0);
        distinct_modes.insert(top);
        multisets.insert(value.clone());
    }
    let mut best_mode = ((0u16, 0u32), 0usize);
    for (key, count) in modes.iter() {
        if *count > best_mode.1 {
            best_mode = (*key, *count);
        }
    }
    let mut ranked: Vec<((u16, u32), usize)> = modes.iter().map(|(key, count)| (*key, *count)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let top_line: Vec<String> = ranked
        .iter()
        .take(5)
        .map(|((id, count), words)| {
            let prime = list[*id as usize];
            format!("({},{}) x{count} in {words} words", prime.a, prime.b)
        })
        .collect();
    println!(
        "MODE|{} words|{} distinct words|{} distinct modes|{} distinct mode primes|{} distinct multisets|commonest {}|measured",
        stream.len(),
        vocab.len(),
        distinct_modes.len(),
        mode_only.len(),
        multisets.len(),
        top_line.join(" ; ")
    );

    // ---- the sum of the norms: is it a useful order, and do the roots land close together?
    let mut sorted: Vec<i128> = sums.clone();
    sorted.sort_unstable();
    let bands: Vec<usize> = sums
        .iter()
        .map(|value| {
            let mut low = 0usize;
            let mut high = sorted.len();
            while low < high {
                let middle = (low + high) / 2;
                if sorted[middle] < *value {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low * 100 / sorted.len()
        })
        .collect();
    println!(
        "MEANSUM|{} words|smallest {}|largest {}|{} distinct sums|measured",
        vocab.len(),
        sorted[0],
        sorted[sorted.len() - 1],
        {
            let mut unique = sorted.clone();
            unique.dedup();
            unique.len()
        }
    );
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
    let mut pool: HashMap<usize, Vec<usize>> = HashMap::new();
    for (id, len) in lengths.iter().enumerate() {
        pool.entry(*len).or_default().push(id);
    }
    for group in groups.iter() {
        let found: Vec<usize> = group
            .iter()
            .filter_map(|word| index.get(&characters(word.as_bytes())).copied())
            .collect();
        if found.len() < 2 {
            println!("MEANGROUP|{}|found {} of {}|too few to measure|measured", group.join("/"), found.len(), group.len());
            continue;
        }
        let values: Vec<i128> = found.iter().map(|id| sums[*id]).collect();
        let low = *values.iter().min().unwrap();
        let high = *values.iter().max().unwrap();
        let spread = high - low;
        let mut occupied: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for id in found.iter() {
            occupied.insert(bands[*id]);
        }
        // a random group of the same size, drawn from words of the same lengths
        let mut closer = 0usize;
        for _ in 0..1_000 {
            let mut drawn: Vec<i128> = Vec::new();
            for id in found.iter() {
                let candidates = &pool[&lengths[*id]];
                drawn.push(sums[candidates[draw() % candidates.len()]]);
            }
            let drawn_spread = drawn.iter().max().unwrap() - drawn.iter().min().unwrap();
            if drawn_spread < spread {
                closer += 1;
            }
        }
        println!(
            "MEANGROUP|{}|{} members|sums {}|spread {spread}|bands occupied {} of 100|{closer} of 1000 random groups of the same lengths were tighter|measured",
            group.join("/"),
            found.len(),
            values.iter().map(|value| value.to_string()).collect::<Vec<String>>().join(","),
            occupied.len()
        );
    }

    // ---- the ratio between two words, and whether it holds across contexts
    let blocks = 100usize;
    let per_block = block_counts(&stream, vocab.len(), blocks);
    let pairs: Vec<(&str, &str)> = vec![
        ("كتاب", "كتب"),
        ("عالم", "علم"),
        ("عامل", "عمل"),
        ("مكتبة", "كتب"),
        ("معلم", "علم"),
        ("دراسة", "درس"),
    ];
    for (left, right) in pairs.iter() {
        let a = match index.get(&characters(left.as_bytes())) {
            Some(id) => *id,
            None => continue,
        };
        let b = match index.get(&characters(right.as_bytes())) {
            Some(id) => *id,
            None => continue,
        };
        let mass_a = sums[a];
        let mass_b = sums[b];
        // the norm mass in each block: the count times the word's norm sum, an integer
        let mut held = 0usize;
        let mut tested = 0usize;
        let mut both_seen = 0usize;
        let mut positive_held = 0usize;
        let mut positive_tested = 0usize;
        let mut proportional_in_all = true;
        for (i, block_i) in per_block.iter().enumerate() {
            let a_i = block_i[a] as i128 * mass_a;
            let b_i = block_i[b] as i128 * mass_b;
            if block_i[a] > 0 && block_i[b] > 0 {
                both_seen += 1;
            }
            for block_j in per_block.iter().skip(i + 1) {
                let a_j = block_j[a] as i128 * mass_a;
                let b_j = block_j[b] as i128 * mass_b;
                if a_i == 0 && b_i == 0 && a_j == 0 && b_j == 0 {
                    continue;
                }
                tested += 1;
                let equal = a_i * b_j == b_i * a_j;
                if equal {
                    held += 1;
                } else {
                    proportional_in_all = false;
                }
                if a_i > 0 && b_i > 0 && a_j > 0 && b_j > 0 {
                    positive_tested += 1;
                    if equal {
                        positive_held += 1;
                    }
                }
            }
        }
        println!(
            "PROP|{left}/{right}|lengths {} {}|norm sums {mass_a} {mass_b}|blocks with both {} of {blocks}|ratio held in {held} of {tested} block pairs, {positive_held} of {positive_tested} with all four counts positive|constant ratio: {proportional_in_all}|measured",
            lengths[a],
            lengths[b],
            both_seen
        );
    }

    // ---- do two words move together across contexts?
    let mut order: Vec<usize> = (0..vocab.len()).collect();
    order.sort_by(|a, b| frequency[*b].cmp(&frequency[*a]).then(a.cmp(b)));
    let top: Vec<usize> = order.iter().take(200).copied().collect();
    // the real blocks, and a shuffled stream that keeps every count and destroys the order
    let mut shuffled: Vec<usize> = stream.clone();
    for position in (1..shuffled.len()).rev() {
        let other = draw() % (position + 1);
        shuffled.swap(position, other);
    }
    let shuffled_blocks = block_counts(&shuffled, vocab.len(), blocks);
    for (name, table) in [("real", &per_block), ("shuffled", &shuffled_blocks)].iter() {
        let mut direct = 0usize;
        let mut inverse = 0usize;
        let mut flat = 0usize;
        let mut strong_direct = 0usize;
        let mut strong_inverse = 0usize;
        let mut strongest: Vec<(i64, usize, usize, usize, usize)> = Vec::new();
        for i in 0..top.len() {
            for j in (i + 1)..top.len() {
                let a = top[i];
                let b = top[j];
                let series_a: Vec<u32> = table.iter().map(|row| row[a]).collect();
                let series_b: Vec<u32> = table.iter().map(|row| row[b]).collect();
                let (agree, disagree) = association(&series_a, &series_b);
                if agree == 0 && disagree == 0 {
                    flat += 1;
                    continue;
                }
                let margin = agree - disagree;
                let total = agree + disagree;
                if margin > 0 {
                    direct += 1;
                } else if margin < 0 {
                    inverse += 1;
                } else {
                    flat += 1;
                }
                if margin > 0 && 4 * margin > total {
                    strong_direct += 1;
                }
                if margin < 0 && -4 * margin > total {
                    strong_inverse += 1;
                }
                strongest.push((margin, a, b, agree as usize, disagree as usize));
            }
        }
        strongest.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        let mut show = String::new();
        if name == &"real" {
            for (margin, a, b, agree, disagree) in strongest.iter().take(3) {
                let left = String::from_utf8_lossy(&word_bytes(&vocab[*a])).to_string();
                let right = String::from_utf8_lossy(&word_bytes(&vocab[*b])).to_string();
                show.push_str(&format!("{left}/{right} +{margin} ({agree} vs {disagree}) ; "));
            }
            for (margin, a, b, agree, disagree) in strongest.iter().rev().take(3) {
                let left = String::from_utf8_lossy(&word_bytes(&vocab[*a])).to_string();
                let right = String::from_utf8_lossy(&word_bytes(&vocab[*b])).to_string();
                show.push_str(&format!("{left}/{right} {margin} ({agree} vs {disagree}) ; "));
            }
        }
        println!(
            "LINK|{name}|{} frequent words|{} pairs|{direct} direct|{inverse} inverse|{flat} flat|{strong_direct} strong direct|{strong_inverse} strong inverse|{blocks} blocks|strongest {show}|measured",
            top.len(),
            top.len() * (top.len() - 1) / 2
        );
    }
    Ok(())
}

fn word_bytes(word: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    for point in word.iter() {
        if let Some(character) = char::from_u32(*point) {
            let mut buffer = [0u8; 4];
            out.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list() -> Vec<E> {
        primes()
    }

    fn counted(word: &str) -> Vec<(u16, u32)> {
        counts(&characters(word.as_bytes()), &list()).expect("the word factors")
    }

    #[test]
    fn the_mode_and_the_sum_do_not_move_when_the_word_is_read_twice() {
        for word in ["كتب", "كتاب", "عالم", "محمد", "كتابة"].iter() {
            let first = counted(word);
            let second = counted(word);
            assert_eq!(first, second, "reading {word} twice must give one answer");
            assert_eq!(mode(&first), mode(&second), "the mode of {word} must not move");
            let list = list();
            assert_eq!(norm_sum(&first, &list), norm_sum(&second, &list), "the sum of {word} must not move");
        }
        // and the values themselves, so a change in the algebra shows up here and not only downstream
        let list = list();
        let book = counted("كتب");
        let letters: Vec<(i128, i128)> = {
            let mut out = Vec::new();
            for (id, count) in book.iter() {
                for _ in 0..*count {
                    let prime = list[*id as usize];
                    out.push((prime.a, prime.b));
                }
            }
            out.sort_unstable();
            out
        };
        assert_eq!(letters, vec![(2, 0), (2, 0), (9, 2), (11, 2)], "كتب must be these four primes");
        assert_eq!(norm_sum(&book, &list), 4 + 4 + 67 + 103, "its sum of norms must be 178");
        let top = mode(&book);
        assert_eq!(list[top.0 as usize], E { a: 2, b: 0 }, "its mode must be the prime two");
        assert_eq!(top.1, 2, "and it must appear twice");
    }

    /// Four blocks of twelve words. The first two carry the prayer formula, the last two do not, so
    /// صلى and وسلم rise and fall together while صلى and قال move apart.
    const TEXT: &str = concat!(
        "صلى الله عليه وسلم صلى الله عليه وسلم صلى الله عليه وسلم ",
        "صلى الله عليه وسلم قال الله كان البيت قال الله كان البيت ",
        "قال الله كان البيت قال الله كان البيت قال الله كان البيت ",
        "قال الله كان البيت قال الله كان البيت قال الله كان البيت"
    );

    fn series(text: &str, left: &str, right: &str) -> (Vec<u32>, Vec<u32>) {
        let tokens = split(text.as_bytes());
        assert_eq!(tokens.len(), 48, "the fixed text must be forty-eight words");
        let mut index: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut stream: Vec<usize> = Vec::new();
        for token in tokens.iter() {
            let next = index.len();
            let id = *index.entry(token.clone()).or_insert(next);
            stream.push(id);
        }
        let table = block_counts(&stream, index.len(), 4);
        let find = |word: &str| *index.get(&characters(word.as_bytes())).expect("the word is in the text");
        let (a, b) = (find(left), find(right));
        (
            table.iter().map(|row| row[a]).collect(),
            table.iter().map(|row| row[b]).collect(),
        )
    }

    #[test]
    fn a_pair_that_moves_together_is_direct_and_a_pair_that_moves_apart_is_inverse() {
        let (prayed, greeted) = series(TEXT, "صلى", "وسلم");
        assert_eq!(prayed, vec![3, 1, 0, 0], "the text must put the formula in the first two blocks");
        assert_eq!(greeted, vec![3, 1, 0, 0]);
        let (agree, disagree) = association(&prayed, &greeted);
        assert!(agree > disagree, "صلى and وسلم must come out direct, and came out {agree} to {disagree}");
        assert_eq!(disagree, 0, "they never move apart in this text");

        let (_, said) = series(TEXT, "صلى", "قال");
        assert_eq!(said, vec![0, 2, 3, 3], "the second pair of blocks must carry قال and the first must not");
        let (agree, disagree) = association(&prayed, &said);
        assert!(disagree > agree, "صلى and قال must come out inverse, and came out {agree} to {disagree}");
        assert_eq!(agree, 0, "they never move together in this text");
    }
}
