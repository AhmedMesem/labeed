//! The checks the owner demanded for the set shape, in Rust: the position map's injectivity, the
//! word sets' collisions, the smallest distance between two words, and the size of a set.
//!
//!     EVAL=/tmp/corpus/w100k24.txt ./target/release/setcheck
use rutrix::setword::{chamfer_with_cap, distance, point_at, size, union, word_set};
use std::collections::HashMap;

/// The first collision the position map produces: the two (byte, position) pairs and the point
/// they both land on.
type Clash = ((u8, usize), (u8, usize), (i64, i64, i64));

fn is_word_char(c: char) -> bool {
    let code = c as u32;
    let punctuation = matches!(code, 0x060c | 0x060d | 0x061b | 0x061c | 0x061e | 0x061f | 0x06d4)
        || (0x066a..=0x066d).contains(&code);
    (0x0600..=0x06ff).contains(&code) && !punctuation
}

fn words_of(text: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in String::from_utf8_lossy(text).chars() {
        if is_word_char(c) {
            current.push(c);
        } else if !current.is_empty() {
            if current.chars().count() >= 3 {
                out.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if current.chars().count() >= 3 {
        out.push(current);
    }
    out
}

fn main() {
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
    let cap = 1_000i64;
    let mut buckets = [0usize; 5];
    let mut best = i64::MAX;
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
}
