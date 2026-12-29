//! **The word as one point, and the order inside it.** The sum of the characters' points is commutative, so `stop`, `post`
//! and `pots` land on the same point; turning each character by its place, `sum of rot^i(symbol_i)`, keeps the order. This
//! file counts the anagrams the text actually holds and runs the fixed probe on both encodings: the cosine between the two
//! words' points, the divergence between the characters that follow each word in the text, and the area under the curve of
//! `kl - cos` that says whether synonyms and antonyms come apart.

use std::collections::HashMap;

fn number(name: &str, fallback: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

/// A point of the lattice: `a + b*w`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Point {
    a: i64,
    b: i64,
}

/// The turn `(a, b) -> (-b, a - b)`, the multiplication by `w`.
fn turn(p: Point) -> Point {
    Point { a: -p.b, b: p.a - p.b }
}

fn lattice_bound(n: usize) -> i64 {
    let area = n as f64 * 3f64.sqrt() / 2.0;
    let radius = (area / std::f64::consts::PI).sqrt();
    let extent = (2.0 * radius).ceil() as i64;
    if extent % 2 == 0 { extent.max(2) } else { (extent + 1).max(2) }
}

fn main() {
    let corpus_path = std::env::var("CORPUS").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let pairs_path = std::env::var("PAIRS").unwrap_or_else(|_| "data/probe-pairs.tsv".to_string());
    let take = number("TRAIN_CHARS", 0);
    let text: String = std::fs::read_to_string(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let text: String = if take > 0 { text.chars().take(take).collect() } else { text };

    // The words as the plain reading takes them, and the alphabet in order of first appearance.
    let words: Vec<&str> = text
        .split(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '(' | ')' | '[' | ']' | '—' | '–' | '…'))
        .filter(|w| !w.is_empty())
        .collect();
    let mut index: HashMap<char, usize> = HashMap::new();
    for character in text.chars() {
        let next = index.len();
        index.entry(character).or_insert(next);
    }
    let bound = lattice_bound(index.len());
    let side = bound + 1;
    let half = bound / 2;
    let point_of = |character: char| -> Point {
        let i = *index.get(&character).unwrap_or(&0) as i64;
        Point { a: (i / side) - half, b: (i % side) - half }
    };

    // **The anagrams the text holds.** Two distinct words with the same multiset of characters, which the plain sum cannot
    // tell apart and the turned sum can.
    let mut by_letters: HashMap<Vec<char>, Vec<&str>> = HashMap::new();
    let mut distinct: Vec<&str> = words.clone();
    distinct.sort_unstable();
    distinct.dedup();
    for word in &distinct {
        let mut letters: Vec<char> = word.chars().collect();
        letters.sort_unstable();
        by_letters.entry(letters).or_default().push(word);
    }
    let classes = by_letters.values().filter(|group| group.len() > 1).count();
    let involved: usize = by_letters.values().filter(|group| group.len() > 1).map(|group| group.len()).sum();
    let example = by_letters
        .values()
        .find(|group| group.len() > 1)
        .map(|group| group.join(", "))
        .unwrap_or_else(|| "none".to_string());
    println!(
        "ANAGRAM|{} distinct words|{classes} letter classes hold more than one word|{involved} words in those classes|an example: {example}|measured",
        distinct.len()
    );

    // The two encodings of one word.
    let plain = |word: &str| -> Point {
        let mut sum = Point { a: 0, b: 0 };
        for character in word.chars() {
            let p = point_of(character);
            sum = Point { a: sum.a + p.a, b: sum.b + p.b };
        }
        sum
    };
    // **The word at `1 + e` with `e*e = 0`.** The plain sum is the real part; the coefficient of `e` is the sum of the
    // place times the symbol's first coordinate, which is the one number the plain sum cannot see.
    let quad = |word: &str| -> [f64; 4] {
        let mut sum = Point { a: 0, b: 0 };
        let mut norms = 0i64;
        let mut weighted = 0i64;
        for (place, character) in word.chars().enumerate() {
            let p = point_of(character);
            sum = Point { a: sum.a + p.a, b: sum.b + p.b };
            norms += p.a * p.a + p.a * p.b + p.b * p.b;
            weighted += place as i64 * p.a;
        }
        [sum.a as f64, sum.b as f64, norms as f64, weighted as f64]
    };
    {
        let mut seen: HashMap<[i64; 4], usize> = HashMap::new();
        for word in &distinct {
            let q = quad(word);
            *seen.entry([q[0] as i64, q[1] as i64, q[2] as i64, q[3] as i64]).or_insert(0) += 1;
        }
        let shared = seen.values().filter(|count| **count > 1).count();
        // The same lattice, three numbers instead of four, so the two counts are one comparison.
        let mut triple: HashMap<[i64; 3], usize> = HashMap::new();
        for word in &distinct {
            let q = quad(word);
            *triple.entry([q[0] as i64, q[1] as i64, q[2] as i64]).or_insert(0) += 1;
        }
        let mut pair: HashMap<[i64; 2], usize> = HashMap::new();
        for word in &distinct {
            let q = quad(word);
            *pair.entry([q[0] as i64, q[1] as i64]).or_insert(0) += 1;
        }
        println!(
            "PAIR|{} distinct two-number vectors|{} shared|measured",
            pair.len(),
            pair.values().filter(|count| **count > 1).count()
        );
        println!(
            "TRIPLE|{} distinct three-number vectors|{} shared|measured",
            triple.len(),
            triple.values().filter(|count| **count > 1).count()
        );
        println!(
            "QUAD|{} distinct words|{} distinct four-number vectors|{shared} vectors shared|measured",
            distinct.len(),
            seen.len()
        );
    }
    let turned = |word: &str| -> Point {
        let mut sum = Point { a: 0, b: 0 };
        let mut place = Point { a: 1, b: 0 };
        for character in word.chars() {
            let p = point_of(character);
            let rotated = Point { a: place.a * p.a - place.b * p.b, b: place.a * p.b + place.b * p.a - place.b * p.b };
            sum = Point { a: sum.a + rotated.a, b: sum.b + rotated.b };
            place = turn(place);
        }
        sum
    };

    // The characters that follow each word in the text: the word's own usage, counted and not learned.
    let mut next: HashMap<String, HashMap<char, u64>> = HashMap::new();
    let mut at = 0usize;
    let mut starts: Vec<usize> = Vec::new();
    for (i, character) in text.char_indices() {
        let boundary = character.is_whitespace() || matches!(character, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '(' | ')' | '[' | ']' | '—' | '–' | '…');
        if boundary && i > at {
            starts.push(at);
            at = i + character.len_utf8();
        } else if boundary {
            at = i + character.len_utf8();
        }
    }
    for start in starts {
        let rest = &text[start..];
        let word: String = rest.chars().take_while(|c| !c.is_whitespace()).collect();
        if word.is_empty() {
            continue;
        }
        if let Some(character) = rest[word.len()..].chars().find(|c| !c.is_whitespace()) {
            *next.entry(word.clone()).or_default().entry(character).or_insert(0) += 1;
        }
    }

    let pairs = std::fs::read_to_string(&pairs_path).unwrap_or_else(|e| {
        eprintln!("{pairs_path}: {e}");
        std::process::exit(2);
    });
    let as_vector = |p: Point| -> [f64; 4] { [p.a as f64, p.b as f64, 0.0, 0.0] };
    #[derive(Clone, Copy)]
    enum Enc {
        Plain,
        Turned,
        Quad,
    }
    for (name, which) in [("plain", Enc::Plain), ("turned", Enc::Turned), ("quad", Enc::Quad)] {
        let encode = |word: &str| -> [f64; 4] {
            match which {
                Enc::Plain => as_vector(plain(word)),
                Enc::Turned => as_vector(turned(word)),
                Enc::Quad => quad(word),
            }
        };
        let mut synonym = Vec::new();
        let mut antonym = Vec::new();
        for line in pairs.lines() {
            if line.starts_with('#') || line.starts_with("first\t") || line.trim().is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() < 3 {
                continue;
            }
            let (first, second, kind) = (fields[0], fields[1], fields[2]);
            let (pa, pb) = (encode(first), encode(second));
            let dot: f64 = pa.iter().zip(pb.iter()).map(|(x, y)| x * y).sum();
            let na: f64 = pa.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nb: f64 = pb.iter().map(|x| x * x).sum::<f64>().sqrt();
            let cos = dot / (na * nb).max(1e-12);
            let empty = HashMap::new();
            let da = next.get(first).unwrap_or(&empty);
            let db = next.get(second).unwrap_or(&empty);
            let total_a: u64 = da.values().sum();
            let total_b: u64 = db.values().sum();
            let mut kl = 0.0f64;
            let mut characters: Vec<char> = da.keys().cloned().collect();
            characters.extend(db.keys().cloned());
            characters.sort_unstable();
            characters.dedup();
            for character in characters {
                let x = (*da.get(&character).unwrap_or(&0) as f64 + 0.5) / (total_a as f64 + 0.5 * index.len() as f64);
                let y = (*db.get(&character).unwrap_or(&0) as f64 + 0.5) / (total_b as f64 + 0.5 * index.len() as f64);
                kl += x * (x / y).ln();
            }
            if kind == "synonym" {
                synonym.push((cos, kl));
            } else {
                antonym.push((cos, kl));
            }
        }
        if synonym.is_empty() || antonym.is_empty() {
            println!("GEOM|{name}|no pairs|measured");
            continue;
        }
        let mean = |pairs: &Vec<(f64, f64)>, which: usize| -> f64 {
            pairs.iter().map(|p| if which == 0 { p.0 } else { p.1 }).sum::<f64>() / pairs.len() as f64
        };
        let score = |pair: &(f64, f64)| pair.1 - pair.0;
        let mut wins = 0.0;
        for a in &antonym {
            for b in &synonym {
                let (x, y) = (score(a), score(b));
                wins += if x > y { 1.0 } else if (x - y).abs() < 1e-12 { 0.5 } else { 0.0 };
            }
        }
        let auc = wins / (antonym.len() * synonym.len()) as f64;
        println!(
            "GEOM|{name}|{} synonyms|{} antonyms|mean cos {:.4} against {:.4}|mean kl {:.4} against {:.4}|AUC of kl-cos {auc:.4}|measured",
            synonym.len(),
            antonym.len(),
            mean(&synonym, 0),
            mean(&antonym, 0),
            mean(&synonym, 1),
            mean(&antonym, 1)
        );
    }
}
