//! **The word, beside the character.** The model's price is bits for each symbol, and the symbol is a character. A reader
//! wants the price of a word, so the same text is counted: how many characters, how many words by the plain separators, the
//! rate between them, the vocabulary the text actually uses and `log2` of it, and the same price for a trigram over the same
//! slice - so the two are on one unit and not on two.

use std::collections::{HashMap, HashSet};

use rutrix::knobs::number;

/// A word as the text writes it: a run of characters that are neither a space nor a punctuation mark the plain reading
/// stops at. Apostrophes stay inside a word, so `don't` is one word and not two.
fn words(text: &str) -> Vec<&str> {
    text.split(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '(' | ')' | '[' | ']' | '—' | '–' | '…'))
        .filter(|w| !w.is_empty())
        .collect()
}

fn collatz_steps(index: usize) -> u64 {
    let mut value = index as u64;
    let mut steps = 0u64;
    while value > 1 && steps < 1_000 {
        value = if value % 2 == 0 { value / 2 } else { 3 * value + 1 };
        steps += 1;
    }
    steps
}

fn main() {
    let path = std::env::var("CORPUS").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/eval.txt".to_string());
    let take = number("TRAIN_CHARS", 0);
    let eval_take = number("EVAL_CHARS", 20000);
    let train: String = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2);
    });
    let train: String = if take > 0 { train.chars().take(take).collect() } else { train };
    let eval: String = std::fs::read_to_string(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    let eval: String = eval.chars().take(eval_take).collect();

    let characters = train.chars().count();
    let list = words(&train);
    let vocabulary: HashSet<&str> = list.iter().copied().collect();
    let rate = characters as f64 / list.len().max(1) as f64;
    println!(
        "WORDS|{characters} characters|{} words|{rate:.4} characters a word|{} distinct words|log2 of the vocabulary {:.4}|measured",
        list.len(),
        vocabulary.len(),
        (vocabulary.len() as f64).log2()
    );


    // The steps a symbol's index takes to reach one, over the alphabet the learning slice uses: the fifth number the lift
    // reads. The range is the whole question - a wide range is information a flat one is not.
    let symbols_used = number("SYMBOLS", 119);
    let mut steps: Vec<u64> = (0..symbols_used).map(collatz_steps).collect();
    let low = steps.iter().cloned().min().unwrap_or(0);
    let high = steps.iter().cloned().max().unwrap_or(0);
    let mean = steps.iter().sum::<u64>() as f64 / steps.len().max(1) as f64;
    steps.sort_unstable();
    let median = steps.get(steps.len() / 2).cloned().unwrap_or(0);
    let distinct = { let set: HashSet<u64> = steps.iter().cloned().collect(); set.len() };
    println!(
        "COLLATZ|{symbols_used} indices|lowest {low}|highest {high}|mean {mean:.3}|median {median}|distinct counts {distinct}|measured"
    );

    // **The counter on the word, which is the ceiling the word unit has to beat.** Orders one, two and three over the words
    // of the same slice, priced with a half added to every count over the training vocabulary, and read both for the word and
    // for the character so the two units sit on one line.
    let eval_words = words(&eval);
    let vocabulary_size = vocabulary.len() as f64;
    for order in [1usize, 2, 3] {
        let mut table: HashMap<Vec<&str>, HashMap<&str, u64>> = HashMap::new();
        for window in list.windows(order + 1) {
            let context: Vec<&str> = window[..order].to_vec();
            *table.entry(context).or_default().entry(window[order]).or_insert(0) += 1;
        }
        let mut bits = 0.0f64;
        let mut counted = 0usize;
        for window in eval_words.windows(order + 1) {
            let context: Vec<&str> = window[..order].to_vec();
            let target = window[order];
            let empty = HashMap::new();
            let row = table.get(&context).unwrap_or(&empty);
            let seen: u64 = row.values().sum();
            let inside = *row.get(target).unwrap_or(&0) as f64;
            bits -= ((inside + 0.5) / (seen as f64 + 0.5 * vocabulary_size)).log2();
            counted += 1;
        }
        let per_word = bits / counted.max(1) as f64;
        println!(
            "WORDCOUNT|order {order}|{per_word:.4} bits a word|{:.4} bits a character|{counted} positions|{vocabulary_size} words in the training vocabulary|measured",
            per_word / rate
        );
    }

    // **How long a word gets.** The unit the two-level model commits at is a word, so its ceiling is a setting that has to
    // come from the text and not from a habit: the longest word, the 99.9th percentile, the mean, how many words pass twenty
    // characters, and how many would be cut if the cap were the longest plus four.
    let mut lengths: Vec<usize> = list.iter().map(|w| w.chars().count()).collect();
    lengths.sort_unstable();
    let longest = lengths.last().cloned().unwrap_or(0);
    let percentile = lengths.get(((lengths.len() as f64) * 0.999) as usize).cloned().unwrap_or(longest);
    let mean_length = lengths.iter().sum::<usize>() as f64 / lengths.len().max(1) as f64;
    let over_twenty = lengths.iter().filter(|l| **l > 20).count();
    let cap = longest + 4;
    let cut = lengths.iter().filter(|l| **l > cap).count();
    println!(
        "LENGTH|{} words|longest {longest}|99.9 percentile {percentile}|mean {mean_length:.3}|over twenty characters {over_twenty}|a cap of {cap} cuts {cut}|measured",
        lengths.len()
    );

    // **The word as one point of the lattice.** Each character enters as its own point, multiplied by `w^i` for its place
    // in the word, and the word is the sum: order is kept and the cost is two turns and an addition for each character.
    // The question is whether the sum still tells words apart.
    let bound = {
        let area = vocabulary.len() as f64 * 3f64.sqrt() / 2.0;
        let radius = (area / std::f64::consts::PI).sqrt();
        let extent = (2.0 * radius).ceil() as i64;
        if extent % 2 == 0 { extent.max(2) } else { (extent + 1).max(2) }
    };
    let side = bound + 1;
    let half = bound / 2;
    let point_of = |index: usize| -> (i64, i64) {
        (((index as i64) / side) - half, ((index as i64) % side) - half)
    };
    let mut symbol_index: HashMap<char, usize> = HashMap::new();
    for character in train.chars() {
        let next = symbol_index.len();
        symbol_index.entry(character).or_insert(next);
    }
    let mut points: HashMap<(i64, i64, i64), Vec<&str>> = HashMap::new();
    let mut widest = 0i64;
    for word in &list {
        let (mut a, mut b) = (0i64, 0i64);
        let mut norms = 0i64;
        for (place, character) in word.chars().enumerate() {
            let (ca, cb) = point_of(*symbol_index.get(&character).unwrap_or(&0));
            norms += ca * ca + ca * cb + cb * cb;
            // `w^place` applied to the character's point: each turn is `(a, b) -> (-b, a - b)`.
            let (mut ra, mut rb) = (ca, cb);
            for _ in 0..place.min(40) {
                let next = (-rb, ra - rb);
                ra = next.0;
                rb = next.1;
            }
            a += ra;
            b += rb;
        }
        widest = widest.max(a.abs()).max(b.abs());
        let entry = points.entry((a, b, norms)).or_default();
        if !entry.contains(word) {
            entry.push(word);
        }
    }
    let distinct_points = points.len();
    let collisions: Vec<&Vec<&str>> = points.values().filter(|words| words.len() > 1).collect();
    let example = collisions.first().map(|words| format!("{} and {}", words[0], words[1])).unwrap_or_else(|| "none".to_string());
    let mut pair_points: HashMap<(i64, i64), usize> = HashMap::new();
    for key in points.keys() {
        *pair_points.entry((key.0, key.1)).or_insert(0) += 1;
    }
    let pair_collisions = pair_points.values().filter(|count| **count > 1).count();
    println!(
        "WORDGEOM|{} distinct words|{distinct_points} distinct points in three numbers|{pair_collisions} points shared in two numbers|widest coordinate {widest}|{:.2} bits for one coordinate|{:.2} bits for two|{:.2} bits for the vocabulary|an example: {example}|measured",
        vocabulary.len(),
        ((2 * widest + 1) as f64).log2(),
        (2.0 * ((2 * widest + 1) as f64).log2()),
        (vocabulary.len() as f64).log2()
    );

    // **How often the fallback fires.** A vocabulary of the training slice's words covers every word of the training slice by
    // construction; the question is the held-out slice, which is where an unknown word has to be carried as its own tuple.
    {
        let mut known: HashSet<&str> = HashSet::new();
        for word in &list {
            known.insert(word);
        }
        let eval_words = words(&eval);
        let outside: Vec<&&str> = eval_words.iter().filter(|word| !known.contains(**word)).collect();
        let mut outside_types: HashSet<&str> = HashSet::new();
        for word in &outside {
            outside_types.insert(**word);
        }
        println!(
            "OOV|{} words in the held-out slice|{} of them outside the training vocabulary ({:.4}%)|{} distinct of {}|measured",
            eval_words.len(),
            outside.len(),
            100.0 * outside.len() as f64 / eval_words.len().max(1) as f64,
            outside_types.len(),
            eval_words.iter().collect::<HashSet<_>>().len()
        );
    }
    // The trigram on the same slice, priced the way the model's own trigram is: the count of the three symbols over the
    // count of the two before them, with a half added to every count so a trigram the slice never showed is not infinite.
    let mut triple: HashMap<(char, char, char), u64> = HashMap::new();
    let mut pair: HashMap<(char, char), u64> = HashMap::new();
    let symbols: Vec<char> = train.chars().collect();
    for window in symbols.windows(3) {
        *triple.entry((window[0], window[1], window[2])).or_insert(0) += 1;
    }
    for window in symbols.windows(2) {
        *pair.entry((window[0], window[1])).or_insert(0) += 1;
    }
    let eval_symbols: Vec<char> = eval.chars().collect();
    let mut bits = 0.0f64;
    let mut positions = 0usize;
    for window in eval_symbols.windows(3) {
        let count = *triple.get(&(window[0], window[1], window[2])).unwrap_or(&0) as f64;
        let base = *pair.get(&(window[0], window[1])).unwrap_or(&0) as f64;
        bits -= ((count + 0.5) / (base + 0.5 * 128.0)).log2();
        positions += 1;
    }
    let per_character = bits / positions.max(1) as f64;
    println!(
        "TRIGRAM|{per_character:.4} bits a character|{positions} positions|{:.4} bits a word|{} distinct trigrams|log2 of them {:.4}|measured",
        per_character * rate,
        triple.len(),
        (triple.len() as f64).log2()
    );
}
