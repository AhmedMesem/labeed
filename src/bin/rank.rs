//! The transformer's rank curve: does a bigger training corpus buy rank or just count.
//!
//! ```text
//! TRAIN=... TEST=... cargo run --release --bin rank
//! ```
//!
//! The same model, the same parameter count, the same number of steps, trained on the first 100, 200,
//! 400 and 710 KB of one document and read on the same held-out document every time. Four weight
//! matrices are measured at each size: the embedding, the head, and the query and key projections, as
//! the effective rank and the participation ratio of their squared singular values.
//!
//! The control is the part of the curve that is not learning at all: the fraction of held-out
//! positions whose exact context of `window` characters appears somewhere in the training slice. A
//! model that only ever sees a context it memorised cannot be credited with a rank it did not need.

use std::collections::HashSet;
use std::time::Instant;

use rutrix::hex::{characters, BinaryAttention, BinaryBlockGrads, BinaryGrads, BinaryMoments, Scratch};

fn main() {
    let path = |name: &str, fallback: &str| std::env::var(name).unwrap_or_else(|_| fallback.to_string());
    let train_bytes = std::fs::read(path("TRAIN", "/downloads/arabic_train_clean.txt")).expect("train");
    let test_bytes = std::fs::read(path("TEST", "/downloads/arabic_test_clean.txt")).expect("test");
    let width: usize = std::env::var("DIM").ok().and_then(|value| value.parse().ok()).unwrap_or(16);
    let window: usize = std::env::var("CWINDOW").ok().and_then(|value| value.parse().ok()).unwrap_or(32);
    let steps: usize = std::env::var("STEPS").ok().and_then(|value| value.parse().ok()).unwrap_or(20_000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(0.01);

    let train_chars = characters(&train_bytes);
    let mut alphabet: Vec<u32> = Vec::new();
    for character in train_chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let unknown = alphabet.len();
    let symbols = alphabet.len() + 1;
    let encode = |chars: &[u32]| -> Vec<usize> {
        chars
            .iter()
            .map(|character| alphabet.iter().position(|item| item == character).unwrap_or(unknown))
            .collect()
    };
    let test_chars = characters(&test_bytes);
    let test = encode(&test_chars);
    println!(
        "ALPHABET|{} characters|{symbols} symbols with the unknown|width {width}|window {window}|steps {steps}|the held-out document is {} characters|measured",
        alphabet.len(),
        test_chars.len()
    );

    // The training corpus at each size, cut on a character boundary.
    let mut sizes: Vec<usize> = vec![100_000, 200_000, 400_000];
    sizes.push(train_bytes.len());
    let mut marks: Vec<usize> = Vec::new();
    for size in sizes.iter() {
        let mut at = 0usize;
        let mut count = 0usize;
        for character in train_chars.iter() {
            let length = char::from_u32(*character).map(|c| c.len_utf8()).unwrap_or(1);
            if at + length > *size {
                break;
            }
            at += length;
            count += 1;
        }
        marks.push(count);
    }

    let mut curves: Vec<Vec<f64>> = Vec::new();
    for (size, count) in sizes.iter().zip(marks.iter()) {
        let train = encode(&train_chars[..*count]);
        let mut model = BinaryAttention::new(width, window, symbols, 1, 20261226);
        let mut grads = BinaryGrads {
            embed: vec![0f64; model.embed.len()],
            head: vec![0f64; model.head.len()],
            blocks: (0..model.blocks.len())
                .map(|_| BinaryBlockGrads {
                    latent_q: vec![0f64; width * width],
                    latent_k: vec![0f64; width * width],
                    gain: 0.0,
                    bias: vec![0f64; window],
                })
                .collect(),
        };
        let mut moments = BinaryMoments::default();
        let mut scratch = Scratch::default();
        let mut state: u64 = 20261226;
        let mut next = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state >> 11
        };
        let span = train.len().saturating_sub(window).max(1);
        let started = Instant::now();
        let mut running = 0f64;
        for step in 1..=steps {
            let at = (next() as usize) % span;
            let tokens = &train[at..at + window];
            for value in grads.embed.iter_mut() {
                *value = 0.0;
            }
            for value in grads.head.iter_mut() {
                *value = 0.0;
            }
            for block in grads.blocks.iter_mut() {
                block.latent_q.iter_mut().for_each(|value| *value = 0.0);
                block.latent_k.iter_mut().for_each(|value| *value = 0.0);
                block.bias.iter_mut().for_each(|value| *value = 0.0);
                block.gain = 0.0;
            }
            let cost = model.loss_and_grads(tokens, &mut grads, &mut scratch);
            running = if step == 1 { cost } else { 0.99 * running + 0.01 * cost };
            model.step(&grads, rate, &mut moments);
        }
        let trained = started.elapsed();

        // Held out, the same document for every size.
        let (mut bits, mut counted) = (0f64, 0usize);
        let mut costs: Vec<f64> = Vec::new();
        for index in 0..test.len() / window {
            let start = index * window;
            let tokens = &test[start..start + window];
            let h = model.hidden(tokens);
            let logits = model.logits(&h);
            for position in 0..window.saturating_sub(1) {
                let code = tokens[position + 1];
                let row = &logits[position];
                let peak = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
                let share = ((row[code] - peak).exp() / total.max(1e-12)).max(1e-12);
                bits -= share.log2();
                costs.push(-share.log2());
                counted += 1;
            }
        }

        // The control: how much of the held-out document the model has actually seen.
        let mut seen: HashSet<Vec<usize>> = HashSet::new();
        for at in 0..train.len().saturating_sub(window) {
            seen.insert(train[at..at + window].to_vec());
        }
        let mut appeared = 0usize;
        let mut positions = 0usize;
        for at in 0..test.len().saturating_sub(window) {
            positions += 1;
            if seen.contains(&test[at..at + window]) {
                appeared += 1;
            }
        }

        curves.push(costs);
        let block = &model.blocks[0];
        let q = effective_rank(&block.latent_q, width, width);
        let k = effective_rank(&block.latent_k, width, width);
        let embed = effective_rank(&model.embed, symbols, width);
        let head = effective_rank(&model.head, symbols, width);
        println!(
            "CURVE|{size} bytes|{count} characters trained|{:.4} bits a character held out|{counted} positions|{:.0} ms|running {running:.4}|measured",
            bits / counted.max(1) as f64,
            trained.as_millis() as f64
        );
        println!(
            "RANK|{size} bytes|query {:.2}|key {:.2}|embedding {:.2}|head {:.2}|participation query {:.2}|key {:.2}|embedding {:.2}|head {:.2}|measured",
            q.0, k.0, embed.0, head.0, q.1, k.1, embed.1, head.1
        );
        println!(
            "SEEN|{size} bytes|{appeared} of {positions} held-out positions have their exact {window} character context in the training slice|{:.4}|measured",
            appeared as f64 / positions.max(1) as f64
        );
    }
    // The spread of the curve against its own noise: the paired difference of every position's cost
    // between the smallest and the largest corpus, and its standard error.
    let first = &curves[0];
    let last = &curves[curves.len() - 1];
    let n = first.len().min(last.len()).max(1) as f64;
    let differences: Vec<f64> = first.iter().zip(last.iter()).map(|(a, b)| a - b).collect();
    let mean = differences.iter().sum::<f64>() / n;
    let variance = differences.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>() / (n - 1.0).max(1.0);
    println!(
        "PAIRED|100000 bytes minus {} bytes|{mean:.4} bits a position|standard error {:.4}|{n} positions|measured",
        sizes[sizes.len() - 1],
        (variance / n).sqrt()
    );
    println!("PARAMETERS|{} at width {width}|measured", BinaryAttention::new(width, window, symbols, 1, 1).parameters());
}

/// Effective rank as two to the entropy of the normalised squared singular values, and the
/// participation ratio of the same spectrum, from the eigenvalues of the Gram matrix.
fn effective_rank(matrix: &[f64], rows: usize, columns: usize) -> (f64, f64) {
    let small = rows.min(columns);
    let mut gram = vec![vec![0f64; small]; small];
    for one in 0..small {
        for other in 0..small {
            let mut sum = 0f64;
            for inner in 0..rows.max(columns) {
                let (a, b) = if rows >= columns {
                    (matrix[one * columns + inner.min(columns - 1)], matrix[other * columns + inner.min(columns - 1)])
                } else {
                    (matrix[inner.min(rows - 1) * columns + one], matrix[inner.min(rows - 1) * columns + other])
                };
                sum += a * b;
            }
            gram[one][other] = sum;
        }
    }
    let eigenvalues = jacobi(&mut gram);
    let total: f64 = eigenvalues.iter().filter(|value| **value > 1e-12).sum();
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let mut entropy = 0f64;
    let mut squares = 0f64;
    for value in eigenvalues.iter().filter(|value| **value > 1e-12) {
        let share = value / total;
        entropy -= share * share.log2();
        squares += share * share;
    }
    (2f64.powf(entropy), 1.0 / squares)
}

/// The eigenvalues of a symmetric matrix by cyclic Jacobi rotations.
///
/// The indices are the arithmetic: a rotation touches row `one` and row `other` of the same matrix,
/// so the loops are over positions rather than over values.
#[allow(clippy::needless_range_loop)]
fn jacobi(matrix: &mut [Vec<f64>]) -> Vec<f64> {
    let n = matrix.len();
    for _sweep in 0..60 {
        let mut off = 0f64;
        for one in 0..n {
            for other in one + 1..n {
                off += matrix[one][other] * matrix[one][other];
            }
        }
        if off < 1e-24 {
            break;
        }
        for one in 0..n {
            for other in one + 1..n {
                let value = matrix[one][other];
                if value.abs() < 1e-18 {
                    continue;
                }
                let difference = matrix[other][other] - matrix[one][one];
                let angle = 0.5 * (2.0 * value).atan2(difference);
                let (sin, cos) = angle.sin_cos();
                for at in 0..n {
                    let one_value = matrix[at][one];
                    let other_value = matrix[at][other];
                    matrix[at][one] = cos * one_value - sin * other_value;
                    matrix[at][other] = sin * one_value + cos * other_value;
                }
                for at in 0..n {
                    let one_value = matrix[one][at];
                    let other_value = matrix[other][at];
                    matrix[one][at] = cos * one_value - sin * other_value;
                    matrix[other][at] = sin * one_value + cos * other_value;
                }
            }
        }
    }
    (0..n).map(|at| matrix[at][at]).collect()
}
