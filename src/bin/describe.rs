//! What the trained weights would cost as a description.
//!
//! `V` in the objective is the raw size: eight bytes a weight in f64, one byte a weight in int8.
//! The minimum description length is not the raw size, and the difference is whatever the weights
//! repeat. This binary reads a file written by `scale` (`SAVE_WEIGHTS=path`) and prices schemes a
//! reader can decode without the original file:
//!
//! - a dictionary of the distinct values plus an index a weight, at `ceil(log2 D)` bits an index;
//! - the same values entropy-coded at their empirical entropy, the floor a dictionary sits above;
//! - a dictionary of the distinct rows of each matrix plus an index a row, which is what an exact
//!   repeat buys: a row that appears k times is one copy and k indices;
//! - the int8 arm, each row scaled by its own largest magnitude over 127, priced raw and entropy
//!   coded with the row scales counted at four bytes each.
//!
//! Usage:
//!   SAVE_WEIGHTS=/tmp/w.txt DIM=8 HIDDEN=32 MODE=char WINDOW=8 STEPS=300000 RATE=0.005 \
//!     CORPUS=/tmp/corpus/slice8_cap400.txt ./target/release/scale quran:/tmp/eval_big_quran.txt
//!   ./target/release/describe /tmp/w.txt

use std::collections::HashMap;

struct Weights {
    matrices: Vec<(String, usize, usize, Vec<f64>)>,
    vectors: Vec<(String, Vec<f64>)>,
}

fn read(path: &str) -> Result<Weights, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let first = lines.next().ok_or_else(|| format!("{path} is empty"))?;
    if !first.starts_with("rutrix-scale-weights") {
        return Err(format!("{path} is not a weights file"));
    }
    lines.next();
    let mut matrices = Vec::new();
    let mut vectors = Vec::new();
    while let Some(line) = lines.next() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "matrix" => {
                let rows: usize = parts[2].parse().map_err(|_| format!("{path}: bad rows"))?;
                let cols: usize = parts[3].parse().map_err(|_| format!("{path}: bad cols"))?;
                let mut values = Vec::with_capacity(rows * cols);
                for _ in 0..rows {
                    let row: Vec<f64> = lines
                        .next()
                        .ok_or_else(|| format!("{path}: matrix ends early"))?
                        .split_whitespace()
                        .map(|text| text.parse::<f64>().map_err(|_| format!("{path}: {text} is not a number")))
                        .collect::<Result<_, _>>()?;
                    values.extend(row);
                }
                matrices.push((parts[1].to_string(), rows, cols, values));
            }
            "vector" => {
                let values: Vec<f64> = lines
                    .next()
                    .ok_or_else(|| format!("{path}: vector ends early"))?
                    .split_whitespace()
                    .map(|text| text.parse::<f64>().map_err(|_| format!("{path}: {text} is not a number")))
                    .collect::<Result<_, _>>()?;
                vectors.push((parts[1].to_string(), values));
            }
            _ => {}
        }
    }
    Ok(Weights { matrices, vectors })
}

fn bits_for(distinct: usize) -> f64 {
    if distinct <= 1 {
        0.0
    } else {
        (distinct as f64).log2().ceil()
    }
}

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or_else(|| "describe <weights file>".to_string())?;
    let weights = read(&path)?;

    let mut all: Vec<f64> = Vec::new();
    for (_, _, _, values) in weights.matrices.iter() {
        all.extend_from_slice(values);
    }
    for (_, values) in weights.vectors.iter() {
        all.extend_from_slice(values);
    }
    let n = all.len();
    let raw_bytes = n * 8;

    let mut counts: HashMap<u64, usize> = HashMap::new();
    for value in all.iter() {
        *counts.entry(value.to_bits()).or_insert(0) += 1;
    }
    let distinct = counts.len();
    let mut ranked: Vec<usize> = counts.values().cloned().collect();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let top = ranked.iter().take(10).sum::<usize>();
    let top_mass = top as f64 / n as f64;

    let dictionary_bytes = ((distinct as f64 * 64.0 + n as f64 * bits_for(distinct)) / 8.0).ceil() as usize;
    let entropy_per = counts
        .values()
        .map(|count| {
            let p = *count as f64 / n as f64;
            -p * p.log2()
        })
        .sum::<f64>();
    let entropy_bytes = ((distinct as f64 * 64.0 + entropy_per * n as f64) / 8.0).ceil() as usize;

    let mut row_bits = 0f64;
    let mut row_total = 0usize;
    let mut row_distinct = 0usize;
    let mut matrix_weights = 0usize;
    let mut col_bits = 0f64;
    let mut col_total = 0usize;
    let mut col_distinct = 0usize;
    for (_, rows, cols, values) in weights.matrices.iter() {
        matrix_weights += rows * cols;
        let mut seen: HashMap<Vec<u64>, usize> = HashMap::new();
        for row in 0..*rows {
            let key: Vec<u64> = (0..*cols).map(|col| values[row * cols + col].to_bits()).collect();
            *seen.entry(key).or_insert(0) += 1;
        }
        row_total += rows;
        row_distinct += seen.len();
        row_bits += seen.len() as f64 * (*cols as f64) * 64.0 + *rows as f64 * bits_for(seen.len());

        let mut seen_columns: HashMap<Vec<u64>, usize> = HashMap::new();
        for col in 0..*cols {
            let key: Vec<u64> = (0..*rows).map(|row| values[row * cols + col].to_bits()).collect();
            *seen_columns.entry(key).or_insert(0) += 1;
        }
        col_total += cols;
        col_distinct += seen_columns.len();
        col_bits += seen_columns.len() as f64 * (*rows as f64) * 64.0 + *cols as f64 * bits_for(seen_columns.len());
    }
    let row_bytes = (row_bits / 8.0).ceil() as usize;
    let col_bytes = (col_bits / 8.0).ceil() as usize;

    // The int8 arm: every row scaled by its own largest magnitude over 127, then the bytes of the
    // quantised weights. The same quantisation `quant` runs, priced as a description.
    let mut bytes: Vec<u8> = Vec::new();
    let mut scales = 0usize;
    for (_, rows, cols, values) in weights.matrices.iter() {
        for row in 0..*rows {
            let largest = (0..*cols).map(|col| values[row * cols + col].abs()).fold(0f64, f64::max).max(1e-12);
            for col in 0..*cols {
                let quantised = (values[row * cols + col] / (largest / 127.0)).round().clamp(-127.0, 127.0) as i8;
                bytes.push(quantised as u8);
            }
            scales += 1;
        }
    }
    let int8_raw = bytes.len() + scales * 4;
    let mut byte_counts: HashMap<u8, usize> = HashMap::new();
    for byte in bytes.iter() {
        *byte_counts.entry(*byte).or_insert(0) += 1;
    }
    let byte_entropy = byte_counts
        .values()
        .map(|count| {
            let p = *count as f64 / bytes.len() as f64;
            -p * p.log2()
        })
        .sum::<f64>();
    let int8_entropy = (bytes.len() as f64 * byte_entropy / 8.0).ceil() as usize + byte_counts.len() + scales * 4;

    println!(
        "WEIGHTS|{n} weights|raw V {raw_bytes} bytes|{distinct} distinct values|top ten carry {:.4} of the mass|measured",
        top_mass
    );
    println!(
        "INT8|{} quantised weights|{} distinct bytes|{byte_entropy:.4} bits a byte|raw V {int8_raw} bytes|entropy-coded V {int8_entropy} bytes|measured",
        bytes.len(),
        byte_counts.len()
    );
    println!(
        "SCHEME|dictionary|{dictionary_bytes} bytes|{} bits an index|measured",
        bits_for(distinct) as usize
    );
    println!("SCHEME|entropy|{entropy_bytes} bytes|{entropy_per:.4} bits a weight|measured");
    println!(
        "SCHEME|row dictionary|{row_bytes} bytes|{row_distinct} distinct rows of {row_total}|{matrix_weights} weights of {n} covered|measured"
    );
    println!(
        "SCHEME|column dictionary|{col_bytes} bytes|{col_distinct} distinct columns of {col_total}|{matrix_weights} weights of {n} covered|measured"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::bits_for;

    /// An index a weight costs `ceil(log2 D)` bits, and a dictionary can never be cheaper than the
    /// raw size when every value is distinct: it pays a word for the value and an index besides.
    #[test]
    fn a_dictionary_of_distinct_values_costs_more_than_raw() {
        let distinct = 4025usize;
        let n = 4025usize;
        let dictionary = (distinct as f64 * 64.0 + n as f64 * bits_for(distinct)) / 8.0;
        assert!(dictionary > n as f64 * 8.0);
        assert_eq!(bits_for(1), 0.0);
        assert_eq!(bits_for(2), 1.0);
        assert_eq!(bits_for(3), 2.0);
    }
}
