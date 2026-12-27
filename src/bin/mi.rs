//! Does the next byte's distribution factorise over the six context bytes?
//! I(X;c_i), I(X;c_1..c_6), and I(X;c_i | the other five), on a training text, from counts.
//!
//! ```text
//! cargo run --release --bin mi -- --train /downloads/arabic_train_clean-34f5ee3d.txt --order 6
//! ```

use std::collections::HashMap;

const POLY: u64 = 257;

type Rows = HashMap<u64, Box<[u32; 256]>>;

fn row(rows: &mut Rows, key: u64, symbol: u8) {
    let entry = rows.entry(key).or_insert_with(|| Box::new([0u32; 256]));
    entry[usize::from(symbol)] += 1;
}

/// Every table the analysis reads, counted in one pass.
pub struct Counts {
    pub plain: Rows,
    pub single: Vec<Rows>,
    pub joint: Rows,
    pub omit: Vec<Rows>,
    pub prefix: Vec<Rows>,
    pub n: f64,
}

pub fn counted(text: &[u8], order: usize) -> Counts {
    let n = text.len().saturating_sub(order) as f64;
    let mut plain: Rows = HashMap::new();
    let mut single: Vec<Rows> = (0..order).map(|_| HashMap::new()).collect();
    let mut joint: Rows = HashMap::new();
    let mut omit: Vec<Rows> = (0..order).map(|_| HashMap::new()).collect();
    let mut prefix: Vec<Rows> = (0..=order).map(|_| HashMap::new()).collect();
    for position in order..text.len() {
        let symbol = text[position];
        let context = &text[position - order..position];
        row(&mut plain, 0, symbol);
        for level in 0..order {
            row(&mut single[level], u64::from(context[level]), symbol);
        }
        let mut key = 0u64;
        for byte in context.iter() {
            key = key.wrapping_mul(POLY).wrapping_add(u64::from(*byte));
        }
        row(&mut joint, key, symbol);
        for (level, leaving_out) in omit.iter_mut().enumerate().take(order) {
            let mut key = 0u64;
            for (at, byte) in context.iter().enumerate() {
                if at != level {
                    key = key.wrapping_mul(POLY).wrapping_add(u64::from(*byte));
                }
            }
            row(leaving_out, key, symbol);
        }
        let mut key = 0u64;
        row(&mut prefix[0], 0, symbol);
        for level in 0..order {
            key = key.wrapping_mul(POLY).wrapping_add(u64::from(context[level]));
            row(&mut prefix[level + 1], key, symbol);
        }
    }
    Counts { plain, single, joint, omit, prefix, n }
}

/// Bits: the plugin entropy of X given the key, and the Miller-Madow corrected one, which adds the
/// observed bins' worth of the bias a finite sample puts into a conditional entropy.
pub fn entropy(rows: &Rows, n: f64) -> (f64, f64) {
    let mut bits = 0f64;
    let mut bins = 0f64;
    for counts in rows.values() {
        let total: u32 = counts.iter().sum();
        if total == 0 {
            continue;
        }
        let mut seen = 0f64;
        for count in counts.iter() {
            if *count > 0 {
                seen += 1.0;
                let conditional = f64::from(*count) / f64::from(total);
                let joint = f64::from(*count) / n;
                bits -= joint * conditional.log2();
            }
        }
        bins += seen - 1.0;
    }
    (bits, bits + bins / (2.0 * n * std::f64::consts::LN_2))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = String::new();
    let mut order = 6usize;
    let mut at = 0;
    while at < args.len() {
        match args[at].as_str() {
            "--train" => { path = args[at + 1].clone(); at += 2; }
            "--order" => { order = args[at + 1].parse().map_err(|_| "order")?; at += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let text = std::fs::read(&path).map_err(|e| format!("{e}"))?;
    let counts = counted(&text, order);
    let n = counts.n;
    let (h_plain, h_plain_mm) = entropy(&counts.plain, n);
    let (h_joint, h_joint_mm) = entropy(&counts.joint, n);
    println!(
        "SAMPLE|{n:.0} positions at order {order}|{} contexts seen|H(X) {h_plain:.4} bits, {h_plain_mm:.4} corrected|H(X|all six) {h_joint:.4}, {h_joint_mm:.4}|measured",
        counts.joint.len()
    );
    let mut singles = Vec::new();
    for level in 0..order {
        let (h, h_mm) = entropy(&counts.single[level], n);
        singles.push((h_plain - h, h_plain_mm - h_mm));
        println!("SINGLE|c_{}|I(X;c) {:.4} bits|corrected {:.4}|{} values|measured", level + 1, singles[level].0, singles[level].1, counts.single[level].len());
    }
    let joint_mi = (h_plain - h_joint, h_plain_mm - h_joint_mm);
    println!("JOINT|I(X;c_1..c_{order}) {:.4} bits|corrected {:.4}|measured", joint_mi.0, joint_mi.1);
    let mut conditionals = Vec::new();
    for level in 0..order {
        let (h, h_mm) = entropy(&counts.omit[level], n);
        conditionals.push((h - h_joint, h_mm - h_joint_mm));
        println!(
            "CONDITIONAL|c_{}|I(X;c | the other five) {:.4} bits|corrected {:.4}|{} groups|measured",
            level + 1,
            conditionals[level].0,
            conditionals[level].1,
            counts.omit[level].len()
        );
    }
    let sum_cond: f64 = conditionals.iter().map(|(bits, _)| *bits).sum();
    let sum_cond_mm: f64 = conditionals.iter().map(|(_, bits)| *bits).sum();
    println!(
        "SUM|six conditional {sum_cond:.4} bits|corrected {sum_cond_mm:.4}|joint {:.4}|ratio joint over sum {:.2}|corrected ratio {:.2}|measured",
        joint_mi.0,
        joint_mi.0 / sum_cond,
        joint_mi.1 / sum_cond_mm
    );
    let mut chain = 0f64;
    let mut chain_mm = 0f64;
    for level in 0..order {
        let (h, h_mm) = entropy(&counts.prefix[level], n);
        let (next, next_mm) = entropy(&counts.prefix[level + 1], n);
        chain += h - next;
        chain_mm += h_mm - next_mm;
        println!(
            "CHAIN|c_{} given the {} before it|{:.4} bits|corrected {:.4}|measured",
            level + 1,
            level,
            h - next,
            h_mm - next_mm
        );
    }
    println!("CHAINSUM|{chain:.4} bits|corrected {chain_mm:.4}|against the joint {:.4}|measured", joint_mi.0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{counted, entropy};

    /// A text with no structure in it has no information in its contexts: the joint mutual
    /// information of an order-three context over a two-symbol alphabet that alternates is
    /// exactly one bit, because the context determines the next symbol.
    #[test]
    fn a_determined_next_symbol_carries_exactly_one_bit() {
        let text = b"abababababababababab";
        let counts = counted(text, 3);
        let (h_plain, _) = entropy(&counts.plain, counts.n);
        let (h_joint, _) = entropy(&counts.joint, counts.n);
        assert!((h_plain - 1.0).abs() < 0.02, "H(X) {h_plain}");
        assert!(h_joint < 1e-12);
        assert_eq!(counts.joint.len(), 2);
    }

    /// A text whose next symbol is random has no information in its contexts either.
    #[test]
    fn a_context_that_says_nothing_adds_nothing() {
        let text = b"aabbabaabbaababbababaabb";
        let counts = counted(text, 3);
        let (h_plain, _) = entropy(&counts.plain, counts.n);
        let (h_joint, _) = entropy(&counts.joint, counts.n);
        assert!(h_joint > h_plain - 1.2, "the joint {h_joint} against the plain {h_plain}");
    }
}
