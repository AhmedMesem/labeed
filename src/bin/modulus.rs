//! The unit computes, then reduces modulo m: the arithmetic that has something to commute with.
//!
//! ```text
//! cargo run --release --bin modulus
//! ```
//!
//! The line carries the modulus, so the unit reads it out of the question like the operands, and the
//! answer is `(a op b) mod m` padded to four digits. The question is still exactly the window at the
//! first answer byte: six spaces, two digits, the operator, two digits, `%`, three digits of modulus,
//! and the equals sign.
//!
//! Three moduli: 7, where the reduction collapses every product onto seven residues; 97, where it
//! collapses onto ninety-seven; and 9,973, which is larger than any product of two two-digit numbers
//! and therefore never reduces anything at all.
//!
//! The control that decides whether any of this shows anything: the same corpus with the same modulus
//! in the text, and a unit that computes the product but does not reduce it. If that control reads as
//! well as the real unit, the answer is being read out of the line rather than computed and the result
//! is an artefact. The same mistake was made once already, with an injected result the table copied.

use rutrix::hex::{Counter, Pack, Packed};

const FIRST: u32 = 10;
const LIMIT: u32 = 100;
const BOUND: u32 = 50;
const ORDER: usize = 16;
const SEP: &str = "      ";

fn question(pair: (u32, u32), op: char, modulus: u32) -> String {
    format!("{SEP}{}{}{}%{:03}=", pair.0, op, pair.1, modulus)
}

fn answer(pair: (u32, u32), op: char, modulus: u32) -> String {
    let value = match op {
        '*' => pair.0 * pair.1,
        _ => pair.0 + pair.1,
    };
    format!("{:04}", value % modulus)
}

fn line(pair: (u32, u32), op: char, modulus: u32) -> String {
    format!("{}{}\n", question(pair, op, modulus), answer(pair, op, modulus))
}

fn main() {
    let path = |name: &str, fallback: &str| std::env::var(name).unwrap_or_else(|_| fallback.to_string());
    let clean_test = std::fs::read(path("TEST", "/downloads/arabic_test_clean.txt")).expect("test");

    let pairs: Vec<(u32, u32)> = (FIRST..LIMIT).flat_map(|a| (FIRST..LIMIT).map(move |b| (a, b))).collect();
    let mut shuffled = pairs.clone();
    let mut seed = 0x5EED_1234_ABCD_9876u64;
    for at in (1..shuffled.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let other = (seed % (at as u64 + 1)) as usize;
        shuffled.swap(at, other);
    }
    let cut = shuffled.len() / 10;
    let (withheld, trained) = shuffled.split_at(cut);
    let low: Vec<(u32, u32)> = pairs.iter().copied().filter(|(a, b)| *a < BOUND && *b < BOUND).collect();
    let high: Vec<(u32, u32)> = pairs.iter().copied().filter(|(a, b)| *a > BOUND && *b > BOUND).collect();

    // The prose the gate is trained and read against: ordinary Arabic, where no question parses.
    let mut prose_counter = Counter::new(ORDER, 4 << 20);
    for byte in clean_test.iter().take(clean_test.len() / 2) {
        prose_counter.observe(*byte);
    }
    let mut prose_packed = Packed::build(&prose_counter, Pack::safe());
    let mut prose: Vec<Record> = Vec::new();
    for byte in clean_test.iter().skip(clean_test.len() / 2).take(4_000) {
        let holds = prose_packed.holds();
        let counter_share = prose_packed.probability(*byte).max(1e-12);
        let mut top = 0f64;
        let mut entropy = 0f64;
        for other in 0..=255u8 {
            let share = prose_packed.probability(other).max(1e-12);
            if share > top {
                top = share;
            }
            entropy -= share * share.log2();
        }
        prose.push(Record {
            features: [1.0, 0.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, 1.0],
            counter: counter_share,
            unit: 1e-12,
        });
        prose_packed.read(*byte);
    }

    for (name, train, test) in [
        ("random holdout", trained.to_vec(), withheld.to_vec()),
        ("out of range", low.clone(), high.clone()),
    ] {
        for modulus in [7u32, 97, 9_973] {
            let tag = format!("{name}, mod {modulus}");
            let gate_cut = train.len() / 10;
            let (gate_train, table_train) = train.split_at(gate_cut);
            let mut table_text: Vec<u8> = Vec::new();
            for pair in table_train {
                for op in ['+', '*'] {
                    table_text.extend_from_slice(line(*pair, op, modulus).as_bytes());
                }
            }
            let mut counter = Counter::new(ORDER, 4 << 20);
            for byte in table_text.iter() {
                counter.observe(*byte);
            }
            let mut packed = Packed::build(&counter, Pack::safe());
            println!(
                "TABLE|{tag}|{} contexts|{} entries|{} bytes|measured",
                packed.contexts(),
                packed.entries(),
                packed.size()
            );

            // Exactness, the unit reducing and the control not reducing.
            for op in ['+', '*'] {
                let mut right = 0usize;
                let mut control_right = 0usize;
                for pair in test.iter() {
                    let asked = question(*pair, op, modulus);
                    if unit(asked.as_bytes(), true) == Some(answer(*pair, op, modulus)) {
                        right += 1;
                    }
                    if unit(asked.as_bytes(), false) == Some(answer(*pair, op, modulus)) {
                        control_right += 1;
                    }
                }
                println!(
                    "UNIT|{tag}|operator {op}|exact right {right} of {}|{:.4}|the control without the reduction {control_right} of {}|{:.4}|measured",
                    test.len(),
                    right as f64 / test.len().max(1) as f64,
                    test.len(),
                    control_right as f64 / test.len().max(1) as f64
                );
            }

            // The gate, trained on arithmetic and prose together.
            let mut records: Vec<Record> = Vec::new();
            for pair in gate_train {
                for op in ['+', '*'] {
                    walk(&mut packed, *pair, op, modulus, true, &mut |record| records.push(record));
                }
            }
            let mut both = records.clone();
            both.extend(prose.iter().map(|record| Record { features: record.features, counter: record.counter, unit: record.unit }));
            let weights = fit(&both);
            let mut prose_total = 0f64;
            let mut prose_count = 0usize;
            for record in prose.iter() {
                prose_total += sigmoid(dot(&weights, &record.features));
                prose_count += 1;
            }
            println!(
                "GATE|{tag}|weights {}|mean on prose {:.4}|measured",
                weights.iter().map(|value| format!("{value:.3}")).collect::<Vec<String>>().join(" "),
                prose_total / prose_count.max(1) as f64
            );

            // The composition three ways: the counter alone, with the unit, and with the control.
            let mut plain = 0f64;
            let mut with_unit = 0f64;
            let mut with_control = 0f64;
            let mut symbols = 0usize;
            let mut gate_total = 0f64;
            for pair in test.iter() {
                for op in ['+', '*'] {
                    walk(&mut packed, *pair, op, modulus, true, &mut |record: Record| {
                        let gate = sigmoid(dot(&weights, &record.features));
                        let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
                        plain -= record.counter.log2();
                        with_unit -= mixed.log2();
                        gate_total += gate;
                        symbols += 1;
                    });
                    walk(&mut packed, *pair, op, modulus, false, &mut |record: Record| {
                        let gate = sigmoid(dot(&weights, &record.features));
                        let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
                        with_control -= mixed.log2();
                    });
                }
            }
            let n = symbols.max(1) as f64;
            println!(
                "COMPOSE|{tag}|the counter alone {:.4} bits a character|with the unit {:.4}|with the unit not reducing {:.4}|mean gate {:.4}|{symbols} positions|measured",
                plain / n,
                with_unit / n,
                with_control / n,
                gate_total / n
            );
        }
    }
    println!(
        "PARAMETERS|the gate has 6 weights, 48 bytes as f64|the unit has 0 parameters, it parses, computes and reduces|the modulus is in the line and nowhere else|measured"
    );
}

#[derive(Clone)]
struct Record {
    features: [f64; 6],
    counter: f64,
    unit: f64,
}

fn walk(packed: &mut Packed, pair: (u32, u32), op: char, modulus: u32, reduce: bool, mut see: impl FnMut(Record)) {
    let truth = answer(pair, op, modulus);
    let asked = question(pair, op, modulus);
    let said = unit(asked.as_bytes(), reduce);
    for byte in asked.as_bytes() {
        packed.read(*byte);
    }
    let shown = format!("{truth}\n");
    for (at, symbol) in shown.as_bytes().iter().enumerate() {
        let holds = packed.holds();
        let counter_share = packed.probability(*symbol).max(1e-12);
        let mut top = 0f64;
        let mut entropy = 0f64;
        for other in 0..=255u8 {
            let share = packed.probability(other).max(1e-12);
            if share > top {
                top = share;
            }
            entropy -= share * share.log2();
        }
        let unit_symbol = said.as_deref().unwrap_or("").as_bytes().get(at).copied().unwrap_or(b'\n');
        let unit_share: f64 = if unit_symbol == *symbol { 1.0 } else { 1e-12 };
        let surprise = (-packed.probability(unit_symbol).max(1e-12).log2()).min(8.0) / 8.0;
        see(Record {
            features: [1.0, 1.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, surprise],
            counter: counter_share,
            unit: unit_share,
        });
        packed.read(*symbol);
    }
}

fn fit(records: &[Record]) -> [f64; 6] {
    let mut weights = [0f64; 6];
    let mut rate = 0.5f64;
    let mut last = f64::INFINITY;
    for epoch in 0..4_000 {
        let mut gradient = [0f64; 6];
        let mut total = 0f64;
        for record in records.iter() {
            let gate = sigmoid(dot(&weights, &record.features));
            let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
            total -= mixed.log2();
            let slope = -(record.unit - record.counter) / (mixed * std::f64::consts::LN_2);
            let through = slope * gate * (1.0 - gate);
            for (at, feature) in record.features.iter().enumerate() {
                gradient[at] += through * feature;
            }
        }
        let n = records.len().max(1) as f64;
        for at in 0..6 {
            weights[at] -= rate * gradient[at] / n;
        }
        if epoch % 400 == 0 {
            if (last - total / n).abs() < 1e-6 {
                rate *= 0.5;
            }
            last = total / n;
        }
    }
    weights
}

fn dot(weights: &[f64; 6], features: &[f64; 6]) -> f64 {
    weights.iter().zip(features.iter()).map(|(a, b)| a * b).sum()
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value.clamp(-30.0, 30.0)).exp())
}

/// The unit: parse the operands, the operator and the modulus out of the question, compute, and reduce
/// if asked. Given the question and nothing else.
fn unit(question: &[u8], reduce: bool) -> Option<String> {
    let text = std::str::from_utf8(question).ok()?;
    let body = text.trim_start();
    let (expression, _) = body.split_once('=')?;
    let (operands, modulus) = expression.split_once('%')?;
    let modulus: u32 = modulus.trim().parse().ok()?;
    if modulus == 0 {
        return None;
    }
    let (left, right, op) = if let Some((left, right)) = operands.split_once('*') {
        (left, right, '*')
    } else if let Some((left, right)) = operands.split_once('+') {
        (left, right, '+')
    } else {
        return None;
    };
    let a: u32 = left.trim().parse().ok()?;
    let b: u32 = right.trim().parse().ok()?;
    let value = if op == '*' { a * b } else { a + b };
    let value = if reduce { value % modulus } else { value };
    Some(format!("{value:04}"))
}
