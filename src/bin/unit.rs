//! The unit: exact arithmetic, two operators, and a learned gate that decides when to use it.
//!
//! ```text
//! cargo run --release --bin unit
//! ```
//!
//! The counter encodes and decodes as before. The unit reads the question - and only the question -
//! from the same window the counter sees, parses `a+b=` or `a*b=` and computes the answer. Nothing in
//! its input is the answer: the window at the first answer byte is the six spaces and the question,
//! and the unit is handed exactly those bytes. It carries no parameters and no table.
//!
//! Addition and multiplication and nothing else. Subtraction and division are not new operations - if
//! they come they come out of the modular structure - so they are not here.
//!
//! The gate is one weight per feature, six features, learned on pairs the table was not built from so
//! that it sees both a context the table holds and one it does not, and learned again on arithmetic
//! mixed with prose so that closing is a thing it can learn. Then it is read on contexts the table
//! holds, on the withheld pairs, on the out-of-range pairs, and on ordinary text where the unit does
//! not apply at all.
//!
//! Each operator is measured alone and both together, so the second operator's cost is visible beside
//! the first's.
//!
//! The failure this design exists to avoid, measured on the two-operator corpus: a gate trained on
//! arithmetic alone opens on everything - mean 0.9971, open on all 12,296 bytes of prose - because no
//! arithmetic position exists where closing is the cheaper choice, and on ordinary text it then charges
//! 10.4602 bits a byte against the counter's 2.0053. That is why the gate below is trained on arithmetic and prose together, and not
//! as a refinement: a gate trained only where the unit works is a gate that destroys the data where it
//! does not.

use rutrix::hex::{Counter, Pack, Packed};

const FIRST: u32 = 10;
const LIMIT: u32 = 100;
const BOUND: u32 = 50;
const ORDER: usize = 12;
const SEP: &str = "      ";

/// One line: six spaces, the question, the answer padded to its width, a newline. The question is
/// always six bytes, so the window at the first answer byte is the question and nothing else.
fn line(pair: (u32, u32), op: char) -> String {
    match op {
        '*' => format!("{SEP}{}*{}={:04}\n", pair.0, pair.1, pair.0 * pair.1),
        _ => format!("{SEP}{}+{}={:03}\n", pair.0, pair.1, pair.0 + pair.1),
    }
}

fn answer(pair: (u32, u32), op: char) -> String {
    match op {
        '*' => format!("{:04}", pair.0 * pair.1),
        _ => format!("{:03}", pair.0 + pair.1),
    }
}

fn main() {
    let path = |name: &str, fallback: &str| std::env::var(name).unwrap_or_else(|_| fallback.to_string());
    let clean_test = std::fs::read(path("TEST", "/downloads/arabic_test_clean.txt")).expect("test");

    let pairs: Vec<(u32, u32)> = (FIRST..LIMIT).flat_map(|a| (FIRST..LIMIT).map(move |b| (a, b))).collect();

    // The same shuffle and the same cut as the addition-only run, so the withheld pairs are the same
    // pairs and the addition line can be read against its own recorded numbers.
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

    // The prose the gate is also trained on and read against: ordinary Arabic, where no question
    // parses.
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

    let mut last_arith = [0f64; 6];
    let mut last_mixed = [0f64; 6];
    for (name, train, test) in [
        ("random holdout", trained.to_vec(), withheld.to_vec()),
        ("out of range", low.clone(), high.clone()),
    ] {
        for (ops_name, ops) in [("addition", vec!['+']), ("multiplication", vec!['*']), ("both", vec!['+', '*'])] {
            let tag = format!("{name}, {ops_name}");
            // The table the gate is learned on is built from nine tenths of the training pairs, so a
            // tenth of them are contexts the table does not hold.
            let gate_cut = train.len() / 10;
            let (gate_train, table_train) = train.split_at(gate_cut);
            let mut table_text: Vec<u8> = Vec::new();
            for pair in table_train {
                for op in ops.iter() {
                    table_text.extend_from_slice(line(*pair, *op).as_bytes());
                }
            }
            let mut counter = Counter::new(ORDER, 4 << 20);
            for byte in table_text.iter() {
                counter.observe(*byte);
            }
            let mut packed = Packed::build(&counter, Pack::safe());
            println!(
                "TABLE|{tag}|{} contexts|{} entries|{} bytes|built on {} pairs, the gate on {}|measured",
                packed.contexts(),
                packed.entries(),
                packed.size(),
                table_train.len(),
                gate_train.len()
            );

            // The unit alone: exact arithmetic on the question, no table, no learning.
            for op in ops.iter() {
                let mut right = 0usize;
                for pair in test.iter() {
                    let question = format!("{SEP}{}{}{}=", pair.0, op, pair.1);
                    if unit(question.as_bytes()) == Some(answer(*pair, *op)) {
                        right += 1;
                    }
                }
                println!(
                    "UNIT|{tag}|operator {op}|exact right {right} of {}|{:.4}|the input is the question and nothing else|measured",
                    test.len(),
                    right as f64 / test.len().max(1) as f64
                );
            }

            // The gate's training records: arithmetic, and the same records again with prose added.
            let mut records: Vec<Record> = Vec::new();
            for pair in gate_train {
                for op in ops.iter() {
                    walk(&mut packed, *pair, *op, &mut |record| records.push(record));
                }
            }
            let mut both = records.clone();
            both.extend(prose.iter().map(|record| Record { features: record.features, counter: record.counter, unit: record.unit }));
            let weights_arith = fit(&records);
            let weights = fit(&both);
            last_arith = weights_arith;
            last_mixed = weights;
            println!(
                "GATE|{tag}|{} arithmetic and {} prose positions|weights {}|measured",
                records.len(),
                prose.len(),
                weights.iter().map(|value| format!("{value:.3}")).collect::<Vec<String>>().join(" ")
            );

            // Where the gate opens, with the gate learned on arithmetic alone and with the one learned
            // on both. The first is the failure; the second is the design.
            for (label, weights) in [("arithmetic only", &weights_arith), ("arithmetic and prose", &weights)] {
                let mut held = Tally::default();
                for pair in table_train.iter().take(400) {
                    for op in ops.iter() {
                        walk(&mut packed, *pair, *op, &mut |record| held.add(weights, &record));
                    }
                }
                println!("WHERE|{tag}|contexts the table holds, gate on {label}|{}|measured", held.line());
                let mut gone = Tally::default();
                for pair in test.iter() {
                    for op in ops.iter() {
                        walk(&mut packed, *pair, *op, &mut |record| gone.add(weights, &record));
                    }
                }
                println!("WHERE|{tag}|withheld pairs, gate on {label}|{}|measured", gone.line());
                if name == "out of range" {
                    let mut near = Tally::default();
                    for pair in low.iter().take(400) {
                        for op in ops.iter() {
                            walk(&mut packed, *pair, *op, &mut |record| near.add(weights, &record));
                        }
                    }
                    println!("WHERE|{tag}|in-range pairs, gate on {label}|{}|measured", near.line());
                }
            }

            // The composition against the counter alone, on the same positions, with the gate the
            // design uses.
            let mut plain = 0f64;
            let mut mixed_bits = 0f64;
            let mut symbols = 0usize;
            let mut gate_total = 0f64;
            for pair in test.iter() {
                for op in ops.iter() {
                    walk(&mut packed, *pair, *op, &mut |record: Record| {
                        let gate = sigmoid(dot(&weights, &record.features));
                        let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
                        plain -= record.counter.log2();
                        mixed_bits -= mixed.log2();
                        gate_total += gate;
                        symbols += 1;
                    });
                }
            }
            let n = symbols.max(1) as f64;
            println!(
                "COMPOSE|{tag}|the counter alone {:.4} bits a character|the composition {:.4}|mean gate {:.4}|{symbols} positions|measured",
                plain / n,
                mixed_bits / n,
                gate_total / n
            );
        }
    }

    // Ordinary text: the unit does not apply, so the gate must close or it charges for nothing. Both
    // gates are read, the one learned on arithmetic alone and the one learned on arithmetic and prose.
    for (label, weights) in [("trained on arithmetic only", &last_arith), ("trained on arithmetic and prose", &last_mixed)] {
        let mut text_counter = Counter::new(ORDER, 4 << 20);
        let half = clean_test.len() / 2;
        for byte in clean_test.iter().take(half) {
            text_counter.observe(*byte);
        }
        let mut text_packed = Packed::build(&text_counter, Pack::safe());
        let mut plain = 0f64;
        let mut mixed_bits = 0f64;
        let mut symbols = 0usize;
        let mut gate_total = 0f64;
        let mut open = 0usize;
        let mut applicable = 0usize;
        let mut window: std::collections::VecDeque<u8> = std::collections::VecDeque::new();
        for byte in clean_test.iter().skip(half) {
            window.push_back(*byte);
            if window.len() > ORDER {
                window.pop_front();
            }
            if window.len() == ORDER && unit(window.make_contiguous()).is_some() {
                applicable += 1;
            }
            let holds = text_packed.holds();
            let counter_share = text_packed.probability(*byte).max(1e-12);
            let mut top = 0f64;
            let mut entropy = 0f64;
            for other in 0..=255u8 {
                let share = text_packed.probability(other).max(1e-12);
                if share > top {
                    top = share;
                }
                entropy -= share * share.log2();
            }
            let features = [1.0, 0.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, 1.0];
            let gate = sigmoid(dot(weights, &features));
            if gate > 0.5 {
                open += 1;
            }
            let mixed = (gate * 1e-12 + (1.0 - gate) * counter_share).max(1e-12);
            plain -= counter_share.log2();
            mixed_bits -= mixed.log2();
            gate_total += gate;
            symbols += 1;
            text_packed.read(*byte);
        }
        let n = symbols.max(1) as f64;
        println!(
            "TEXT|ordinary text, the unit inapplicable, the gate {label}|the counter alone {:.4} bits a byte|the composition {:.4}|mean gate {:.4}|open on {open} of {symbols} bytes|{applicable} windows where a question parsed|measured",
            plain / n,
            mixed_bits / n,
            gate_total / n
        );
    }
    println!(
        "PARAMETERS|the gate has 6 weights, 48 bytes as f64|the unit has 0 parameters and 0 bytes of table, it parses and adds or multiplies|the counter is unchanged|measured"
    );
}

/// One position: what the counter says about the true symbol, what the unit says, and the features the
/// gate is allowed to read. None of the features is the answer; the counter's opinion of the unit's
/// symbol is the counter's own number.
#[derive(Clone)]
struct Record {
    features: [f64; 6],
    counter: f64,
    unit: f64,
}

fn walk(packed: &mut Packed, pair: (u32, u32), op: char, mut see: impl FnMut(Record)) {
    let truth = answer(pair, op);
    let question = format!("{SEP}{}{}{}=", pair.0, op, pair.1);
    let answer = format!("{truth}\n");
    let said = unit(question.as_bytes());
    for byte in question.as_bytes() {
        packed.read(*byte);
    }
    for (at, symbol) in answer.as_bytes().iter().enumerate() {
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
        let unit_says = unit_symbol == *symbol;
        let unit_share: f64 = if unit_says { 1.0 } else { 1e-12 };
        let surprise = (-packed.probability(unit_symbol).max(1e-12).log2()).min(8.0) / 8.0;
        see(Record {
            features: [1.0, 1.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, surprise],
            counter: counter_share,
            unit: unit_share,
        });
        packed.read(*symbol);
    }
}

#[derive(Default)]
struct Tally {
    count: usize,
    total: f64,
    open: usize,
    closed: usize,
}

impl Tally {
    fn add(&mut self, weights: &[f64; 6], record: &Record) {
        let gate = sigmoid(dot(weights, &record.features));
        self.count += 1;
        self.total += gate;
        if gate > 0.5 {
            self.open += 1;
        } else {
            self.closed += 1;
        }
    }

    fn line(&self) -> String {
        format!(
            "mean gate {:.4}|open {:.4}|{} of {} positions above a half",
            self.total / self.count.max(1) as f64,
            self.open as f64 / self.count.max(1) as f64,
            self.open,
            self.count
        )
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

/// The unit. Given the question and nothing else: parse the operator, compute, pad the answer.
fn unit(question: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(question).ok()?;
    let body = text.trim_start();
    let (operands, _) = body.split_once('=')?;
    if let Some((left, right)) = operands.split_once('*') {
        let a: u32 = left.trim().parse().ok()?;
        let b: u32 = right.trim().parse().ok()?;
        return Some(format!("{:04}", a * b));
    }
    let (left, right) = operands.split_once('+')?;
    let a: u32 = left.trim().parse().ok()?;
    let b: u32 = right.trim().parse().ok()?;
    Some(format!("{:03}", a + b))
}
