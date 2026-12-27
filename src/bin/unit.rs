//! The unit: exact arithmetic, and a learned gate that decides when to use it.
//!
//! ```text
//! cargo run --release --bin unit
//! ```
//!
//! The counter encodes and decodes as before. The unit reads the question - and only the question -
//! from the same window the counter sees, parses `a+b=` and computes the sum. Nothing in its input is
//! the answer: the window at the first answer byte is the six spaces and the question, and the unit is
//! handed exactly those bytes.
//!
//! The gate is one weight per feature, six features, learned on pairs the table was not built from so
//! that it sees both a context the table holds and one it does not. Then it is read four ways: on
//! contexts the table holds, on the withheld pairs, on the out-of-range pairs, and on ordinary text
//! where the unit does not apply at all.
//!
//! The question the run answers: does a thing that is exact get used where the table fails, and does
//! it stay out of the way where the table works.
//!
//! The failure this design exists to avoid, measured on this corpus: a gate trained on arithmetic
//! alone opens on everything - mean 0.9998, open on every withheld and every out-of-range position -
//! because no arithmetic position exists where closing is the cheaper choice, and the weight on
//! whether a question parses comes out at 0.000. On ordinary text it then stays open and charges
//! 10.3388 bits a byte against the counter's 2.0053. That is why the gate below is trained on
//! arithmetic and prose together, and not as a refinement: a gate trained only where the unit works
//! is a gate that destroys the data where it does not.

use rutrix::hex::{Counter, Pack, Packed};

const FIRST: u32 = 10;
const LIMIT: u32 = 100;
const BOUND: u32 = 50;
const ORDER: usize = 12;
const SEP: &str = "      ";

fn main() {
    let path = |name: &str, fallback: &str| std::env::var(name).unwrap_or_else(|_| fallback.to_string());
    let clean_test = std::fs::read(path("TEST", "/downloads/arabic_test_clean.txt")).expect("test");

    let pairs: Vec<(u32, u32)> = (FIRST..LIMIT).flat_map(|a| (FIRST..LIMIT).map(move |b| (a, b))).collect();
    let line = |pair: (u32, u32)| format!("{SEP}{}+{}={:03}\n", pair.0, pair.1, pair.0 + pair.1);

    // Split one: a random holdout, the same seed and the same cut as the arithmetic run, so the 810
    // withheld pairs are the same 810 that read 0 of 810.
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

    let mut weights_text = [0f64; 6];
    let mut weights_arith_text = [0f64; 6];
    for (name, train, test) in [
        ("random holdout", trained.to_vec(), withheld.to_vec()),
        ("out of range", low.clone(), high.clone()),
    ] {
        println!("SPLIT|{name}|{} pairs trained|{} pairs tested|measured", train.len(), test.len());
        // The table the gate is learned on is built from nine tenths of the training pairs, so a tenth
        // of them are contexts the table does not hold. A gate trained only on held contexts can never
        // learn what to do on a held-out one.
        let gate_cut = train.len() / 10;
        let (gate_train, table_train) = train.split_at(gate_cut);
        let table_text = text(table_train, &line);
        let mut counter = Counter::new(ORDER, 4 << 20);
        for byte in table_text.iter() {
            counter.observe(*byte);
        }
        let mut packed = Packed::build(&counter, Pack::safe());
        println!(
            "TABLE|{name}|{} contexts|{} entries|{} bytes|built on {} pairs, the gate on {}|measured",
            packed.contexts(),
            packed.entries(),
            packed.size(),
            table_train.len(),
            gate_train.len()
        );

        // The unit alone: exact arithmetic on the question, no table, no learning.
        let mut right = 0usize;
        for pair in test.iter() {
            let question = format!("{SEP}{}+{}=", pair.0, pair.1);
            let truth = format!("{:03}", pair.0 + pair.1);
            if unit(question.as_bytes()) == Some(truth) {
                right += 1;
            }
        }
        println!(
            "UNIT|{name}|exact right {right} of {}|{:.4}|the input is the question and nothing else|measured",
            test.len(),
            right as f64 / test.len().max(1) as f64
        );

        // Features at every answer position, for the gate's training and for its reading.
        let mut weights = [0f64; 6];
        let mut records: Vec<Record> = Vec::new();
        for pair in gate_train {
            walk(&mut packed, *pair, &line, &mut |record| records.push(record));
        }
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
        let weights_arith = weights;
        // The gate as it would be trained on the data it will meet: arithmetic and prose together, so
        // the inapplicable case is represented and closing is something it can learn.
        let mut prose: Vec<Record> = Vec::new();
        let mut prose_counter = Counter::new(ORDER, 4 << 20);
        for byte in clean_test.iter().take(clean_test.len() / 2) {
            prose_counter.observe(*byte);
        }
        let mut prose_packed = Packed::build(&prose_counter, Pack::safe());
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
        let mut both = records.clone();
        both.extend(prose.iter().map(|record| Record { features: record.features, counter: record.counter, unit: record.unit }));
        let weights = fit(&both);
        if name == "out of range" {
            weights_text = weights;
            weights_arith_text = weights_arith;
        }
        println!(
            "GATE|{name}|mixed, {} arithmetic and {} prose positions|weights {}|measured",
            records.len(),
            prose.len(),
            weights.iter().map(|value| format!("{value:.3}")).collect::<Vec<String>>().join(" ")
        );
        println!(
            "GATE|{name}|learned on {} positions|weights {}|{:.4} bits a position on the gate's own pairs|measured",
            records.len(),
            weights.iter().map(|value| format!("{value:.3}")).collect::<Vec<String>>().join(" "),
            last
        );

        // Where the gate opens: contexts the table holds, the withheld pairs, the out-of-range pairs
        // and ordinary text, where the unit does not apply.
        let mut held = Tally::default();
        for pair in table_train.iter().take(400) {
            walk(&mut packed, *pair, &line, &mut |record| held.add(&weights, &record));
        }
        println!("WHERE|{name}|contexts the table holds|{}|measured", held.line());
        let mut gone = Tally::default();
        for pair in test.iter() {
            walk(&mut packed, *pair, &line, &mut |record| gone.add(&weights, &record));
        }
        println!("WHERE|{name}|withheld pairs|{}|measured", gone.line());
        if name == "out of range" {
            let mut near = Tally::default();
            for pair in low.iter().take(400) {
                walk(&mut packed, *pair, &line, &mut |record| near.add(&weights, &record));
            }
            println!("WHERE|{name}|in-range pairs|{}|measured", near.line());
        }

        // The composition against the counter alone, on the same positions.
        let mut plain = 0f64;
        let mut mixed_bits = 0f64;
        let mut symbols = 0usize;
        let mut gate_total = 0f64;
        for pair in test.iter() {
            walk(&mut packed, *pair, &line, &mut |record: Record| {
                let gate = sigmoid(dot(&weights, &record.features));
                let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
                plain -= record.counter.log2();
                mixed_bits -= mixed.log2();
                gate_total += gate;
                symbols += 1;
            });
        }
        let n = symbols.max(1) as f64;
        println!(
            "COMPOSE|{name}|the counter alone {:.4} bits a character|the composition {:.4}|mean gate {:.4}|{symbols} positions|measured",
            plain / n,
            mixed_bits / n,
            gate_total / n
        );
    }

    // Ordinary text: the unit does not apply, so the gate must close or it charges for nothing.
    for (label, weights) in [("trained on arithmetic only", &weights_arith_text), ("trained on arithmetic and prose", &weights_text)] {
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
        "PARAMETERS|the gate has 6 weights, 48 bytes as f64|the unit has 0 parameters and 0 bytes of table, it parses and adds|the counter is unchanged|measured"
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

fn walk(packed: &mut Packed, pair: (u32, u32), _line: &dyn Fn((u32, u32)) -> String, mut see: impl FnMut(Record)) {
    let truth = format!("{:03}", pair.0 + pair.1);
    let question = format!("{SEP}{}+{}=", pair.0, pair.1);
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
            features: [
                1.0,
                1.0,
                if holds { 1.0 } else { 0.0 },
                top,
                entropy / 8.0,
                surprise,
            ],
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

/// The unit. Given the question and nothing else, the sum, three digits.
fn unit(question: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(question).ok()?;
    let body = text.trim_start();
    let (operands, _) = body.split_once('=')?;
    let (left, right) = operands.split_once('+')?;
    let a: u32 = left.trim().parse().ok()?;
    let b: u32 = right.trim().parse().ok()?;
    Some(format!("{:03}", a + b))
}

fn text(pairs: &[(u32, u32)], line: &dyn Fn((u32, u32)) -> String) -> Vec<u8> {
    let mut out = Vec::new();
    for pair in pairs {
        out.extend_from_slice(line(*pair).as_bytes());
    }
    out
}
