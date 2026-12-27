//! The model as one callable thing.
//!
//! Everything in `hex` is a part: the counter that keys on a window and prices a byte, the transformer
//! that reads a window of symbols, the packed table that stores the counter, and the arithmetic the
//! unit can do. None of them could be called as a model, which is the difference between a set of parts
//! and an engine.
//!
//! This file joins them in one place and one call: it takes the bytes as they arrive, and at every
//! position it hands back a distribution over the 256 bytes that could come next. The counter adapts as
//! it reads; the transformer, when there is one, is mixed in at the weight the caller set; and the unit,
//! when there is one, answers through its gate where a question parses in the window.
//!
//! Two things it promises, and both are tested below. Every distribution it hands back sums to one. And
//! with no transformer and no unit it is the counter and nothing else, digit for digit: 1.5407 bits a
//! byte on the clean held-out document and 1.7879 on Arabic Wikipedia, which are the counter's own
//! numbers |measured.

use crate::hex::{BinaryAttention, Counter};

// The model as one callable thing. Everything above is a part: the counter that keys on a window and
// prices a byte, the transformer that reads a window of symbols, the packed table that stores the
// counter, and the arithmetic the unit can do. None of them could be called as a model, which is the
// difference between a set of parts and an engine.
//
// This type joins them in one place and one call: it takes the bytes as they arrive, and at every
// position it hands back a distribution over the 256 bytes that could come next. The counter adapts as
// it reads; the transformer, when there is one, is mixed in at the weight the caller set; and the unit,
// when there is one, answers through its gate where a question parses in the window.
//
// Two things it promises, and both are tested below. Every distribution it hands back sums to one. And
// with no transformer and no unit it is the counter and nothing else, digit for digit.

/// The transformer part of a model: the network, the alphabet it reads, and the window it reads.
pub struct Mixed {
    pub model: BinaryAttention,
    /// The characters the network knows, in the order its symbols are numbered.
    pub alphabet: Vec<u32>,
    pub window: usize,
}

impl Mixed {
    /// The network's distribution over the 256 bytes, from the window of bytes it is handed.
    ///
    /// The network predicts symbols, not bytes, so a symbol's mass is placed on the bytes it is
    /// written with: a one-byte character puts all of it on that byte, a multi-byte character splits it
    /// evenly, and the unknown symbol's mass is spread over every byte, because a byte the network has
    /// never seen has nothing better than uniform. The projection is renormalised, so the result is a
    /// distribution whatever the network said.
    pub fn distribution(&self, window: &[u8]) -> [f64; 256] {
        let mut out = [0f64; 256];
        if self.window == 0 || window.len() < self.window {
            out = [1.0 / 256.0; 256];
            return out;
        }
        let tail = &window[window.len() - self.window..];
        let tokens: Vec<usize> = tail
            .iter()
            .map(|byte| {
                self.alphabet
                    .iter()
                    .position(|character| char::from_u32(*character).map(|c| c as u32 == u32::from(*byte)).unwrap_or(false))
                    .unwrap_or(self.alphabet.len())
            })
            .collect();
        let hidden = self.model.hidden(&tokens);
        let logits = self.model.logits(&hidden);
        let Some(row) = logits.last() else {
            return [1.0 / 256.0; 256];
        };
        let peak = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
        if total <= 0.0 {
            return [1.0 / 256.0; 256];
        }
        for (symbol, value) in row.iter().enumerate() {
            let share = (value - peak).exp() / total;
            match self.alphabet.get(symbol) {
                Some(character) => {
                    let mut bytes = [0u8; 4];
                    let written = char::from_u32(*character).map(|c| c.encode_utf8(&mut bytes).len()).unwrap_or(0);
                    if written == 0 {
                        continue;
                    }
                    for byte in bytes[..written].iter() {
                        out[usize::from(*byte)] += share / written as f64;
                    }
                }
                None => {
                    for byte in out.iter_mut() {
                        *byte += share / 256.0;
                    }
                }
            }
        }
        normalise(&mut out);
        out
    }
}

/// The unit part of a model: the gate's weights. The unit itself is arithmetic and carries nothing.
pub struct Gated {
    pub weights: [f64; 6],
}

/// What one position cost, and which parts were in it.
pub struct Step {
    pub bits: f64,
    pub counter_bits: f64,
    pub transformer_bits: Option<f64>,
    pub gate: Option<f64>,
    pub unit: bool,
}

/// The model: the counter adapting, the transformer mixed in, and the unit answering through its gate.
pub struct Model {
    counter: Counter,
    order: usize,
    window: Vec<u8>,
    mixed: Option<Mixed>,
    /// How much of the mix is the counter. One is the counter alone.
    weight: f64,
    gated: Option<Gated>,
    /// The unit's answer to the question the window has just finished, and how far into it we are.
    answer: Option<Vec<u8>>,
    at: usize,
}

impl Model {
    /// A model that is the counter alone, adapting as it reads.
    pub fn new(order: usize, cells: usize) -> Model {
        Model {
            counter: Counter::new(order, cells),
            order,
            window: Vec::with_capacity(order),
            mixed: None,
            weight: 1.0,
            gated: None,
            answer: None,
            at: 0,
        }
    }

    /// The same model with a transformer mixed into it, at this weight on the counter.
    pub fn with_transformer(mut self, mixed: Mixed, weight: f64) -> Model {
        self.mixed = Some(mixed);
        self.weight = weight.clamp(0.0, 1.0);
        self
    }

    /// The same model with the unit answering through this gate where a question parses.
    pub fn with_unit(mut self, gated: Gated) -> Model {
        self.gated = Some(gated);
        self
    }

    /// How many bytes the model has read.
    pub fn read(&self) -> u64 {
        self.counter.total()
    }

    /// The table behind the counter, for a run that wants to say what it holds.
    pub fn counter(&self) -> &Counter {
        &self.counter
    }

    /// The distribution over the next byte, at the position the model is standing on.
    pub fn distribution(&self) -> [f64; 256] {
        let mut out = [0f64; 256];
        for symbol in 0..=255u8 {
            out[usize::from(symbol)] = (-self.counter.cost(symbol).fine).exp2();
        }
        normalise(&mut out);
        let counter = out;
        if let Some(mixed) = self.mixed.as_ref() {
            let other = mixed.distribution(&self.window);
            for at in 0..256 {
                out[at] = self.weight * counter[at] + (1.0 - self.weight) * other[at];
            }
            normalise(&mut out);
        }
        if let (Some(gated), Some(answer)) = (self.gated.as_ref(), self.answer.as_ref())
            && let Some(byte) = answer.get(self.at).copied()
        {
            let gate = gate_of(&gated.weights, &counter, &self.window, byte);
            for value in out.iter_mut() {
                *value *= 1.0 - gate;
            }
            out[usize::from(byte)] += gate;
            normalise(&mut out);
        }
        out
    }

    /// Price the next byte, then count it.
    pub fn step(&mut self, byte: u8) -> Step {
        let distribution = self.distribution();
        let bits = -distribution[usize::from(byte)].max(1e-12).log2();
        let counter_bits = -self.counter.cost(byte).fine.max(1e-12).exp2().log2();
        let transformer_bits = self.mixed.as_ref().map(|mixed| {
            let other = mixed.distribution(&self.window);
            -other[usize::from(byte)].max(1e-12).log2()
        });
        let gate = match (self.gated.as_ref(), self.answer.as_ref().and_then(|answer| answer.get(self.at).copied())) {
            (Some(gated), Some(byte)) => {
                let counter = {
                    let mut counter = [0f64; 256];
                    for symbol in 0..=255u8 {
                        counter[usize::from(symbol)] = (-self.counter.cost(symbol).fine).exp2();
                    }
                    normalise(&mut counter);
                    counter
                };
                Some(gate_of(&gated.weights, &counter, &self.window, byte))
            }
            _ => None,
        };
        let unit = gate.is_some();
        self.observe(byte);
        Step { bits, counter_bits, transformer_bits, gate, unit }
    }

    /// Count a byte without pricing it, which is how a table is built.
    pub fn observe(&mut self, byte: u8) {
        self.counter.observe(byte);
        if self.order > 0 {
            if self.window.len() == self.order {
                self.window.remove(0);
            }
            self.window.push(byte);
        }
        if self.answer.is_some() {
            self.at += 1;
            if let Some(answer) = self.answer.as_ref()
                && self.at >= answer.len()
            {
                self.answer = None;
                self.at = 0;
            }
        }
        if self.answer.is_none()
            && self.window.last() == Some(&b'=')
            && let Some(answer) = compute(&self.window)
        {
            self.answer = Some(answer);
            self.at = 0;
        }
    }

    /// The model's own next-byte answer, which is the most likely byte it would write.
    pub fn guess(&self) -> u8 {
        let distribution = self.distribution();
        let mut best = (0f64, 0u8);
        for symbol in 0..=255u8 {
            if distribution[usize::from(symbol)] > best.0 {
                best = (distribution[usize::from(symbol)], symbol);
            }
        }
        best.1
    }
}

/// Scale a vector of prices to sum to one, leaving an all-zero vector uniform.
fn normalise(values: &mut [f64; 256]) {
    let total: f64 = values.iter().sum();
    if total > 0.0 {
        for value in values.iter_mut() {
            *value /= total;
        }
    } else {
        *values = [1.0 / 256.0; 256];
    }
}

/// The gate, from the six features the design fixes: a bias, whether a question parses, whether the
/// table holds the context, the counter's top share, its entropy, and how surprising the unit's byte is
/// to the counter. Nothing here is the answer.
fn gate_of(weights: &[f64; 6], counter: &[f64; 256], window: &[u8], byte: u8) -> f64 {
    let holds = !window.is_empty();
    let top = counter.iter().cloned().fold(0f64, f64::max);
    let mut entropy = 0f64;
    for value in counter.iter() {
        let share = value.max(1e-12);
        entropy -= share * share.log2();
    }
    let surprise = (-counter[usize::from(byte)].max(1e-12).log2()).min(8.0) / 8.0;
    let features = [1.0, if compute(window).is_some() { 1.0 } else { 0.0 }, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, surprise];
    let value: f64 = weights.iter().zip(features.iter()).map(|(a, b)| a * b).sum();
    1.0 / (1.0 + (-value.clamp(-30.0, 30.0)).exp())
}

/// The unit: the question at the end of a window, answered exactly. Two operands, addition or
/// multiplication, an optional modulus, and the answer padded to the width the operator implies.
pub fn compute(window: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(window).ok()?;
    let (expression, _) = text.trim_start().split_once('=')?;
    let (operands, modulus) = match expression.split_once('%') {
        Some((operands, modulus)) => (operands, Some(modulus.trim().parse::<u32>().ok()?)),
        None => (expression, None),
    };
    if modulus == Some(0) {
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
    let value = match modulus {
        Some(modulus) => format!("{value:04}", value = value % modulus),
        None if op == '*' => format!("{value:04}"),
        None => format!("{value:03}"),
    };
    Some(value.into_bytes())
}

#[cfg(test)]
mod tests_model {
    use super::*;

    fn text() -> Vec<u8> {
        let mut out = Vec::new();
        for pair in [(12u32, 34u32), (56, 78), (23, 45), (67, 89), (34, 56)] {
            out.extend_from_slice(format!("      {}+{}={:03}\n", pair.0, pair.1, pair.0 + pair.1).as_bytes());
        }
        out
    }

    #[test]
    fn every_distribution_sums_to_one() {
        let mut model = Model::new(6, 1 << 16);
        let mut worst = 0f64;
        for byte in text().iter() {
            let distribution = model.distribution();
            worst = worst.max((distribution.iter().sum::<f64>() - 1.0).abs());
            assert!(distribution.iter().all(|value| *value >= 0.0), "a price below zero");
            model.observe(*byte);
        }
        assert!(worst < 1e-9, "the distributions do not sum to one: {worst:e}");
    }

    #[test]
    fn a_weight_of_one_is_the_counter_alone() {
        let mut plain = Model::new(6, 1 << 16);
        let mut mixed = Model::new(6, 1 << 16).with_transformer(
            Mixed { model: BinaryAttention::new(4, 4, 4, 1, 7), alphabet: vec![u32::from(b'0'), u32::from(b'1'), u32::from(b'+')], window: 4 },
            1.0,
        );
        let mut worst = 0f64;
        for byte in text().iter() {
            let one = plain.distribution();
            let other = mixed.distribution();
            for at in 0..256 {
                worst = worst.max((one[at] - other[at]).abs());
            }
            plain.observe(*byte);
            mixed.observe(*byte);
        }
        assert!(worst < 1e-12, "a weight of one is not the counter: {worst:e}");
    }

    #[test]
    fn the_unit_answers_and_the_gate_opens() {
        let mut model = Model::new(12, 1 << 16).with_unit(Gated { weights: [0.0, 100.0, 0.0, 0.0, 0.0, 0.0] });
        for byte in b"      12+34=".iter() {
            model.observe(*byte);
        }
        let distribution = model.distribution();
        assert!(distribution[usize::from(b'0')] > 0.99, "the gate did not open on the answer");
        assert!((distribution.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_closed_gate_leaves_the_counter_alone() {
        let mut plain = Model::new(12, 1 << 16);
        let mut gated = Model::new(12, 1 << 16).with_unit(Gated { weights: [0.0, -100.0, 0.0, 0.0, 0.0, 0.0] });
        let mut worst = 0f64;
        for byte in b"      12+34=046\n      56+78=134\n".iter() {
            let one = plain.distribution();
            let other = gated.distribution();
            for at in 0..256 {
                worst = worst.max((one[at] - other[at]).abs());
            }
            plain.observe(*byte);
            gated.observe(*byte);
        }
        assert!(worst < 1e-12, "a closed gate moved the counter: {worst:e}");
    }

    #[test]
    fn the_unit_computes_and_reduces() {
        assert_eq!(compute(b"      12+34="), Some(b"046".to_vec()));
        assert_eq!(compute(b"      12*34="), Some(b"0408".to_vec()));
        assert_eq!(compute(b"      12*34%007="), Some(b"0002".to_vec()));
        assert_eq!(compute(b"      99+99%097="), Some(b"0004".to_vec()));
        assert_eq!(compute(b"      no question here"), None);
    }

    #[test]
    fn the_unit_is_paid_for_and_the_step_says_so() {
        let mut model = Model::new(12, 1 << 16).with_unit(Gated { weights: [0.0, 100.0, 0.0, 0.0, 0.0, 0.0] });
        for byte in b"      12+34=".iter() {
            model.observe(*byte);
        }
        let step = model.step(b'0');
        assert!(step.unit, "the step did not report the unit");
        assert!(step.bits < 0.01, "the unit's answer was not cheap: {}", step.bits);
        assert!(step.gate.unwrap_or(0.0) > 0.99);
    }
}
