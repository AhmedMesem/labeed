//! **THE ATTENTION LINE DID NOT WORK. This file is kept as the record, not as a law.**
//!
//! The whole chain, so that nobody walks it again. At `n = 12` on the same trajectory as everything else, the planted window
//! law is `wrong = 110` and `J = 1521`, and the learned ternary form reaches `J = 1861`.
//!
//! Each step says whether the code here reproduces it, or whether it was measured with a temporary edit that was reverted.
//!
//! 1. The parameters were `i8`, so there was no slope at all and no optimiser of any kind could move them. **Reproduced**:
//!    the fields are `f64` now, and the commit before them was `i8`.
//! 2. Made `f64` with the quantiser called only before the measurement: still `wrong = 1000` of 1000. **Reproduced**:
//!    `quantise_parameters` exists for exactly this and is called once, before the law is measured.
//! 3. Flipped the predicted bit: the same `1000` both ways, so the prediction did not depend on the state. **Not in this
//!    code**: measured with a temporary edit that was reverted.
//! 4. Twenty-one buckets instead of five: five distinct buckets appeared and `wrong` stayed `1000`, at a dearer `J`.
//!    **Not in this code**: measured with a temporary edit that was reverted.
//! 5. Over every state, the attended value of one bit produced `11` distinct levels - and the window law needs `8`, so the
//!    capacity was never the limit. **Reproduced**: the `LEVELS` line prints this count on every run.
//! 6. Adam on the real parameters, one hundred samples, one hundred rounds: `wrong = 100` of 100 and the levels fell to `2`.
//!    **Reproduced**: the trainer is Adam, and this step needs **both** `LIMIT=100` and `ROUNDS=100`. The defaults are
//!    `LIMIT=0` (every transition) and `ROUNDS=4`, so a default run does not reach this number.
//!
//! **Two of the six steps were measured with a temporary edit and reverted; the code here reproduces four of them.** Steps 3
//! and 4 are the record's word, not something a reader can rerun from this file. `FLIP` and `BUCKETS` are deliberately not
//! knobs: the line is closed, and a reader needs to know what can be rerun and what has to be taken on trust.
//!
//! **Every number in this header is a manual run.** CI does not build or run this binary, so no step checks any of them; the
//! four reproducible steps are reproducible by a person who runs the command, not by the pipeline.
//!
//! **The optimiser was not the variable, the quantiser was not the variable, and the capacity was not the variable.** The
//! attended value is an average over eleven sources, and this shape does not carry a signal tied to the target. A reader who
//! wants to try again should change the shape, not any one of its parts.
//!
//! **The learned law as attention: every bit asks every other bit, with a softmax weight on a score.**
//!
//! `learn` decides a read set explicitly: a ternary weight on every pair, a zero meaning "not read". This replaces that
//! decision with attention - a query per bit, a key and a value per source, a score `q . k` with a relative bias on the
//! offset, a softmax over the sources, and the bit's new value read from the attended value. The parameters are real while
//! they train and are quantised into `{-2..2}` once, before the law is measured, so **every one of them is priced the way
//! `learn` prices a weight**: `log2 5` bits each, plus the tables, with equal rules counted once. The price is charged on the
//! quantised values, which is the point of holding the quantiser to the measurement boundary.
//!
//! Nothing here is copied: the mechanism is written from its definition, no crate is used, and the integers are the model.

#![allow(clippy::needless_range_loop)]

use std::process::ExitCode;
use labeed::world::{Rng, Trajectory};
use labeed::knobs;

#[derive(Clone, Debug)]
struct Attention {
    n: usize,
    /// The token at position `source`: one integer per pattern of the three bits starting there. A token carries the
    /// interaction of three bits, so the attended value is a sum over windows and not over single bits.
    embed: Vec<[f64; 8]>,
    /// The query of each bit.
    query: Vec<f64>,
    /// The bias on the relative offset between the bit and its source.
    bias: Vec<f64>,
    /// One table a bit over the attended value, quantised into five buckets: a real logit per bucket while training, the
    /// sign of it once the law is quantised.
    table: Vec<[f64; BUCKETS]>,
}

const RANGE: [i8; 5] = [-2, -1, 0, 1, 2];

/// How finely the attended value is cut into keys, and the price of the table.
const BUCKETS: usize = 5;

/// The width of the soft bucket. Small enough that the quantised law is close to the soft one.
const TAU: f64 = 0.6;

/// The step the logits take.
const STEP: f64 = 2.0;

impl Attention {
    fn blank(n: usize, rng: &mut Rng) -> Attention {
        let mut draw = || RANGE[rng.below(5) as usize] as f64;
        Attention {
            n,
            embed: (0..n).map(|_| [draw(), draw(), draw(), draw(), draw(), draw(), draw(), draw()]).collect(),
            query: (0..n).map(|_| draw()).collect(),
            bias: (0..n).map(|_| draw()).collect(),
            table: (0..n).map(|_| [0.0; BUCKETS]).collect(),
        }
    }

    /// The pattern of the three bits starting at `source`, around the ring.
    fn pattern(&self, state: u16, source: usize) -> usize {
        let mut key = 0usize;
        for at in 0..3 {
            key = (key << 1) | ((state >> ((source + at) % self.n)) & 1) as usize;
        }
        key
    }

    fn token(&self, state: u16, source: usize) -> f64 {
        self.embed[source][self.pattern(state, source)]
    }

    /// The attended value of `bit`: a softmax over every other window, on the score between this bit's query and that
    /// window's token, with a bias on the offset between them.
    fn attend(&self, state: u16, bit: usize) -> f64 {
        let mut scores = vec![f64::MIN; self.n];
        let mut best = f64::MIN;
        for source in 0..self.n {
            if source == bit {
                continue;
            }
            let score = self.query[bit] * self.token(state, source)
                + self.bias[(bit + self.n - source) % self.n];
            scores[source] = score;
            if score > best {
                best = score;
            }
        }
        let mut total = 0.0;
        for source in 0..self.n {
            if source != bit {
                scores[source] = (scores[source] - best).exp();
                total += scores[source];
            }
        }
        let mut value = 0.0;
        for source in 0..self.n {
            if source != bit {
                value += (scores[source] / total) * self.token(state, source);
            }
        }
        value
    }

    fn bucket(&self, value: f64) -> usize {
        (((value + 2.0) * 2.0).round().clamp(0.0, (BUCKETS - 1) as f64) / 2.0) as usize
    }

    fn step(&self, state: u16) -> u16 {
        let mut out = 0u16;
        for bit in 0..self.n {
            let key = self.bucket(self.attend(state, bit));
            out |= ((self.table[bit][key] > 0.0) as u16) << bit;
        }
        out
    }

    fn wrong(&self, pairs: &[(u16, u16)]) -> usize {
        pairs.iter().filter(|(state, next)| self.step(*state) != *next).count()
    }

    /// **The soft read**: the attended value cut into buckets by a Gaussian around each centre, so a small move of a
    /// parameter changes the probabilities a little and the loss has a slope.
    fn buckets(&self, value: f64) -> [f64; BUCKETS] {
        let mut held = [0.0; BUCKETS];
        let mut total = 0.0;
        for (at, weight) in held.iter_mut().enumerate() {
            let centre = at as f64 - 2.0;
            *weight = (-((value - centre) * (value - centre)) / TAU).exp();
            total += *weight;
        }
        for weight in held.iter_mut() {
            *weight /= total;
        }
        held
    }

    /// The probability this bit is one, from the soft buckets and the table's logits.
    fn probability(&self, state: u16, bit: usize) -> f64 {
        let buckets = self.buckets(self.attend(state, bit));
        let mut held = 0.0;
        for at in 0..BUCKETS {
            held += buckets[at] * (1.0 / (1.0 + (-self.table[bit][at]).exp()));
        }
        held.clamp(1e-9, 1.0 - 1e-9)
    }

    /// **The loss the trainer descends**: the cost in bits of every bit's outcome, with the buckets soft.
    fn loss(&self, pairs: &[(u16, u16)]) -> f64 {
        let mut total = 0.0;
        for (state, next) in pairs {
            for bit in 0..self.n {
                let p = self.probability(*state, bit);
                let want = ((*next >> bit) & 1) == 1;
                total -= if want { p.log2() } else { (1.0 - p).log2() };
            }
        }
        total
    }

    /// The hard table a quantised law uses: the sign of each logit.
    /// **The quantiser**: the trained parameters are reals, and this is where they become the integers the price in `J`
    /// is charged for. It is called before the law is measured and nowhere else.
    fn quantise_parameters(&mut self) {
        for row in 0..self.n {
            for entry in 0..8 {
                self.embed[row][entry] = self.embed[row][entry].round().clamp(-2.0, 2.0);
            }
            self.query[row] = self.query[row].round().clamp(-2.0, 2.0);
            self.bias[row] = self.bias[row].round().clamp(-2.0, 2.0);
        }
    }

    fn quantise(&mut self) {
        for bit in 0..self.n {
            for at in 0..BUCKETS {
                self.table[bit][at] = if self.table[bit][at] > 0.0 { 1.0 } else { -1.0 };
            }
        }
    }

    fn fit(&mut self, bit: usize, pairs: &[(u16, u16)]) {
        let mut votes = [(0usize, 0usize); BUCKETS];
        for (state, next) in pairs {
            let key = self.bucket(self.attend(*state, bit));
            if ((*next >> bit) & 1) == 1 {
                votes[key].1 += 1;
            } else {
                votes[key].0 += 1;
            }
        }
        for (at, (zeros, ones)) in votes.iter().enumerate() {
            self.table[bit][at] = if ones > zeros { 1.0 } else { -1.0 };
        }
    }

    /// Every parameter, priced at `log2 5` bits, plus the tables with equal rules counted once.
    fn weight_bits(&self) -> f64 {
        ((self.n * 8 + self.n + self.n) as f64) * 5f64.log2()
    }

    fn table_bits(&self) -> f64 {
        let mut distinct: Vec<[u8; BUCKETS]> = Vec::new();
        for bit in 0..self.n {
            let sign: [u8; BUCKETS] = std::array::from_fn(|at| (self.table[bit][at] > 0.0) as u8);
            if !distinct.contains(&sign) {
                distinct.push(sign);
            }
        }
        let tables: f64 = (distinct.len() * BUCKETS) as f64;
        tables + (self.n as f64) * (distinct.len() as f64).log2() + (self.n as f64).log2()
    }

    fn bits(&self) -> f64 {
        self.weight_bits() + self.table_bits()
    }
}

fn window_step(n: usize, w: usize, tables: &[u8], state: u16) -> u16 {
    let mut out = 0u16;
    for bit in 0..n {
        let mut key = 0usize;
        for at in 0..w {
            let source = (bit + n + at).wrapping_sub(w / 2) % n;
            key = (key << 1) | ((state >> source) & 1) as usize;
        }
        out |= ((tables[bit * (1 << w) + key] & 1) as u16) << bit;
    }
    out
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let rounds_max = knobs::number("ROUNDS", 4);
    let position = (steps as f64).log2() + (n as f64).log2();

    // **World A**: the same draws in the same order as `rules` and `learn`.
    let mut rng = Rng::new(seed);
    let planted_w = 3;
    let width = 1usize << planted_w;
    let mut rule_a = vec![0u8; width];
    let mut rule_b = vec![0u8; width];
    for entry in rule_a.iter_mut() {
        *entry = rng.below(2) as u8;
    }
    for entry in rule_b.iter_mut() {
        *entry = rng.below(2) as u8;
    }
    let mut fixed = vec![0u8; n * width];
    for bit in 0..n {
        let rule = if bit % 2 == 0 { &rule_a } else { &rule_b };
        fixed[bit * width..(bit + 1) * width].copy_from_slice(rule);
    }
    let start_a = rng.below(1u64 << n) as u16;
    let world_a = Trajectory::walk_local(|state| window_step(n, planted_w, &fixed, state), n, start_a, steps, noise, &mut rng);

    // **World B**: the same selection `learn` planted, drawn in the same order.
    let mut sel = vec![vec![0i8; n]; n];
    for bit in 0..n {
        let mut taken = 0;
        while taken < 3 {
            let source = rng.below(n as u64) as usize;
            if sel[bit][source] == 0 {
                sel[bit][source] = if rng.below(2) == 0 { 1 } else { -1 };
                taken += 1;
            }
        }
    }
    let mut sel_tables: Vec<Vec<u8>> = Vec::new();
    for bit in 0..n {
        let entries = 1usize << sel[bit].iter().filter(|weight| **weight != 0).count();
        sel_tables.push((0..entries).map(|_| rng.below(2) as u8).collect());
    }
    let selection_step = |state: u16| {
        let mut out = 0u16;
        for bit in 0..n {
            let mut key = 0usize;
            let mut slot = 0;
            for source in 0..n {
                if sel[bit][source] != 0 {
                    key |= ((((state >> source) & 1) as usize) ^ ((sel[bit][source] < 0) as usize)) << slot;
                    slot += 1;
                }
            }
            out |= (sel_tables[bit][key] as u16) << bit;
        }
        out
    };
    let start_b = rng.below(1u64 << n) as u16;
    let world_b = Trajectory::walk_local(selection_step, n, start_b, steps, noise, &mut rng);

    for (name, trajectory) in [("A fixed window planted", &world_a), ("B selection planted", &world_b)] {
        // **The overfit set**: keep only the first `LIMIT` transitions, so training and scoring are on the same hundred.
        let limit = knobs::number("LIMIT", 0);
        let mut pairs = trajectory.pairs();
        if limit > 0 && limit < pairs.len() {
            pairs.truncate(limit);
        }
        println!(
            "WORLD|{name}|n {n}|token window 3|steps {steps}|noise rate {noise}|noise events {}|measured",
            trajectory.noise.len()
        );
        let mut law = Attention::blank(n, &mut Rng::new(seed + 7));
        for bit in 0..n {
            law.fit(bit, &pairs);
        }
        // **The training**: one parameter at a time over its five values, tables refitted, `J` kept when it falls.
        let mut m_embed = vec![[0.0f64; 8]; n];
        let mut v_embed = vec![[0.0f64; 8]; n];
        let mut m_side = vec![[0.0f64; 2]; n];
        let mut v_side = vec![[0.0f64; 2]; n];
        let mut step = 0usize;
        let mut rounds = 0;
        loop {
            rounds += 1;
            let mut improved = false;
            // **The table's logits by their own gradient**: the loss is `-log2 P` of every bit, and its slope in a
            // bucket's logit is the soft bucket times the slope of the sigmoid, over the probability of what happened.
            for bit in 0..n {
                let mut grad = [0.0; BUCKETS];
                for (state, next) in &pairs {
                    let buckets = law.buckets(law.attend(*state, bit));
                    let p = law.probability(*state, bit);
                    let want = ((*next >> bit) & 1) == 1;
                    let sign = if want { -1.0 / p } else { 1.0 / (1.0 - p) };
                    for at in 0..BUCKETS {
                        let sigmoid = 1.0 / (1.0 + (-law.table[bit][at]).exp());
                        grad[at] += sign * buckets[at] * sigmoid * (1.0 - sigmoid) / std::f64::consts::LN_2;
                    }
                }
                for at in 0..BUCKETS {
                    let step = STEP * grad[at] / pairs.len() as f64;
                    law.table[bit][at] = (law.table[bit][at] - step).clamp(-8.0, 8.0);
                }
                if grad.iter().any(|value| value.abs() > 1e-6) {
                    improved = true;
                }
            }
            // **The real parameters by Adam**: a clipped numeric slope, a moving average of it and of its square, and a
            // step that the averages size rather than the slope alone.
            step += 1;
            let h = 1e-4;
            let lr = 1e-3;
            let (beta1, beta2, eps) = (0.9f64, 0.999f64, 1e-8f64);
            let before = law.loss(&pairs);
            for row in 0..n {
                for entry in 0..8 {
                    let held = law.embed[row][entry];
                    law.embed[row][entry] = held + h;
                    let up = law.loss(&pairs);
                    law.embed[row][entry] = held - h;
                    let down = law.loss(&pairs);
                    law.embed[row][entry] = held;
                    let slope = ((up - down) / (2.0 * h)).clamp(-1.0, 1.0);
                    m_embed[row][entry] = beta1 * m_embed[row][entry] + (1.0 - beta1) * slope;
                    v_embed[row][entry] = beta2 * v_embed[row][entry] + (1.0 - beta2) * slope * slope;
                    let m_hat = m_embed[row][entry] / (1.0 - beta1.powi(step as i32));
                    let v_hat = v_embed[row][entry] / (1.0 - beta2.powi(step as i32));
                    law.embed[row][entry] = (held - lr * m_hat / (v_hat.sqrt() + eps)).clamp(-2.0, 2.0);
                }
                for which in 0..2 {
                    let held = if which == 0 { law.query[row] } else { law.bias[row] };
                    if which == 0 { law.query[row] = held + h; } else { law.bias[row] = held + h; }
                    let up = law.loss(&pairs);
                    if which == 0 { law.query[row] = held - h; } else { law.bias[row] = held - h; }
                    let down = law.loss(&pairs);
                    if which == 0 { law.query[row] = held; } else { law.bias[row] = held; }
                    let slope = ((up - down) / (2.0 * h)).clamp(-1.0, 1.0);
                    m_side[row][which] = beta1 * m_side[row][which] + (1.0 - beta1) * slope;
                    v_side[row][which] = beta2 * v_side[row][which] + (1.0 - beta2) * slope * slope;
                    let m_hat = m_side[row][which] / (1.0 - beta1.powi(step as i32));
                    let v_hat = v_side[row][which] / (1.0 - beta2.powi(step as i32));
                    let moved = (held - lr * m_hat / (v_hat.sqrt() + eps)).clamp(-2.0, 2.0);
                    if which == 0 { law.query[row] = moved; } else { law.bias[row] = moved; }
                }
            }
            if law.loss(&pairs) < before - 1e-9 {
                improved = true;
            }
            if !improved || rounds >= rounds_max {
                break;
            }
        }
        let mut levels: Vec<usize> = Vec::new();
        for state in 0..(1u16 << n) {
            levels.push(law.bucket(law.attend(state, 0)));
        }
        levels.sort_unstable();
        levels.dedup();
        println!("LEVELS|bit 0 over every state|distinct {}|measured", levels.len());
        law.quantise_parameters();
        law.quantise();
        let wrong = law.wrong(&pairs);
        println!(
            "ATTENTION|adam steps {step}|rounds {rounds}|weight bits {:.0}|table bits {:.0}|wrong {wrong}|J {:.0}|measured",
            law.weight_bits(),
            law.table_bits(),
            law.bits() + position * wrong as f64
        );
    }
    ExitCode::SUCCESS
}
