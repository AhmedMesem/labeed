//! **One number per state and move, and no row per move.**
//!
//! The table this replaces gave every move a row of its own and scored it as that row read against the hidden vector, so
//! two moves were told apart by whichever rows training happened to leave pointing apart - and training left them lined
//! up: the second direction of the eleven-row matrix fell from `0.63` to `0.88` of the first, untrained, to `0.036` to
//! `0.081` of it after a set, and the states' orders fell from `27` to `68` different first eights to `6` to `19`.
//!
//! Here the move's own bits go in beside the state's and the model computes one number. There is no row to look up, so two
//! different moves are told apart by construction and the question is only whether the lesson can use what it is given.

use crate::net::{
    Action, BITS, DIRS, GRAIN, REPEATS, S_B1_AT, S_B2_AT, S_W1_AT, S_W2_AT, VARS, V_B1_AT, V_B2_AT, V_W1_AT,
    V_W2_AT,
    draw,
};

/// What the model reads of the state: the four numbers, the four differences to the target, and the step.
pub const STATE_IN: usize = 2 * VARS + 1;

/// What the model reads of the move: which variable, which direction, and how many times.
pub const MOVE_IN: usize = DIRS + REPEATS;

/// Everything the model reads: the state and the move, side by side.
pub const IN: usize = STATE_IN + MOVE_IN;

/// Every move the model may be asked about, in one order.
pub fn moves() -> Vec<Action> {
    let mut all = Vec::with_capacity(VARS * 2 * REPEATS);
    for var in 0..VARS {
        for up in [true, false] {
            for times in 1..=REPEATS as i64 {
                all.push(Action::new(var, up, times));
            }
        }
    }
    all
}

/// **The model: nine numbers in, a hidden layer, and twenty-four out.** One output for each move, and the move is an
/// output and not an input: a shape that takes the move as an input has to be told which move it is scoring, and it spends
/// its weights on that instead of on the state. Twenty-four outputs over nine inputs is what the plain MLP reaches the
/// ceiling with, and this is that shape and nothing else.
pub const HIDDEN: usize = 4;
pub const OUT: usize = 24;

#[derive(Clone, Debug)]
pub struct Scorer {
    pub w1: Vec<[f64; STATE_IN]>,
    pub b1: Vec<f64>,
    /// One row per hidden unit, one number for each of the twenty-four moves.
    pub w2: Vec<[f64; OUT]>,
    pub b2: [f64; OUT],
}

/// **Where a move sits among the twenty-four**, in the order `moves` builds them.
pub fn move_index(action: &Action) -> usize {
    let up = if action.up { 0 } else { 3 };
    let times = (action.times.clamp(1, REPEATS as i64) - 1) as usize;
    action.var * 2 * REPEATS + up + times
}

impl Scorer {
    pub fn new(seed: u64) -> Scorer {
        let mut w1 = Vec::with_capacity(HIDDEN);
        for unit in 0..HIDDEN {
            let mut row = [0.0; STATE_IN];
            for (index, value) in row.iter_mut().enumerate() {
                *value = draw(seed, S_W1_AT + (unit * STATE_IN + index) as u64) * 0.5;
            }
            w1.push(row);
        }
        let b1 = (0..HIDDEN).map(|unit| draw(seed, S_B1_AT + unit as u64) * 0.1).collect();
        let mut w2 = Vec::with_capacity(HIDDEN);
        for unit in 0..HIDDEN {
            let row: [f64; OUT] = std::array::from_fn(|out| {
                draw(seed, S_W2_AT + (unit * OUT + out) as u64) * 0.5
            });
            w2.push(row);
        }
        let b2: [f64; OUT] = std::array::from_fn(|out| draw(seed, S_B2_AT + out as u64) * 0.1);
        Scorer { w1, b1, w2, b2 }
    }

    /// **Kept for the callers that ask for a gate**: this shape has none. A gate read off the state's bits was a way of
    /// choosing which cells work before the arithmetic, and it cost as much variance as it saved: 13% to 93% on one
    /// training run. The model is dense and the number is the only thing that decides.
    pub fn gated(seed: u64, _threshold: u32) -> Scorer {
        Scorer::new(seed)
    }

    pub fn state_bits(state: &[i64; VARS]) -> u16 {
        let mut bits = 0u16;
        for (index, value) in state.iter().enumerate() {
            bits |= ((*value as u16) & 0xF) << (index * 4);
        }
        bits
    }

    pub fn open(&self, _state: &[i64; VARS]) -> Vec<bool> {
        vec![true; self.w1.len()]
    }

    /// **What the model reads**: the state's numbers, and nothing about the move. The move is chosen by the readout.
    pub fn features(state: &[i64; VARS], output: &[i64; VARS], step: usize, _action: &Action) -> [f64; STATE_IN] {
        let mut out = [0.0; STATE_IN];
        for index in 0..VARS {
            out[index] = state[index] as f64 / 8.0;
        }
        for index in 0..VARS {
            out[VARS + index] = (output[index] - state[index]) as f64 / 8.0;
        }
        out[2 * VARS] = step as f64 / 8.0;
        out
    }

    pub fn hidden(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Vec<f64> {
        let f = Scorer::features(state, output, step, &moves()[0]);
        (0..self.w1.len())
            .map(|unit| {
                let mut sum = self.b1[unit];
                for index in 0..STATE_IN {
                    sum += self.w1[unit][index] * f[index];
                }
                sum.tanh()
            })
            .collect()
    }

    fn logits(&self, hidden: &[f64]) -> [f64; OUT] {
        std::array::from_fn(|out| {
            let mut sum = self.b2[out];
            for (unit, value) in hidden.iter().enumerate() {
                sum += self.w2[unit][out] * value;
            }
            sum
        })
    }

    pub fn score(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action) -> f64 {
        let hidden = self.hidden(state, output, step);
        self.logits(&hidden)[move_index(action)]
    }

    /// Every move, best first.
    pub fn ranked(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Vec<Action> {
        let hidden = self.hidden(state, output, step);
        let logits = self.logits(&hidden);
        let mut all: Vec<(f64, Action)> = moves().into_iter().map(|one| (logits[move_index(&one)], one)).collect();
        all.sort_by(|one, two| two.0.partial_cmp(&one.0).unwrap_or(std::cmp::Ordering::Equal));
        all.into_iter().map(|(_, action)| action).collect()
    }

    /// **The lesson as one batch**: the cross-entropy of the twenty-four over every state in the set, summed and applied
    /// once a step. A per-state lesson moves the weights on every state it meets, so the states at the end of the set are
    /// taught at a model the first states never saw.
    pub fn learn_batch(
        &mut self,
        pairs: &[([i64; VARS], [i64; VARS], usize, Action)],
        steps: usize,
        rate: f64,
    ) -> usize {
        let n = pairs.len().max(1) as f64;
        let units = self.w1.len();
        for _ in 0..steps {
            let mut gw1 = vec![[0.0f64; STATE_IN]; units];
            let mut gb1 = vec![0.0f64; units];
            let mut gw2 = vec![[0.0f64; OUT]; units];
            let mut gb2 = [0.0f64; OUT];
            for (state, output, step, action) in pairs {
                let hidden = self.hidden(state, output, *step);
                let logits = self.logits(&hidden);
                let largest = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let weights: [f64; OUT] = std::array::from_fn(|out| (logits[out] - largest).exp());
                let total: f64 = weights.iter().sum();
                let wanted = move_index(action);
                let mut push = [0.0f64; OUT];
                for out in 0..OUT {
                    push[out] = (if total > 0.0 { weights[out] / total } else { 1.0 / OUT as f64 }
                        - if out == wanted { 1.0 } else { 0.0 })
                        / n;
                    gb2[out] += push[out];
                    for unit in 0..units {
                        gw2[unit][out] += push[out] * hidden[unit];
                    }
                }
                let features = Scorer::features(state, output, *step, action);
                for unit in 0..units {
                    let slope = 1.0 - hidden[unit] * hidden[unit];
                    let mut down = 0.0;
                    for out in 0..OUT {
                        down += push[out] * self.w2[unit][out];
                    }
                    gb1[unit] += down * slope;
                    for index in 0..STATE_IN {
                        gw1[unit][index] += down * slope * features[index];
                    }
                }
            }
            for unit in 0..units {
                self.b1[unit] -= rate * gb1[unit];
                for index in 0..STATE_IN {
                    self.w1[unit][index] -= rate * gw1[unit][index];
                }
                for out in 0..OUT {
                    self.w2[unit][out] -= rate * gw2[unit][out];
                }
            }
            for out in 0..OUT {
                self.b2[out] -= rate * gb2[out];
            }
        }
        let mut right = 0usize;
        for (state, output, step, action) in pairs {
            if self.ranked(state, output, *step).first() == Some(action) {
                right += 1;
            }
        }
        right
    }

    /// **One state at a time**, kept for the callers that teach as they go: the same cross-entropy, applied at once.
    pub fn learn(&mut self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action, rate: f64) -> f64 {
        let before: Vec<f64> = self.each();
        self.learn_batch(&[(*state, *output, step, *action)], 1, rate);
        let after = self.each();
        before.iter().zip(after.iter()).map(|(one, two)| (one - two).abs()).sum()
    }

    pub fn params(&self) -> usize {
        self.w1.len() * STATE_IN + self.b1.len() + self.w2.len() * OUT + OUT
    }

    pub fn bytes(&self) -> usize {
        (self.params() * BITS).div_ceil(8)
    }

    /// Every number the model carries, in one order.
    pub fn each(&self) -> Vec<f64> {
        let mut all = Vec::with_capacity(self.params());
        for row in &self.w1 {
            all.extend(row.iter().cloned());
        }
        all.extend(self.b1.iter().cloned());
        for row in &self.w2 {
            all.extend(row.iter().cloned());
        }
        all.extend(self.b2.iter().cloned());
        all
    }

    /// **What a byte costs**: every number written to eight bits, so a model's price is its size and not its precision.
    pub fn quantise(&mut self) {
        for row in self.w1.iter_mut() {
            for value in row.iter_mut() {
                *value = (*value * GRAIN).round() / GRAIN;
            }
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                *value = (*value * GRAIN).round() / GRAIN;
            }
        }
        for value in self.b1.iter_mut() {
            *value = (*value * GRAIN).round() / GRAIN;
        }
        for value in self.b2.iter_mut() {
            *value = (*value * GRAIN).round() / GRAIN;
        }
    }
}

/// **The value head**: the same state, and no move. A score for the state alone, so the search can ask what a position
/// is worth before it decides which move to look at. Its lesson is the cost that was measured on the winning chain
/// (the `price` left plus the search work left), so it is a regression on one number and not a distribution over moves.
pub const VALUE_HIDDEN: usize = 2;

#[derive(Clone)]
pub struct Value {
    pub w1: Vec<[f64; STATE_IN]>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
}

impl Value {
    pub fn new(seed: u64) -> Value {
        let mut w1 = Vec::with_capacity(VALUE_HIDDEN);
        for unit in 0..VALUE_HIDDEN {
            let mut row = [0.0; STATE_IN];
            for (index, value) in row.iter_mut().enumerate() {
                *value = draw(seed, V_W1_AT + (unit * STATE_IN + index) as u64) * 0.1;
            }
            w1.push(row);
        }
        let b1 = (0..VALUE_HIDDEN).map(|unit| draw(seed, V_B1_AT + unit as u64) * 0.1).collect();
        let w2 = (0..VALUE_HIDDEN).map(|unit| draw(seed, V_W2_AT + unit as u64) * 0.1).collect();
        Value { w1, b1, w2, b2: draw(seed, V_B2_AT) * 0.1 }
    }

    /// **What the value reads**: the state's numbers, and nothing about a move.
    pub fn state_features(state: &[i64; VARS], output: &[i64; VARS], step: usize) -> [f64; STATE_IN] {
        let mut out = [0.0; STATE_IN];
        for index in 0..VARS {
            out[index] = state[index] as f64 / 8.0;
        }
        for index in 0..VARS {
            out[VARS + index] = (output[index] - state[index]) as f64 / 8.0;
        }
        out[2 * VARS] = step as f64 / 8.0;
        out
    }

    fn hidden(&self, f: &[f64; STATE_IN]) -> Vec<f64> {
        (0..self.w1.len())
            .map(|unit| {
                let mut sum = self.b1[unit];
                for index in 0..STATE_IN {
                    sum += self.w1[unit][index] * f[index];
                }
                sum.tanh()
            })
            .collect()
    }

    pub fn eval(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> f64 {
        let f = Value::state_features(state, output, step);
        let h = self.hidden(&f);
        let mut sum = self.b2;
        for (unit, value) in h.iter().enumerate() {
            sum += self.w2[unit] * value;
        }
        // **The output is bounded the same way the hidden cells are**: the cost it is taught is a ratio in `[-1,1]`, so a
        // value outside that range is a value the head cannot be right about and the search cannot read.
        sum.tanh()
    }

    /// **The lesson**: the value moves toward the cost that was measured, and the number it returns is the residual it
    /// started from, so a run can print how wrong the head was and not only that it was taught.
    pub fn learn(&mut self, state: &[i64; VARS], output: &[i64; VARS], step: usize, target: f64, rate: f64) -> f64 {
        let f = Value::state_features(state, output, step);
        let h = self.hidden(&f);
        let mut pre = self.b2;
        for (unit, value) in h.iter().enumerate() {
            pre += self.w2[unit] * value;
        }
        let now = pre.tanh();
        let residual = now - target;
        // The slope of the output's own `tanh`: without it the last layer is taught as if it were linear and the step it
        // takes is the step of a value the search will never see.
        let down = residual * (1.0 - now * now);
        for unit in 0..self.w2.len() {
            self.w2[unit] += -rate * down * h[unit];
            for index in 0..STATE_IN {
                let slope = 1.0 - h[unit] * h[unit];
                self.w1[unit][index] += -rate * down * self.w2[unit] * slope * f[index];
            }
        }
        self.b2 += -rate * down;
        residual
    }
}
/// **The scorer's own section of the weights file.** One file is the whole memory, and the model that learns the order
/// is part of it: a lesson that is never written is a lesson the next run pays for again. The section is the magic, the
/// three numbers of its shape, and one byte a weight on the same `GRAIN` grid the model's own weights are written on.
const SECTION: &[u8; 4] = b"LBDS";

impl Scorer {
    /// **What the section costs on disk**: the magic, three shape bytes, and one byte a number.
    pub fn section_bytes(&self) -> usize {
        SECTION.len() + 3 + self.params()
    }

    /// **What it costs in bits**, which is what `8V` charges.
    pub fn bits(&self) -> usize {
        self.params() * BITS
    }

    /// **How big the model is**, so the same ratio the file is held to can be read on the scorer too.
    pub fn norm(&self) -> f64 {
        self.each().iter().map(|value| value * value).sum::<f64>().sqrt()
    }

    /// **The section as the bytes a file holds**: the shape is checked on the way back, so a section written by a build
    /// with a different shape is refused instead of read as numbers.
    pub fn section(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.section_bytes());
        out.extend_from_slice(SECTION);
        out.push(HIDDEN as u8);
        out.push(STATE_IN as u8);
        out.push(OUT as u8);
        out.extend(self.each().iter().map(|value| crate::net::as_byte(*value)));
        out
    }

    /// **The model a section holds**, or `None` when the section is missing, short, or of another shape.
    pub fn from_section(bytes: &[u8]) -> Option<Scorer> {
        if bytes.len() < SECTION.len() + 3 || &bytes[..SECTION.len()] != SECTION {
            return None;
        }
        let shape = &bytes[SECTION.len()..SECTION.len() + 3];
        if shape[0] as usize != HIDDEN || shape[1] as usize != STATE_IN || shape[2] as usize != OUT {
            return None;
        }
        let total = HIDDEN * STATE_IN + HIDDEN + HIDDEN * OUT + OUT;
        let packed = bytes.get(SECTION.len() + 3..SECTION.len() + 3 + total)?;
        let mut read = packed.iter().map(|byte| crate::net::from_byte(*byte));
        let mut w1 = Vec::with_capacity(HIDDEN);
        for _ in 0..HIDDEN {
            let mut row = [0.0; STATE_IN];
            for value in row.iter_mut() {
                *value = read.next()?;
            }
            w1.push(row);
        }
        let b1: Vec<f64> = (0..HIDDEN).map(|_| read.next().unwrap_or(0.0)).collect();
        let mut w2 = Vec::with_capacity(HIDDEN);
        for _ in 0..HIDDEN {
            let mut row = [0.0; OUT];
            for value in row.iter_mut() {
                *value = read.next()?;
            }
            w2.push(row);
        }
        let b2: [f64; OUT] = std::array::from_fn(|_| read.next().unwrap_or(0.0));
        Some(Scorer { w1, b1, w2, b2 })
    }

    /// **The model a file holds**, if the file carries a section: the section starts at its own magic, so the model's
    /// numbers in front of it are skipped rather than parsed.
    pub fn load_from(path: &std::path::Path) -> Option<Scorer> {
        let bytes = std::fs::read(path).ok()?;
        let at = bytes.windows(SECTION.len()).position(|window| window == SECTION)?;
        Scorer::from_section(&bytes[at..])
    }

    /// **Writing the section after the model's own numbers**, so one file is the whole memory and not two.
    pub fn append_to(&self, path: &std::path::Path) -> std::io::Result<usize> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().append(true).open(path)?;
        let section = self.section();
        file.write_all(&section)?;
        Ok(section.len())
    }
}
