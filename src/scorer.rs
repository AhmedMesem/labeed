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
    Action, BITS, DIRS, GRAIN, GATE_AT, HIDDEN, NORM_CEILING, OUT_STRIDE, REPEATS, S_B1_AT, S_B2_AT, S_W1_AT, S_W2_AT,
    VARS, V_B1_AT, V_B2_AT, V_W1_AT, V_W2_AT, draw,
};

/// What the model reads of the state: the four numbers, the four differences to the target, and the step.
pub const STATE_IN: usize = 2 * VARS + 1;

/// What the model reads of the move: which variable, which direction, and how many times.
pub const MOVE_IN: usize = DIRS + REPEATS;

/// Everything the model reads: the state and the move, side by side.
pub const IN: usize = STATE_IN + MOVE_IN;

/// **The gap the energy lesson insists on**, printed by the run and not tuned to make a result look better.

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

/// A small deterministic stream, so a seed is a model and the same seed is the same model.
fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1;
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (state >> 33) as f64 / (1u64 << 31) as f64;
        bits * 2.0 - 1.0
    }
}

/// **The model: one hidden layer and one number out.**
#[derive(Clone, Debug)]
pub struct Scorer {
    pub w1: Vec<[f64; IN]>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
    /// **The gate**: one mask of state bits per hidden cell, and one threshold for all of them. A cell works in a state
    /// when enough of the bits its mask names are set there. The gate is a judgement and not a weight: it is read off the
    /// state before anything is computed, it never sees the move, and training does not move it. An empty gate is a model
    /// with no gate, where every cell works in every state.
    pub gate: Vec<u16>,
    pub threshold: u32,
}

impl Scorer {
    pub fn new(seed: u64) -> Scorer {
        let mut w1 = Vec::with_capacity(HIDDEN);
        for unit in 0..HIDDEN {
            let mut row = [0.0; IN];
            for (index, value) in row.iter_mut().enumerate() {
                *value = draw(seed, S_W1_AT + (unit * IN + index) as u64) * 0.1;
            }
            w1.push(row);
        }
        // **The output starts small and not at nothing**: a readout of zeros gives every move the same number, so the
        // search would open every node on the same move and the first lesson would be the only thing deciding anything.
        let w2 = (0..HIDDEN).map(|unit| draw(seed, S_W2_AT + unit as u64) * 0.5).collect();
        Scorer { w1, b1: vec![0.0; HIDDEN], w2, b2: 0.0, gate: Vec::new(), threshold: 0 }
    }

    /// **The state as the gate reads it**: the low four bits of each number, and nothing else. The gate sees the state
    /// before the move is written beside it, which is the whole point of a gate: it decides what works before the move
    /// can reach anything.
    pub fn state_bits(state: &[i64; VARS]) -> u16 {
        let mut bits = 0u16;
        for (index, value) in state.iter().enumerate() {
            bits |= ((*value as u16) & 0xF) << (index * 4);
        }
        bits
    }

    /// **Which cells work in this state**: the masks are fixed when the model is made, the threshold is one number, and
    /// the move is not an input to this.
    pub fn open(&self, state: &[i64; VARS]) -> Vec<bool> {
        if self.gate.is_empty() {
            return vec![true; self.w1.len()];
        }
        let bits = Scorer::state_bits(state);
        self.gate.iter().map(|mask| (bits & mask).count_ones() >= self.threshold).collect()
    }

    /// **The model with one gate and one threshold**: a mask per hidden cell drawn from the seed, and the threshold given.
    pub fn gated(seed: u64, threshold: u32) -> Scorer {
        let mut model = Scorer::new(seed);
        let mut gate = Vec::with_capacity(HIDDEN);
        for unit in 0..HIDDEN {
            let mut mask = 0u16;
            for bit in 0..16 {
                if draw(seed, GATE_AT + (unit * 16 + bit) as u64) > 0.0 {
                    mask |= 1 << bit;
                }
            }
            gate.push(mask);
        }
        model.gate = gate;
        model.threshold = threshold;
        model
    }

    /// **What the model reads**: the state's numbers as the table's model read them, and the move's bits beside them.
    pub fn features(state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action) -> [f64; IN] {
        let mut out = [0.0; IN];
        for index in 0..VARS {
            out[index] = state[index] as f64 / 8.0;
        }
        for index in 0..VARS {
            out[VARS + index] = (output[index] - state[index]) as f64 / 8.0;
        }
        out[2 * VARS] = step as f64 / 8.0;
        out[STATE_IN + action.var * 2 + usize::from(!action.up)] = 1.0;
        out[STATE_IN + DIRS + (action.times.clamp(1, REPEATS as i64) - 1) as usize] = 1.0;
        out
    }

    pub fn hidden(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action) -> Vec<f64> {
        let f = Scorer::features(state, output, step, action);
        let open = self.open(state);
        (0..self.w1.len())
            .map(|unit| {
                if !open[unit] {
                    return 0.0;
                }
                let mut sum = self.b1[unit];
                for (index, value) in f.iter().enumerate() {
                    sum += self.w1[unit][index] * value;
                }
                sum.tanh()
            })
            .collect()
    }

    /// **The one number**, for this state and this move.
    pub fn score(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action) -> f64 {
        let h = self.hidden(state, output, step, action);
        let mut sum = self.b2;
        for (unit, value) in h.iter().enumerate() {
            sum += self.w2[unit] * value;
        }
        sum
    }

    /// Every move, best first.
    pub fn ranked(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Vec<Action> {
        let mut all: Vec<(f64, Action)> =
            moves().into_iter().map(|action| (self.score(state, output, step, &action), action)).collect();
        all.sort_by(|one, two| two.0.partial_cmp(&one.0).unwrap_or(std::cmp::Ordering::Equal));
        all.into_iter().map(|(_, action)| action).collect()
    }

    /// **The lesson**: the softmax over every move in this state, and the weights moved down its gradient, so the move
    /// that was taken gains share against the moves that were not. Both layers move, because the move is an input now and
    /// a first layer that cannot hear it is a first layer that makes the move invisible.
    pub fn learn(&mut self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action, rate: f64) -> f64 {
        let all = moves();
        let scores: Vec<f64> = all.iter().map(|one| self.score(state, output, step, one)).collect();
        let largest = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let shares: Vec<f64> = scores.iter().map(|score| (score - largest).exp()).collect();
        let total: f64 = shares.iter().sum();
        let shares: Vec<f64> = shares.iter().map(|share| if total > 0.0 { share / total } else { 1.0 / all.len() as f64 }).collect();
        let hidden: Vec<Vec<f64>> = all.iter().map(|one| self.hidden(state, output, step, one)).collect();
        let features: Vec<[f64; IN]> = all.iter().map(|one| Scorer::features(state, output, step, one)).collect();
        let mut moved = 0.0;
        // The gradient of the cross-entropy on the score of each move: its share, less one where it is the move taken.
        let gradient: Vec<f64> = all
            .iter()
            .enumerate()
            .map(|(at, one)| shares[at] - if one == action { 1.0 } else { 0.0 })
            .collect();
        let open = self.open(state);
        for unit in 0..self.w2.len() {
            // **A cell the gate did not open did not run**, so there is nothing to correct in it and its weights are left
            // where they are; a lesson that moved a closed cell would be teaching a number the state never reads.
            if !open[unit] {
                continue;
            }
            let mut down = 0.0;
            for at in 0..all.len() {
                down += gradient[at] * hidden[at][unit];
            }
            let change = -rate * down;
            self.w2[unit] += change;
            moved += change.abs();
            for index in 0..IN {
                let mut down = 0.0;
                for at in 0..all.len() {
                    let slope = 1.0 - hidden[at][unit] * hidden[at][unit];
                    down += gradient[at] * self.w2[unit] * slope * features[at][index];
                }
                let change = -rate * down;
                self.w1[unit][index] += change;
                moved += change.abs();
            }
        }
        let change = -rate * gradient.iter().sum::<f64>();
        self.b2 += change;
        moved += change.abs();
        moved
    }

    pub fn params(&self) -> usize {
        self.w1.len() * IN + self.b1.len() + self.w2.len() + 1
    }

    /// **What the gate costs**: sixteen bits a mask, and it is paid for like everything else.
    pub fn gate_bytes(&self) -> usize {
        self.gate.len() * 2
    }

    /// **What the model costs**: every number it carries at eight bits, which is the price `J` charges it.
    pub fn bytes(&self) -> usize {
        (self.params() * BITS).div_ceil(8) + self.gate_bytes()
    }

    /// Every number the model carries, in one order.
    pub fn each(&self) -> Vec<f64> {
        let mut all = Vec::with_capacity(self.params());
        for row in &self.w1 {
            all.extend(row.iter().cloned());
        }
        all.extend(self.b1.iter().cloned());
        all.extend(self.w2.iter().cloned());
        all.push(self.b2);
        all
    }

    /// The weights on the byte grid they are paid for, so what is read is what was written.
    pub fn quantise(&mut self) {
        for row in self.w1.iter_mut() {
            for value in row.iter_mut() {
                *value = (*value * GRAIN).round() / GRAIN;
            }
        }
        for value in self.b1.iter_mut().chain(self.w2.iter_mut()) {
            *value = (*value * GRAIN).round() / GRAIN;
        }
        self.b2 = (self.b2 * GRAIN).round() / GRAIN;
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
