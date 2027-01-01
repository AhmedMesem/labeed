//! **The model is the weights.** There is no list of rules to choose from: the network reads the numbers and the step it is
//! on, and it says what to do - which variable, up or down, and how many times. That sentence is the whole rule set.
//!
//! Input `[x0, x1, x2, x3, k]`: the four numbers and the step the chain is on, divided by eight so a run on bigger numbers
//! cannot swamp the weights. One hidden layer with `tanh`. Output: eight scores for the variable and the direction, and
//! three scores for how many times - one, two or three. The action is the most likely of the two heads together.
//!
//! A chain is a sequence of actions, and it is a chain because running it lands on the output. Learning is the weights
//! moving: an action that was part of a chain that reached is raised in the state it was taken in.

/// The numbers a chain works on.
pub const VARS: usize = 4;

/// The longest chain a run may build.
pub const STEPS: usize = 6;

/// The hidden units. **Two**, because the weights are paid for at eight bits a byte and a model that costs more than the
/// problems it answers is a model that loses on `J` however well it answers them.
pub const HIDDEN: usize = 2;

/// **How many bits a weight costs.** Eight: one byte each, which is what the model is paid for, and not the eight bytes a
/// float would cost. The file holds one byte per weight and the run reads exactly what it wrote.
pub const BITS: usize = 8;

/// The finest step a byte can hold: a weight is written as a whole number of these, and the byte reaches to `127/GRAIN`.
/// The range is wide on purpose - a weight that is clipped is a weight the run did not choose - and how many sit at the
/// limit is printed, so a clip is never silent.
pub const GRAIN: f64 = 8.0;

/// What the network reads: the four numbers, the four differences between them and the target, and the step.
pub const IN: usize = 2 * VARS + 1;

/// The direction scores: two for each variable.
pub const DIRS: usize = 2 * VARS;

/// How many times an action may be repeated: one, two or three.
pub const REPEATS: usize = 3;

/// Everything the network says.
pub const OUT: usize = DIRS + REPEATS;

/// **One thing the model can do**: a variable, up or down, and how many times.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Action {
    pub var: usize,
    pub up: bool,
    pub times: i64,
}

impl Action {
    pub fn new(var: usize, up: bool, times: i64) -> Action {
        Action { var, up, times }
    }
}

/// **The weights, and nothing else.** A first layer, a hidden bias, a second layer, an output bias.
#[derive(Clone, Debug)]
pub struct Net {
    pub w1: Vec<[f64; IN]>,
    pub b1: Vec<f64>,
    pub w2: Vec<Vec<f64>>,
    pub b2: [f64; OUT],
    /// **Which numbers are still carried.** A weight that was pruned is not paid for and not written: it sits at zero
    /// and the mask says so. The model gets smaller as it learns, which is the only way a model that is worth carrying
    /// can stay worth carrying.
    pub dead: Vec<bool>,
}

/// A small deterministic stream, so a run with a seed can be run again and land on the same weights.
fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 2_000_001) as f64 / 1_000_000.0 - 1.0
    }
}

/// **Where a move is built among the twenty-four**: variable, direction, count, in the order the ranking builds them.
fn place(action: &Action) -> (usize, usize, i64) {
    (action.var, usize::from(!action.up), action.times)
}

impl Net {
    /// **The weights a run starts from.** Small and drawn from the seed: nothing has been learned, and the first actions
    /// are the network's guess and not a rule anybody wrote.
    pub fn new(seed: u64) -> Net {
        let mut next = stream(seed);
        let mut w1 = Vec::with_capacity(HIDDEN);
        for _ in 0..HIDDEN {
            let mut row = [0.0; IN];
            for value in row.iter_mut() {
                *value = next() * 0.5;
            }
            w1.push(row);
        }
        let mut b1 = vec![0.0; HIDDEN];
        for value in b1.iter_mut() {
            *value = next() * 0.1;
        }
        let mut w2 = Vec::with_capacity(OUT);
        for _ in 0..OUT {
            let mut row = vec![0.0; HIDDEN];
            for value in row.iter_mut() {
                *value = next() * 0.5;
            }
            w2.push(row);
        }
        let mut b2 = [0.0; OUT];
        for value in b2.iter_mut() {
            *value = next() * 0.1;
        }
        let dead = vec![false; w1.len() * IN + b1.len() + w2.len() * HIDDEN + b2.len()];
        // The mask is one entry for every number the model holds, in the order `each` reads them.
        Net { w1, b1, w2, b2, dead }
    }

    /// **What the network reads**: the numbers, the difference between each of them and the target, and the step, all
    /// divided by eight so they sit beside the weights. The surface is kept beside the difference and not replaced by it:
    /// a difference alone says how far to go and not where the numbers are, and which of the two a lesson used is the
    /// thing a run on a second surface measures.
    pub fn features(state: &[i64; VARS], output: &[i64; VARS], step: usize) -> [f64; IN] {
        let mut out = [0.0; IN];
        for index in 0..VARS {
            out[index] = state[index] as f64 / 8.0;
        }
        for index in 0..VARS {
            out[VARS + index] = (output[index] - state[index]) as f64 / 8.0;
        }
        out[2 * VARS] = step as f64 / 8.0;
        out
    }

    /// The hidden layer: `tanh` of the first layer read against the features.
    pub fn hidden(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Vec<f64> {
        let f = Net::features(state, output, step);
        let mut out = vec![0.0; self.b1.len()];
        for (unit, row) in self.w1.iter().enumerate() {
            let mut sum = self.b1[unit];
            for (index, value) in f.iter().enumerate() {
                sum += row[index] * value;
            }
            out[unit] = sum.tanh();
        }
        out
    }

    /// Everything the network says in a state: eight direction scores and three counts.
    ///
    /// **Every call is counted**, so a run can say what the search and the update asked the network for: a forward is the
    /// unit of work here and a count of them is the same number on two machines.
    pub fn forward(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> [f64; OUT] {
        FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let h = self.hidden(state, output, step);
        let mut out = [0.0; OUT];
        for (unit, row) in self.w2.iter().enumerate() {
            let mut sum = self.b2[unit];
            for (index, value) in h.iter().enumerate() {
                sum += row[index] * value;
            }
            out[unit] = sum;
        }
        out
    }

    /// **The score of an action**: the direction's score plus the count's score. The two heads are added and not
    /// multiplied, so a strong direction can carry a weak count and the action is still one thing the network said.
    pub fn score(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action) -> f64 {
        let out = self.forward(state, output, step);
        Net::score_of(&out, action)
    }

    /// **The score of an action read off a forward the caller already has.** `score` is this plus the forward: the
    /// network's answer in a state is one row of `OUT` numbers, and every action's score is a sum of two of them, so a
    /// caller that asks about twenty-four actions in one state asks the network once and reads the row twenty-four times.
    pub fn score_of(out: &[f64; OUT], action: &Action) -> f64 {
        let direction = action.var * 2 + usize::from(!action.up);
        let count = (action.times.clamp(1, REPEATS as i64) - 1) as usize;
        out[direction] + out[DIRS + count]
    }


/// **Every action, the likeliest first.** Twenty-four of them: four variables, two directions, three counts.
    pub fn ranked(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Vec<Action> {
        // **The shape a caller already has.** `ranked` keeps giving the moves and nothing else: the score travels with
        // them in `ranked_of`, which is what a caller that wants both asks for, and a caller that only wants the order is
        // not made to carry a number it will not read.
        let out = self.forward(state, output, step);
        Net::ranked_of(&out).iter().map(|(_, action)| *action).collect()
    }

    /// **Every action, the likeliest first, from a forward the caller already has.** The same order `ranked` gives, and
    /// the same two numbers a score is, so a caller that needs both asks the network once.
    pub fn ranked_of(out: &[f64; OUT]) -> [(f64, Action); VARS * 2 * REPEATS] {
        // **The twenty-four scores are read once and the sort reads the readings.** The comparator used to add the two
        // numbers a score is out of for both sides of every comparison - twenty-four additions for the ranking and two
        // more for every one of the hundred and ten comparisons a sort of twenty-four takes - and the score of a move is
        // the same number wherever it is asked for. The table is indexed by the move's own id, and the order it sorts into
        // is the order the comparator gave: the same keys, compared the same way, with a stable sort.
        let mut all = [(0.0f64, Action::new(0, true, 1)); VARS * 2 * REPEATS];
        let mut at = 0usize;
        for var in 0..VARS {
            for up in [true, false] {
                for times in 1..=REPEATS as i64 {
                    let action = Action::new(var, up, times);
                    all[at] = (Net::score_of(out, &action), action);
                    at += 1;
                }
            }
        }
        // **The same order, sorted without the buffer.** A stable sort keeps the order two equal scores were built in and
        // pays for a scratch buffer to do it; the key is made total instead - the score first, then the place the move was
        // built in - so the unstable sort gives the same order and allocates nothing.
        all.sort_unstable_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| place(&left.1).cmp(&place(&right.1)))
        });
        all
    }

    /// **A flip**: the weights move by a little noise, so the next proposal is a different one. This is the search's
    /// hand, and it is on the weights and not on a list.
    pub fn perturb(&mut self, scale: f64, seed: u64) {
        let mut next = stream(seed);
        for row in self.w1.iter_mut() {
            for value in row.iter_mut() {
                *value += next() * scale;
            }
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                *value += next() * scale;
            }
        }
    }

    /// **What learning is here**: the direction and the count that were used are raised in the state they were used in,
    /// and the ones that were not are lowered by the share they held.
    pub fn learn(&mut self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action, rate: f64) -> f64 {
        let h = self.hidden(state, output, step);
        let out = self.forward(state, output, step);
        let direction = action.var * 2 + usize::from(!action.up);
        let count = (action.times.clamp(1, REPEATS as i64) - 1) as usize;
        let mut moved = 0.0;
        for head in 0..2 {
            let (chosen, size, offset) = if head == 0 { (direction, DIRS, 0) } else { (count, REPEATS, DIRS) };
            let largest = out[offset..offset + size].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            let mut shares = [0.0; OUT];
            for at in 0..size {
                let value = (out[offset + at] - largest).exp();
                shares[at] = value;
                total += value;
            }
            for at in 0..size {
                let share = if total > 0.0 { shares[at] / total } else { 1.0 / size as f64 };
                let move_by = if at == chosen { 1.0 - share } else { -share };
                for (index, value) in h.iter().enumerate() {
                    let step_size = rate * move_by * value;
                    self.w2[offset + at][index] += step_size;
                    moved += step_size.abs();
                }
            }
        }
        moved
    }
}

/// **How many times the network was asked for an answer.** The unit of work in this tree: one forward is the hidden layer
/// and the output layer, and every score, rank and share is a reading of one of its rows.
static FORWARDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The count, and the way back to zero so a reading covers one run and not the load before it.
pub fn forwards() -> usize {
    FORWARDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The first four bytes of a weights file, so a file that is not one is refused instead of read as numbers.
const MAGIC: &[u8; 4] = b"LBDW";

/// **One weight as the byte it costs**: a whole number of `GRAIN` steps, so what is written is what is carried.
fn as_byte(value: f64) -> u8 {
    (value.clamp(-127.0 / GRAIN, 127.0 / GRAIN) * GRAIN).round() as i8 as u8
}

/// A weight read back from its byte.
fn from_byte(byte: u8) -> f64 {
    (byte as i8) as f64 / GRAIN
}

impl Net {
    /// Every weight and every bias, in one order: the first layer, its bias, the second layer, its bias.
    fn each(&self) -> Vec<f64> {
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

    /// **How many numbers the model holds.** Each one costs `BITS` bits, and the model is not free.
    pub fn params(&self) -> usize {
        self.dead.iter().filter(|dead| !**dead).count()
    }

    /// Every number the model could hold, pruned or not.
    pub fn total(&self) -> usize {
        self.dead.len()
    }

    /// How many units the hidden layer holds. It starts at `HIDDEN` and it changes: a problem the model cannot answer
    /// adds one, and a model that cannot grow is a model that stops at the first thing it does not know.
    pub fn units(&self) -> usize {
        self.b1.len()
    }

    /// **Growing**: one more hidden unit, wired to every input and to every action, and the mask grows with it. The unit
    /// is added at the end, so every number that was carried keeps its place and its byte.
    pub fn grow(&mut self, seed: u64) -> usize {
        let mut next = stream(seed);
        let mut row = [0.0; IN];
        for value in row.iter_mut() {
            *value = next() * 0.5;
        }
        self.w1.push(row);
        self.b1.push(next() * 0.1);
        for unit in self.w2.iter_mut() {
            unit.push(next() * 0.5);
        }
        // The mask is rebuilt in the order `each` reads the numbers, and the new unit is at the end of each group.
        let mut dead = Vec::with_capacity(self.dead.len() + IN + 1 + OUT);
        let old_units = self.units() - 1;
        let mut at = 0usize;
        for _ in 0..old_units {
            dead.extend_from_slice(&self.dead[at..at + IN]);
            at += IN;
        }
        dead.extend(std::iter::repeat_n(false, IN));
        for _ in 0..old_units {
            dead.push(self.dead[at]);
            at += 1;
        }
        dead.push(false);
        for _ in 0..OUT {
            dead.extend_from_slice(&self.dead[at..at + old_units]);
            at += old_units;
            dead.push(false);
        }
        dead.extend_from_slice(&self.dead[at..at + OUT]);
        self.dead = dead;
        self.units()
    }

    /// **Pruning**: a number that is nothing is not carried. It is at zero, it moves no answer, and a byte for it is a
    /// byte the answers pay for. `prune` takes the numbers that quantise to zero and drops them; what is left is what the
    /// model actually uses, and it is what the file holds.
    pub fn prune(&mut self) -> usize {
        let values = self.each();
        let mut dropped = 0usize;
        for (at, value) in values.iter().enumerate() {
            if !self.dead[at] && (*value * GRAIN).round() == 0.0 {
                self.dead[at] = true;
                dropped += 1;
            }
        }
        if dropped > 0 {
            for row in self.w1.iter_mut() {
                for value in row.iter_mut() {
                    if (*value * GRAIN).round() == 0.0 {
                        *value = 0.0;
                    }
                }
            }
            for value in self.b1.iter_mut() {
                if (*value * GRAIN).round() == 0.0 {
                    *value = 0.0;
                }
            }
            for row in self.w2.iter_mut() {
                for value in row.iter_mut() {
                    if (*value * GRAIN).round() == 0.0 {
                        *value = 0.0;
                    }
                }
            }
            for value in self.b2.iter_mut() {
                if (*value * GRAIN).round() == 0.0 {
                    *value = 0.0;
                }
            }
        }
        dropped
    }

    /// **The same model with nothing learned**: the same number of units and the same mask, so the two arms of a
    /// comparison differ in the weight values and in nothing else. A comparison where one arm carries fewer bytes is a
    /// comparison of sizes, and a size that moves is a number that says nothing about learning.
    pub fn same_shape_as(&self, other: &Net) -> Net {
        let mut same = self.clone();
        while same.units() < other.units() {
            same.grow(0x5eed);
        }
        if same.units() == other.units() && same.dead.len() == other.dead.len() {
            same.dead = other.dead.clone();
        }
        same
    }

    /// **What the weights cost to carry**, in bits: every weight and every bias at `BITS` bits each.
    pub fn bits(&self) -> usize {
        self.params() * BITS
    }

    /// **What the file that holds them weighs, in bytes**: the magic, the mask, and one byte for every number still
    /// carried. `V` is this and not a part of it: a header that is not counted is a header that is not paid for.
    pub fn bytes(&self) -> usize {
        4 + 1 + self.total().div_ceil(8) + self.bits() / 8
    }

    /// **Keeping the model inside a size**: when the norm passes `max`, every number is scaled back to it. The direction
    /// of the weights is kept and only their length is bounded, so a run cannot flatten its own prior by growing.
    pub fn clamp_norm(&mut self, max: f64) -> bool {
        let norm = self.norm();
        if norm <= max || norm <= 0.0 {
            return false;
        }
        let scale = max / norm;
        for row in self.w1.iter_mut() {
            for value in row.iter_mut() {
                *value *= scale;
            }
        }
        for value in self.b1.iter_mut() {
            *value *= scale;
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                *value *= scale;
            }
        }
        for value in self.b2.iter_mut() {
            *value *= scale;
        }
        true
    }

    /// **How big the model is, as one number**: the root of the sum of the squares of every number it carries. Two of
    /// these either side of a lesson say whether the lesson moved anything at all.
    pub fn norm(&self) -> f64 {
        self.each()
            .iter()
            .zip(self.dead.iter())
            .filter(|(_, dead)| !**dead)
            .map(|(value, _)| value * value)
            .sum::<f64>()
            .sqrt()
    }

    /// **How far the bytes are pushed**: how many numbers sit at the limit of what a byte holds, and the smallest and
    /// largest of them. A weight that is clipped is a weight the run did not choose, so the count is printed.
    pub fn spread(&self) -> (usize, f64, f64) {
        let limit = 127.0 / GRAIN;
        let mut at_limit = 0usize;
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for (value, dead) in self.each().iter().zip(self.dead.iter()) {
            if *dead {
                continue;
            }
            if value.abs() >= limit - 1.0 / GRAIN {
                at_limit += 1;
            }
            low = low.min(*value);
            high = high.max(*value);
        }
        (at_limit, low, high)
    }

    /// **Writing the weights down.** One file, and it is the whole memory: the magic, the mask of what is still carried,
    /// and one byte for every number that is. The shape is in the code and not in the file, because a file that carries
    /// its own shape pays for it on every problem it answers.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<usize> {
        use std::io::Write;
        let mut file = std::fs::File::create(path)?;
        file.write_all(MAGIC)?;
        file.write_all(&[self.units() as u8])?;
        let mut mask = vec![0u8; self.total().div_ceil(8)];
        for (at, dead) in self.dead.iter().enumerate() {
            if *dead {
                mask[at / 8] |= 1 << (at % 8);
            }
        }
        file.write_all(&mask)?;
        let packed: Vec<u8> = self
            .each()
            .iter()
            .zip(self.dead.iter())
            .filter(|(_, dead)| !**dead)
            .map(|(value, _)| as_byte(*value))
            .collect();
        file.write_all(&packed)?;
        Ok(self.bytes())
    }

    /// **Reading the weights back**, or `None` when there is nothing to read: a file that is missing, short, or not a
    /// weights file is a fresh start and not a guess.
    pub fn load(path: &std::path::Path) -> Option<Net> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 4 || &bytes[..4] != MAGIC {
            return None;
        }
        let units = *bytes.get(4)? as usize;
        let total = units * IN + units + OUT * units + OUT;
        let mask_bytes = bytes.get(5..5 + total.div_ceil(8))?;
        let dead: Vec<bool> = (0..total).map(|at| (mask_bytes[at / 8] >> (at % 8)) & 1 == 1).collect();
        let live = dead.iter().filter(|dead| !**dead).count();
        let packed = bytes.get(5 + total.div_ceil(8)..5 + total.div_ceil(8) + live * BITS / 8)?;
        if bytes.len() != 5 + total.div_ceil(8) + live * BITS / 8 {
            return None;
        }
        let mut read = packed.iter().map(|byte| from_byte(*byte));
        let values: Vec<f64> = (0..total)
            .map(|at| if dead[at] { 0.0 } else { read.next().unwrap_or(0.0) })
            .collect();
        let mut next = values.into_iter();
        let mut w1 = Vec::with_capacity(units);
        for _ in 0..units {
            let mut row = [0.0; IN];
            for value in row.iter_mut() {
                *value = next.next()?;
            }
            w1.push(row);
        }
        let mut b1 = vec![0.0; units];
        for value in b1.iter_mut() {
            *value = next.next()?;
        }
        let mut w2 = Vec::with_capacity(OUT);
        for _ in 0..OUT {
            let mut row = vec![0.0; units];
            for value in row.iter_mut() {
                *value = next.next()?;
            }
            w2.push(row);
        }
        let mut b2 = [0.0; OUT];
        for value in b2.iter_mut() {
            *value = next.next()?;
        }
        Some(Net { w1, b1, w2, b2, dead })
    }
}


/// **`J`, the one number the tree is judged on**: the price of the solutions, plus the weights' size in bits, plus the
/// log of the actions the search tried. The first term is what the answers cost, the second is what
/// the model costs to carry, and the third is what it cost to find them.
pub fn judge(steps: usize, vars: usize, bits: usize, tried: usize) -> (f64, f64, f64, f64) {
    let price = (steps + vars) as f64;
    let weights = bits as f64;
    let selection = (tried.max(1) as f64).log2();
    (price, weights, selection, price + weights + selection)
}

/// **The set's `J`**: the answers' prices, the weights once for all of them, and the actions it took to find each. A
/// model that is charged on every problem it answers is charged for being carried once, and that is the mistake this
/// number exists to avoid.
pub fn cumulative(prices: &[f64], selections: &[f64], bits: usize) -> f64 {
    prices.iter().sum::<f64>() + bits as f64 + selections.iter().sum::<f64>()
}

/// **The two ends of a curve**: the mean of the first `window` numbers and the mean of the last `window`, so a curve is
/// read at its two ends and not by whichever problem moved the total. `None` when there are not two windows to compare.
pub fn ends(values: &[f64], window: usize) -> Option<(f64, f64)> {
    if window == 0 || values.len() < window * 2 {
        return None;
    }
    let first: f64 = values[..window].iter().sum::<f64>() / window as f64;
    let last: f64 = values[values.len() - window..].iter().sum::<f64>() / window as f64;
    Some((first, last))
}

/// **Running a chain**: each action adds to a variable or takes away from it, in order.
pub fn run(chain: &[Action], input: &[i64; VARS]) -> [i64; VARS] {
    let mut state = *input;
    for action in chain {
        let delta = if action.up { action.times } else { -action.times };
        state[action.var] = state[action.var].wrapping_add(delta);
    }
    state
}

/// Whether the chain lands on the output.
pub fn reaches(chain: &[Action], input: &[i64; VARS], output: &[i64; VARS]) -> bool {
    run(chain, input) == *output
}

/// **What a chain costs**: its steps, and how many variables it touched.
pub fn cost(chain: &[Action]) -> (usize, usize) {
    let mut vars = Vec::new();
    for action in chain {
        if !vars.contains(&action.var) {
            vars.push(action.var);
        }
    }
    (chain.len(), vars.len())
}
