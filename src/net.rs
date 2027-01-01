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

/// **The ceiling on the size of the numbers the lesson moves**, and why it is a number and not a taste. The prior the
/// search opens a node with is a softmax over the twenty-four moves, so the size of the second layer is the sharpness of
/// that prior. On the easy set the lesson points the same way on every problem, the second layer's norm went from `1.32`
/// to `6.36`, and the largest share of the prior went from `0.053` to `0.870`: at the end every one of the set's three
/// hundred starting states put more than half of its prior on one move and the prior was worth `2.19` moves out of
/// twenty-four. `2.0` is the largest ceiling at which no starting state on that set puts more than half on one move
/// (`0.4816` at the ceiling, `0.6494` at `2.5`), so the number is read off the measurement. It is a projection on the
/// weights and not a term in the price - a penalty would trade the price against the size and there would be no way to
/// read either - and it is on the second layer alone, because a ceiling that also scaled the first layer would take the
/// signal the lesson is written through down with it. `0` turns it off, and every line prints the ceiling it ran under.
pub const NORM_CEILING: f64 = 2.0;

/// **The share the ceiling holds, when the ceiling is read off the prior instead of off a norm.** A fixed norm means a
/// different thing every time the model changes shape: the same learned norm of `2.0` was worth `15.63` moves of
/// twenty-four on the tree of 1 January and `20.50` on the tree four merges later, because what the scores spread by
/// changed with the model and not with the number. What does not change is the property the ceiling exists for: no single
/// move may hold more than half of the prior. `0` turns this form off and leaves `NORM_CEILING` to the fixed one.
pub const SHARE_CEILING: f64 = 0.5;

/// **What counts as a move the prior still carries.** A move below this share is a move the search will not open before
/// the ones above it, so the count of moves above it is the count of moves the model is actually choosing between.
pub const MOVE_FLOOR: f64 = 0.01;

/// **The prior in one state, as the three numbers a collapse would move**: the largest share one move holds, how many
/// moves hold at least `MOVE_FLOOR`, and `exp(H)` - how many moves the prior is worth when one of them takes all of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    pub largest: f64,
    pub moves: usize,
    pub effective: f64,
}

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

/// **A number by its own address and not by its turn.** The draw is a hash of the seed and the parameter's position, so a
/// parameter gets the same number however many parameters come before it. A change of shape no longer shifts the weights
/// a comparison is standing on: two builds of the same seed agree wherever they carry the same number.
pub fn splitmix64(seed: u64, at: u64) -> u64 {
    let mut z = seed ^ at.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = z;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// One number in `[-1, 1)` at an address.
pub fn draw(seed: u64, at: u64) -> f64 {
    (splitmix64(seed, at) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// The address spaces: one for each group of numbers a model carries, so a row and a bias never share an address.
pub const W1_AT: u64 = 0x0100_0000_0000_0000;
pub const B1_AT: u64 = 0x0200_0000_0000_0000;
pub const W2_AT: u64 = 0x0300_0000_0000_0000;
pub const B2_AT: u64 = 0x0400_0000_0000_0000;
pub const S_W1_AT: u64 = 0x0500_0000_0000_0000;
pub const S_B1_AT: u64 = 0x0600_0000_0000_0000;
pub const S_W2_AT: u64 = 0x0700_0000_0000_0000;
pub const S_B2_AT: u64 = 0x0800_0000_0000_0000;
pub const GATE_AT: u64 = 0x0900_0000_0000_0000;
pub const V_W1_AT: u64 = 0x0a00_0000_0000_0000;
pub const V_B1_AT: u64 = 0x0b00_0000_0000_0000;
pub const V_W2_AT: u64 = 0x0c00_0000_0000_0000;
pub const V_B2_AT: u64 = 0x0d00_0000_0000_0000;
/// **The three models that read a picture**: one space each, and the layer or the axis in the bits above the unit, so a
/// filter is at the same address in a narrow stack and a wide one and the numbers that survive a change of shape are the
/// numbers that were there before it.
pub const WIN_AT: u64 = 0x0e00_0000_0000_0000;
pub const WIN_B_AT: u64 = 0x0f00_0000_0000_0000;
pub const WIN_W2_AT: u64 = 0x1000_0000_0000_0000;
pub const WIN_B2_AT: u64 = 0x1100_0000_0000_0000;
pub const PYR_AT: u64 = 0x1200_0000_0000_0000;
pub const PYR_B_AT: u64 = 0x1300_0000_0000_0000;
pub const PYR_W2_AT: u64 = 0x1400_0000_0000_0000;
pub const PYR_B2_AT: u64 = 0x1500_0000_0000_0000;
pub const PAINT_AT: u64 = 0x1600_0000_0000_0000;
pub const PAINT_B_AT: u64 = 0x1700_0000_0000_0000;
pub const PAINT_W2_AT: u64 = 0x1800_0000_0000_0000;
pub const PAINT_B2_AT: u64 = 0x1900_0000_0000_0000;
pub const PAINT_WPOS_AT: u64 = 0x1a00_0000_0000_0000;
/// The bits a layer sits in: above the unit's index and below the space.
pub const LAYER_STRIDE: u64 = 1 << 40;
/// A stride wide enough that two outputs never meet on one address for any hidden count a run would carry.
pub const OUT_STRIDE: u64 = 1_000_003;

/// **Where a move is built among the twenty-four**: variable, direction, count, in the order the ranking builds them.
fn place(action: &Action) -> (usize, usize, i64) {
    (action.var, usize::from(!action.up), action.times)
}

impl Net {
    /// **The weights a run starts from.** Small and drawn from the seed: nothing has been learned, and the first actions
    /// are the network's guess and not a rule anybody wrote.
    pub fn new(seed: u64) -> Net {
        let mut w1 = Vec::with_capacity(HIDDEN);
        for unit in 0..HIDDEN {
            let mut row = [0.0; IN];
            for (index, value) in row.iter_mut().enumerate() {
                *value = draw(seed, W1_AT + (unit * IN + index) as u64) * 0.5;
            }
            w1.push(row);
        }
        let b1: Vec<f64> = (0..HIDDEN).map(|unit| draw(seed, B1_AT + unit as u64) * 0.1).collect();
        let mut w2 = Vec::with_capacity(OUT);
        for out in 0..OUT {
            let row: Vec<f64> =
                (0..HIDDEN).map(|unit| draw(seed, W2_AT + out as u64 * OUT_STRIDE + unit as u64) * 0.5).collect();
            w2.push(row);
        }
        let b2: [f64; OUT] = std::array::from_fn(|out| draw(seed, B2_AT + out as u64) * 0.1);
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
        for (unit, row) in self.w1.iter_mut().enumerate() {
            for (index, value) in row.iter_mut().enumerate() {
                *value += draw(seed, W1_AT + (unit * IN + index) as u64) * scale;
            }
        }
        for (out, row) in self.w2.iter_mut().enumerate() {
            for (unit, value) in row.iter_mut().enumerate() {
                *value += draw(seed, W2_AT + out as u64 * OUT_STRIDE + unit as u64) * scale;
            }
        }
    }

    /// **What learning is here**: the direction and the count that were used are raised in the state they were used in,
    /// and the ones that were not are lowered by the share they held.
    pub fn learn(&mut self, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action, rate: f64) -> f64 {
        let h = self.hidden(state, output, step);
        let out = self.forward(state, output, step);
        let units = self.units();
        let direction = action.var * 2 + usize::from(!action.up);
        let count = (action.times.clamp(1, REPEATS as i64) - 1) as usize;
        let mut moved = 0.0;
        // **The first layer learns too.** A readout that moves alone leaves the features where the seed put them, so the
        // model can only reweight a random projection of the state and its order ends up saying the most frequent move.
        // The state's numbers are read once here and the output's own push is carried back through the readout to them.
        let features = Net::features(state, output, step);
        let mut down = vec![0.0f64; h.len()];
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
                    if step_size == 0.0 {
                        continue;
                    }
                    // **A number a lesson moves is carried again.** The mask says what the model pays for; a number that has
                    // been pruned sits at zero, is not written and is not paid for, and a lesson that moves it has made it
                    // something, so the mask follows the weights instead of freezing them. Without that, a prune after every
                    // problem takes the numbers a few at a time and the model stops hearing the lesson: the moves are made
                    // on numbers the file does not hold, and a run with more than one round teaches a model that cannot move.
                    let at_w2 = units * IN + units + (offset + at) * units + index;
                    self.dead[at_w2] = false;
                    self.w2[offset + at][index] += step_size;
                    moved += step_size.abs();
                    down[index] += move_by * self.w2[offset + at][index];
                }
            }
        }
        for (unit, row) in self.w1.iter_mut().enumerate() {
            let slope = 1.0 - h[unit] * h[unit];
            for (index, value) in row.iter_mut().enumerate() {
                let change = rate * down[unit] * slope * features[index];
                *value += change;
                moved += change.abs();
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

/// The first four bytes of the section a run writes beside the model, so a file whose numbers run past the model's own
/// are read as a section and not as more weights.
const SECTION: &[u8; 4] = b"LBDS";

/// **How many bits a place in the file's table takes**, one at least: a table of one value is a place that is always
/// zero, and a reference of no bits is not a reference.
fn place_bits(distinct: usize) -> usize {
    if distinct <= 1 { 1 } else { (distinct - 1).ilog2() as usize + 1 }
}

/// **The places the numbers hold in the file's one table**, adding every value not met before, so the table carries
/// each number once and the file carries a place instead of a repeat.
fn places_of(values: &[u8], table: &mut Vec<u8>) -> Vec<usize> {
    let mut places = Vec::with_capacity(values.len());
    for value in values {
        let place = match table.iter().position(|one| one == value) {
            Some(at) => at,
            None => {
                table.push(*value);
                table.len() - 1
            }
        };
        places.push(place);
    }
    places
}

/// **The places packed at the bits one takes.**
fn pack_places(places: &[usize], bits: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity((places.len() * bits).div_ceil(8));
    let mut carry = 0u32;
    let mut held = 0usize;
    for place in places {
        carry |= (*place as u32) << held;
        held += bits;
        while held >= 8 {
            out.push((carry & 0xff) as u8);
            carry >>= 8;
            held -= 8;
        }
    }
    if held > 0 {
        out.push((carry & 0xff) as u8);
    }
    out
}

/// **The numbers a run of places points at**, or `None` when a place is outside the table.
fn unpack_places(bytes: &[u8], count: usize, bits: usize, table: &[u8]) -> Option<Vec<u8>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if bytes.len() < (count * bits).div_ceil(8) {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut carry = 0u32;
    let mut held = 0usize;
    let mut at = 0usize;
    let mask = (1u32 << bits) - 1;
    for _ in 0..count {
        while held < bits {
            carry |= (*bytes.get(at)? as u32) << held;
            at += 1;
            held += 8;
        }
        let place = (carry & mask) as usize;
        carry >>= bits;
        held -= bits;
        out.push(*table.get(place)?);
    }
    Some(out)
}

/// **The one byte that says the rest arrived**: the exclusive-or of every byte before it, so a file that lost or gained
/// a byte is refused instead of read as a model that learned something else.
pub(crate) fn xor_of(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |all, byte| all ^ byte)
}

/// **A section written beside the model**: the three numbers of its shape and its numbers, as the file holds them. Named
/// so the signatures that take one say what they take instead of spelling a pair of arrays out.
pub type Section<'a> = (&'a [u8; 3], &'a [u8]);

/// **The whole file read back**: the model, and the section beside it as its shape and its numbers when there is one.
pub type Stored = (Net, Option<([u8; 3], Vec<u8>)>);

/// The first four bytes of a weights file, so a file that is not one is refused instead of read as numbers.
const MAGIC: &[u8; 4] = b"LBDW";

/// **One weight as the byte it costs**: a whole number of `GRAIN` steps, so what is written is what is carried.
pub(crate) fn as_byte(value: f64) -> u8 {
    (value.clamp(-127.0 / GRAIN, 127.0 / GRAIN) * GRAIN).round() as i8 as u8
}

/// A weight read back from its byte.
pub(crate) fn from_byte(byte: u8) -> f64 {
    (byte as i8) as f64 / GRAIN
}

impl Net {
    /// Every weight and every bias, in one order: the first layer, its bias, the second layer, its bias.
    /// **Every number the model carries, in one list**, so a reader can compare two models number by number instead of
    /// by their size: the file a model is saved to stores each of these in the bytes it costs, and the error that
    /// rounding leaves is a fact about the model and not about the test that reads it.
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
        // **The new unit's numbers come from its own address**, which is where it would have been drawn had the model been
        // built with it from the start: a unit added at the end leaves every number before it where it was.
        let unit = self.w1.len();
        let mut row = [0.0; IN];
        for (index, value) in row.iter_mut().enumerate() {
            *value = draw(seed, W1_AT + (unit * IN + index) as u64) * 0.5;
        }
        self.w1.push(row);
        self.b1.push(draw(seed, B1_AT + unit as u64) * 0.1);
        for (out, head) in self.w2.iter_mut().enumerate() {
            head.push(draw(seed, W2_AT + out as u64 * OUT_STRIDE + unit as u64) * 0.5);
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
        self.stored_bytes(None)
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

    /// **The prior in one state**: the model's distribution over the twenty-four moves, which is the softmax over their
    /// scores and is the same arithmetic the search reads when it opens a node. This is where a collapse would show: a
    /// model whose weights have grown puts `1.0` on one move and `0.0` on the rest, and the search then has one branch.
    pub fn prior(&self, state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Prior {
        let all = self.ranked(state, output, step);
        let scores: Vec<f64> = all.iter().map(|action| self.score(state, output, step, action)).collect();
        let largest = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|score| (score - largest).exp()).collect();
        let total: f64 = weights.iter().sum();
        let shares: Vec<f64> = if total > 0.0 {
            weights.iter().map(|weight| weight / total).collect()
        } else {
            vec![1.0 / scores.len().max(1) as f64; scores.len()]
        };
        let top = shares.iter().cloned().fold(0.0f64, f64::max);
        let moves = shares.iter().filter(|share| **share >= MOVE_FLOOR).count();
        // `exp(H)` with `H` the entropy of the shares in nats: one move holding everything gives `1`, twenty-four even
        // moves give `24`, and the number reads as "how many moves this prior is worth".
        let entropy = -shares
            .iter()
            .filter(|share| **share > 0.0)
            .map(|share| share * share.ln())
            .sum::<f64>();
        Prior { largest: top, moves, effective: entropy.exp() }
    }

    /// **The size of the numbers the lesson moves**: the second layer and its bias. The first layer is not in here, and
    /// that is the whole point of the split: `learn` writes the second layer, so a ceiling that also scales the first one
    /// takes the signal down with it - the first layer never moves, so every projection lowers it and nothing raises it
    /// back, the hidden layer flattens, and the lesson is written through a value that has gone to nothing.
    pub fn learned_norm(&self) -> f64 {
        let mut total = 0.0;
        let mut at = self.w1.len() * IN + self.b1.len();
        for row in &self.w2 {
            for value in row {
                if !self.dead[at] {
                    total += value * value;
                }
                at += 1;
            }
        }
        for value in &self.b2 {
            if !self.dead[at] {
                total += value * value;
            }
            at += 1;
        }
        total.sqrt()
    }

    /// **The ceiling, applied to the numbers the lesson moves and not to the price.** Above `ceiling` the second layer
    /// and its bias are scaled down by `ceiling / learned_norm`, so the direction of every number is kept and only its
    /// size is bounded; the factor that was used is returned, and `1.0` means the ceiling did not bind on this model. A
    /// ceiling of `0` or less is off.
    pub fn bound(&mut self, ceiling: f64) -> f64 {
        let norm = self.learned_norm();
        if ceiling <= 0.0 || norm <= ceiling || norm <= 0.0 {
            return 1.0;
        }
        let scale = ceiling / norm;
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                *value *= scale;
            }
        }
        for value in self.b2.iter_mut() {
            *value *= scale;
        }
        scale
    }

    /// **The ceiling read off the prior instead of off a norm, held on every state the run reads.** The numbers `learn`
    /// moves are the second layer and its bias, and a forward row is linear in them: scaling them by `s` scales the row
    /// by `s` and moves nothing else, because the hidden layer does not read them. So one forward a state is the whole
    /// curve of the prior against `s`, and the largest share of a state at `s` is `1 / sum(exp(s*(score - top)))`. The
    /// factor is the largest one under which no state in `states` gives a move more than `share`; it is found by bisection
    /// on `s`, with the states ordered by their own spread so the state that will refuse a factor is usually the first
    /// one read. `states` is the set the run is judged on and not a sample of it: a bound that holds where it looks is
    /// not a bound.
    pub fn bound_share(&mut self, states: &[([i64; VARS], [i64; VARS])], share: f64) -> (f64, f64) {
        if share <= 0.0 || states.is_empty() || share <= 1.0 / (VARS * 2 * REPEATS) as f64 {
            return (1.0, self.learned_norm());
        }
        // **One forward a state, read into the twenty-four scores the prior is over.** The row is `OUT` numbers and a
        // move's score is two of them added, so the shares are a softmax over twenty-four sums and not over the row: a
        // softmax over the row would be a different number, and the first version of this function bounded that one and
        // then reported a property it did not hold.
        let mut rows: Vec<[f64; VARS * 2 * REPEATS]> = states
            .iter()
            .map(|(state, output)| {
                let out = self.forward(state, output, 0);
                let mut scores = [0.0f64; VARS * 2 * REPEATS];
                let mut at = 0usize;
                for var in 0..VARS {
                    for up in [true, false] {
                        for times in 1..=REPEATS as i64 {
                            scores[at] = Net::score_of(&out, &Action::new(var, up, times));
                            at += 1;
                        }
                    }
                }
                scores
            })
            .collect();
        // The widest spread first, so a factor that has to be refused is refused on the first state read.
        rows.sort_by(|left, right| {
            let spread = |row: &[f64; VARS * 2 * REPEATS]| {
                let low = row.iter().cloned().fold(f64::INFINITY, f64::min);
                let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                high - low
            };
            spread(right).partial_cmp(&spread(left)).unwrap_or(std::cmp::Ordering::Equal)
        });
        let worst = |scale: f64| -> f64 {
            let mut worst = 0.0f64;
            for row in &rows {
                let top = row.iter().map(|score| score * scale).fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = row.iter().map(|score| (score * scale - top).exp()).sum();
                if total > 0.0 {
                    worst = worst.max(1.0 / total);
                }
                if worst > share {
                    return worst;
                }
            }
            worst
        };
        if worst(1.0) <= share {
            return (1.0, self.learned_norm());
        }
        let (mut low, mut high) = (0.0f64, 1.0f64);
        for _ in 0..28 {
            let middle = (low + high) / 2.0;
            if worst(middle) <= share {
                low = middle;
            } else {
                high = middle;
            }
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                *value *= low;
            }
        }
        for value in self.b2.iter_mut() {
            *value *= low;
        }
        (low, self.learned_norm())
    }

    /// **The same model with the learned part at another size**: the second layer and its bias multiplied by `factor`,
    /// which is how the sweep asks what the prior would have been at a size the run did not take. Nothing else changes,
    /// so a difference between two of these is a difference in the learned size and in nothing else.
    pub fn scaled(&self, factor: f64) -> Net {
        let mut same = self.clone();
        for row in same.w2.iter_mut() {
            for value in row.iter_mut() {
                *value *= factor;
            }
        }
        for value in same.b2.iter_mut() {
            *value *= factor;
        }
        same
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

    /// **The file this model writes**, with the section a run carries beside it: the header, one table of every number
    /// the two of them hold, and a place a number instead of the number itself. The section is `(shape, weights)` and is
    /// written by the same call, so one file is the whole memory and a number carried twice is written once.
    fn file_bytes(&self, tail: Option<Section<'_>>) -> Vec<u8> {
        let mut mask = vec![0u8; self.total().div_ceil(8)];
        for (at, dead) in self.dead.iter().enumerate() {
            if *dead {
                mask[at / 8] |= 1 << (at % 8);
            }
        }
        let packed: Vec<u8> = self
            .each()
            .iter()
            .zip(self.dead.iter())
            .filter(|(_, dead)| !**dead)
            .map(|(value, _)| as_byte(*value))
            .collect();
        let mut table: Vec<u8> = Vec::new();
        let net_places = places_of(&packed, &mut table);
        let tail_places = tail.map(|(_, weights)| places_of(weights, &mut table)).unwrap_or_default();
        let bits = place_bits(table.len());
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(self.units() as u8);
        out.extend_from_slice(&mask);
        out.push(if table.len() == 256 { 0 } else { table.len() as u8 });
        out.extend_from_slice(&pack_places(&net_places, bits));
        if let Some((shape, _)) = tail {
            out.extend_from_slice(SECTION);
            out.extend_from_slice(shape);
            out.extend_from_slice(&pack_places(&tail_places, bits));
        }
        out.extend_from_slice(&table);
        let check = xor_of(&out);
        out.push(check);
        out
    }

    /// **What the file costs**, the section beside the model included: the number `8V` is charged for.
    pub fn stored_bytes(&self, tail: Option<Section<'_>>) -> usize {
        self.file_bytes(tail).len()
    }

    /// **Writing the weights down.** One file, and it is the whole memory.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<usize> {
        self.save_with(path, None)
    }

    /// **One file written whole or not at all.** The bytes go to `memory.bin.tmp`, are flushed to the disk, and only
    /// then replace `memory.bin` by a rename - which is one operation to the kernel, so a run that stops in the middle
    /// leaves the file it started with and never half of the one it was writing. The directory is flushed after the
    /// rename so the name itself is on the disk and not only the bytes under it. A section written by the same run - the
    /// scorer's - is in the same file before the rename, so the two are never one without the other.
    pub fn save_with(&self, path: &std::path::Path, tail: Option<Section<'_>>) -> std::io::Result<usize> {
        use std::io::Write;
        let bytes = self.file_bytes(tail);
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(".tmp");
        let temporary = std::path::PathBuf::from(temporary);
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(&bytes)?;
        // **The bytes are on the disk before the name is**, and the name is on the disk before the run ends.
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)?;
        if let Some(directory) = path.parent() {
            let directory = if directory.as_os_str().is_empty() { std::path::Path::new(".") } else { directory };
            if let Ok(handle) = std::fs::File::open(directory) {
                handle.sync_all()?;
            }
        }
        Ok(bytes.len())
    }

    /// **Reading the whole file back**, or `None` when there is nothing to read: a file that is missing, short, of
    /// another shape, or with a byte out of place is a fresh start and not a guess. The model comes back with the
    /// section beside it - its shape and its numbers - so one call reads the whole memory.
    pub fn load_file(path: &std::path::Path) -> Option<Stored> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 6 || &bytes[..4] != MAGIC {
            return None;
        }
        let units = *bytes.get(4)? as usize;
        let total = units * IN + units + OUT * units + OUT;
        let mask_bytes = total.div_ceil(8);
        let mask = bytes.get(5..5 + mask_bytes)?;
        let dead: Vec<bool> = (0..total).map(|at| (mask[at / 8] >> (at % 8)) & 1 == 1).collect();
        let live = dead.iter().filter(|dead| !**dead).count();
        let mut at = 5 + mask_bytes;
        let raw = *bytes.get(at)?;
        at += 1;
        let distinct = if raw == 0 { 256 } else { raw as usize };
        let bits = place_bits(distinct);
        let net_refs_len = (live * bits).div_ceil(8);
        let net_refs = bytes.get(at..at + net_refs_len)?.to_vec();
        at += net_refs_len;
        let mut tail: Option<([u8; 3], Vec<u8>, usize)> = None;
        if bytes.get(at..)?.starts_with(SECTION) {
            at += SECTION.len();
            let shape = [*bytes.get(at)?, *bytes.get(at + 1)?, *bytes.get(at + 2)?];
            at += 3;
            let count = shape[0] as usize * shape[1] as usize
                + shape[0] as usize
                + shape[0] as usize * shape[2] as usize
                + shape[2] as usize;
            let refs_len = (count * bits).div_ceil(8);
            let refs = bytes.get(at..at + refs_len)?.to_vec();
            at += refs_len;
            tail = Some((shape, refs, count));
        }
        let table = bytes.get(at..at + distinct)?;
        at += distinct;
        let check = *bytes.get(at)?;
        at += 1;
        if at != bytes.len() {
            return None;
        }
        // **The file says it arrived**: a byte out of place anywhere before the last one is a file that is not the one
        // that was written, and it is refused instead of read as a model that learned something else.
        if xor_of(&bytes[..bytes.len() - 1]) != check {
            return None;
        }
        let net_values = unpack_places(&net_refs, live, bits, table)?;
        let mut read = net_values.iter().map(|byte| from_byte(*byte));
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
        let net = Net { w1, b1, w2, b2, dead };
        let tail = match tail {
            Some((shape, refs, count)) => Some((shape, unpack_places(&refs, count, bits, table)?)),
            None => None,
        };
        Some((net, tail))
    }

    /// **Reading the weights back**, or `None` when there is nothing to read.
    pub fn load(path: &std::path::Path) -> Option<Net> {
        Net::load_file(path).map(|(net, _)| net)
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

// ===== the window: what the model reads when the thing it is given is an image =====

/// **The side of a window, in pixels, unless the run is told another.** A window has to have a middle and the answer it
/// carries is the answer of that pixel, so the side is odd. The side is not what the model costs: what the model costs is
/// the filter below, and a window twice as wide is the same model reading more of the picture.
#[cfg(not(feature = "bits"))]
pub const SIDE: usize = 15;
/// **Under `bits` a window is the same fifteen bytes, in bits.**
#[cfg(feature = "bits")]
pub const SIDE: usize = 120;

/// **The channels a pixel enters as**: three. One bit a pixel was measured first and it is not enough - a grey window is
/// a window with the colour thrown away, and on this task the colour is most of what separates a cat from what it is
/// lying on.
#[cfg(not(feature = "bits"))]
pub const CHANNELS: usize = 3;
/// **Under `bits` a cell is one bit**, so there is one channel and one level.
#[cfg(feature = "bits")]
pub const CHANNELS: usize = 1;

/// **The levels a channel is read against**: two, at the thirds of the range, so a channel is two bits - is it above
/// `85`, is it above `170`. Two readings of one channel and not a code: the pair is `00`, `01` or `11` and never `10`.
#[cfg(not(feature = "bits"))]
pub const LEVELS: usize = 2;
#[cfg(feature = "bits")]
pub const LEVELS: usize = 1;

/// **Where the levels sit**, in the order they are read.
#[cfg(not(feature = "bits"))]
pub const LEVELS_AT: [u8; LEVELS] = [85, 170];
#[cfg(feature = "bits")]
pub const LEVELS_AT: [u8; LEVELS] = [1];

/// **The bits a pixel enters as**: a level for every channel, so six.
pub const PIXEL: usize = CHANNELS * LEVELS;

/// **The side of a filter, in pixels**: three, so a unit reads a three-by-three patch of the window and nothing else.
#[cfg(not(feature = "bits"))]
pub const PATCH: usize = 3;
/// **Under `bits` a filter reads the same three bytes**, which is twenty-four bits.
#[cfg(feature = "bits")]
pub const PATCH: usize = 24;

/// **The numbers a filter holds**: a patch of the window's own bits, so `PATCH * PATCH * PIXEL`.
pub const FILTER: usize = PATCH * PATCH * PIXEL;

/// **The answers a window can carry**: the thing is the cat, or it is not. Two, because the question is one question and
/// a head of two is the smallest head that can say one thing rather than another.
pub const ANSWERS: usize = 2;

/// **The bits a window of a given side is**: one a level a channel a pixel.
pub fn bits(shape: &[usize]) -> usize {
    shape.iter().product::<usize>() * PIXEL
}

/// **The words a window of a given side is held in**: sixty-four bits each, and the last one is not full.
pub fn words(shape: &[usize]) -> usize {
    bits(shape).div_ceil(64)
}

/// **A window as the model holds it**: the bits, in as few words as they fit, and the side they were read on. Bit `at` is
/// `words[at / 64] >> (at % 64)`, and the order is the order the window is read in: a level a channel a pixel, across the
/// side and then down it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    /// **The extent of each axis, in the order the axes are read**: `[side, side]` for an image, `[samples]` for a sound,
    /// `[rows, cols, frames]` for a film. The last axis moves fastest, which is the order a square window always had.
    pub shape: Vec<usize>,
    pub words: Vec<u64>,
}

impl Window {
    /// An empty window of a side, ready to have its bits set.
    pub fn of(shape: &[usize]) -> Window {
        Window { shape: shape.to_vec(), words: vec![0; words(shape)] }
    }

    /// **A square window**, which is what an image is read on: the same shape on both of its axes.
    pub fn new(side: usize) -> Window {
        Window::of(&[side, side])
    }

    /// The first axis, which for an image is its side.
    pub fn side(&self) -> usize {
        self.shape[0]
    }

    /// **The bit a cell sits at**: the axes in order with the last one fastest, and then the cell's own bits. A window of
    /// one axis has one axis of strides and the same bits a pixel always had, so nothing about an image moves.
    pub fn cell(&self, coord: &[usize], channel: usize, level: usize) -> usize {
        let mut flat = 0usize;
        let mut stride = 1usize;
        for axis in (0..self.shape.len()).rev() {
            flat += coord[axis] * stride;
            stride *= self.shape[axis];
        }
        flat * PIXEL + channel * LEVELS + level
    }

    /// **One bit of the window**: `+1` when it is set and `-1` when it is not. Not `1` and `0`: a zero input contributes
    /// nothing whatever its weight is, so a layer reading `0` cannot tell a dark pixel from a missing one.
    pub fn at(&self, bit: usize) -> f64 {
        if (self.words[bit / 64] >> (bit % 64)) & 1 == 1 { 1.0 } else { -1.0 }
    }

    /// Set one bit, which is what cutting a window out of an image does.
    pub fn set(&mut self, bit: usize) {
        self.words[bit / 64] |= 1 << (bit % 64);
    }

    /// The window as the numbers the first layer reads, in the order they sit.
    pub fn read(&self) -> Vec<f64> {
        (0..bits(&self.shape)).map(|bit| self.at(bit)).collect()
    }
}

/// **One layer of the stack**: a filter a unit, shared across every position of what it reads, and the bias it adds.
#[derive(Clone, Debug)]
pub struct Layer {
    /// One filter a unit, each `PATCH * PATCH * reads` numbers: a patch of what this layer is given.
    pub w: Vec<Vec<f64>>,
    pub b: Vec<f64>,
}

/// **The same model, reading a window, with its first layers shared across the window's positions.** A unit is a filter of
/// `PATCH x PATCH` numbers read at every position its input allows, and a layer's output is the same kind of map one
/// deeper: what a second layer reads is a patch of the first layer's readings. So the pattern a unit carries at depth
/// `d` is `2d + 1` pixels across, and the numbers it costs are the filter's and not the window's - the window's side is
/// free, the depth is not. The head, the eight bits a number, the `GRAIN` a number is written on, the head of two and the
/// price `V` are the arithmetic net's, because it is the same model and only what it reads has changed shape.
#[derive(Clone, Debug)]
pub struct WindowNet {
    pub layers: Vec<Layer>,
    /// One row a unit of the last layer: what that unit says about each answer.
    pub w2: Vec<[f64; ANSWERS]>,
    pub b2: [f64; ANSWERS],
}

impl WindowNet {
    /// **The weights a run starts from**: drawn from the seed, small, and nothing has been learned. Each layer is drawn at
    /// `1/sqrt(its filter)` a number and not at a half: a row of half-sized weights against a map of `+1`s is a reading of
    /// about three, and a `tanh` at three is flat - the unit is at the end of its range before the first lesson.
    pub fn new(units: usize, depth: usize, seed: u64) -> WindowNet {
        let mut layers = Vec::with_capacity(depth.max(1));
        let mut reads = PIXEL;
        for layer in 0..depth.max(1) {
            let width = PATCH * PATCH * reads;
            let spread = 1.0 / (width as f64).sqrt();
            let at = WIN_AT + layer as u64 * LAYER_STRIDE;
            let w: Vec<Vec<f64>> = (0..units)
                .map(|unit| (0..width).map(|index| draw(seed, at + (unit * width + index) as u64) * spread).collect())
                .collect();
            let b: Vec<f64> = (0..units)
                .map(|unit| draw(seed, WIN_B_AT + layer as u64 * LAYER_STRIDE + unit as u64) * 0.1)
                .collect();
            layers.push(Layer { w, b });
            reads = units;
        }
        let w2: Vec<[f64; ANSWERS]> = (0..units)
            .map(|unit| std::array::from_fn(|answer| draw(seed, WIN_W2_AT + (unit * ANSWERS + answer) as u64) * 0.5))
            .collect();
        let b2: [f64; ANSWERS] = std::array::from_fn(|answer| draw(seed, WIN_B2_AT + answer as u64) * 0.1);
        WindowNet { layers, w2, b2 }
    }

    /// **How many pixels across a unit's pattern is at this depth**: `2d + 1` with a three-wide filter, which is what a
    /// second layer buys that a wider window does not - a bigger pattern, at the same cost per position.
    pub fn reach(depth: usize) -> usize {
        2 * depth.max(1) + 1
    }

    /// How many units a layer holds.
    pub fn units(&self) -> usize {
        self.layers.last().map(|layer| layer.b.len()).unwrap_or(0)
    }

    /// How deep the stack is.
    pub fn depth(&self) -> usize {
        self.layers.len()
    }

    /// **How many positions a filter is read at on a map of this side**, on a stride of `step`: every place a patch fits,
    /// or every `step`-th of them. A three-hundred-wide window has ninety-four thousand places, and reading every one of
    /// them costs sixteen times what reading every fourth does - so the stride is a knob and it is printed with the run.
    pub fn places(shape: &[usize], step: usize) -> usize {
        shape.iter().map(|extent| (extent.saturating_sub(PATCH)) / step.max(1) + 1).product()
    }

    /// **Where a place is**, on the same stride.
    pub fn at(shape: &[usize], step: usize, index: usize) -> [usize; 3] {
        let mut coord = [0usize; 3];
        let mut rest = index;
        for axis in (0..shape.len()).rev() {
            let span = (shape[axis].saturating_sub(PATCH)) / step.max(1) + 1;
            coord[axis] = (rest % span) * step;
            rest /= span;
        }
        coord
    }

    /// **One filter read at one place, without building the patch**: the same number `patch` then a dot product gives, and
    /// the allocation is what a window of ninety-four thousand places cannot afford.
    fn dot(map: &[f64], shape: &[usize], channels: usize, coord: &[usize], filter: &[f64]) -> f64 {
        let mut sum = 0.0;
        let mut at = 0;
        let axes = shape.len();
        let mut cell = [0usize; 3];
        for _ in 0..PATCH.pow(axes as u32) {
            let start = WindowNet::offset(shape, coord, &cell[..axes]) * channels;
            for channel in 0..channels {
                sum += filter[at] * map[start + channel];
                at += 1;
            }
            WindowNet::next_cell(&mut cell, axes);
        }
        sum
    }

    /// **How many numbers the model holds**: every filter of every layer, every bias, and the head. The window's side is
    /// not in this number; the depth is.
    pub fn params(&self) -> usize {
        let mut total = 0;
        for layer in &self.layers {
            for row in &layer.w {
                total += row.len();
            }
            total += layer.b.len();
        }
        total + self.units() * ANSWERS + ANSWERS
    }

    /// **What the file that holds them weighs**: the magic, the depth, the width, and one byte a number.
    pub fn bytes(&self) -> usize {
        4 + 2 + self.params()
    }

    /// **One map read out of another**: every place a patch fits, one reading a unit. The map is `side * side * channels`
    /// numbers, in the same order a window is: a channel a pixel, across the side and then down it.
    fn patch(map: &[f64], shape: &[usize], channels: usize, at: usize, step: usize) -> Vec<f64> {
        let coord = WindowNet::at(shape, step, at);
        let axes = shape.len();
        let mut out = Vec::with_capacity(PATCH.pow(axes as u32) * channels);
        let mut cell = [0usize; 3];
        for _ in 0..PATCH.pow(axes as u32) {
            let start = WindowNet::offset(shape, &coord[..axes], &cell[..axes]) * channels;
            out.extend_from_slice(&map[start..start + channels]);
            WindowNet::next_cell(&mut cell, axes);
        }
        out
    }

    /// **The cells of the patch a place reads**, in the order a filter holds them: `PATCH` cells an axis, the last axis
    /// fastest. Two axes is the nine cells an image filter has always had, in the order it had them.
    /// **The cell after this one**, counting like an odometer with the last axis fastest: no division, which is what the
    /// inner loop of a lesson is made of. The first cell is all zeros, so a walk starts there and steps `total` times.
    fn next_cell(cell: &mut [usize; 3], axes: usize) {
        for axis in (0..axes).rev() {
            cell[axis] += 1;
            if cell[axis] < PATCH {
                return;
            }
            cell[axis] = 0;
        }
    }

    /// **Where a cell of the patch sits in the map**: the same mixed radix a window uses, the last axis fastest.
    fn offset(shape: &[usize], coord: &[usize], cell: &[usize]) -> usize {
        // **One axis and two axes are the cases every run in this tree uses**, and they are written out because the inner
        // loop of a lesson calls this millions of times: the general form below is the same arithmetic, a loop deep.
        match shape.len() {
            1 => coord[0] + cell[0],
            2 => (coord[0] + cell[0]) * shape[1] + coord[1] + cell[1],
            axes => {
                let mut flat = 0usize;
                let mut stride = 1usize;
                for axis in (0..axes).rev() {
                    flat += (coord[axis] + cell[axis]) * stride;
                    stride *= shape[axis];
                }
                flat
            }
        }
    }

    /// **Every map the stack makes, and the places it kept**: the window as the first map, then a map a layer, and for the
    /// last layer the position each unit read its largest reading at, which is the reading the answer came from.
    pub fn maps(&self, window: &Window, step: usize) -> (Vec<Vec<f64>>, Vec<usize>) {
        let mut map: Vec<f64> = window.read();
        let mut shape = window.shape.clone();
        let mut channels = PIXEL;
        let mut stack = vec![map.clone()];
        for layer in &self.layers {
            let places = WindowNet::places(&shape, step);
            let coords: Vec<[usize; 3]> = (0..places).map(|at| WindowNet::at(&shape, step, at)).collect();
            let mut next = vec![0.0; places * layer.b.len()];
            for (unit, row) in layer.w.iter().enumerate() {
                for (at, coord) in coords.iter().enumerate() {
                    let sum = layer.b[unit] + WindowNet::dot(&map, &shape, channels, &coord[..shape.len()], row);
                    next[at * layer.b.len() + unit] = sum.tanh();
                }
            }
            map = next;
            for extent in shape.iter_mut() {
                *extent = (extent.saturating_sub(PATCH)) / step.max(1) + 1;
            }
            channels = layer.b.len();
            stack.push(map.clone());
        }
        // **The place each unit read largest**, which is the place the answer came from and the only place the lesson
        // moves a filter at.
        let units = self.units().max(1);
        let places = map.len() / units;
        let where_ = (0..units)
            .map(|unit| {
                let mut best = f64::NEG_INFINITY;
                let mut at_best = 0usize;
                for at in 0..places {
                    let value = map[at * units + unit];
                    if value > best {
                        best = value;
                        at_best = at;
                    }
                }
                at_best
            })
            .collect();
        (stack, where_)
    }

    /// **The hidden layer: the largest reading of each unit of the last layer, over the window.** The largest and not the
    /// mean: the mean of a detector over every position of a window is nearly the same number whatever the window holds,
    /// which was measured - a mean-pooled stack answered 0.0990 where the largest-reading one answered 0.5102 - so the
    /// pooling is the largest and the lesson goes to the place that won.
    pub fn hidden(&self, window: &Window) -> Vec<f64> {
        self.hidden_on(window, 1)
    }

    /// The hidden layer on a stride over the positions.
    pub fn hidden_on(&self, window: &Window, step: usize) -> Vec<f64> {
        let (stack, where_) = self.maps(window, step);
        let last = stack.last().expect("a stack");
        let units = self.units().max(1);
        (0..units).map(|unit| last[where_[unit] * units + unit]).collect()
    }

    /// What the head says about the two answers, read off a hidden layer the caller already has.
    pub fn scores(&self, h: &[f64]) -> [f64; ANSWERS] {
        let mut out = self.b2;
        for (unit, row) in self.w2.iter().enumerate() {
            for (answer, value) in out.iter_mut().enumerate() {
                *value += row[answer] * h[unit];
            }
        }
        out
    }

    /// **The two answers as shares**: the softmax over the head.
    pub fn shares(scores: &[f64; ANSWERS]) -> [f64; ANSWERS] {
        let largest = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut out = [0.0; ANSWERS];
        let mut total = 0.0;
        for (at, score) in scores.iter().enumerate() {
            out[at] = (score - largest).exp();
            total += out[at];
        }
        if total > 0.0 {
            for value in out.iter_mut() {
                *value /= total;
            }
        } else {
            out = [1.0 / ANSWERS as f64; ANSWERS];
        }
        out
    }

    /// **The answer the model gives a window.** A tie goes to the answer that is not the cat: a model with nothing to say
    /// has not found the cat, and a coin that says it has is a coin that is right half the time by luck.
    pub fn guess(&self, window: &Window) -> usize {
        self.guess_on(window, 1)
    }

    /// The answer on a stride over the positions.
    pub fn guess_on(&self, window: &Window, step: usize) -> usize {
        let scores = self.scores(&self.hidden_on(window, step));
        usize::from(scores[1] > scores[0])
    }

    /// **The two answers' shares for one window**, which is what a price is read off.
    pub fn share_of(&self, window: &Window) -> [f64; ANSWERS] {
        self.share_on(window, 1)
    }

    /// The two answers' shares on a stride over the positions.
    pub fn share_on(&self, window: &Window, step: usize) -> [f64; ANSWERS] {
        WindowNet::shares(&self.scores(&self.hidden_on(window, step)))
    }

    /// **Learning**: the answer that was right is raised by the share it did not hold and the other is lowered by the
    /// share it did, which is the rule the arithmetic net's `learn` applies to the moves, carried back through the stack.
    /// The gradient enters each layer at the place the layer above read and leaves it through the slope of the `tanh`
    /// there, so a deeper stack is the same rule applied once more and not a second rule.
    pub fn learn(&mut self, window: &Window, answer: usize, rate: f64) -> f64 {
        self.learn_on(window, answer, rate, 1)
    }

    /// Learning on a stride over the positions.
    pub fn learn_on(&mut self, window: &Window, answer: usize, rate: f64, stride: usize) -> f64 {
        let (stack, where_) = self.maps(window, stride);
        let units = self.units();
        let h: Vec<f64> = self.hidden_on(window, stride);
        let p = WindowNet::shares(&self.scores(&h));
        let mut d = [0.0; ANSWERS];
        for (at, value) in d.iter_mut().enumerate() {
            *value = p[at] - if at == answer { 1.0 } else { 0.0 };
        }
        let mut back = vec![0.0; units];
        for (unit, value) in back.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (at, blame) in d.iter().enumerate() {
                sum += blame * self.w2[unit][at];
            }
            *value = sum * (1.0 - h[unit] * h[unit]);
        }
        let mut moved = 0.0;
        for (unit, row) in self.w2.iter_mut().enumerate() {
            for (at, value) in row.iter_mut().enumerate() {
                let step = rate * d[at] * h[unit];
                *value -= step;
                moved += step.abs();
            }
        }
        for (at, value) in self.b2.iter_mut().enumerate() {
            let step = rate * d[at];
            *value -= step;
            moved += step.abs();
        }
        // **The blame, layer by layer, from the top down**: what each map is blamed for, at the places the layer above
        // read it. The top layer's blame starts at the places the head pooled.
        let mut blame: Vec<f64> = {
            let mut map = vec![0.0; stack.last().map(|last| last.len()).unwrap_or(0)];
            for unit in 0..units {
                map[where_[unit] * units + unit] = back[unit];
            }
            map
        };
        for depth in (0..self.layers.len()).rev() {
            let below = &stack[depth];
            let below_shape = {
                let mut shape = window.shape.clone();
                for _ in 0..depth {
                    for extent in shape.iter_mut() {
                        *extent = (extent.saturating_sub(PATCH)) / stride.max(1) + 1;
                    }
                }
                shape
            };
            let below_channels = if depth == 0 { PIXEL } else { self.layers[depth - 1].b.len() };
            let layer = &mut self.layers[depth];
            let mut pass = vec![0.0; below.len()];
            let places = WindowNet::places(&below_shape, stride);
            for unit in 0..layer.b.len() {
                let mut at_best: Option<usize> = None;
                for at in 0..places {
                    let value = blame[at * layer.b.len() + unit];
                    if value != 0.0 {
                        at_best = Some(at);
                        break;
                    }
                }
                let Some(at) = at_best else { continue };
                let patch = WindowNet::patch(below, &below_shape, below_channels, at, stride);
                let delta = blame[at * layer.b.len() + unit];
                for (index, value) in layer.w[unit].iter_mut().enumerate() {
                    let step = rate * delta * patch[index];
                    *value -= step;
                    moved += step.abs();
                }
                let step = rate * delta;
                layer.b[unit] -= step;
                moved += step.abs();
                // What the layer below is blamed for, at the places this patch read it.
                let coord = WindowNet::at(&below_shape, stride, at);
                let below_axes = below_shape.len();
                let mut cell = [0usize; 3];
                for cell_at in 0..PATCH.pow(below_axes as u32) {
                    let index = WindowNet::offset(&below_shape, &coord[..below_axes], &cell[..below_axes]) * below_channels;
                    WindowNet::next_cell(&mut cell, below_axes);
                    for channel in 0..below_channels {
                        let slope = 1.0 - below[index + channel] * below[index + channel];
                        pass[index + channel] += delta * layer.w[unit][cell_at * below_channels + channel] * slope;
                    }
                }
            }
            blame = pass;
        }
        moved
    }

    /// **The model the file would hold**: every number moved to the byte it would be written as, and how many numbers
    /// moved. A run that scores its own `f64` weights and prices them at eight bits a number is pricing a model it does
    /// not carry.
    pub fn quantise(&mut self) -> usize {
        let mut moved = 0usize;
        let mut place = |value: &mut f64| {
            let byte = from_byte(as_byte(*value));
            if byte != *value {
                moved += 1;
                *value = byte;
            }
        };
        for layer in self.layers.iter_mut() {
            for row in layer.w.iter_mut() {
                for value in row.iter_mut() {
                    place(value);
                }
            }
            for value in layer.b.iter_mut() {
                place(value);
            }
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                place(value);
            }
        }
        for value in self.b2.iter_mut() {
            place(value);
        }
        moved
    }

    /// **How big the model is, as one number**: the root of the sum of the squares of every number it holds.
    pub fn norm(&self) -> f64 {
        let mut total = 0.0;
        for layer in &self.layers {
            for row in &layer.w {
                for value in row {
                    total += value * value;
                }
            }
            for value in &layer.b {
                total += value * value;
            }
        }
        for row in &self.w2 {
            for value in row {
                total += value * value;
            }
        }
        for value in &self.b2 {
            total += value * value;
        }
        total.sqrt()
    }
}

/// **The pyramid: the same filter read at four sizes of the same view.** Each level is the same square of the world at
/// half the resolution of the one above it, so the coarsest level holds the whole frame in a handful of pixels and says
/// where, and the finer ones add what in detail. The filter is one object: the levels share it, so `V` grows with the
/// number of levels and not with the size of the picture, and a level costs work and not bytes.
#[derive(Clone, Debug)]
pub struct PyramidNet {
    /// The one filter a unit carries, read at every level.
    pub layer: Layer,
    pub w2: Vec<[f64; ANSWERS]>,
    pub b2: [f64; ANSWERS],
    pub levels: usize,
}

impl PyramidNet {
    /// **The weights a run starts from**, drawn at `1/sqrt(filter)` so a unit starts on the slope of its `tanh`.
    pub fn new(units: usize, levels: usize, seed: u64) -> PyramidNet {
        let spread = 1.0 / (FILTER as f64).sqrt();
        let w: Vec<Vec<f64>> = (0..units)
            .map(|unit| (0..FILTER).map(|index| draw(seed, PYR_AT + (unit * FILTER + index) as u64) * spread).collect())
            .collect();
        let b: Vec<f64> = (0..units).map(|unit| draw(seed, PYR_B_AT + unit as u64) * 0.1).collect();
        let w2: Vec<[f64; ANSWERS]> = (0..levels * units)
            .map(|row| std::array::from_fn(|answer| draw(seed, PYR_W2_AT + (row * ANSWERS + answer) as u64) * 0.5))
            .collect();
        let b2: [f64; ANSWERS] = std::array::from_fn(|answer| draw(seed, PYR_B2_AT + answer as u64) * 0.1);
        PyramidNet { layer: Layer { w, b }, w2, b2, levels }
    }

    pub fn units(&self) -> usize {
        self.layer.b.len()
    }

    /// **What the model costs**: the filter once, its bias once, and the head one row a unit a level.
    pub fn params(&self) -> usize {
        self.units() * FILTER + self.units() + self.levels * self.units() * ANSWERS + ANSWERS
    }

    pub fn bytes(&self) -> usize {
        4 + 2 + self.params()
    }

    /// **One level's readings, and the place each unit read largest at**: the same rule as one window's, applied to a
    /// window of another size, which is all a level is.
    fn level(&self, window: &Window) -> (Vec<f64>, Vec<usize>) {
        let places = WindowNet::places(&window.shape, 1);
        let map = window.read();
        let mut out = vec![0.0; self.units()];
        let mut where_ = vec![0usize; self.units()];
        for (unit, row) in self.layer.w.iter().enumerate() {
            let mut best = f64::NEG_INFINITY;
            let mut at_best = 0usize;
            for at in 0..places {
                let coord = WindowNet::at(&window.shape, 1, at);
                let sum = self.layer.b[unit] + WindowNet::dot(&map, &window.shape, PIXEL, &coord[..window.shape.len()], row);
                if sum > best {
                    best = sum;
                    at_best = at;
                }
            }
            out[unit] = best.tanh();
            where_[unit] = at_best;
        }
        (out, where_)
    }

    /// **Every level's readings, coarse to fine**: the head reads them together, so the finest level's detail and the
    /// coarsest level's place are one answer.
    pub fn hidden(&self, windows: &[Window]) -> (Vec<f64>, Vec<Vec<usize>>) {
        let mut all = Vec::with_capacity(self.levels * self.units());
        let mut places = Vec::with_capacity(windows.len());
        for window in windows.iter().take(self.levels) {
            let (h, where_) = self.level(window);
            all.extend(h);
            places.push(where_);
        }
        (all, places)
    }

    pub fn scores(&self, h: &[f64]) -> [f64; ANSWERS] {
        let mut out = self.b2;
        for (unit, row) in self.w2.iter().enumerate() {
            if unit >= h.len() {
                break;
            }
            for (answer, value) in out.iter_mut().enumerate() {
                *value += row[answer] * h[unit];
            }
        }
        out
    }

    pub fn guess(&self, windows: &[Window]) -> usize {
        let (h, _) = self.hidden(windows);
        let scores = self.scores(&h);
        usize::from(scores[1] > scores[0])
    }

    pub fn share_of(&self, windows: &[Window]) -> [f64; ANSWERS] {
        let (h, _) = self.hidden(windows);
        WindowNet::shares(&self.scores(&h))
    }

    /// **Learning**: the same rule as one window's, once a level, because every level is the same filter reading a
    /// different size of the same view and the lesson has to reach the filter through all of them.
    pub fn learn(&mut self, windows: &[Window], answer: usize, rate: f64) -> f64 {
        let (h, places) = self.hidden(windows);
        let p = WindowNet::shares(&self.scores(&h));
        let mut d = [0.0; ANSWERS];
        for (at, value) in d.iter_mut().enumerate() {
            *value = p[at] - if at == answer { 1.0 } else { 0.0 };
        }
        let mut moved = 0.0;
        for (unit, row) in self.w2.iter_mut().enumerate() {
            if unit >= h.len() {
                break;
            }
            for (at, value) in row.iter_mut().enumerate() {
                let step = rate * d[at] * h[unit];
                *value -= step;
                moved += step.abs();
            }
        }
        for (at, value) in self.b2.iter_mut().enumerate() {
            let step = rate * d[at];
            *value -= step;
            moved += step.abs();
        }
        for (level, window) in windows.iter().take(self.levels).enumerate() {
            let map = window.read();
            for unit in 0..self.units() {
                let mut back = 0.0;
                for (at, blame) in d.iter().enumerate() {
                    back += blame * self.w2[level * self.units() + unit][at];
                }
                let slope = 1.0 - h[level * self.units() + unit] * h[level * self.units() + unit];
                let delta = back * slope;
                let at = places[level][unit];
                let patch = WindowNet::patch(&map, &window.shape, PIXEL, at, 1);
                for (index, value) in self.layer.w[unit].iter_mut().enumerate() {
                    let step = rate * delta * patch[index];
                    *value -= step;
                    moved += step.abs();
                }
                let step = rate * delta;
                self.layer.b[unit] -= step;
                moved += step.abs();
            }
        }
        moved
    }

    pub fn quantise(&mut self) -> usize {
        let mut moved = 0usize;
        let mut place = |value: &mut f64| {
            let byte = from_byte(as_byte(*value));
            if byte != *value {
                moved += 1;
                *value = byte;
            }
        };
        for row in self.layer.w.iter_mut() {
            for value in row.iter_mut() {
                place(value);
            }
        }
        for value in self.layer.b.iter_mut() {
            place(value);
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                place(value);
            }
        }
        for value in self.b2.iter_mut() {
            place(value);
        }
        moved
    }

    pub fn norm(&self) -> f64 {
        let mut total = 0.0;
        for row in &self.layer.w {
            for value in row {
                total += value * value;
            }
        }
        for value in &self.layer.b {
            total += value * value;
        }
        for row in &self.w2 {
            for value in row {
                total += value * value;
            }
        }
        for value in &self.b2 {
            total += value * value;
        }
        total.sqrt()
    }
}
/// **The numbers a painter's filter reads beside a point's bits**: where the point is, as two numbers, because a filter
/// shared across every position cannot tell the middle of a picture from its corner and answers with the average of both.
pub const POSITION: usize = 2;

/// **What a filter holds when it reads this many axes**: `PATCH` cells an axis, each cell its own bits. The place of a
/// cell is not one of them: it was read here as a number an axis and it never moved a held-out price, so it came out and
/// the filter is eighteen numbers on one axis and fifty-four on two.
pub fn pfilter(axes: usize) -> usize {
    PATCH.pow(axes as u32) * PIXEL
}

/// **Where a window sits in the picture**: the picture's extent, so a point's place can be read as a number between `-1`
/// and `1`. A place and not a learned code: the decoder knows it from the order it is painting in, so nothing has to be
/// stored to carry it, and it is a number the filter can multiply by a weight rather than a table it would have to hold.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub shape: [usize; 3],
    pub axes: usize,
    /// The pixel being answered, which is the one place the head can read even after the pooling has taken the largest
    /// reading and thrown away where it came from.
    pub here: [usize; 3],
}

impl Place {
    /// Where a point sits on one axis, from `-1` at the near end to `1` at the far one.
    pub fn pos(&self, axis: usize, at: usize) -> f64 {
        let extent = self.shape[axis];
        if extent <= 1 { 0.0 } else { at as f64 / (extent - 1) as f64 * 2.0 - 1.0 }
    }
}

/// **The painter: the same filter, a head of six bits instead of two answers.** A window goes in and the next pixel's bits
/// come out, one score a bit, and a bit is a coin with the model's own rate - so an answer that comes next can be painted
/// and the painting can be the window for the pixel after it. The filter, the eight bits a number and the `GRAIN` are the
/// same model's; what changed is that the head says six things that are each true or false rather than one of two.
#[derive(Clone, Debug)]
pub struct Painter {
    /// How many axes this painter reads: one for a sound, two for an image, three for a film.
    pub axes: usize,
    pub w1: Vec<Vec<f64>>,
    pub b1: Vec<f64>,
    /// One row a unit, a score for each of the pixel's bits.
    pub w2: Vec<[f64; PIXEL]>,
    pub b2: [f64; PIXEL],
    /// **Where the pixel is**, two numbers a bit: the pooling takes the largest reading of each filter and throws away
    /// which place it came from, so the place reaches the head here or not at all.
    pub wpos: [[f64; POSITION]; PIXEL],
}

impl Painter {
    pub fn new(units: usize, seed: u64, axes: usize) -> Painter {
        let width = pfilter(axes);
        let spread = 1.0 / (width as f64).sqrt();
        let w1: Vec<Vec<f64>> = (0..units)
            .map(|unit| (0..width).map(|index| draw(seed, PAINT_AT + (unit * width + index) as u64) * spread).collect())
            .collect();
        let b1: Vec<f64> = (0..units).map(|unit| draw(seed, PAINT_B_AT + unit as u64) * 0.1).collect();
        let w2: Vec<[f64; PIXEL]> = (0..units)
            .map(|unit| std::array::from_fn(|bit| draw(seed, PAINT_W2_AT + (unit * PIXEL + bit) as u64) * 0.5))
            .collect();
        let b2: [f64; PIXEL] = std::array::from_fn(|bit| draw(seed, PAINT_B2_AT + bit as u64) * 0.1);
        let wpos: [[f64; POSITION]; PIXEL] = std::array::from_fn(|bit| {
            std::array::from_fn(|place| draw(seed, PAINT_WPOS_AT + (bit * POSITION + place) as u64) * 0.1)
        });
        Painter { axes, w1, b1, w2, b2, wpos }
    }

    pub fn units(&self) -> usize {
        self.b1.len()
    }

    pub fn params(&self) -> usize {
        self.units() * pfilter(self.axes) + self.units() + self.units() * PIXEL + PIXEL + PIXEL * POSITION
    }

    pub fn bytes(&self) -> usize {
        4 + 2 + self.params()
    }

    /// **What the filter reads at one place**: the patch's bits, cell by cell. The place of a cell is not read here: a
    /// coordinate over the whole picture said a fifth of a percent of its range and bought no held-out price on either
    /// task, so the filter carries the bits and nothing else.
    fn place(window: &Window, coord: &[usize]) -> Vec<f64> {
        let axes = window.shape.len();
        let mut out = Vec::with_capacity(pfilter(axes));
        let mut cell = [0usize; 3];
        for _ in 0..PATCH.pow(axes as u32) {
            let mut point = [0usize; 3];
            for (axis, value) in point.iter_mut().enumerate().take(axes) {
                *value = coord[axis] + cell[axis];
            }
            let start = window.cell(&point[..axes], 0, 0);
            for channel in 0..PIXEL {
                out.push(window.at(start + channel));
            }
            WindowNet::next_cell(&mut cell, axes);
        }
        out
    }

    /// **The largest reading of each unit** over the window, which is the same pooling the cat model uses.
    fn hidden(&self, window: &Window) -> (Vec<f64>, Vec<usize>) {
        let places = WindowNet::places(&window.shape, 1);
        let mut out = vec![0.0; self.units()];
        let mut where_ = vec![0usize; self.units()];
        for (unit, row) in self.w1.iter().enumerate() {
            let mut best = f64::NEG_INFINITY;
            let mut at_best = 0usize;
            for place in 0..places {
                let coord = WindowNet::at(&window.shape, 1, place);
                let values = Painter::place(window, &coord[..window.shape.len()]);
                let mut sum = self.b1[unit];
                for (index, value) in values.iter().enumerate() {
                    sum += row[index] * value;
                }
                if sum > best {
                    best = sum;
                    at_best = place;
                }
            }
            out[unit] = best.tanh();
            where_[unit] = at_best;
        }
        (out, where_)
    }

    /// The six scores a window gives the pixel after it.
    pub fn scores(&self, window: &Window, at: &Place) -> [f64; PIXEL] {
        let (h, _) = self.hidden(window);
        let mut out = self.b2;
        for (unit, row) in self.w2.iter().enumerate() {
            for (bit, value) in out.iter_mut().enumerate() {
                *value += row[bit] * h[unit];
            }
        }
        for (bit, value) in out.iter_mut().enumerate() {
            for axis in 0..self.axes {
                *value += self.wpos[bit][axis] * at.pos(axis, at.here[axis]);
            }
        }
        out
    }

    /// **The chance each bit is set**, which is what a price is read off.
    pub fn chances(scores: &[f64; PIXEL]) -> [f64; PIXEL] {
        let mut out = [0.0; PIXEL];
        for (at, score) in scores.iter().enumerate() {
            out[at] = 1.0 / (1.0 + (-score).exp());
        }
        out
    }

    /// **The bits the model would set**, which is the pixel it would paint.
    pub fn paint(&self, window: &Window, at: &Place) -> [u8; PIXEL] {
        let scores = self.scores(window, at);
        let mut out = [0u8; PIXEL];
        for (at, score) in scores.iter().enumerate() {
            out[at] = u8::from(*score > 0.0);
        }
        out
    }

    /// **Learning**: each bit is a coin and the step is the difference between the coin and the bit that was there, which
    /// is the same rule the cat model's two answers are moved by, once a bit.
    pub fn learn(&mut self, window: &Window, target: [u8; PIXEL], rate: f64, at: &Place) -> f64 {
        let (h, where_) = self.hidden(window);
        let p = Painter::chances(&self.scores(window, at));
        let mut d = [0.0; PIXEL];
        for (at, value) in d.iter_mut().enumerate() {
            *value = p[at] - target[at] as f64;
        }
        let mut moved = 0.0;
        for (unit, row) in self.w2.iter_mut().enumerate() {
            for (bit, value) in row.iter_mut().enumerate() {
                let step = rate * d[bit] * h[unit];
                *value -= step;
                moved += step.abs();
            }
        }
        for (bit, value) in self.b2.iter_mut().enumerate() {
            let step = rate * d[bit];
            *value -= step;
            moved += step.abs();
        }

        for (bit, row) in self.wpos.iter_mut().enumerate() {
            for axis in 0..self.axes {
                let step = rate * d[bit] * at.pos(axis, at.here[axis]);
                row[axis] -= step;
                moved += step.abs();
            }
        }
        for (unit, row) in self.w1.iter_mut().enumerate() {
            let mut back = 0.0;
            for (bit, blame) in d.iter().enumerate() {
                back += blame * self.w2[unit][bit];
            }
            let delta = back * (1.0 - h[unit] * h[unit]);
            let coord = WindowNet::at(&window.shape, 1, where_[unit]);
            let patch = Painter::place(window, &coord[..window.shape.len()]);
            for (index, value) in row.iter_mut().enumerate() {
                let step = rate * delta * patch[index];
                *value -= step;
                moved += step.abs();
            }
            let step = rate * delta;
            self.b1[unit] -= step;
            moved += step.abs();
        }
        moved
    }

    pub fn quantise(&mut self) -> usize {
        let mut moved = 0usize;
        let mut place = |value: &mut f64| {
            let byte = from_byte(as_byte(*value));
            if byte != *value {
                moved += 1;
                *value = byte;
            }
        };
        for row in self.w1.iter_mut() {
            for value in row.iter_mut() {
                place(value);
            }
        }
        for value in self.b1.iter_mut() {
            place(value);
        }
        for row in self.w2.iter_mut() {
            for value in row.iter_mut() {
                place(value);
            }
        }
        for value in self.b2.iter_mut() {
            place(value);
        }
        for row in self.wpos.iter_mut() {
            for value in row.iter_mut() {
                place(value);
            }
        }
        moved
    }
}

impl Painter {
    /// **The map: a reading a place, kept where it was read.** The head reads every place with the same `1x1` weights, so
    /// the model pays for the channels and not for the window's area, and the place a reading came from is not thrown
    /// away before the answer is taken - which is what the pooling did.
    pub fn maps(&self, window: &Window) -> Vec<Vec<f64>> {
        let places = WindowNet::places(&window.shape, 1);
        let mut out = Vec::with_capacity(places);
        for place in 0..places {
            let coord = WindowNet::at(&window.shape, 1, place);
            let values = Painter::place(window, &coord[..window.shape.len()]);
            let mut row = vec![0.0; self.units()];
            for (unit, filter) in self.w1.iter().enumerate() {
                let mut sum = self.b1[unit];
                for (index, value) in values.iter().enumerate() {
                    sum += filter[index] * value;
                }
                row[unit] = sum.tanh();
            }
            out.push(row);
        }
        out
    }

    /// **What the head says at one place**, with the place's own coordinates beside the channels.
    pub fn scores_at(&self, h: &[f64], at: &Place) -> [f64; PIXEL] {
        let mut out = self.b2;
        for (unit, row_of) in self.w2.iter().enumerate() {
            for (bit, value) in out.iter_mut().enumerate() {
                *value += row_of[bit] * h[unit];
            }
        }
        for (bit, value) in out.iter_mut().enumerate() {
            // **The place term is summed in a local and added once**, which is the rounding the single expression
            // `wpos[0] * row + wpos[1] * col` had. Adding each axis straight onto the score rounds once an axis, and this
            // model turns a difference of 1e-16 into a tenth of a bit over one lesson: the taught price moved from
            // 3.7245 to 3.8671 when it was written the other way. The order of the additions is part of the model.
            let mut place = 0.0;
            for axis in 0..self.axes {
                place += self.wpos[bit][axis] * at.pos(axis, at.here[axis]);
            }
            *value += place;
        }
        out
    }

    /// **Learning on the whole map**: every place answers the pixel after it, so one window is as many answers as it has
    /// places and the head is trained on all of them at once. The filter is moved by the blame that comes back through
    /// every place, which is what a `1x1` head over a map costs.
    pub fn learn_map(&mut self, window: &Window, targets: &[[u8; PIXEL]], at: &Place, rate: f64) -> f64 {
        let map = self.maps(window);
        let places = map.len();
        let mut moved = 0.0;
        let mut blame = vec![vec![0.0f64; self.units()]; places];
        for place in 0..places {
            let coord = WindowNet::at(&window.shape, 1, place);
            let (row, col) = (coord[0] + window.side() / 2 + 1, coord[1] + window.side() / 2 + 1);
            let _ = (row, col);
            let h = &map[place];
            let scores = self.scores_at(h, at);
            let p = Painter::chances(&scores);
            let mut d = [0.0; PIXEL];
            for (bit, value) in d.iter_mut().enumerate() {
                *value = p[bit] - targets[place][bit] as f64;
            }
            for (unit, row_of) in self.w2.iter_mut().enumerate() {
                for (bit, value) in row_of.iter_mut().enumerate() {
                    let step = rate * d[bit] * h[unit];
                    *value -= step;
                    moved += step.abs();
                }
            }
            for (bit, value) in self.b2.iter_mut().enumerate() {
                let step = rate * d[bit];
                *value -= step;
                moved += step.abs();
            }
            for (unit, value) in blame[place].iter_mut().enumerate() {
                let mut sum = 0.0;
                for (bit, want) in d.iter().enumerate() {
                    sum += want * self.w2[unit][bit];
                }
                *value = sum * (1.0 - h[unit] * h[unit]);
            }
        }
        // The filter, moved by the blame every place carried back.
        for (place, coord) in (0..places).map(|place| (place, WindowNet::at(&window.shape, 1, place))) {
            let values = Painter::place(window, &coord[..window.shape.len()]);
            for (unit, filter) in self.w1.iter_mut().enumerate() {
                let delta = blame[place][unit];
                if delta == 0.0 {
                    continue;
                }
                for (index, value) in filter.iter_mut().enumerate() {
                    let step = rate * delta * values[index];
                    *value -= step;
                    moved += step.abs();
                }
                let step = rate * delta;
                self.b1[unit] -= step;
                moved += step.abs();
            }
        }
        moved
    }
}

#[cfg(test)]
mod keyed {
    use super::{Painter, PyramidNet, WindowNet};

    /// **A shape change keeps the numbers that are still there.** The draw is at the parameter's address, so a filter is
    /// the same filter in a narrow stack and a wide one, and a head row is the same row when the layer under it grew. On a
    /// stream it is not: the row before it changed length, and every draw after that moves - which is why two runs on one
    /// seed were not comparable once a shape changed.
    #[test]
    fn a_shape_change_keeps_the_numbers_it_kept() {
        let seed = 0x5eedu64;
        let shared = |one: &[f64], two: &[f64]| -> (usize, usize) {
            let n = one.len().min(two.len());
            ((0..n).filter(|index| one[*index] == two[*index]).count(), n)
        };
        let (mut same, mut all) = (0usize, 0usize);
        let mut add = |(agreed, n): (usize, usize)| {
            same += agreed;
            all += n;
        };

        // The window's head is drawn after every layer, so a wider stack used to move every number in it. Its scale is a
        // half and not the filter's, so the number that is at the same address is the same number and not only the same
        // draw: a filter's own numbers are the same draw at a scale its width sets, and the scale is what moves with it.
        let (narrow, wide) = (WindowNet::new(2, 2, seed), WindowNet::new(4, 2, seed));
        add(shared(&narrow.w2[0], &wide.w2[0]));
        add(shared(&narrow.b2, &wide.b2));
        add((usize::from(narrow.layers[1].b[0] == wide.layers[1].b[0]), 1));

        // The pyramid's head is drawn after the filter, so a wider filter used to move every head row with it.
        let (few, many) = (PyramidNet::new(2, 2, seed), PyramidNet::new(4, 2, seed));
        add(shared(&few.w2[0], &many.w2[0]));

        // The painter's head is drawn after a filter whose width is the axis count.
        let (flat, deep) = (Painter::new(2, seed, 2), Painter::new(2, seed, 3));
        add(shared(&flat.w2[0], &deep.w2[0]));

        assert!(all > 0, "there is a number to compare");
        assert_eq!(same, all, "{} of {all} numbers moved with the shape", all - same);
    }
}
