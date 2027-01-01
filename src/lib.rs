//! **A model whose shape is a state, and a search that flips one bit of it at a time.**
//!
//! The state is a `u64`. It encodes the model's **wiring** and nothing else: for each of the eight output bits of a byte,
//! which bits of the byte before it that output reads. Bit `o * 8 + k` is set when output `o` reads context bit `k`, so
//! the word carries sixty-four connections and no counts - a state that stored a distribution would be a counter wearing
//! a shape's name, and the counter is what this tree is not.
//!
//! A **move** flips exactly one of those sixty-four bits. `legal` says which flips are allowed: an output that reads
//! nothing has no law, and a context bit that nothing reads is a wire hanging in the air. Both are refused, so every
//! state the search can reach is a wiring that describes a model.
//!
//! The **price** is the one number the tree is judged on: `J = H·N + 8·V`, with `H` the bits a position the wired law
//! costs on the text, `N` the positions it was measured on, and `V` the law's store in bytes - one bit an entry, over the
//! `2^reads` patterns each output's table carries.

/// The bits in a symbol. The corpus is read as bytes, and a byte is eight positions of the law.
pub const BITS: usize = 8;

/// **A wiring: which of the previous byte's bits each output reads.** Bit `o * BITS + k` is output `o` reading context
/// bit `k`. Nothing else is in the word, so a state and a model are the same object and a flip is a change to the model.
pub type State = u64;

/// The context bits output `o` reads, lowest first.
pub fn reads(state: State, output: usize) -> Vec<usize> {
    (0..BITS).filter(|k| state >> (output * BITS + k) & 1 == 1).collect()
}

/// **The bits a flip may move, and the rule that refuses the rest.** An output with no read has no law, and a context bit
/// no output reads is a wire that goes nowhere: both are states the search is not allowed to visit, so the rule is a
/// filter on the moves and not a penalty inside the price.
pub fn legal(state: State) -> Vec<u8> {
    let mut out = Vec::new();
    for bit in 0..(BITS * BITS) as u8 {
        let next = state ^ (1u64 << bit);
        if wired(next) {
            out.push(bit);
        }
    }
    out
}

/// **Whether every output reads something and every context bit is read.** The two conditions `legal` enforces, in one
/// place so a state reached by a flip is judged by the same rule as the state it came from.
pub fn wired(state: State) -> bool {
    let mut read = [false; BITS];
    for output in 0..BITS {
        let mut any = false;
        for (k, seen) in read.iter_mut().enumerate() {
            if state >> (output * BITS + k) & 1 == 1 {
                any = true;
                *seen = true;
            }
        }
        if !any {
            return false;
        }
    }
    read.iter().all(|held| *held)
}

/// The entry a context falls on: the pattern of the bits the output reads, packed low bit first.
pub fn key(context: u8, reads: &[usize]) -> usize {
    let mut key = 0usize;
    for (slot, k) in reads.iter().enumerate() {
        key |= (((context >> k) & 1) as usize) << slot;
    }
    key
}

/// **The law a state describes, fitted on the text by majority.** One table an output, `2^reads` entries of one bit: the
/// bit the output takes when it sees that pattern. This is a fit and not a count table - what is kept is the decision,
/// and the votes it came from are thrown away.
pub struct Law {
    pub tables: Vec<Vec<u8>>,
    pub reads: Vec<Vec<usize>>,
}

impl Law {
    pub fn fit(state: State, text: &[u8]) -> Law {
        let reads: Vec<Vec<usize>> = (0..BITS).map(|output| reads(state, output)).collect();
        let mut tables: Vec<Vec<u8>> = reads
            .iter()
            .map(|held| vec![0u8; 1usize << held.len()])
            .collect();
        let mut votes: Vec<Vec<(u32, u32)>> = reads
            .iter()
            .map(|held| vec![(0u32, 0u32); 1usize << held.len()])
            .collect();
        for at in 1..text.len() {
            let context = text[at - 1];
            let next = text[at];
            for output in 0..BITS {
                let key = key(context, &reads[output]);
                if (next >> output) & 1 == 1 {
                    votes[output][key].1 += 1;
                } else {
                    votes[output][key].0 += 1;
                }
            }
        }
        for output in 0..BITS {
            for (entry, (zeros, ones)) in votes[output].iter().enumerate() {
                tables[output][entry] = u8::from(ones > zeros);
            }
        }
        Law { tables, reads }
    }

    /// The bit the law gives for a context.
    pub fn step(&self, context: u8, output: usize) -> u8 {
        self.tables[output][key(context, &self.reads[output])]
    }

    /// The whole byte the law gives for a context.
    pub fn predict(&self, context: u8) -> u8 {
        let mut out = 0u8;
        for output in 0..BITS {
            out |= self.step(context, output) << output;
        }
        out
    }

    /// **`V`, the store in bytes.** One bit an entry, and the entries are the tables the law is: `sum 2^reads` bits,
    /// rounded up to bytes because a byte is what the model ships as.
    pub fn bytes(&self) -> usize {
        let bits: usize = self.reads.iter().map(|held| 1usize << held.len()).sum();
        bits.div_ceil(8)
    }
}

/// **`H`, the bits a position the law costs.** A position is one byte of the text, and its cost is the sum over the
/// eight bits of `-log2` of the chance the law gives the bit it did not choose - the law is deterministic, so the chance
/// it assigns the wrong bit is the rate at which it is wrong on this text and the chance it assigns the right one is one
/// minus that. The rate is measured on the same positions the price is taken over, so `H` is the law's own error read as
/// bits and not an estimate from somewhere else.
pub fn price(law: &Law, text: &[u8]) -> (f64, usize) {
    if text.len() < 2 {
        return (0.0, 0);
    }
    let mut wrong = 0usize;
    let mut positions = 0usize;
    for at in 1..text.len() {
        let guessed = law.predict(text[at - 1]);
        let differs = (guessed ^ text[at]).count_ones() as usize;
        wrong += differs;
        positions += 1;
    }
    let bits = positions * BITS;
    let rate = (wrong as f64 + 0.5) / (bits as f64 + 1.0);
    let cost = -((1.0 - rate).log2()) * (bits - wrong) as f64 - rate.log2() * wrong as f64;
    (cost / positions.max(1) as f64, positions)
}

/// **`J`, the one number.** `H·N + 8·V`: what the law costs to predict the text, plus what it costs to carry.
pub fn objective(h: f64, n: usize, v_bytes: usize) -> f64 {
    h * n as f64 + 8.0 * v_bytes as f64
}
