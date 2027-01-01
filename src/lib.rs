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

/// **One output's gate: an operation and the two context bits it reads.** Eight bits an output, sixty-four for the
/// byte: `op` in the low two bits, the first source in the next three, the second in the last three. The four operations
/// are the ones a bit can carry - `XOR`, `AND`, `OR` and `XNOR`, which is `XOR` inverted - so the state expresses every
/// rule of two inputs and not only the linear ones.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Gate {
    pub op: u8,
    pub a: usize,
    pub b: usize,
}

/// The four operations, by their two-bit code.
pub const OPS: [&str; 4] = ["xor", "and", "or", "xnor"];

/// The gate output `o` carries.
pub fn gate(state: State, output: usize) -> Gate {
    let field = (state >> (output * BITS)) & 0xff;
    Gate { op: (field & 0b11) as u8, a: ((field >> 2) & 0b111) as usize, b: ((field >> 5) & 0b111) as usize }
}

/// The state with output `o`'s gate replaced.
pub fn with_gate(state: State, output: usize, gate: Gate) -> State {
    let field = (gate.op as u64) | ((gate.a as u64) << 2) | ((gate.b as u64) << 5);
    (state & !(0xffu64 << (output * BITS))) | (field << (output * BITS))
}

/// **The bits a flip may move, and the rule that refuses the rest.** A context bit no output reads is a wire that goes
/// nowhere, so a flip that would leave one unread lands on a state the search is not allowed to visit: the rule filters
/// the moves and is not a penalty inside the price.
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

/// **Whether every context bit is read by some output.** The one condition `legal` enforces: with two sources an output
/// always reads something, so the only state that is not a model is one that leaves a bit of the context hanging.
pub fn wired(state: State) -> bool {
    let mut read = [false; BITS];
    for output in 0..BITS {
        let gate = gate(state, output);
        read[gate.a] = true;
        read[gate.b] = true;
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

/// **The rule a state is.** Each output bit is the gate its eight bits name, over the two context bits it reads: the
/// value is **computed** from the state, never taken from the data. A table filled by majority would be a counted
/// distribution wearing a wiring's name, and the tree is not a counter.
pub fn predict(state: State, context: u8) -> u8 {
    let mut out = 0u8;
    for output in 0..BITS {
        let gate = gate(state, output);
        let a = (context >> gate.a) & 1;
        let b = (context >> gate.b) & 1;
        let value = match gate.op {
            0 => a ^ b,
            1 => a & b,
            2 => a | b,
            _ => (a ^ b) ^ 1,
        };
        out |= value << output;
    }
    out
}

/// **`V`, the store in bytes.** The model is the sixty-four wires and nothing else, so the store is eight bytes: a rule
/// costs what its state costs, and there is no table to carry.
pub fn rule_bytes() -> usize {
    (BITS * BITS).div_ceil(8)
}

/// **The code, with the model's own accuracy as its `q`.** A model that names a bit and is right `p` of the time is
/// charged `-log2 p` for the bits it gets right and `-log2(1-p)` for the ones it gets wrong: the self-information of its
/// own prediction, which is what a coder built on a model charges. `p` is read off the same text the price is taken over
/// and is **the model's own**, because one shared `q` favours whichever model it happens to sit nearer to.
pub fn code(q: f64, guessed: u8, actual: u8) -> f64 {
    let wrong = (guessed ^ actual).count_ones() as usize;
    let right = BITS - wrong;
    (right as f64) * -(q.log2()) + (wrong as f64) * -((1.0 - q).log2())
}

/// **The accuracy a model's predictions have on this text**, as a chance a bit, smoothed so that a perfect model is not a
/// division by zero: `(right + 0.5) / (bits + 1)`.
pub fn accuracy(right: usize, bits: usize) -> f64 {
    (right as f64 + 0.5) / (bits as f64 + 1.0)
}

/// **`H` for the wiring**, the bits a position, and the positions it was measured on. The accuracy is the model's own
/// and the code is the same function the bigram is measured with: two models, one ruler, and each ruler set to the model
/// it measures.
pub fn price_rule(state: State, text: &[u8]) -> (f64, usize, f64) {
    if text.len() < 2 {
        return (0.0, 0, 0.0);
    }
    let mut right = 0usize;
    for at in 1..text.len() {
        right += BITS - (predict(state, text[at - 1]) ^ text[at]).count_ones() as usize;
    }
    let positions = text.len() - 1;
    let q = accuracy(right, positions * BITS);
    let mut bits = 0.0;
    for at in 1..text.len() {
        bits += code(q, predict(state, text[at - 1]), text[at]);
    }
    (bits / positions as f64, positions, q)
}

/// **The counted bigram, on the same ruler.** Its prediction for a byte is the byte that followed the same byte most often
/// in this text, and its store is the table it needs: `256 * 256` entries of a byte each. This is the model the wiring has
/// to beat, and it is measured by the same `code` so the comparison is a comparison of models.
pub fn bigram(text: &[u8]) -> (f64, usize, usize, f64) {
    if text.len() < 2 {
        return (0.0, 0, 256 * 256, 0.0);
    }
    let mut counts = vec![vec![0u32; 256]; 256];
    for at in 1..text.len() {
        counts[text[at - 1] as usize][text[at] as usize] += 1;
    }
    let mut guess = vec![0u8; 256];
    for (context, row) in counts.iter().enumerate() {
        let mut best = 0usize;
        for (byte, held) in row.iter().enumerate() {
            if *held > row[best] {
                best = byte;
            }
        }
        guess[context] = best as u8;
    }
    let mut right = 0usize;
    for at in 1..text.len() {
        right += BITS - (guess[text[at - 1] as usize] ^ text[at]).count_ones() as usize;
    }
    let positions = text.len() - 1;
    let q = accuracy(right, positions * BITS);
    let mut bits = 0.0;
    for at in 1..text.len() {
        bits += code(q, guess[text[at - 1] as usize], text[at]);
    }
    (bits / positions as f64, positions, 256 * 256, q)
}

/// **`J`, the one number.** `H·N + 8·V + log2(M)`: what the model costs to predict the text, plus what it costs to
/// carry, plus what it costs to name it out of the `M` states the search measured. The selection term is in the function
/// and not added by a caller, so a `J` printed anywhere is the same arithmetic.
pub fn objective(h: f64, n: usize, v_bytes: usize, m: usize) -> f64 {
    h * n as f64 + 8.0 * v_bytes as f64 + (m.max(1) as f64).log2()
}
