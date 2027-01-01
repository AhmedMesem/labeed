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
/// **The model is the weights**: the network that says which variable, which way and how many times.
pub mod net;
pub mod pattern;
pub mod scorer;

/// The bits in a symbol. The corpus is read as bytes, and a byte is eight positions of the law.
pub const BITS: usize = 8;

/// **A wiring: which of the previous byte's bits each output reads.** Bit `o * BITS + k` is output `o` reading context
/// bit `k`. Nothing else is in the word, so a state and a model are the same object and a flip is a change to the model.
pub type State = u128;

/// **One output's gate: an operation, the two context bits it reads, and how sure it is.** Eight bits an output for the
/// gate - two for the operation, three for the first source, three for the second - and one bit an output above them for
/// the confidence, so a state is seventy-two bits and its store is nine bytes.
///
/// The operations are `xor`, `and`, `or` and `coin`. `coin` is the one that is not a function of the context: it gives
/// both bits a half, which is what a model that knows nothing says, and it is what makes a uniform model expressible and
/// its price exactly eight bits a byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Gate {
    pub op: u8,
    pub a: usize,
    pub b: usize,
    /// `false` for the sharpness the class starts at, `true` for the sharper one. A confident gate is not a certain one:
    /// its chance is `0.99966` and not `1`, so a confident mistake costs `11.5` bits and not an infinity.
    pub sharp: bool,
}

/// The operations, by their two-bit code.
pub const OPS: [&str; 4] = ["xor", "and", "or", "coin"];

/// The two sharpnesses: `sigmoid(2) = 0.8808` and `sigmoid(8) = 0.99966`.
pub const SHARP: [f64; 2] = [2.0, 8.0];

/// The gate output `o` carries.
pub fn gate(state: State, output: usize) -> Gate {
    let field = ((state >> (output * BITS)) & 0xff) as u8;
    let sharp = (state >> (64 + output)) & 1 == 1;
    Gate { op: field & 0b11, a: ((field >> 2) & 0b111) as usize, b: ((field >> 5) & 0b111) as usize, sharp }
}

/// The state with output `o`'s gate replaced.
pub fn with_gate(state: State, output: usize, gate: Gate) -> State {
    let field = (gate.op as u128) | ((gate.a as u128) << 2) | ((gate.b as u128) << 5);
    let sharp = u128::from(gate.sharp);
    (state & !(0xffu128 << (output * BITS)) & !(1u128 << (64 + output))) | (field << (output * BITS)) | (sharp << (64 + output))
}

/// **The chance a gate gives the bit one.** `coin` is a half; the other three are `sigmoid(s * (2g - 1))` on the gate's
/// answer, so a gate that names one gives it `0.88` or `0.99966` and the other bit the rest.
pub fn chance(gate: Gate, context: u8) -> f64 {
    if gate.op == 3 {
        return 0.5;
    }
    let a = (context >> gate.a) & 1;
    let b = (context >> gate.b) & 1;
    let value = match gate.op {
        0 => a ^ b,
        1 => a & b,
        _ => a | b,
    };
    let scale = SHARP[usize::from(gate.sharp)];
    1.0 / (1.0 + (-scale * (2.0 * value as f64 - 1.0)).exp())
}

/// **What one bit costs**: `-log2` of the chance the gate gave the bit that came. The eight bits' costs add up to
/// `-log2 P(the byte that came)` under the product distribution the gates describe, which is the number a softmax over
/// the 256 scores gives, because the scores are the eight bits' own logits added.
pub fn bit_cost(gate: Gate, context: u8, bit: usize, actual: u8) -> f64 {
    let p = chance(gate, context);
    let came = (actual >> bit) & 1;
    let chance = if came == 1 { p } else { 1.0 - p };
    -chance.log2()
}

/// **The bits a flip may move, and the rule that refuses the rest.** A context bit no output reads is a wire that goes
/// nowhere, so a flip that would leave one unread lands on a state the search is not allowed to visit: the rule filters
/// the moves and is not a penalty inside the price.
pub fn legal(state: State) -> Vec<u8> {
    let mut out = Vec::new();
    for bit in 0..(BITS * BITS + BITS) as u8 {
        let next = state ^ (1u128 << bit);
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
        if gate.op != 3 {
            read[gate.a] = true;
            read[gate.b] = true;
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

/// **The byte the gates name**, for a run that wants the argmax and not the distribution: `coin` names zero and the
/// other three name their gate's answer. The price does not go through this function - it goes through the chances.
pub fn predict(state: State, context: u8) -> u8 {
    let mut out = 0u8;
    for output in 0..BITS {
        out |= u8::from(chance(gate(state, output), context) > 0.5) << output;
    }
    out
}

/// **`V`, the store in bytes.** The model is the sixty-four wires and nothing else, so the store is eight bytes: a rule
/// costs what its state costs, and there is no table to carry.
pub fn rule_bytes() -> usize {
    // Sixty-four bits of gates and eight of confidence.
    (BITS * BITS + BITS).div_ceil(8)
}

/// **The sharpness of a bit's distribution.** A gate names one bit and the model pays for the bit that came by how much
/// chance it gave it: `p = sigmoid(SHARPNESS * (2*gate - 1))`, so a gate that says one gives that bit `0.88` and the other
/// `0.12`. It is a constant of the class and not a fitted parameter, and it is the same for every gate: what a model can
/// express is which bit it names, and how sure it is, and nothing about the text enters the price except through them.
pub const SHARPNESS: f64 = 2.0;


/// **`H` for the wiring**, the bits a position, and the positions it was measured on: the eight bits' own costs under
/// the chances the state's gates give, which is `-log2 P(the byte that came)` under the distribution they describe.
pub fn price_rule(state: State, text: &[u8]) -> (f64, usize) {
    if text.len() < 2 {
        return (0.0, 0);
    }
    let mut bits = 0.0;
    for at in 1..text.len() {
        let context = text[at - 1];
        let actual = text[at];
        for output in 0..BITS {
            bits += bit_cost(gate(state, output), context, output, actual);
        }
    }
    let positions = text.len() - 1;
    (bits / positions as f64, positions)
}

/// **The counted bigram, on the same ruler.** Its prediction is a distribution: `(count + 1) / (total + 256)` for the
/// byte that came, which is the code its own table pays. Its store is the table it needs, `256 * 256` entries of a byte.
pub fn bigram(text: &[u8]) -> (f64, usize, usize) {
    let mut counts = vec![vec![0u32; 256]; 256];
    for at in 1..text.len() {
        counts[text[at - 1] as usize][text[at] as usize] += 1;
    }
    let mut bits = 0.0;
    for at in 1..text.len() {
        let row = &counts[text[at - 1] as usize];
        let total: u32 = row.iter().sum();
        let chance = (row[text[at] as usize] as f64 + 1.0) / (total as f64 + 256.0);
        bits += -chance.log2();
    }
    let positions = text.len().saturating_sub(1);
    (bits / positions.max(1) as f64, positions, 256 * 256)
}

/// **`J`, the one number.** `H·N + 8·V + log2(M)`: what the model costs to predict the text, plus what it costs to
/// carry, plus what it costs to name it out of the `M` states the search measured. The selection term is in the function
/// and not added by a caller, so a `J` printed anywhere is the same arithmetic.
pub fn objective(h: f64, n: usize, v_bytes: usize, m: usize) -> f64 {
    h * n as f64 + 8.0 * v_bytes as f64 + (m.max(1) as f64).log2()
}
