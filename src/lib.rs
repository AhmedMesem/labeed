//! **The laws, as functions, and every number in them a bit.**
//!
//! Three laws decide everything in this tree, and they are here as arithmetic a test can call. `LAWS.md`
//! states them and says what each one prices; this file is the functions.
//!
//! **The state law**: `J = N·H + 8·V + log2(M)` in bits, and a change pays exactly when
//! `N > 8·ΔV/|ΔH|`. It is the definition of the value, so no model of its class can be against it.
//!
//! **The destiny law**: the orbit of a deterministic map has a tail `μ` and a cycle `c`,
//! the orbit written out costs `(μ + c)·n` bits for an `n`-bit state, and the map costs `8V + log2(M)`.
//! The map is the cheaper description exactly when the orbit is dearer, which is the one falsifiable
//! claim the tree carries: a smaller map with the same orbit, or a program that prints it, would break it.
//!
//! **The fewest-variables law**: a variable is a row of the map and a row is bits in the
//! store, so at equal `H` the model with fewer rows wins at every `N`, and a row has to earn its bits
//! back through the data.
//!
//! **The fourth name is not here.** The dimensions law was withdrawn from this tree: `ρ ≥ λ₁/2` holds by
//! definition, so `k = λ₁²/ρ² ≤ 4` for every lattice and no member of the class can be against it, and
//! the spectral reading that seemed to confirm it was `13.06` times under the bound, which is a
//! contradiction and not a measurement. A law no member can be against is a definition, and this file
//! keeps the definitions the tree actually prices with.

#![allow(clippy::needless_range_loop)]
// **The indices are the derivation.** A map is `W[i][j]`, a row is `i`, a column is `j`, and the
// gradient is written as the same sum the law is written as. An iterator that hid `i` and `j` behind a
// `zip` would be a shorter program and a page a reader could not check against the law.

/// A rank-`r` growth beside the store, and the gate that says whether it earns its bytes.
pub mod adapter;
/// The cache: the keys and values of every position, so a token costs its own row.
pub mod cache;
/// The baseline the transformer is measured against: one byte of context, counted.
pub mod bigram;
/// What a store costs to write down: a dictionary of its values and a reference a value.
pub mod code;
/// The facts the weights do not hold: rows of `(context -> next)` written at run time and priced in `V`.
pub mod container;
pub mod facts;
/// The geometry: the update preconditioned by the Fisher, and what the metric buys in steps.
pub mod geom;
/// The model: a latent chain and the bit balance of every step it is made of.
pub mod int8;
pub mod latent;
/// The whole store in one file: the weights, the blocks, the optimiser and the fact table.
pub mod store;
/// The declarations, and the macro that turns one into code, a price line and a test.
pub mod step;
/// The tokenizer: a byte is a token, and the round trip is the identity.
pub mod token;
/// The pyramid: a window read at fewer and fewer positions, and the decoder that reads it back.
pub mod pyramid;
/// The model that reads a window: tokens, blocks, and the same price.
pub mod transformer;

/// A weight, a store byte, and the unit of every price in this tree.
pub const BITS: usize = 8;

/// **The Boltzmann constant**, in joules a kelvin. The softmax is the Boltzmann distribution, so every
/// temperature in this tree is an energy once it is multiplied by this.
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// **The natural logarithm of two**, because a bit is a factor of two and a nat is a factor of e.
pub const LN2: f64 = std::f64::consts::LN_2;

/// **The reference temperature**, in kelvin. Three hundred is room temperature and it is a named constant
/// rather than a number in a formula: a joule line is only a comparison if the temperature it was taken at is
/// the same for every line.
pub const REFERENCE_KELVIN: f64 = 300.0;

/// The energy of one bit at the reference temperature: `k·T·ln2` joules, which is Landauer's floor for erasing
/// a bit and the smallest energy any store in this tree can cost.
pub const BIT_JOULE: f64 = BOLTZMANN * REFERENCE_KELVIN * LN2;

/// **Bits as joules** at the reference temperature: `bits · k·T·ln2`.
///
/// `8V` is a bit count and a bit count is an energy once the temperature is named: erasing a bit at 300 K costs
/// `k·T·ln2` and nothing costs less. The column is the same number in the other unit, so it never disagrees with
/// the bits - and it says out loud that a store has a physical floor and not only an arithmetic one.
pub fn joules(bits: f64) -> f64 {
    bits * BIT_JOULE
}

/// **A softmax temperature as a kelvin**, under one declared unit: one logit is one bit of energy at the
/// reference temperature. The softmax `p ∝ exp(z/T)` is the Boltzmann distribution `p ∝ exp(-E/kT)` with
/// `kT = T`, so a temperature of `T` bits is an energy of `T·k·T_ref·ln2` joules, and the kelvin that energy
/// corresponds to is `T · T_ref · ln2`.
pub fn kelvin(bits: f64) -> f64 {
    bits * REFERENCE_KELVIN * LN2
}

/// `J = N·H + 8·V + log2(M)`, in bits.
///
/// `N` positions, `H` bits a position, `V` the store in bytes at eight bits each, and `M` the
/// alternatives the choice was made among. The selection term is inside the function and not added by
/// a caller, so a `J` printed anywhere is the same arithmetic.
pub fn objective(h: f64, n: usize, v: usize, m: usize) -> f64 {
    h * n as f64 + 8.0 * v as f64 + (m.max(1) as f64).log2()
}

/// `N > 8·ΔV/|ΔH|`: the positions a change has to be measured on before it pays for itself.
///
/// `None` when `ΔH` is not a gain: a change that reads no better is dearer at every `N`, and a
/// threshold would be a way of saying "almost never" instead of "never".
pub fn threshold(dv: usize, dh: f64) -> Option<f64> {
    if dh <= 0.0 {
        return None;
    }
    Some(8.0 * dv as f64 / dh)
}

/// What one byte costs a position at `N` positions: `8/N` bits.
pub fn byte_per_position(n: usize) -> f64 {
    8.0 / n.max(1) as f64
}

/// The orbit written out: `(μ + c)·n` bits, with `n` the bits a state.
pub fn orbit_bits(mu: usize, c: usize, n_bits: usize) -> f64 {
    (mu + c) as f64 * n_bits as f64
}

/// The map, in bits: `8V + log2(M)`.
pub fn map_bits(v: usize, m: usize) -> f64 {
    8.0 * v as f64 + (m.max(1) as f64).log2()
}

/// The destiny law: the map is the cheaper description exactly when the orbit is dearer than it.
pub fn map_is_cheaper(mu: usize, c: usize, n_bits: usize, v: usize, m: usize) -> bool {
    orbit_bits(mu, c, n_bits) > map_bits(v, m)
}

/// The orbit a map can afford, in bits over bits: `(8V + log2 M)/n`.
///
/// This is the depth of the chain, and it is a division and not a choice: past it the states written
/// out are cheaper than the map that produces them, which is the same statement as the map not paying
/// for itself.
pub fn depth_bits(v: usize, n_bits: usize, m: usize) -> f64 {
    map_bits(v, m) / n_bits as f64
}

/// **A balance in bits**: what a declaration pays and what it earns, and nothing counted.
///
/// The confidence a declaration carries is this number and not a tally of claims: a step that earns
/// more bits than it pays holds, a step that earns less is printed as losing, and a step whose balance
/// was never measured does not build. `net` is the balance and `holds` is the verdict.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Balance {
    pub pays: f64,
    pub earns: f64,
}

impl Balance {
    pub fn new(pays: f64, earns: f64) -> Balance {
        Balance { pays, earns }
    }

    /// `earns - pays`, in bits.
    pub fn net(&self) -> f64 {
        self.earns - self.pays
    }

    /// Whether the declaration earns its bits.
    pub fn holds(&self) -> bool {
        self.net() > 0.0
    }
}
