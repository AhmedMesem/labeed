//! **The world: `n` bits, a deterministic law, and details that are random.**
//!
//! A state is `n` bits. The law is a deterministic map on them, written as two tables on two halves of the bits - `2·2^h·h`
//! bits for `h = n/2`, against `n·2^n` for a table on the whole state. A trajectory is the law's orbit with noise: at each
//! step the law is applied unless a drawn bit is flipped first. The search sees the states and nothing else, and what it has
//! to find is the law - and the law is worth what it costs to describe, against what the trajectory costs to write down
//! without it.
//!
//! **The bits are the only currency.** `J` is the law's description plus the details': the noise events, their positions and
//! which bit each one flipped.
//!
//! **One constraint is an acceptance condition and not decoration**: `log2(mu + dim_F(C)) <= B_cap`, with `mu` the longest
//! transient of the law's functional graph, `C` the states on its cycles, and `B_cap = n`, the capacity of the space. At
//! every `n` this world can hold, the bound is far inside the capacity - it is the one constraint in the chain written in
//! bits, and it is printed so that a reader sees it is satisfied and not so that it carries a result.


/// One splitmix64 stream. No dependency, and the same sequence on every machine.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, bound: u64) -> u64 {
        self.draw() % bound
    }
}

/// **A law: one deterministic map, written as a table on each half of the bits.** `n` is the width of the space and the
/// split is part of the law: which bits are in which half is what a sublaw is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Law {
    pub n: usize,
    /// The bits of the low half, as a mask; the other bits are the high half.
    pub low: u16,
    pub low_table: Vec<u8>,
    pub high_table: Vec<u8>,
}

impl Law {
    /// The bits of the high half.
    pub fn high(&self) -> u16 {
        ((1u32 << self.n) - 1) as u16 & !self.low
    }

    pub fn half(&self) -> usize {
        self.n / 2
    }

    /// The bits of `state` that belong to a half, packed into a key.
    pub fn key(&self, state: u16, mask: u16) -> usize {
        let mut key = 0usize;
        let mut slot = 0;
        for bit in 0..self.n {
            if mask >> bit & 1 == 1 {
                key |= (((state >> bit) & 1) as usize) << slot;
                slot += 1;
            }
        }
        key
    }

    /// Put a key back into the bits it came from.
    pub fn place(&self, mask: u16, value: u8) -> u16 {
        let mut out = 0u16;
        let mut slot = 0;
        for bit in 0..self.n {
            if mask >> bit & 1 == 1 {
                out |= (((value >> slot) & 1) as u16) << bit;
                slot += 1;
            }
        }
        out
    }

    /// One step: the law applied once.
    pub fn step(&self, state: u16) -> u16 {
        let low = self.low_table[self.key(state, self.low)];
        let high = self.high_table[self.key(state, self.high())];
        self.place(self.low, low) | self.place(self.high(), high)
    }

    /// **What the law costs**: two tables of `2^h` entries of `h` bits.
    pub fn bits(&self) -> f64 {
        2.0 * (1u32 << self.half()) as f64 * self.half() as f64
    }

    /// The cost of a law that does not factor: a table on the whole state.
    pub fn whole_bits(n: usize) -> f64 {
        (n as f64) * (1u64 << n) as f64
    }

    pub fn line(&self) -> String {
        format!(
            "LAW|n {}|low {:x}|low table {}|high table {}|bits {:.0}|set",
            self.n,
            self.low,
            self.low_table.iter().map(|entry| format!("{entry:x}")).collect::<String>(),
            self.high_table.iter().map(|entry| format!("{entry:x}")).collect::<String>(),
            self.bits()
        )
    }
}

/// **One trajectory, and the noise that made it.** The search sees `states` and nothing else; `noise` is the record the
/// experimenter keeps.
#[derive(Clone, Debug)]
pub struct Trajectory {
    pub states: Vec<u16>,
    /// `(step, bit)` for each noise event.
    pub noise: Vec<(usize, u8)>,
}

impl Trajectory {
    pub fn walk(law: &Law, start: u16, steps: usize, noise: f64, rng: &mut Rng) -> Trajectory {
        let mut states = Vec::with_capacity(steps + 1);
        let mut noise_at = Vec::new();
        let mut state = start;
        states.push(state);
        let threshold = (noise * 1024.0) as u64;
        for step in 0..steps {
            let mut next = law.step(state);
            if threshold > 0 && rng.below(1024) < threshold {
                let bit = rng.below(law.n as u64) as u8;
                next ^= 1 << bit;
                noise_at.push((step, bit));
            }
            states.push(next);
            state = next;
        }
        Trajectory { states, noise: noise_at }
    }

    /// The same walk for a law that is a table a bit: the caller supplies the step, so the walk is one function.
    pub fn walk_local<L: Fn(u16) -> u16>(law: L, n: usize, start: u16, steps: usize, noise: f64, rng: &mut Rng) -> Trajectory {
        let mut states = Vec::with_capacity(steps + 1);
        let mut noise_at = Vec::new();
        let mut state = start;
        states.push(state);
        let threshold = (noise * 1024.0) as u64;
        for step in 0..steps {
            let mut next = law(state);
            if threshold > 0 && rng.below(1024) < threshold {
                let bit = rng.below(n as u64) as u8;
                next ^= 1 << bit;
                noise_at.push((step, bit));
            }
            states.push(next);
            state = next;
        }
        Trajectory { states, noise: noise_at }
    }

    pub fn pairs(&self) -> Vec<(u16, u16)> {
        self.states.windows(2).map(|pair| (pair[0], pair[1])).collect()
    }
}

/// **The functional graph of a law**: the longest transient `mu`, and the dimension over GF(2) of the span of the states on
/// its cycles. The constraint `log2(mu + dim_F(C)) <= B_cap` is read on these two numbers.
pub struct Shape {
    pub mu: usize,
    pub cycle_states: usize,
    pub dim: usize,
}

impl Shape {
    pub fn of(law: &Law) -> Shape {
        let states = 1u32 << law.n;
        let mut mu = 0usize;
        let mut on_cycle: Vec<u16> = Vec::new();
        for start in 0..states {
            let mut seen: Vec<u16> = Vec::new();
            let mut state = start as u16;
            loop {
                if let Some(at) = seen.iter().position(|held| *held == state) {
                    mu = mu.max(at);
                    if at == 0 || start as u16 == state {
                        on_cycle.extend(seen[at..].iter().copied());
                    }
                    break;
                }
                seen.push(state);
                state = law.step(state);
            }
        }
        on_cycle.sort_unstable();
        on_cycle.dedup();
        let cycle_states = on_cycle.len();
        Shape { mu, cycle_states, dim: rank_of(&on_cycle, law.n) }
    }
}

/// **The rank over GF(2) of a set of `n`-bit states.**
pub fn rank_of(states: &[u16], n: usize) -> usize {
    let mut basis = vec![0u16; n];
    let mut rank = 0;
    for state in states {
        let mut x = *state;
        while x != 0 {
            let high = 15 - x.leading_zeros() as usize;
            if basis[high] == 0 {
                basis[high] = x;
                rank += 1;
                break;
            }
            x ^= basis[high];
        }
    }
    rank
}
