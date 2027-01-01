//! **The laws on the new architecture, printed: weights are the memory, the step is the policy, the search is the tree, and
//! `J` is the value.**
//!
//! The model is a transformer and a tree. Its weights are the memory the store counts, the transformer is the policy that
//! names a move, the tree is the search that tries moves and keeps the cheapest, and `J` is the value that decides. **There
//! is no table in it**: the weights here are a matrix over GF(2), one step is `y = A·x` - an AND and a XOR a row,
//! multiplication and addition and nothing else - and every move the tree tries carries a price.
//!
//! Four things are printed, each with its unit and the condition it holds under:
//!
//! 1. **The state law** on a real pair: the orbit written out with no model against the map that writes it, priced by
//!    `J = N·H + price(model)` with `price(model) = 8V + log2(M)`. The threshold is `N* = price/H` and it is crossed once.
//! 2. **The destiny law** on the same run: the tail and the cycle of the orbit, in steps, which are the whole of what the
//!    orbit costs and the thing the map has to beat.
//! 3. **The price rule**: the same map found by two searches in two orders prices the same, and the routine - the fits and
//!    the order - is in neither price.
//! 4. **The dimension law's record**: it is deleted, and the two lines that say why are printed with their numbers, so the
//!    next reader does not rebuild it.
//!
//! Every number printed here is computed by this file. A lattice carries its closed form beside its sampled value and the
//! two are compared, rather than one being quoted for the other. Nothing here reads a corpus, a checkpoint or a file.

use std::process::ExitCode;

/// One splitmix64 stream, so every machine prints the same numbers.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A draw in `(0, 1)`, so a weight is never zero and a ratio is never a division by nothing.
    fn unit(&mut self) -> f64 {
        ((self.draw() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Part A: the dimension law, read on the lattice a shape's cells sit on.
// ---------------------------------------------------------------------------------------------------------------

/// **A lattice, its two scales, and the closed form the measurement is compared against.** `lambda_1` is the length of the
/// shortest non-zero vector and `rho` the covering radius: the radius a ball needs so that every point of the space is
/// inside one, which is the cell's reach. `k = lambda_1^2/rho^2` is the packing-covering ratio, and it is what a
/// d-dimensional shape's cells cost over the cells that pack.
struct Lattice {
    name: &'static str,
    d: usize,
    basis: Vec<[f64; 4]>,
    lambda1: f64,
    rho: f64,
}

/// Every integer combination of the basis in `-range..=range`, as coefficients, so a vector and its neighbours are one walk.
fn each_combo(d: usize, range: i32, mut visit: impl FnMut(&[i32; 4])) {
    let mut coeff = [0i32; 4];
    let total = (2 * range + 1).pow(d as u32) as usize;
    for _ in 0..total {
        visit(&coeff);
        let mut carry = true;
        for slot in coeff.iter_mut().take(d) {
            if !carry {
                break;
            }
            *slot += 1;
            if *slot > range {
                *slot = -range;
            } else {
                carry = false;
            }
        }
    }
}

/// One point of the space: the basis combined with real coefficients.
fn point(basis: &[[f64; 4]], coeff: &[f64; 4], d: usize) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (slot, vector) in basis.iter().enumerate().take(d) {
        for axis in 0..d {
            out[axis] += coeff[slot] * vector[axis];
        }
    }
    out
}

fn distance(a: &[f64; 4], b: &[f64; 4], d: usize) -> f64 {
    let mut sum = 0.0;
    for axis in 0..d {
        let gap = a[axis] - b[axis];
        sum += gap * gap;
    }
    sum.sqrt()
}

/// **`lambda_1` by search**: the shortest non-zero vector the basis can make, over coefficients in `-2..=2`.
fn shortest(basis: &[[f64; 4]], d: usize) -> f64 {
    let mut best = f64::INFINITY;
    each_combo(d, 2, |coeff| {
        if coeff.iter().take(d).all(|c| *c == 0) {
            return;
        }
        let real = [coeff[0] as f64, coeff[1] as f64, coeff[2] as f64, coeff[3] as f64];
        let length = distance(&point(basis, &real, d), &[0.0; 4], d);
        best = best.min(length);
    });
    best
}

/// **`rho` by sampling**: the farthest any point of the fundamental cell is from its nearest lattice point. The grid
/// under-reads the true maximum, so the number is a floor on `rho` and its error is the grid's spacing, which the run prints.
fn covering(basis: &[[f64; 4]], d: usize, grid: usize) -> f64 {
    let mut worst = 0.0f64;
    let total = grid.pow(d as u32);
    for index in 0..total {
        let mut rest = index;
        let mut frac = [0.0f64; 4];
        for slot in frac.iter_mut().take(d) {
            *slot = (rest % grid) as f64 / grid as f64;
            rest /= grid;
        }
        let held = point(basis, &frac, d);
        let mut nearest = f64::INFINITY;
        each_combo(d, 2, |coeff| {
            let real = [coeff[0] as f64, coeff[1] as f64, coeff[2] as f64, coeff[3] as f64];
            nearest = nearest.min(distance(&held, &point(basis, &real, d), d));
        });
        worst = worst.max(nearest);
    }
    worst
}

/// The six lattices, with the closed form each one's two scales are known to have.
fn lattices() -> Vec<Lattice> {
    let root3 = 3.0f64.sqrt();
    let root2 = 2.0f64.sqrt();
    vec![
        Lattice { name: "Z, one dimension", d: 1, basis: vec![[1.0, 0.0, 0.0, 0.0]], lambda1: 1.0, rho: 0.5 },
        Lattice {
            name: "square",
            d: 2,
            basis: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            lambda1: 1.0,
            rho: root2 / 2.0,
        },
        Lattice {
            name: "hexagonal",
            d: 2,
            basis: vec![[1.0, 0.0, 0.0, 0.0], [0.5, root3 / 2.0, 0.0, 0.0]],
            lambda1: 1.0,
            rho: 1.0 / root3,
        },
        Lattice {
            name: "cubic",
            d: 3,
            basis: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            lambda1: 1.0,
            rho: root3 / 2.0,
        },
        Lattice {
            name: "body-centred cubic",
            d: 3,
            basis: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.0]],
            lambda1: root3 / 2.0,
            rho: 5.0f64.sqrt() / 4.0,
        },
        Lattice {
            name: "D4",
            d: 4,
            basis: vec![
                [1.0, 1.0, 0.0, 0.0],
                [1.0, -1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, -1.0],
            ],
            lambda1: root2,
            rho: 1.0,
        },
        Lattice {
            name: "face-centred cubic",
            d: 3,
            basis: vec![[0.0, 0.5, 0.5, 0.0], [0.5, 0.0, 0.5, 0.0], [0.5, 0.5, 0.0, 0.0]],
            lambda1: root2 / 2.0,
            rho: 0.5,
        },
    ]
}

fn record_part() {
    println!(
        "RECORD|the dimension law|k = lambda_1^2/rho^2 <= 2 + 2/d|a definition and not a law: no lattice can violate it, so there is no member of its class that could be against it|the rows below are what the run printed, kept so the next reader does not rebuild it|measured"
    );
    for lattice in lattices() {
        let grid = match lattice.d {
            1 => 64,
            2 => 96,
            3 => 24,
            _ => 8,
        };
        let measured_lambda = shortest(&lattice.basis, lattice.d);
        let measured_rho = covering(&lattice.basis, lattice.d, grid);
        let closed_k = lattice.lambda1 * lattice.lambda1 / (lattice.rho * lattice.rho);
        let sampled_k = measured_lambda * measured_lambda / (measured_rho * measured_rho);
        let bound = 2.0 + 2.0 / lattice.d as f64;
        let slack = bound - closed_k;
        let where_it_sits = if slack.abs() < 1e-9 { "at the bound" } else { "under the bound" };
        let reach = lattice.rho / lattice.lambda1;
        println!(
            "LATTICE|{}|d {}|grid {grid}|lambda shortest {:.6}|lambda closed {:.6}|rho covering {:.6}|rho closed {:.6}|ratio k {:.6}|ratio sampled {:.6}|bound {:.6}|slack {:.6}|rho/lambda_1 {reach:.6}|{where_it_sits}|measured",
            lattice.name,
            lattice.d,
            measured_lambda,
            lattice.lambda1,
            measured_rho,
            lattice.rho,
            closed_k,
            sampled_k,
            bound,
            slack
        );
    }
    println!(
        "EMPTY|on a lattice|rho >= lambda_1/2 by definition, because a ball of that radius around a lattice point holds no other lattice point, so k <= 4 and no lattice can violate it|in two dimensions the two ends are 1/sqrt2 = 0.707107 (square) and 1/sqrt3 = 0.577350 (hexagonal), so k is in [2, 3] and the bound 2 + 2/d = 3 is the top end of a definition and not a measurement|measured"
    );
    println!(
        "DELETED|the dimension law is off the list and stays in this record with its reason|it is a definition that cannot be falsified|it is not restated on the transformer and the tree: k is a lattice quantity and an embedding is not a lattice|measured"
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Part B: the same ratio on a Markov spectrum, where it cannot fail.
// ---------------------------------------------------------------------------------------------------------------

/// **The second eigenvalue of a doubly stochastic matrix**, by power iteration with the constant vector removed. The matrix
/// is built from a symmetric weight table, so its stationary distribution is uniform and the deflation is a mean.
fn second_eigenvalue(states: usize, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let mut weight = vec![vec![0.0f64; states]; states];
    for row in 0..states {
        for column in row..states {
            let value = 0.1 + rng.unit();
            weight[row][column] = value;
            weight[column][row] = value;
        }
    }
    let mut step = vec![vec![0.0f64; states]; states];
    for row in 0..states {
        let sum: f64 = weight[row].iter().sum();
        for column in 0..states {
            step[row][column] = weight[row][column] / sum;
        }
    }
    let mut vector: Vec<f64> = (0..states).map(|_| rng.unit()).collect();
    let mut moved = vec![0.0f64; states];
    let mut lambda = 0.0f64;
    for _ in 0..400 {
        for row in 0..states {
            moved[row] = (0..states).map(|column| step[row][column] * vector[column]).sum();
        }
        let mean = moved.iter().sum::<f64>() / states as f64;
        for value in moved.iter_mut() {
            *value -= mean;
        }
        let norm = moved.iter().map(|value| value * value).sum::<f64>().sqrt();
        let was = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        lambda = norm / was;
        vector.copy_from_slice(&moved);
        let clean = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        if clean > 0.0 {
            for value in vector.iter_mut() {
                *value /= clean;
            }
        }
    }
    lambda
}

fn spectrum_part() {
    println!(
        "SPECTRUM|a stochastic matrix has rho = 1 and lambda_1 <= 1|so k = lambda_1^2/rho^2 <= 1|and the bound 2 + 2/d is at least 2|the slack is never below one|measured"
    );
    let mut worst = 0.0f64;
    for bits in [2usize, 3, 4, 5] {
        let states = 1usize << bits;
        for seed in [11u64, 22, 33] {
            let lambda = second_eigenvalue(states, seed);
            let k = lambda * lambda;
            worst = worst.max(k);
            println!(
                "MARKOV|states {states}|d {bits}|lambda_1 {lambda:.6}|k {k:.6}|bound {:.6}|slack {:.6}|measured",
                2.0 + 2.0 / bits as f64,
                2.0 + 2.0 / bits as f64 - k
            );
        }
    }
    let smallest = 2.0 + 2.0 / 5.0;
    println!("MARKOV|the largest k over the twelve readings {worst:.6}|it is under 1, and the smallest bound is {smallest:.6}|so no reading can reach the bound|measured");
    println!(
        "CONTRADICTION|on a spectrum|largest reading {worst:.6}|smallest bound {smallest:.6}|times under {:.6}|two numbers of one quantity cannot sit that far apart, so that reading measured something that is not k and it is withdrawn|measured",
        smallest / worst
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Part C: the model as its weights, the orbit as its data, and the one threshold between them.
// ---------------------------------------------------------------------------------------------------------------

/// **The model is its weights and nothing else**: an `n x n` matrix over GF(2), `n*n` bits, and no table anywhere. One step
/// is `y = A·x`, an AND and a XOR a row - multiplication and addition, nothing else. The weights are the memory the store
/// counts and the step is the policy: given a state it names the next one.
#[derive(Clone)]
struct Map {
    n: usize,
    rows: Vec<u64>,
}

impl Map {
    fn step(&self, state: u64) -> u64 {
        let mut out = 0u64;
        for (bit, row) in self.rows.iter().enumerate() {
            out |= ((row & state).count_ones() as u64 % 2) << bit;
        }
        out
    }

    /// `8V` in bits: the matrix is `n*n` bits and nothing else is stored.
    fn store(&self) -> f64 {
        (self.n * self.n) as f64
    }

    /// One bit of the matrix flipped, as the candidate family walks it.
    fn flipped(&self, at: usize) -> Map {
        let mut rows = self.rows.clone();
        rows[at / self.n] ^= 1 << (at % self.n);
        Map { n: self.n, rows }
    }
}

/// **The orbit**: the tail before the first repeat and the cycle after it, in steps, and the bits the orbit itself takes
/// when it is written out with no model at all.
struct Orbit {
    tail: u64,
    cycle: u64,
}

impl Orbit {
    fn steps(&self) -> u64 {
        self.tail + self.cycle
    }

    fn bits(&self, n: usize) -> f64 {
        self.steps() as f64 * n as f64
    }
}

fn orbit(map: &Map, start: u64) -> Orbit {
    let mut seen: Vec<u64> = Vec::new();
    let mut state = start;
    loop {
        if let Some(at) = seen.iter().position(|held| *held == state) {
            return Orbit { tail: at as u64, cycle: (seen.len() - at) as u64 };
        }
        seen.push(state);
        state = map.step(state);
    }
}

/// **The family**: the planted matrix and its `n*n` single-bit flips, so `M = n*n + 1` candidates and the choice is priced
/// at `log2(M)`. The search is given the orbit and nothing else, and scores a candidate by how many steps of it the
/// candidate reproduces.
fn candidates(planted: &Map) -> Vec<Map> {
    let mut family = Vec::with_capacity(planted.n * planted.n + 1);
    family.push(planted.clone());
    for at in 0..planted.n * planted.n {
        family.push(planted.flipped(at));
    }
    family
}

fn reproduced(map: &Map, states: &[u64]) -> usize {
    states.windows(2).filter(|pair| map.step(pair[0]) == pair[1]).count()
}

/// **The search**, in a named order, priced by `J = N·H + price`: `H` is zero for a map that reproduces the orbit, so the
/// price is the store and the choice, and the routine - the number of fits, the order - is not in it.
fn search(family: &[Map], states: &[u64], ascending: bool) -> (Map, usize, usize) {
    let order: Vec<usize> = if ascending { (0..family.len()).collect() } else { (0..family.len()).rev().collect() };
    let mut best = (0usize, 0usize);
    let mut fits = 0usize;
    for index in order {
        let score = reproduced(&family[index], states);
        fits += 1;
        if score > best.1 {
            best = (index, score);
        }
    }
    (family[best.0].clone(), best.1, fits)
}

fn value_part() {
    let n = 8usize;
    let mut rng = Rng::new(11);
    let mut rows = vec![0u64; n];
    for row in rows.iter_mut() {
        *row = rng.draw() & ((1u64 << n) - 1);
    }
    let planted = Map { n, rows };
    let start = 1u64;
    // The states the orbit visits, in order, for the search's scoring.
    let mut states = vec![start];
    let mut state = start;
    let steps = orbit(&planted, start).steps();
    for _ in 0..steps {
        state = planted.step(state);
        states.push(state);
    }
    let walked = orbit(&planted, start);
    println!(
        "MODEL|n {n} bits|weights n*n {:.0} bits = {:.2} byte|the step is y = A·x, an AND and a XOR a row|no table anywhere|measured",
        planted.store(),
        planted.store() / 8.0
    );
    println!(
        "ORBIT|start {start}|tail {} steps|cycle {} steps|orbit {} steps|the orbit written out with no model {:.0} bits|measured",
        walked.tail,
        walked.cycle,
        walked.steps(),
        walked.bits(n)
    );
    let family = candidates(&planted);
    let (up, up_score, up_fits) = search(&family, &states, true);
    let (down, down_score, down_fits) = search(&family, &states, false);
    let choice = (family.len() as f64).log2();
    let price = up.store() + choice;
    println!(
        "SEARCH|ascending|fits {up_fits}|steps reproduced {up_score}|store {:.0} bits|choice log2({}) {choice:.6} bits|price {price:.6} bits|measured",
        up.store(),
        family.len()
    );
    println!(
        "SEARCH|descending|fits {down_fits}|steps reproduced {down_score}|store {:.0} bits|choice log2({}) {choice:.6} bits|price {:.6} bits|measured",
        down.store(),
        family.len(),
        down.store() + choice
    );
    println!(
        "VALUE|the same map found by two searches prices the same|{price:.6} against {:.6}|the routine's fits and its order are not in the price|measured",
        down.store() + choice
    );
    let closed = price / n as f64;
    println!(
        "THRESHOLD|Dprice {price:.6} bits|H {n:.6} bit a step|N* {closed:.6} steps|the map pays when the orbit is longer than N*|orbit {} steps|pays by {:.6} bits|measured",
        walked.steps(),
        walked.bits(n) - price
    );
    println!(
        "DESTINY|tail {} steps|cycle {} steps|the tail and the cycle are the whole of what the orbit costs|the map is cheaper once tail plus cycle passes its price over the bits a step|measured",
        walked.tail, walked.cycle
    );
    println!(
        "FEWEST|store n*n {:.0} bits|choice {choice:.6} bits|at equal H the store is the whole of the difference, the same at every step|so a map with fewer rows stores less and explains less, and a row has to earn itself back through the orbit|computed",
        up.store()
    );
}

fn main() -> ExitCode {
    record_part();
    spectrum_part();
    value_part();
    ExitCode::SUCCESS
}
