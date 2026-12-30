//! **Which law a series is worth, and how often the rule that chooses gets it right.**
//!
//! A series is either a random walk on its own coefficient or a series whose coefficient steps once and stays. The two
//! laws are a constant coefficient and a Kalman filter that lets it move, each priced by a code length, and the shorter
//! one is the rule's answer. This binary generates both shapes, applies the rule, and reports how often the answer is the
//! shape that was generated.
//!
//! **The generator is written here and is part of the specification.** `SplitMix64` seeds a `xoshiro256**`, and a normal
//! is the Box-Muller pair from two uniforms. There is no dependency, so the numbers in `specs/verdict.md` are reproduced
//! by this binary and by nothing else.

const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;

/// One stream of bits, from a seed, with no state outside this struct.
struct Rng {
    state: [u64; 4],
}

impl Rng {
    fn seeded(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(GOLD);
        let mut next = || {
            z = z.wrapping_add(GOLD);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng { state: [next(), next(), next(), next()] }
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// A uniform on `(0, 1]`, never zero, so the logarithm in Box-Muller is finite.
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 1.0) * (1.0 / (1u64 << 53) as f64)
    }

    fn normal(&mut self, sigma: f64) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        sigma * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// One series of `n` numbers, the coefficient that made it, and the two laws' code lengths.
fn one(seed: u64, shape: &str, n: usize, sigma: f64, v: f64) -> (f64, f64, bool) {
    let mut rng = Rng::seeded(seed);
    let mut eps = vec![0.0f64; n];
    for e in eps.iter_mut() {
        *e = rng.normal(sigma);
    }
    let mut phi = vec![0.5f64; n];
    if shape == "rw" && v > 0.0 {
        let mut walk = 0.5;
        for p in phi.iter_mut() {
            walk += rng.normal(v);
            *p = walk;
        }
    } else if shape == "break" && v > 0.0 {
        for p in phi[n / 2..].iter_mut() {
            *p = 0.5 + v;
        }
    }
    for p in phi.iter_mut() {
        *p = p.clamp(-0.99, 0.99);
    }
    let mut y = vec![0.0f64; n];
    let mut prev = 0.0f64;
    for t in 0..n {
        let cur = phi[t] * prev + eps[t];
        y[t] = cur;
        prev = cur;
    }
    let t_len = (0.7 * n as f64) as usize;

    // The constant law: one coefficient for the whole training run, and a variance from what it leaves behind.
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for t in 0..t_len.saturating_sub(1) {
        num += y[t] * y[t + 1];
        den += y[t] * y[t];
    }
    let phi_hat = if den > 0.0 { num / den } else { 0.0 };
    let mut squares = 0.0f64;
    for t in 0..t_len.saturating_sub(1) {
        let r = y[t + 1] - phi_hat * y[t];
        squares += r * r;
    }
    let count = t_len.saturating_sub(1).max(1) as f64;
    let raw = squares / count;
    let floored = raw < 1e-300;
    let s2 = raw.max(1e-300);
    let nll_c = 0.5 * ((std::f64::consts::TAU * s2).ln() * t_len as f64 + squares / s2);

    // The moving law: eleven filters, each with its own assumed step, and the best of them is the law's price.
    let search = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1, 3e-1];
    let mut best = f64::NEG_INFINITY;
    for &sv in search.iter() {
        let mut x = 0.0f64;
        let mut p = 1.0f64;
        let mut ll = 0.0f64;
        for t in 1..t_len {
            p += sv * sv;
            let h = y[t - 1];
            let s = p * h * h + s2;
            let e = y[t] - x * h;
            let k = p * h / s;
            x += k * e;
            p *= 1.0 - k * h;
            ll += -0.5 * ((std::f64::consts::TAU * s).ln() + e * e / s);
        }
        if ll > best {
            best = ll;
        }
    }
    let nll_rw = -best;

    let log_t = (t_len as f64).log2();
    let j_c = nll_c / std::f64::consts::LN_2 + 0.5 * log_t;
    let j_rw = nll_rw / std::f64::consts::LN_2 + 1.0 * log_t;
    (j_c, j_rw, floored)
}

fn text(shape: &str, n: usize, sigma: &str, v: &str) -> String {
    format!("{shape}|{n}|{sigma}|{v}")
}

fn cell(shape: &str, n: usize, sigma_text: &str, sigma: f64, v_text: &str, v: f64) -> (f64, u32, usize) {
    cell_seeds(shape, n, sigma_text, sigma, v_text, v, 100)
}

fn cell_seeds(shape: &str, n: usize, sigma_text: &str, sigma: f64, v_text: &str, v: f64, seeds: u64) -> (f64, u32, usize) {
    let key = text(shape, n, sigma_text, v_text);
    let seed = crc32(key.as_bytes());
    let mut right = 0usize;
    let mut floored = 0usize;
    for k in 0..seeds {
        let (j_c, j_rw, floor) = one(seed as u64 ^ (k.wrapping_mul(GOLD)), shape, n, sigma, v);
        if floor {
            floored += 1;
        }
        let verdict = j_rw < j_c;
        let truth = v > 0.0;
        if verdict == truth {
            right += 1;
        }
    }
    (right as f64 / seeds as f64, seed, floored)
}

fn main() {
    let sigmas = ["0.001", "0.005", "0.02", "0.1", "0.4", "1.0"];
    let sig = [0.001f64, 0.005, 0.02, 0.1, 0.4, 1.0];
    let vs = ["0.0", "0.001", "0.003", "0.01", "0.03", "0.06", "0.1", "0.2"];
    let vv = [0.0f64, 0.001, 0.003, 0.01, 0.03, 0.06, 0.1, 0.2];
    for shape in ["rw", "break"] {
        for n in [1000usize, 10000] {
            for (si, st) in sigmas.iter().enumerate() {
                for (vi, vt) in vs.iter().enumerate() {
                    let (m, seed, floored) = cell(shape, n, st, sig[si], vt, vv[vi]);
                    println!("CELL|{shape}|{n}|{st}|{vt}|match {m:.6}|seeds 100|s2 floor {floored}|seed {seed}|measured");
                }
            }
        }
    }
    // **The four cells the boundary leans on, at a thousand seeds.** One cell of a hundred carries about 4.3 points of
    // error, which is most of the distance between a match of one and a match of nine tenths; a thousand brings it to
    // about 1.4 and separates the two by three times the error.
    for (n, v_text, v) in [(10000usize, "0.003", 0.003f64), (10000, "0.01", 0.01), (30000, "0.001", 0.001), (30000, "0.003", 0.003)] {
        let (m, seed, floored) = cell_seeds("rw", n, "0.1", 0.1, v_text, v, 1000);
        println!("DEEP|rw|{n}|0.1|{v_text}|match {m:.6}|seeds 1000|s2 floor {floored}|seed {seed}|measured");
    }
    // The boundary table: the smallest v whose match is at least 0.9, straight-line in log v between the two points that
    // straddle it, and never between zero and the first non-zero v.
    for shape in ["rw", "break"] {
        for n in [300usize, 1000, 3000, 10000, 30000] {
            for (si, st) in sigmas.iter().enumerate() {
                let mut below: Option<(f64, f64)> = None;
                let mut edge = None;
                for (vi, vt) in vs.iter().enumerate() {
                    let (m, _, _) = cell(shape, n, st, sig[si], vt, vv[vi]);
                    if m >= 0.9 {
                        edge = Some(match below {
                            None => vv[vi],
                            Some((lo_v, lo_m)) => {
                                let hi_v = vv[vi];
                                let hi_m = m;
                                if lo_v == 0.0 {
                                    hi_v
                                } else {
                                    let f = (0.9 - lo_m) / (hi_m - lo_m);
                                    (lo_v.ln() + f * (hi_v.ln() - lo_v.ln())).exp()
                                }
                            }
                        });
                        break;
                    }
                    below = Some((vv[vi], m));
                }
                match edge {
                    Some(e) => println!("EDGE|{shape}|{n}|{st}|v {e:.6}|measured"),
                    None => println!("EDGE|{shape}|{n}|{st}|v none|measured"),
                }
            }
        }
    }
}
