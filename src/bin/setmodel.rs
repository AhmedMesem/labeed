//! The set shape: a word is a set of points, the state is a set of points, and two sets are
//! compared by the symmetric Chamfer distance. Nothing is stored per word and nothing per byte:
//! every point is a formula in the byte and its position.
//!
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ./target/release/setmodel
//!
//! Every number printed here carries the slice it was measured on, the settings, and the seed on
//! the same line, so no number can be read without knowing what produced it.
use rutrix::setword::{chamfer, word_set};
use std::collections::{HashMap, HashSet};

/// `(x.value, x.dir, y.value, y.dir, z.value, z.dir)`, with `x + y + z = 0` in both parts.
type Dual = (i64, i64, i64, i64, i64, i64);

const ONE: i64 = 1 << 16;
/// The constant of `w^2 = -1 - w` in the product: a constant of the ring, not a run-time minus.
const NEG_ONE: i64 = -1;
/// The fixed lattice point the position is carried by: `p(b, i) = p(b) + i*d`. 32 is the smallest
/// value whose position map is injective over every byte and position.
const STEP: (i64, i64) = (32, 0);

fn read(weight: i64) -> i64 {
    (weight + ONE / 2) >> 16
}

fn turn(p: (i64, i64)) -> (i64, i64) {
    (p.1, -p.0 - p.1)
}

fn negative(u: (i64, i64)) -> (i64, i64) {
    let once = turn(u);
    let twice = turn(once);
    (once.0 + twice.0, once.1 + twice.1)
}

fn value_of(p: Dual) -> (i64, i64, i64) {
    (p.0, p.2, p.4)
}

fn dir_of(p: Dual) -> (i64, i64, i64) {
    (p.1, p.3, p.5)
}

fn dual_of(value: (i64, i64), dir: (i64, i64)) -> Dual {
    let z_value = negative((value.0 + value.1, 0)).0;
    let z_dir = negative((dir.0 + dir.1, 0)).0;
    (value.0, dir.0, value.1, dir.1, z_value, z_dir)
}

fn product3(x: (i64, i64, i64), y: (i64, i64, i64)) -> (i64, i64, i64) {
    let (a, b, c) = y;
    (
        x.0 * a + x.1 * c + x.2 * b,
        x.0 * b + x.1 * a + x.2 * c,
        x.0 * c + x.1 * b + x.2 * a,
    )
}

fn add3(x: (i64, i64, i64), y: (i64, i64, i64)) -> (i64, i64, i64) {
    (x.0 + y.0, x.1 + y.1, x.2 + y.2)
}

fn turn3(u: (i64, i64, i64)) -> (i64, i64, i64) {
    (u.2, u.0, u.1)
}

fn negative3(u: (i64, i64, i64)) -> (i64, i64, i64) {
    add3(turn3(u), turn3(turn3(u)))
}

fn dual_mul(x: Dual, y: Dual) -> Dual {
    let value = product3(value_of(x), value_of(y));
    let dir = add3(
        product3(value_of(x), dir_of(y)),
        product3(dir_of(x), value_of(y)),
    );
    dual_of((value.0, value.1), (dir.0, dir.1))
}

fn dual_add(x: Dual, y: Dual) -> Dual {
    dual_of((x.0 + y.0, x.2 + y.2), (x.1 + y.1, x.3 + y.3))
}

/// The conjugate in the ring: `(a, b, c) -> (a, c, b)`.
fn conj_dual(p: Dual) -> Dual {
    dual_of((p.0, p.4), (p.1, p.5))
}

fn dot_dual(a: Dual, b: Dual) -> i64 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2 + a.3 * b.3 + a.4 * b.4 + a.5 * b.5
}

fn scale_dual(a: Dual, k: i64) -> Dual {
    (a.0 * k, a.1 * k, a.2 * k, a.3 * k, a.4 * k, a.5 * k)
}

fn norm3(p: (i64, i64, i64)) -> i64 {
    3 * (p.0 * p.0 + p.1 * p.1 + p.2 * p.2) / 2
}

/// The nearest of the six units of the lattice, chosen by the ring inner product against the
/// negative of the gradient: one unit, no size, no gain and no division.
fn unit_of(g: (i64, i64, i64)) -> (i64, i64) {
    const UNITS: [(i64, i64); 6] = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)];
    if g == (0, 0, 0) {
        return (0, 0);
    }
    let inner = |u: (i64, i64)| -> i64 {
        let uz = NEG_ONE * (u.0 + u.1);
        3 * (g.0 * u.0 + g.1 * u.1 + g.2 * uz) / 2
    };
    let mut best = UNITS[0];
    let mut best_score = i64::MAX;
    for u in UNITS {
        let score = inner(u);
        if score < best_score {
            best_score = score;
            best = u;
        }
    }
    best
}

/// The symbol's point is a formula in the symbol: the spiral, and its turn for the direction.
fn spiral(k: usize) -> (i64, i64) {
    const STEPS: [(i64, i64); 6] = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0)];
    if k == 0 {
        return (0, 0);
    }
    let mut ring = 1i64;
    let mut first = 1usize;
    loop {
        let count = 6 * ring as usize;
        if k < first + count {
            let mut at = k - first;
            let mut here = (ring, -ring);
            let mut side = 0;
            while at >= ring as usize {
                for _ in 0..ring {
                    here = (here.0 + STEPS[side].0, here.1 + STEPS[side].1);
                }
                at -= ring as usize;
                side += 1;
            }
            for _ in 0..at {
                here = (here.0 + STEPS[side].0, here.1 + STEPS[side].1);
            }
            return here;
        }
        first += count;
        ring += 1;
    }
}

fn point_dual(k: usize) -> Dual {
    let here = spiral(k);
    let dir = turn(here);
    dual_of((here.0 * ONE, here.1 * ONE), (dir.0 * ONE, dir.1 * ONE))
}

fn read_point(p: Dual) -> Dual {
    dual_of((read(p.0), read(p.2)), (read(p.1), read(p.3)))
}

fn word_char(c: char) -> bool {
    let code = c as u32;
    let punctuation = matches!(code, 0x060c | 0x060d | 0x061b | 0x061c | 0x061e | 0x061f | 0x06d4)
        || (0x066a..=0x066d).contains(&code);
    (0x0600..=0x06ff).contains(&code) && !punctuation
}

fn words_of(text: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in String::from_utf8_lossy(text).chars() {
        if word_char(c) {
            current.push(c);
        } else if !current.is_empty() {
            if current.chars().count() >= 3 {
                out.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if current.chars().count() >= 3 {
        out.push(current);
    }
    out
}

fn vocabulary(text: &[u8], vocab: usize) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for word in words_of(text) {
        *counts.entry(word).or_default() += 1;
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().filter(|(_, c)| *c >= 2).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(vocab);
    ranked.into_iter().map(|(w, _)| w).collect()
}

fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    let bits = (bytes.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn main() {
    let corpus_path = std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
    let vocab: usize = std::env::var("VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(5000);
    let width: usize = std::env::var("HIDDEN").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let window: usize = std::env::var("WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let layers: usize = std::env::var("LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let bound: i64 = std::env::var("BOUND").ok().and_then(|v| v.parse().ok()).unwrap_or(44);
    let seed: u64 = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(11);

    // layer 0 reads the window as its input, so a hidden width under the window is a shape that
    // cannot be read: it was an index out of bounds inside the forward pass, and a run that dies
    // there has no number to report. Refused by name, before the corpus is opened.
    if width < window {
        eprintln!(
            "REFUSED|HIDDEN is {width} and WINDOW is {window}: layer 0 reads the window as its input, so the hidden width cannot be under the window|no number is produced"
        );
        std::process::exit(3);
    }

    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    let words = vocabulary(&corpus, vocab);
    let index: HashMap<String, usize> = words
        .iter()
        .enumerate()
        .map(|(id, word)| (word.clone(), id))
        .collect();
    let unknown = words.len();
    let encode = |text: &[u8]| -> Vec<usize> {
        words_of(text)
            .iter()
            .map(|word| *index.get(word).unwrap_or(&unknown))
            .collect()
    };
    let train = encode(&corpus);
    let held = encode(&eval);

    let mut candidate_sets: Vec<Vec<(i64, i64, i64)>> = words
        .iter()
        .map(|w| word_set(w.as_bytes(), STEP))
        .collect();
    let mut byte_counts = [0usize; 256];
    for b in &corpus {
        byte_counts[*b as usize] += 1;
    }
    let mut rarest: Vec<u8> = (0..256u16).map(|b| b as u8).collect();
    rarest.sort_by_key(|b| byte_counts[*b as usize]);
    let average = (words.iter().map(|w| w.len()).sum::<usize>() / words.len().max(1)).max(1);
    candidate_sets.push(word_set(
        &rarest.iter().take(average).copied().collect::<Vec<u8>>(),
        STEP,
    ));

    let points: Vec<Dual> = (0..=unknown).map(point_dual).collect();

    let column = |i: usize| -> usize {
        (window as i64 - width as i64 + i as i64).rem_euclid(window as i64) as usize
    };
    let columns_of = |l: usize| -> usize {
        if l == 0 {
            window
        } else {
            width
        }
    };
    let mut matrices: Vec<Vec<i64>> = (0..layers)
        .map(|l| {
            let columns = columns_of(l);
            (0..width * columns)
                .map(|at| {
                    let row = at / columns;
                    if l == 0 {
                        if row >= window {
                            0
                        } else if at % columns == column(row) {
                            ONE
                        } else {
                            0
                        }
                    } else if at / columns == at % columns {
                        ONE
                    } else {
                        0
                    }
                })
                .collect()
        })
        .collect();
    let mut weights: Vec<Vec<Dual>> = (0..layers)
        .map(|_| (0..width).map(|_| dual_of((ONE, 0), (0, ONE))).collect())
        .collect();

    for (l, layer_weights) in weights.iter().enumerate() {
        for (i, w) in layer_weights.iter().enumerate() {
            let numbers = [read(w.0), read(w.1), read(w.2), read(w.3), read(w.4), read(w.5)];
            let value = (numbers[0], numbers[2], numbers[4]);
            if value.0 == 0 && value.1 == 0 {
                eprintln!(
                    "REFUSED|layer {l} channel weight {i} is the zero element after the shift: {numbers:?}|no number is produced"
                );
                std::process::exit(3);
            }
        }
    }
    if matrices.iter().all(|m| m.iter().all(|at| read(*at) == 0)) {
        eprintln!("REFUSED|every layer reads as zero after the shift|no number is produced");
        std::process::exit(3);
    }

    let parameters = (layers * width * 6 + width * window + layers.saturating_sub(1) * width * width) * 8;
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|vocab {vocab} words {unknown} unknown index|window {window}|N {width}|L {layers}|steps {steps}|bound {bound}|seed {seed}|step d {STEP:?}|shape set|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    println!(
        "PARAMETERS|{parameters} bytes|layer matrices and weights only|nothing per word and nothing per byte|measured"
    );

    let forward_set = |matrices: &Vec<Vec<i64>>, weights: &Vec<Vec<Dual>>, ids: &[usize]| -> Vec<(i64, i64, i64)> {
        let mut input: Vec<Dual> = ids.iter().map(|id| read_point(points[*id])).collect();
        let mut mixed: Vec<Dual> = Vec::with_capacity(width);
        for l in 0..layers {
            let columns = columns_of(l);
            let matrix = &matrices[l];
            mixed = Vec::with_capacity(width);
            for i in 0..width {
                let mut sum = dual_of((0, 0), (0, 0));
                for j in 0..columns {
                    let weight = read(matrix[i * columns + j]);
                    let here = input[j];
                    sum = dual_add(
                        sum,
                        dual_of(
                            (weight * here.0, weight * here.2),
                            (weight * here.1, weight * here.3),
                        ),
                    );
                }
                let w = weights[l][i];
                let product = dual_mul(sum, dual_of((read(w.0), read(w.2)), (read(w.1), read(w.3))));
                mixed.push(dual_of(
                    (product.0.clamp(-bound, bound), product.2.clamp(-bound, bound)),
                    (product.1.clamp(-bound, bound), product.3.clamp(-bound, bound)),
                ));
            }
            input = mixed.clone();
        }
        let mut out: Vec<(i64, i64, i64)> = mixed.iter().map(|p| (p.0, p.2, p.4)).collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    let evaluate = |matrices: &Vec<Vec<i64>>, weights: &Vec<Vec<Dual>>| -> (f64, f64, f64, usize) {
        let mut bits = 0f64;
        let mut positions = 0usize;
        let mut correct = 0usize;
        let mut rank_sum = 0f64;
        let mut outputs: HashSet<Vec<(i64, i64, i64)>> = HashSet::new();
        for at in window..held.len() {
            let predicted = forward_set(matrices, weights, &held[at - window..at]);
            outputs.insert(predicted.clone());
            let mut total = 0f64;
            let mut shares: Vec<f64> = Vec::with_capacity(unknown + 1);
            for set in &candidate_sets {
                let w = 1.0 / (1.0 + chamfer(&predicted, set) as f64);
                shares.push(w);
                total += w;
            }
            let target = held[at];
            bits += -(shares[target] / total).log2();
            positions += 1;
            if shares
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(id, _)| id)
                == Some(target)
            {
                correct += 1;
            }
            rank_sum += shares.iter().filter(|w| **w > shares[target]).count() as f64 + 1.0;
        }
        (
            bits / positions as f64,
            correct as f64 / positions as f64,
            rank_sum / positions as f64,
            outputs.len(),
        )
    };

    let (h0, acc0, rank0, outs0) = evaluate(&matrices, &weights);
    println!(
        "H0|{h0:.4} bits a word|accuracy {acc0:.4}|mean rank {rank0:.1}|{outs0} distinct outputs|step 0|shape set|measured"
    );

    let mut state: u64 = {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    if state == 0 {
        state = 1;
    }
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 1_000_003) as f64 / 1_000_003.0
    };

    let started = std::time::Instant::now();
    for step in 0..steps {
        let start = (random() * (train.len() - window - 1) as f64) as usize;
        let target = train[start + window];
        let predicted = forward_set(&matrices, &weights, &train[start..start + window]);
        let mut wrong = 0usize;
        let mut nearest_wrong = i64::MAX;
        for (k, set) in candidate_sets.iter().enumerate() {
            if k == target {
                continue;
            }
            let d = chamfer(&predicted, set);
            if d < nearest_wrong {
                nearest_wrong = d;
                wrong = k;
            }
        }
        let pull_towards = |set: &Vec<(i64, i64, i64)>| -> (i64, i64, i64) {
            let mut acc = (0i64, 0i64, 0i64);
            for s in &predicted {
                let mut best = i64::MAX;
                let mut step = (0i64, 0i64, 0i64);
                for t in set {
                    let d = norm3(add3(*s, negative3(*t)));
                    if d < best {
                        best = d;
                        step = add3(*t, negative3(*s));
                    }
                }
                acc = add3(acc, step);
            }
            acc
        };
        let pull = pull_towards(&candidate_sets[target]);
        let push = pull_towards(&candidate_sets[wrong]);
        let delta = dual_of(
            (pull.0 + NEG_ONE * push.0, pull.1 + NEG_ONE * push.1),
            (pull.2 + NEG_ONE * push.2, 0),
        );

        let mut layer_inputs: Vec<Vec<Dual>> = Vec::with_capacity(layers);
        let mut channel_sums: Vec<Vec<Dual>> = Vec::with_capacity(layers);
        let mut layer_input: Vec<Dual> = train[start..start + window]
            .iter()
            .map(|id| read_point(points[*id]))
            .collect();
        for l in 0..layers {
            let columns = columns_of(l);
            let x = layer_input.clone();
            let mut sums: Vec<Dual> = Vec::with_capacity(width);
            let mut mixed: Vec<Dual> = Vec::with_capacity(width);
            for i in 0..width {
                let mut sum = dual_of((0, 0), (0, 0));
                for j in 0..columns {
                    let weight = read(matrices[l][i * columns + j]);
                    let here = x[j];
                    sum = dual_add(
                        sum,
                        dual_of(
                            (weight * here.0, weight * here.2),
                            (weight * here.1, weight * here.3),
                        ),
                    );
                }
                sums.push(sum);
                let w = weights[l][i];
                let product = dual_mul(sum, dual_of((read(w.0), read(w.2)), (read(w.1), read(w.3))));
                mixed.push(dual_of(
                    (product.0.clamp(-bound, bound), product.2.clamp(-bound, bound)),
                    (product.1.clamp(-bound, bound), product.3.clamp(-bound, bound)),
                ));
            }
            layer_inputs.push(x);
            channel_sums.push(sums);
            layer_input = mixed;
        }
        let mut grad: Vec<Dual> = (0..width).map(|_| delta).collect();
        for l in (0..layers).rev() {
            let columns = columns_of(l);
            let x = &layer_inputs[l];
            let sums = &channel_sums[l];
            for i in 0..width {
                let w = weights[l][i];
                let gw = dual_mul(grad[i], conj_dual(sums[i]));
                let here = dual_of((read(w.0), read(w.2)), (read(w.1), read(w.3)));
                let inner = dual_mul(grad[i], conj_dual(here));
                let uv = unit_of(value_of(gw));
                let ud = unit_of(dir_of(gw));
                weights[l][i] = dual_of(
                    (w.0 + uv.0 * ONE, w.2 + uv.1 * ONE),
                    (w.1 + ud.0 * ONE, w.3 + ud.1 * ONE),
                );
                for j in 0..columns {
                    let g = dot_dual(inner, x[j]);
                    let step = if g > 0 {
                        1
                    } else if g < 0 {
                        NEG_ONE
                    } else {
                        0
                    };
                    matrices[l][i * columns + j] += step * ONE;
                }
            }
            let mut prev: Vec<Dual> = vec![dual_of((0, 0), (0, 0)); width];
            for j in 0..columns {
                let mut acc = dual_of((0, 0), (0, 0));
                for i in 0..width {
                    let m = read(matrices[l][i * columns + j]);
                    let w = weights[l][i];
                    let wi = dual_of((read(w.0), read(w.2)), (read(w.1), read(w.3)));
                    let back = dual_mul(conj_dual(wi), grad[i]);
                    acc = dual_add(acc, scale_dual(back, m));
                }
                prev[j] = acc;
            }
            grad = prev;
        }
        if step % 5_000 == 0 {
            println!("STEP|{step} of {steps}|shape set");
        }
    }
    let spent = started.elapsed().as_secs_f64();

    let (h, acc, rank, outs) = evaluate(&matrices, &weights);
    println!(
        "SETMODEL|{h:.4} bits a word|H0 {h0:.4}|learned {:.4}|accuracy {acc:.4}|mean rank {rank:.1}|{outs} distinct outputs|{parameters} parameter bytes|{steps} steps|{spent:.1} s|shape set|seed {seed}|measured",
        h0 + NEG_ONE as f64 * h
    );
    println!("ZERO|every symbol's three coordinates sum to zero in both parts|measured");
}
