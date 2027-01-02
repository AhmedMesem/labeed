//! **Four stored objects over one candidate loop, in the space that has room for them.**
//!
//! The program space of `experiments/2027-01-02` measures the four objects against a learning effect of
//! `log2(131,072) = 17` bits a domain, and nothing bigger than a few bits can pay there. This binary is the
//! same four objects in the other space: a text, where `N·H` is tens of thousands of bits a domain and a
//! store of a hundred bytes is `800` bits.
//!
//! **The candidate loop is the search, and it is `src/bin/online.rs`'s.** A solution is a map, a move is one
//! chunk's training, and a candidate is accepted only when
//!
//!     ΔJ = N_chunk·ΔH_chunk + N_replay·ΔH_replay + 8·ΔV < 0
//!
//! so the search has an elite set (the accepted maps), a rejected set (the refused candidates), and a `J`
//! per candidate. The four arms are four stored objects over that set:
//!
//!   1 penalty     features (16-bit windows) that recur in a refused candidate's worst positions are
//!                 down-weighted in the next candidate's training. Store: the window -> penalty table.
//!   2 patterns    windows that recur in an accepted candidate's best positions are injected as extra
//!                 training rows for the next candidate. Store: the pattern list.
//!   3 delta       the candidate is the accepted map plus a rank-`r` correction trained on the chunk, not a
//!                 retrain. Store: the correction, `2·d·r` bytes.
//!   4 classifier  a threshold on `H` over a 256-position probe predicts the gate's sign, so most candidates
//!                 are never priced on the full held text. Store: the two coefficients.
//!
//! `composite` is all four over one archive (the accepted maps and the refused candidates' records),
//! described once, and the question is whether that is cheaper than the sum of the four.
//!
//! Two domains, and both numbers the owner asked for: `H` on held text of the domain the model was built on
//! (A), and `H` on held text of the second domain (B) after learning on A, against a map trained on B from
//! scratch with the same budget. `J` prices the store every arm keeps.

use std::collections::HashMap;
use std::process::ExitCode;
use std::str::FromStr;

use labeed::adapter::{self, Adapter};
use labeed::latent::{self, Map};
use labeed::{objective, BITS};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|value| value.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

/// The 16-bit window that ends at a position, as the feature every arm reads.
fn window(text: &[u8], at: usize) -> u16 {
    let a = if at >= 1 { text[at - 1] as u16 } else { 0 };
    let b = text[at] as u16;
    (a << 8) | b
}

/// The rows a price reads: a sample of the chunk at an odd stride, because the gate is a measurement and a
/// full pass over every chunk is a clock rather than a model number. The stride is odd for the reason the
/// map's own trainer's is: an even stride reads the same bit offsets of every byte and prices one of them.
fn sample_rows(text: &[u8], d: usize, want: usize) -> Vec<(Vec<f64>, u8)> {
    let rows = latent::positions(text, d);
    let mut stride = rows.len().div_ceil(want.max(1)).max(1);
    if stride % 2 == 0 {
        stride += 1;
    }
    rows.into_iter().step_by(stride).collect()
}

fn loss(map: &Map, x: &[f64], bit: u8, steps: usize) -> f64 {
    let trace = latent::forward(map, x, steps, true);
    let p = if bit == 1 { trace.p } else { 1.0 - trace.p };
    -p.max(1e-12).log2()
}

/// One pass over `rows`, weighted, with the same clip and the same mean the map's own trainer uses.
fn train_weighted(
    map: &mut Map,
    rows: &[(Vec<f64>, u8)],
    weights: &[f64],
    rate: f64,
    steps: usize,
    cap: usize,
    clip: f64,
) -> usize {
    let d = map.d;
    let stride = rows.len().div_ceil(cap.max(1)).max(1);
    let stride = if stride % 2 == 0 { stride + 1 } else { stride };
    let mut gw = vec![0.0; d * d];
    let mut gb = vec![0.0; d];
    let mut go = vec![0.0; d];
    let mut total = 0.0;
    let mut seen = 0usize;
    for (at, (x, bit)) in rows.iter().enumerate().step_by(stride) {
        let w = weights.get(at).copied().unwrap_or(1.0);
        let grad = latent::backward(map, x, *bit, steps, true);
        for i in 0..d * d {
            gw[i] += w * grad.w[i];
        }
        for i in 0..d {
            gb[i] += w * grad.b[i];
            go[i] += w * grad.out[i];
        }
        total += w;
        seen += 1;
    }
    if seen == 0 || total == 0.0 {
        return 0;
    }
    let mean = 1.0 / total;
    let mut norm = 0.0;
    for value in gw.iter().chain(gb.iter()).chain(go.iter()) {
        norm += (value * mean) * (value * mean);
    }
    norm = norm.sqrt();
    let scale = if norm > clip { clip / norm } else { 1.0 };
    for i in 0..d * d {
        map.w[i] -= rate * scale * gw[i] * mean;
    }
    for i in 0..d {
        map.b[i] -= rate * scale * gb[i] * mean;
        map.out[i] -= rate * scale * go[i] * mean;
    }
    stride
}

fn train_adapter(
    base: &Map,
    adapter: &mut Adapter,
    rows: &[(Vec<f64>, u8)],
    rate: f64,
    steps: usize,
    cap: usize,
    clip: f64,
) -> usize {
    let d = base.d;
    let stride = rows.len().div_ceil(cap.max(1)).max(1);
    let stride = if stride % 2 == 0 { stride + 1 } else { stride };
    let grown = adapter.grown(base);
    let mut dw = vec![0.0; d * d];
    let mut seen = 0usize;
    for (x, bit) in rows.iter().step_by(stride) {
        let grad = latent::backward(&grown, x, *bit, steps, true);
        for at in 0..d * d {
            dw[at] += grad.w[at];
        }
        seen += 1;
    }
    if seen == 0 {
        return 0;
    }
    let mean = 1.0 / seen as f64;
    let (mut dleft, mut dright) = adapter.backward(&dw);
    for value in dleft.iter_mut().chain(dright.iter_mut()) {
        *value *= mean;
    }
    let norm: f64 = dleft
        .iter()
        .chain(dright.iter())
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let scale = if norm > clip { clip / norm } else { 1.0 };
    for (value, grad) in adapter.left.iter_mut().zip(dleft.iter()) {
        *value -= rate * scale * grad;
    }
    for (value, grad) in adapter.right.iter_mut().zip(dright.iter()) {
        *value -= rate * scale * grad;
    }
    stride
}

/// The adapter values whose byte changed, which is what a write to the correction costs.
fn changed(before: &Adapter, after: &Adapter) -> usize {
    before
        .left
        .iter()
        .chain(before.right.iter())
        .zip(after.left.iter().chain(after.right.iter()))
        .filter(|(a, b)| a != b)
        .count()
}

/// The bytes that differ between two stores at the grain the file holds.
fn written(before: &Map, after: &Map) -> usize {
    let mut count = 0usize;
    for (a, b) in before.w.iter().zip(after.w.iter()) {
        if a != b {
            count += 1;
        }
    }
    for (a, b) in before.b.iter().zip(after.b.iter()) {
        if a != b {
            count += 1;
        }
    }
    for (a, b) in before.out.iter().zip(after.out.iter()) {
        if a != b {
            count += 1;
        }
    }
    if before.eta != after.eta {
        count += 1;
    }
    count
}

/// **The store of one arm**, and the bytes it costs.
#[derive(Default)]
struct Store {
    /// 1. window -> penalty, in sixteenths, so one entry is three bytes.
    penalty: HashMap<u16, u8>,
    /// 2. the injected windows, two bytes each.
    patterns: Vec<u16>,
    /// 3. the correction beside the accepted map.
    delta: Option<Adapter>,
    /// 4. the classifier: a threshold on the probe's change, eight bytes.
    classifier: Option<f64>,
    /// The pairs the gate has priced, for the classifier to fit on: (probe change, did it pay).
    pairs: Vec<(f64, bool)>,
    /// The composite's archive: how many accepted maps it holds, and how many refusals it recorded.
    elites: usize,
    rejects: usize,
}

impl Store {
    fn bytes(&self, arm: &str) -> usize {
        match arm {
            "penalty" => self.penalty.len() * 3,
            "patterns" => self.patterns.len() * 2,
            "delta" => self.delta.as_ref().map_or(0, |adapter| adapter.bytes()),
            "classifier" | "badfilter" => self.classifier.map_or(0, |_| 8),
            "composite" => {
                // The archive once: every accepted map at the map's own size, every recorded refusal as
                // the four numbers the gate kept (its ΔH on the chunk and on the replay, as two f64).
                self.elites * (16 * 16 + 16 + 16 + 1) + self.rejects * 16 + self.penalty.len() * 3
                    + self.patterns.len() * 2
                    + self.delta.as_ref().map_or(0, |adapter| adapter.bytes())
                    + self.classifier.map_or(0, |_| 8)
            }
            _ => 0,
        }
    }
}

fn main() -> ExitCode {
    let arm = std::env::var("ARM").unwrap_or_else(|_| "baseline".to_string());
    let a_train_path = std::env::var("TEXT_A").unwrap_or_else(|_| "corpus/a.txt".to_string());
    let a_held_path = std::env::var("HELD_A").unwrap_or_else(|_| "corpus/a-held.txt".to_string());
    let b_train_path = std::env::var("TEXT_B").unwrap_or_else(|_| "corpus/b.txt".to_string());
    let b_held_path = std::env::var("HELD_B").unwrap_or_else(|_| "corpus/b-held.txt".to_string());
    let a_train = read(&a_train_path);
    let a_held = read(&a_held_path);
    let b_train = read(&b_train_path);
    let b_held = read(&b_held_path);

    let d: usize = env_number("D", 16);
    let seed: u64 = env_number("SEED", 11);
    let epochs: usize = env_number("EPOCHS", 100);
    let cap: usize = env_number("CAP", 4093);
    let rate: f64 = env_number("RATE", 0.5);
    let chunk: usize = env_number("CHUNK", 4096);
    let per_chunk: usize = env_number("PER_CHUNK", 2048);
    let rank: usize = env_number("RANK", 4);
    let probe_bytes: usize = env_number("PROBE", 512);
    let price_rows: usize = env_number("PRICE_ROWS", 8192);
    let chunk_epochs: usize = env_number("CHUNK_EPOCHS", 40);
    // A threshold pinned from another run, so the bad filter can be the same object with the comparison
    // flipped instead of a different object with its own fit.
    let pinned: Option<f64> = std::env::var("THRESHOLD").ok().and_then(|value| value.parse().ok());
    let clip: f64 = 1.0;
    let steps = latent::depth(d);
    let m = steps + 1;

    if arm == "sweep" {
        // **The gate's resolution, per text.** One pass over a chunk moves a weight by about 1e-4 and the
        // map's byte is 1/8, so a candidate that has not written a byte is not a candidate. This prints the
        // bytes a chunk writes at each pass count, on whichever text `TEXT_B` names.
        let mut base = Map::new(seed, d);
        base.quantize();
        latent::train(&mut base, &a_train, epochs, rate, steps, cap, clip);
        base.quantize();
        let piece = &b_train[..b_train.len().min(chunk)];
        let rows = latent::positions(piece, d);
        let (h_before, _) = latent::bits_per_position(&base, piece, steps, true);
        for passes in [1usize, 2, 4, 8, 16, 32, 64, 128] {
            let mut candidate = base.clone();
            for _ in 0..passes {
                train_weighted(&mut candidate, &rows, &vec![1.0; rows.len()], rate, steps, per_chunk, clip);
            }
            candidate.quantize();
            let (h_after, _) = latent::bits_per_position(&candidate, piece, steps, true);
            println!(
                "SWEEP|text {b_train_path}|passes {passes}|positions {per_chunk}|bytes written {}|H before {h_before:.6}|H after {h_after:.6}|dH {:+.6}|measured",
                written(&base, &candidate),
                h_after - h_before
            );
        }
        return ExitCode::SUCCESS;
    }

    // The store the old domain leaves: the map, trained the way the tree trains it.
    let mut map = Map::new(seed, d);
    map.quantize();
    let base_stride = latent::train(&mut map, &a_train, epochs, rate, steps, cap, clip);
    map.quantize();
    // The map the old domain leaves, kept as it is: the delta arm grows this one and never retrains it, so
    // the correction is the arm's store and not a second copy of the model.
    let base_map = map.clone();

    // The replay the gate reads, and the probe the classifier reads: both from the old domain, both bytes.
    let replay: Vec<u8> = a_held[..a_held.len().min(4096)].to_vec();
    let probe: Vec<u8> = a_held[a_held.len().min(4096)..a_held.len().min(4096 + probe_bytes)].to_vec();

    let (h_a_before, _n_a) = latent::bits_per_position(&map, &a_held, steps, true);
    let (h_b_before, _n_b) = latent::bits_per_position(&map, &b_held, steps, true);

    let mut store = Store::default();
    if let Some(threshold) = pinned {
        store.classifier = Some(threshold);
    }
    let mut accepted = 0usize;
    let mut refused = 0usize;
    let mut wrote = 0usize;
    let mut screened = 0usize;
    let mut covered = 0.0f64;
    // The bad filter's counterfactual: what the filter dropped, and whether it would have paid.
    let mut dropped = 0usize;
    let mut dropped_payers = 0usize;
    let mut forgone = 0.0f64;
    let mut priced = 0usize;
    let chunks = b_train.len() / chunk.max(1);

    for at in 0..chunks {
        let piece = &b_train[at * chunk..(at + 1) * chunk];
        let rows = latent::positions(piece, d);
        if rows.is_empty() {
            continue;
        }
        // **The candidate.** The delta arm grows the accepted map instead of retraining it; the other
        // three train a map on the chunk, with the weights their store asks for.
        let mut candidate = map.clone();
        let dv;
        if arm == "delta" || arm == "composite" {
            // The correction is kept across chunks: it is the arm's store, and a fresh draw every chunk
            // would be a retrain with extra steps and no memory in it. It is written beside `base_map`, so
            // the candidate is the old map plus the whole correction and never the correction twice.
            let mut adapter = store.delta.clone().unwrap_or_else(|| Adapter::new(seed + at as u64, d, rank));
            let mut was = adapter.clone();
            was.quantize();
            for _ in 0..chunk_epochs {
                train_adapter(&base_map, &mut adapter, &rows, rate, steps, per_chunk, clip);
            }
            adapter.quantize();
            dv = changed(&was, &adapter);
            candidate = adapter.grown(&base_map);
            store.delta = Some(adapter);
        } else {
            let mut weights = vec![1.0f64; rows.len()];
            let mut penalised = 0usize;
            if arm == "penalty" || arm == "composite" {
                for (i, (_x, _bit)) in rows.iter().enumerate() {
                    let w = window(piece, i.min(piece.len().saturating_sub(1)));
                    if let Some(penalty) = store.penalty.get(&w) {
                        weights[i] = 1.0 / (1.0 + *penalty as f64 / 4.0);
                        penalised += 1;
                    }
                }
            }
            let mut extra: Vec<(Vec<f64>, u8)> = Vec::new();
            if arm == "patterns" || arm == "composite" {
                // The injected patterns are windows, and a window is not a position: the rows they inject
                // are the chunk's own rows whose window is a pattern, promoted to a second pass.
                for (i, row) in rows.iter().enumerate() {
                    if store.patterns.contains(&window(piece, i.min(piece.len().saturating_sub(1)))) {
                        extra.push(row.clone());
                    }
                }
            }
            let mut all = rows.clone();
            let mut all_weights = weights.clone();
            for row in extra.iter() {
                all.push(row.clone());
                all_weights.push(1.0);
            }
            if arm == "penalty" || arm == "composite" {
                covered = penalised as f64 / rows.len().max(1) as f64;
            }
            // **A candidate has to write a byte to be a candidate.** One epoch over a chunk moves a weight by
            // about 1e-4 and the map's byte is 1/8, so a single pass leaves the store bit for bit the model it
            // started from and the gate is handed a candidate identical to the map: `CHUNK_EPOCHS` passes are
            // what make the move real, and the cost is printed as the search's work.
            for _ in 0..chunk_epochs {
                train_weighted(&mut candidate, &all, &all_weights, rate, steps, per_chunk, clip);
            }
            candidate.quantize();
            dv = written(&map, &candidate);
        }

        // **The pricing.** The classifier arm reads the probe first and skips the full gate when the probe
        // says the candidate will not pay; that is the object: a cheap feature in place of the price.
        let mut price = true;
        let probe_rows = sample_rows(&probe, d, 4096);
        let h_probe = adapter::bits(&candidate, &probe_rows, steps);
        let h_probe_before = adapter::bits(&map, &probe_rows, steps);
        let feature = (h_probe - h_probe_before) * (probe_rows.len() * BITS) as f64;
        let threshold = store.classifier;
        if (arm == "classifier" || arm == "composite") && threshold.is_some_and(|t| feature >= t) {
            price = false;
            screened += 1;
        }
        // **The bad filter**: the same object, the same store, the same threshold, and the comparison the
        // wrong way round. It screens out the candidates the probe says will pay, which is the one thing a
        // filter that costs bits must not do. Every dropped candidate is priced anyway as a counterfactual,
        // so the run can say how many payers it lost and how many bits that was.
        if arm == "badfilter" && threshold.is_some_and(|t| feature < t) {
            price = false;
            screened += 1;
            dropped += 1;
        }
        // A candidate the classifier will not pay for is refused, not accepted: the object replaces the
        // price, so the decision it replaces is the gate's and not "accept because nothing was measured".

        let mut accept = true;
        let mut dj = 0.0;
        if price {
            priced += 1;
        }
        if price || arm == "badfilter" {
            let chunk_rows = sample_rows(piece, d, price_rows);
            let replay_rows = sample_rows(&replay, d, price_rows.min(4096));
            let d_chunk = (adapter::bits(&candidate, &chunk_rows, steps)
                - adapter::bits(&map, &chunk_rows, steps))
                * (piece.len() * BITS) as f64;
            let d_rep = (adapter::bits(&candidate, &replay_rows, steps)
                - adapter::bits(&map, &replay_rows, steps))
                * (replay.len() * BITS) as f64;
            dj = d_chunk + d_rep + 8.0 * dv as f64;
            accept = dj < 0.0;
            if at < 3 || at % 6 == 0 {
                println!(
                    "GATE|chunk {at}|d chunk {d_chunk:+.1}|d replay {d_rep:+.1}|8dV {:.1}|dJ {dj:+.1}|{}|measured",
                    8.0 * dv as f64,
                    if accept { "accepted" } else { "refused" }
                );
            }
        }

        if !price {
            accept = false;
            if arm == "badfilter" && dj < 0.0 {
                dropped_payers += 1;
                forgone += -dj;
            }
        }
        if accept {
            map = candidate;
            wrote += dv;
            accepted += 1;
            if arm == "composite" {
                store.elites += 1;
            }
            // 2. the patterns: the windows at the chunk's best positions join the list.
            if arm == "patterns" || arm == "composite" {
                for (i, (x, bit)) in rows.iter().enumerate().take(32) {
                    if loss(&map, x, *bit, steps) < 0.5 {
                        let w = window(piece, i.min(piece.len().saturating_sub(1)));
                        if !store.patterns.contains(&w) && store.patterns.len() < 64 {
                            store.patterns.push(w);
                        }
                    }
                }
            }
        } else {
            refused += 1;
            if arm == "composite" {
                store.rejects += 1;
            }
            // 1. the penalty features: the windows at the refused candidate's worst positions.
            if arm == "penalty" || arm == "composite" {
                let mut worst: Vec<(f64, u16)> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, (x, bit))| {
                        (loss(&map, x, *bit, steps), window(piece, i.min(piece.len().saturating_sub(1))))
                    })
                    .collect();
                worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                for (_, w) in worst.iter().take(16) {
                    let entry = store.penalty.entry(*w).or_insert(0);
                    *entry = entry.saturating_add(1).min(15);
                }
            }
        }

        // 4. the classifier: a threshold on the probe's change, refit on every pair the gate has priced.
        // It predicts the gate's sign from a 512-byte probe instead of the full chunk and replay, and it is
        // the object that decides which candidates are never priced at all.
        if (arm == "classifier" || arm == "composite" || arm == "badfilter") && price && pinned.is_none() {
            store.pairs.push((feature, dj < 0.0));
            let yes = store.pairs.iter().filter(|(_f, pay)| *pay).count();
            let no = store.pairs.len() - yes;
            if yes > 0 && no > 0 {
                let mut best = (0.0f64, f64::INFINITY);
                for (value, _pay) in store.pairs.iter() {
                    let mut right = 0usize;
                    for (other, paid) in store.pairs.iter() {
                        if (*other < *value) == *paid {
                            right += 1;
                        }
                    }
                    let score = right as f64 / store.pairs.len() as f64;
                    if score > best.0 {
                        best = (score, *value);
                    }
                }
                store.classifier = Some(best.1);
            }
        }
    }

    // **The two numbers, on held text of both domains.** A is the domain the map was built on, B is the
    // second domain, and the from-scratch control is the same budget spent on B alone.
    let (h_a, n_a_full) = latent::bits_per_position(&map, &a_held, steps, true);
    let (h_b, n_b_full) = latent::bits_per_position(&map, &b_held, steps, true);
    let mut scratch = Map::new(seed, d);
    scratch.quantize();
    // **The same budget, not the same epoch count.** The loop spends `chunks * chunk_epochs * per_chunk`
    // position steps on the second domain; the control spends the same number on it and nothing else.
    // **The arm's whole compute, not only its second half.** The loop spends `chunks * chunk_epochs *
    // per_chunk` on B, and the map it starts from cost `epochs * cap` on A; a control that gets only the
    // first number is a control with less compute than the arm, and the arm's advantage would be the steps.
    let budget = chunks * chunk_epochs * per_chunk;
    let base_steps = epochs * cap;
    let scratch_epochs = ((budget + base_steps) / cap.max(1)).max(1);
    let scratch_stride = latent::train(&mut scratch, &b_train, scratch_epochs, rate, steps, cap, clip);
    scratch.quantize();
    let (h_scratch, n_scratch) = latent::bits_per_position(&scratch, &b_held, steps, true);

    let store_bytes = store.bytes(&arm);
    let v = map.bytes() + store_bytes;
    let j_scratch = objective(h_scratch, n_scratch, scratch.bytes(), m);

    println!(
        "ARM|{arm}|d {d}|depth {steps}|chunks {chunks}|chunk {chunk}|per chunk {per_chunk}|rate {rate}|seed {seed}|rank {rank}|measured"
    );
    println!(
        "BASE|map V {} bytes|stride {base_stride}|H A {h_a_before:.6}|H B {h_b_before:.6}|before the second domain|measured",
        map.bytes()
    );
    println!(
        "RUN|accepted {accepted}|refused {refused}|priced {priced}|screened {screened}|wrote {wrote} bytes|store {store_bytes} bytes|penalty {}|patterns {}|elite {}|measured",
        store.penalty.len(),
        store.patterns.len(),
        store.elites
    );
    println!(
        "HELD|H A {h_a:.6}|N A {n_a_full}|H B {h_b:.6}|N B {n_b_full}|bits a bit|measured"
    );
    println!(
        "SCRATCH|H B {h_scratch:.6}|N {n_scratch}|V {} bytes|stride {scratch_stride}|epochs {scratch_epochs}|positions {}|trained on B alone, the arm's whole budget|measured",
        scratch.bytes(),
        budget + base_steps
    );
    if arm == "badfilter" {
        let store_bits = 8.0 * store_bytes as f64;
        let per = if dropped_payers == 0 { 0.0 } else { forgone / dropped_payers as f64 };
        println!(
            "BADFILTER|screened {screened}|dropped {dropped}|would have paid {dropped_payers}|forgone {forgone:.1} bits|store {store_bits:.0} bits|break-even {:.1} dropped payers|measured",
            if per > 0.0 { store_bits / per } else { f64::INFINITY }
        );
    }
    println!(
        "SEARCH|arm {arm}|candidates {chunks}|priced {priced}|screened {screened}|full pricings saved {screened}|penalty coverage {covered:.3}|threshold {}|not a term in J|measured",
        store.classifier.map_or("none".to_string(), |t| format!("{t:.1}"))
    );
    let j_a = objective(h_a, n_a_full, v, m);
    let j_b = objective(h_b, n_b_full, v, m);
    println!(
        "PROGRAM|arm {arm}|A|NH {:.1} bits|8V {:.1} bits|log2M {:.4} bits|H {h_a:.6}|N {n_a_full}|V {v} bytes|J {j_a:.4}|measured",
        h_a * n_a_full as f64,
        8.0 * v as f64,
        (m as f64).log2()
    );
    println!(
        "PROGRAM|arm {arm}|B|NH {:.1} bits|8V {:.1} bits|log2M {:.4} bits|H {h_b:.6}|N {n_b_full}|V {v} bytes|J {j_b:.4}|measured",
        h_b * n_b_full as f64,
        8.0 * v as f64,
        (m as f64).log2()
    );
    println!(
        "SCRATCHJ|arm {arm}|B only|J {j_scratch:.4} bits|dJ B vs scratch {:+.4}|computed",
        j_scratch - j_b
    );
    ExitCode::SUCCESS
}
