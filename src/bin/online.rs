//! **The online objective: the model updates as the text streams, and the writes are priced.**
//!
//! The law prices a model by `J = N·H + 8V + log2 M`. Offline, `V` is the store the walk ends with. Online, the
//! store is written to as the text arrives, so the description of the model is its first store plus every byte
//! it wrote afterwards: `8·V_0 + 8·Σ ΔV_t`, with `ΔV_t` the weights whose value at the grain the file holds
//! changed in that update. The text costs `Σ -log2 p(x_t)` under the model that stood when each byte arrived.
//!
//!     J(T) = Σ_{t≤T} -log2 p(x_t) + 8·V_0 + 8·Σ_t ΔV_t + log2 M
//!
//! and the question the run answers is whether the second sum is smaller than the bits the updates saved:
//! a model that updates pays for every write, and a write that does not earn its eight bits is a write the
//! law charges for and the text does not repay.
//!
//! Three numbers, one text, one budget:
//!   STATIC   the model at its first store, predicting the whole stream: `N·H_0 + 8V_0`.
//!   ONLINE   the same model updating once a chunk, its writes counted: `Σ bits + 8V_0 + 8ΣΔV`.
//!   OFFLINE  the same model trained on the whole text with the same number of position steps, then priced:
//!            `N·H_off + 8V_final`. It has seen the text it is priced on, so it is an upper bound and the line
//!            says so.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::latent::{self, Map};
use labeed::objective;

/// **The replay buffer**: a sample of what has already streamed, kept as bytes because bytes are what it
/// costs. It is stored state and not a cache: a byte in it is eight bits of `V` from the moment it is kept,
/// and the gate that reads it pays for it whether or not the update it judges is accepted.
fn keep(replay: &mut Vec<u8>, piece: &[u8], cap: usize) {
    replay.extend_from_slice(piece);
    // Past the cap the sample is thinned by half rather than truncated: a buffer that dropped its oldest
    // bytes would be a buffer that only ever holds the present, and the point of it is the past.
    while replay.len() > cap {
        let mut thinned = Vec::with_capacity(replay.len() / 2);
        for at in (0..replay.len()).step_by(2) {
            thinned.push(replay[at]);
        }
        *replay = thinned;
    }
}

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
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

fn main() -> ExitCode {
    let path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let text = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{path}: {error}");
            return ExitCode::from(2);
        }
    };
    let d: usize = env_number("D", 16);
    let seed: u64 = env_number("SEED", 11);
    let chunk: usize = env_number("CHUNK", 512);
    let rate: f64 = env_number("RATE", 0.5);
    let clip: f64 = env_number("CLIP", 1.0);
    let total_steps: usize = env_number("TOTAL_STEPS", 409_600);
    let offline_epochs: usize = env_number("EPOCHS", 100);
    let offline_cap: usize = env_number("CAP", 4096);
    let replay_cap: usize = env_number("REPLAY", 4096);
    let gate = std::env::var("GATE").map(|value| value != "0").unwrap_or(true);
    let steps = latent::depth(d);

    // The stream: chunks of `chunk` bytes, and the budget spread over them in position steps.
    let chunks = text.len() / chunk;
    if chunks == 0 {
        eprintln!("{path}: {} bytes is shorter than a chunk of {chunk}", text.len());
        return ExitCode::from(2);
    }
    let per_chunk = (total_steps / chunks).max(1);

    let mut map = Map::new(seed, d);
    map.quantize();
    let v0 = map.bytes();

    let mut bits_seen = 0.0f64;
    let mut positions_seen = 0usize;
    let mut wrote = 0usize;
    let mut updates = 0usize;
    let mut accepted = 0usize;
    let mut refused = 0usize;
    let mut replay: Vec<u8> = Vec::new();
    for at in 0..chunks {
        let piece = &text[at * chunk..(at + 1) * chunk];
        // Predict the chunk with the model that stands now, then update on it. The order is the point: the
        // bytes are priced before the model is allowed to learn them.
        let (h, n) = latent::bits_per_position(&map, piece, steps, true);
        bits_seen += h * n as f64;
        positions_seen += n;
        // **The gate.** An update is proposed on the chunk and accepted only when it pays on the new text
        // and does not cost the old text more than it saves: `N_new·ΔH_new + N_replay·ΔH_replay + 8·ΔV < 0`.
        // Without the gate the update is permanent, which is what this run used to do and what `GATE=0` runs
        // again, so the two are one text and one budget with one condition between them.
        let mut candidate = map.clone();
        latent::train(&mut candidate, piece, 1, rate, steps, per_chunk, clip);
        candidate.quantize();
        let dv = written(&map, &candidate);
        let mut dj = 0.0;
        let mut accepted_now = true;
        if gate && !replay.is_empty() {
            let (h_new_before, n_new) = latent::bits_per_position(&map, piece, steps, true);
            let (h_new_after, _) = latent::bits_per_position(&candidate, piece, steps, true);
            let (h_rep_before, n_rep) = latent::bits_per_position(&map, &replay, steps, true);
            let (h_rep_after, _) = latent::bits_per_position(&candidate, &replay, steps, true);
            let d_new = (h_new_after - h_new_before) * (n_new * 8) as f64;
            let d_rep = (h_rep_after - h_rep_before) * (n_rep * 8) as f64;
            dj = d_new + d_rep + 8.0 * dv as f64;
            accepted_now = dj < 0.0;
            if !accepted_now {
                refused += 1;
            }
        }
        if accepted_now {
            map = candidate;
            wrote += dv;
            accepted += 1;
        }
        keep(&mut replay, piece, replay_cap);
        updates += 1;
        let j = bits_seen
            + 8.0 * (v0 + replay.len()) as f64
            + 8.0 * wrote as f64
            + ((steps + 1) as f64).log2();
        if updates <= 3 || updates % 100 == 0 || updates == chunks {
            println!(
                "ONLINE|update {updates}|bytes {}|N {positions_seen}|bits {bits_seen:.4}|8dV {:.4}|V {}|replay {} bytes|dJ {dj:.4}|{}|J {j:.4}|H {:.6}|measured",
                (at + 1) * chunk,
                8.0 * wrote as f64,
                v0 + replay.len(),
                replay.len(),
                if accepted_now { "accepted" } else { "refused" },
                bits_seen / positions_seen as f64,
            );
        }
    }

    // The static model: the same first store, predicting the whole stream.
    let (h_static, n_static) = latent::bits_per_position(&Map::new(seed, d), &text, steps, true);
    let j_static = objective(h_static, n_static, v0, steps + 1);

    // The offline model: the same text, the same number of position steps, the walk the tree already has.
    let mut off = Map::new(seed, d);
    off.quantize();
    latent::train(&mut off, &text, offline_epochs, rate, steps, offline_cap, clip);
    off.quantize();
    let (h_off, n_off) = latent::bits_per_position(&off, &text, steps, true);
    let j_off = objective(h_off, n_off, off.bytes(), steps + 1);

    let j_online = bits_seen
        + 8.0 * (v0 + replay.len()) as f64
        + 8.0 * wrote as f64
        + ((steps + 1) as f64).log2();
    println!(
        "SUMMARY|text {path}|bytes {}|chunk {chunk}|updates {updates}|gate {}|accepted {accepted}|refused {refused}|wrote {wrote} bytes|replay cap {replay_cap}|replay {} bytes|budget {total_steps} positions|per chunk {per_chunk}|d {d}|depth {steps}|seed {seed}|rate {rate}|measured",
        text.len(),
        if gate { "on" } else { "off" },
        replay.len()
    );
    println!(
        "STATIC|H {h_static:.6}|N {n_static}|bits {:.4}|8V {:.4}|J {j_static:.4}|bits a bit|measured",
        h_static * n_static as f64,
        8.0 * v0 as f64
    );
    println!(
        "ONLINE|H {:.6}|N {positions_seen}|bits {bits_seen:.4}|8V {:.4}|8dV {:.4}|8 replay {:.4}|J {j_online:.4}|bits a bit|measured",
        bits_seen / positions_seen as f64,
        8.0 * (v0 + replay.len()) as f64,
        8.0 * wrote as f64,
        8.0 * replay.len() as f64,
    );
    println!(
        "OFFLINE|H {h_off:.6}|N {n_off}|bits {:.4}|8V {:.4}|J {j_off:.4}|seen the text yes|bits a bit|measured",
        h_off * n_off as f64,
        8.0 * off.bytes() as f64
    );
    println!(
        "PAYS|online against static {:.4}|online against offline {:.4}|bits saved {:.4}|bits written {:.4}|computed",
        j_static - j_online,
        j_off - j_online,
        (h_static * n_static as f64) - bits_seen,
        8.0 * wrote as f64
    );
    ExitCode::SUCCESS
}
