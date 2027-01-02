//! **The clock: a token with the cache against a token without it.**
//!
//! Both paths are the same weights and the same logits. Without the cache, a token at position `t` recomputes
//! the window `0..=t` from the start: every earlier position's keys and values are built again. With the cache
//! they are read. The run prints the microseconds a token takes at several contexts, both ways, and the ratio.

use std::time::Instant;

use labeed::cache::{Cache, forward_cached};
use labeed::transformer::{self, Ablate, Config, Net};

fn main() {
    let d: usize = std::env::var("D").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let layers: usize = std::env::var("LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let heads: usize = std::env::var("HEADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let ff: usize = std::env::var("FF").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let ctx: usize = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let net = Net::new(Config::new(d, layers, heads, ff, ctx), 11);
    let tokens: Vec<u16> = (0..ctx).map(|i| (i * 37 % 251) as u16).collect();
    println!("CONFIG|d {d}|layers {layers}|heads {heads}|ff {ff}|ctx {ctx}|measured");

    // Without the cache: every token recomputes the window it sits in.
    for len in [16usize, 32, 64] {
        if len > ctx {
            continue;
        }
        let start = Instant::now();
        let mut sink = 0.0;
        for t in 0..len {
            let trace = transformer::forward_seq(&net, &[], &tokens[..=t], Ablate::None);
            sink += trace.logits[t][tokens[t] as usize];
        }
        let elapsed = start.elapsed().as_secs_f64() / len as f64;
        println!("UNCACHED|context {len}|tokens {len}|us a token {:.3}|sink {sink:.6}|measured", elapsed * 1e6);
    }

    // With the cache: the memory is written once and every token is its own row.
    for len in [16usize, 32, 64] {
        if len > ctx {
            continue;
        }
        let start = Instant::now();
        let mut cache = Cache::new(&net, &[]);
        let mut sink = 0.0;
        for t in 0..len {
            let logits = forward_cached(&net, &mut cache, tokens[t], t);
            sink += logits[tokens[t] as usize];
        }
        let elapsed = start.elapsed().as_secs_f64() / len as f64;
        println!("CACHED|context {len}|tokens {len}|us a token {:.3}|sink {sink:.6}|measured", elapsed * 1e6);
    }

    // The memory rows: written once, then read by every token.
    let mem: Vec<Vec<f64>> = (0..4).map(|r| (0..d).map(|i| 0.01 * ((r + i) % 5) as f64).collect()).collect();
    let start = Instant::now();
    let mut cache = Cache::new(&net, &mem);
    let mut sink = 0.0;
    for t in 0..32 {
        let logits = forward_cached(&net, &mut cache, tokens[t], t);
        sink += logits[tokens[t] as usize];
    }
    let elapsed = start.elapsed().as_secs_f64() / 32.0;
    println!("MEMORY|rows 4|tokens 32|us a token {:.3}|sink {sink:.6}|measured", elapsed * 1e6);
}
