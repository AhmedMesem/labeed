//! **The cache is the same model, and it is the same arithmetic.** A cached token has to give the logits the
//! uncached forward gives for the same position, memory included, or the cache is a second model that happens
//! to look like the first. The comparison is bit for bit: the two run the same sums in the same order.

use labeed::cache::{Cache, forward_cached};
use labeed::transformer::{self, Ablate, Config, Net};

fn memory(d: usize, rows: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|r| (0..d).map(|i| 0.1 * ((r * d + i) % 7) as f64 - 0.3).collect())
        .collect()
}

/// **The logits are the same bits**, with a memory and without one.
#[test]
fn the_cache_is_the_same_model() {
    let cfg = Config::new(16, 2, 4, 32, 8);
    let net = Net::new(cfg, 5);
    let tokens: Vec<u16> = (0..6).map(|i| 20 + i as u16).collect();
    for rows in [0usize, 3] {
        let mem = memory(cfg.d, rows);
        let trace = transformer::forward_seq(&net, &mem, &tokens, Ablate::None);
        let mut cache = Cache::new(&net, &mem);
        assert_eq!(cache.len(), rows);
        assert_eq!(cache.mem, rows);
        for t in 0..tokens.len() {
            let logits = forward_cached(&net, &mut cache, tokens[t], t);
            for v in 0..cfg.vocab {
                let want = trace.logits[rows + t][v];
                assert_eq!(logits[v].to_bits(), want.to_bits(), "row {rows} position {t} token {v}: {} against {want}", logits[v]);
            }
        }
        assert_eq!(cache.len(), rows + tokens.len());
    }
}

/// **The cache grows by one a token and the memory is written once.** A cache made from three memory rows and
/// fed five tokens holds eight positions in every layer, and the memory's own keys do not move.
#[test]
fn the_cache_holds_the_memory_once() {
    let cfg = Config::new(16, 1, 4, 32, 8);
    let net = Net::new(cfg, 9);
    let mem = memory(cfg.d, 3);
    let mut cache = Cache::new(&net, &mem);
    let first: Vec<Vec<f64>> = cache.layers[0].k[..3].to_vec();
    for t in 0..5 {
        forward_cached(&net, &mut cache, 40 + t as u16, t);
    }
    assert_eq!(cache.len(), 8);
    for layer in cache.layers.iter() {
        assert_eq!(layer.k.len(), 8);
        assert_eq!(layer.v.len(), 8);
    }
    assert_eq!(cache.layers.len(), cfg.layers);
    assert_eq!(cache.layers[0].k[..3].to_vec(), first, "the memory's keys were rewritten");
}
