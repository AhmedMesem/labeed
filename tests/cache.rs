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

/// **A kept cache is a store, and its file is bit for bit.** The bytes the cache is written as are the bytes it
/// is charged for, and a cache read back gives the same logits it gave before it was written - not close ones.
#[test]
fn a_kept_cache_round_trips_and_is_priced_by_its_bytes() {
    let cfg = Config::new(16, 2, 4, 32, 8);
    let net = Net::new(cfg, 5);
    let mem = memory(cfg.d, 3);
    let tokens: Vec<u16> = (0..4).map(|i| 30 + i as u16).collect();

    let mut cache = Cache::new(&net, &mem);
    for (t, token) in tokens.iter().enumerate() {
        forward_cached(&net, &mut cache, *token, t);
    }

    let bytes = cache.encode();
    assert_eq!(bytes.len(), cache.bytes(), "the file and the price are one number");
    assert_eq!(cache.bits(), (bytes.len() * labeed::BITS) as f64, "a kept cache is charged at 8 a byte");

    let mut read = Cache::decode(&bytes).expect("the file this build wrote is the file it reads");
    assert_eq!(read.mem, cache.mem);
    assert_eq!(read.len(), cache.len());
    // The same token at the same position, from the cache that was kept and the cache that was read back.
    let pos = cache.len();
    let kept = forward_cached(&net, &mut cache, 50, pos);
    let loaded = forward_cached(&net, &mut read, 50, pos);
    for v in 0..cfg.vocab {
        assert_eq!(loaded[v].to_bits(), kept[v].to_bits(), "token {v}: {} against {}", loaded[v], kept[v]);
    }

    // A file that is not this one, and a file that stops in the middle, are both refused.
    assert_eq!(Cache::decode(b"labeed-store 1\n").err(), Some(labeed::cache::CacheFileError::NotACache));
    assert_eq!(Cache::decode(&bytes[..bytes.len() - 8]).err(), Some(labeed::cache::CacheFileError::Truncated));
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(Cache::decode(&longer).err(), Some(labeed::cache::CacheFileError::Trailing));
}
