//! **The store is a file, and its length is `V`.** Two shapes, two lengths: the file the store is written as,
//! and that file compressed. The first has to be exactly what `Config::bytes()` counts plus the header the file
//! has to carry; the second can never be longer than the first, and how much shorter it is says how much of the
//! store is structure rather than information.

use labeed::int8::{Int8Store, HEADER, unlz77};
use labeed::transformer::{Config, Net};

fn store(cfg: Config) -> Int8Store {
    let net = Net::new(cfg, 5);
    Int8Store::from_net(&net)
}

/// **The file is the price, plus the header, on two shapes.** No tolerance: the bytes the store is written as
/// are `Config::bytes()` and the header, and a disagreement is a defect in one of the two counts.
#[test]
fn the_file_is_the_count_and_the_header_on_two_shapes() {
    for cfg in [Config::new(16, 1, 2, 32, 8), Config::new(64, 2, 4, 256, 32)] {
        let store = store(cfg);
        let file = store.encode();
        assert_eq!(file.len(), store.bytes(), "the file and V are one number");
        assert_eq!(store.payload(), cfg.payload(), "the payload is what Config::payload counts");
        assert_eq!(store.shipped(), cfg.bytes(), "V is the container the store ships in");
        assert_eq!(store.bytes(), cfg.payload() + HEADER, "the store's own file is its payload and its header");
        assert_eq!(
            cfg.bytes(),
            store.bytes() + labeed::transformer::CONTAINER_HEADER,
            "V is the store's file and the container around it"
        );
        assert_eq!(HEADER, labeed::int8::INT8_MAGIC.len() + 7 * 8, "the header is the bytes the format spends");
        assert_eq!(store.bits(), (file.len() * labeed::BITS) as f64, "8V, in bits");
    }
}

/// **A store read back is the store written.** The shape, the scales and every weight, byte for byte.
#[test]
fn a_store_round_trips() {
    let cfg = Config::new(16, 1, 2, 32, 8);
    let store = store(cfg);
    let read = Int8Store::decode(&store.encode()).expect("the file this build wrote");
    assert_eq!(read.cfg.vocab, store.cfg.vocab);
    assert_eq!(read.tensors.len(), store.tensors.len());
    assert_eq!(read.tensors, store.tensors);
    assert_eq!(read.bytes(), store.bytes());
}

/// **Compression is never a loss.** The compressed length is at most the file's, and the bytes come back.
#[test]
fn the_compressed_store_is_never_longer_and_comes_back() {
    for cfg in [Config::new(16, 1, 2, 32, 8), Config::new(64, 2, 4, 256, 32)] {
        let store = store(cfg);
        let file = store.encode();
        let packed = store.compress();
        assert!(packed.len() <= file.len(), "packed {} against {}", packed.len(), file.len());
        assert_eq!(unlz77(&packed).expect("the packed bytes are packed"), file);
    }
}
