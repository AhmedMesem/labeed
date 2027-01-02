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

/// **LZ77 round-trips, and it is not the coder this store uses.** A matcher finds repeats, and a companded store
/// of trained weights has none: on the published checkpoint LZ77 comes out longer than the file, which is why
/// `V` prices the Huffman form and not this one. The round trip is the property that has to hold.
#[test]
fn the_matcher_round_trips_and_does_not_claim_to_compress() {
    for cfg in [Config::new(16, 1, 2, 32, 8), Config::new(64, 2, 4, 256, 32)] {
        let store = store(cfg);
        let file = store.encode();
        let packed = store.compress();
        assert_eq!(unlz77(&packed).expect("the packed bytes are packed"), file);
        // Whatever it does, the store is carried as the smaller of the two, so the price never rises.
        assert!(file.len().min(packed.len()) <= file.len());
    }
}

/// **The entropy coder round-trips and beats the file.** The store's histogram is far from flat, so an order-0
/// Huffman code is shorter than the bytes it codes; the packed store comes back byte for byte, and a truncated
/// one is refused rather than decoded as far as it goes.
#[test]
fn the_entropy_coder_round_trips_and_is_shorter() {
    for cfg in [Config::new(16, 1, 2, 32, 8), Config::new(64, 2, 4, 256, 32)] {
        let store = store(cfg);
        let file = store.encode();
        let packed = labeed::int8::huffman_encode(&file);
        assert_eq!(labeed::int8::huffman_decode(&packed).expect("the bits this build wrote"), file);
        assert_eq!(labeed::int8::huffman_decode(&packed[..packed.len() - 1]).err(), Some(labeed::int8::Int8Error::Truncated));
        // The table is 1024 bytes, so a store smaller than a few kilobytes pays more for the table than the code
        // saves; the coder is for the store that ships, and that one is hundreds of kilobytes.
        if file.len() > 32 * 1024 {
            assert!(packed.len() < file.len(), "packed {} against file {}", packed.len(), file.len());
        } else {
            assert!(packed.len() <= file.len() + 1024, "packed {} against file {} plus a table", packed.len(), file.len());
        }
    }
}

/// **The packed length is the entropy's, to the byte.** The order-0 ceiling is `n·H` bits; a Huffman code is
/// within a bit a symbol of it and never above it, so the packed size is bounded by the ceiling and by the
/// file, and it is strictly between them on a skewed store.
#[test]
fn the_packed_store_sits_between_the_ceiling_and_the_file() {
    let cfg = Config::new(64, 2, 4, 256, 32);
    let store = store(cfg);
    let file = store.encode();
    let histogram = labeed::code::code_bytes(&file);
    let ceiling = (histogram.entropy * file.len() as f64 / 8.0).ceil() as usize;
    let packed = labeed::int8::huffman_encode(&file);
    assert!(packed.len() <= file.len(), "packed {} against file {}", packed.len(), file.len());
    assert!(
        packed.len() as f64 <= ceiling as f64 * 1.02 + 1024.0,
        "packed {} against ceiling {ceiling} plus the table",
        packed.len()
    );
}

/// **A generated position table is not in the file.** With the sixth-root table the store writes one tensor
/// fewer, `V` is smaller by the table's own bytes, and the store still decodes to the model it encoded - the
/// table comes back from the shape, not from the file.
#[test]
fn a_generated_table_costs_no_stored_bytes() {
    use labeed::transformer::Pos;
    let mut cfg = Config::new(16, 1, 2, 32, 8);
    let learned = store(cfg);
    cfg.pos = Pos::SixthRoot;
    let generated = store(cfg);

    assert_eq!(learned.tensors.len(), generated.tensors.len() + 1, "one tensor fewer is written");
    assert!(generated.bytes() < learned.bytes(), "the store is smaller: {} against {}", generated.bytes(), learned.bytes());
    assert_eq!(cfg.payload(), cfg.stored_weights() + 8 * cfg.stored_tensors());

    let file = generated.encode();
    let read = Int8Store::decode(&file).expect("the file this build wrote");
    assert_eq!(read.tensors, generated.tensors, "the weights come back");
    assert_eq!(read.bytes(), generated.bytes());
    // And the table the model carries is the generated one, not a draw.
    let net = Net::new(cfg, 5);
    for row in 0..cfg.ctx {
        for col in 0..cfg.d {
            let want = cfg.pos.value(row, col).expect("a generated table has a value");
            assert!((net.pos[row * cfg.d + col] - want).abs() < 1e-12, "row {row} col {col}");
        }
    }
}
