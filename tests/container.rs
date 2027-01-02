//! **One shipped file, and its length is `V`.** The container holds the sections a store ships - the weights,
//! the fact table - and nothing of the working file: `memory.bin` is scratch and is not in it. The tests here
//! hold the format: the length is the sections plus their headers, a container read back is the container
//! written, and the header bytes are counted rather than free.

use labeed::container::{Container, CONTAINER_MAGIC};
use labeed::int8::Int8Store;
use labeed::transformer::{Config, Net};

fn store_and_table(cfg: Config) -> (Vec<u8>, Vec<u8>) {
    let net = Net::new(cfg, 5);
    let weights = Int8Store::from_net(&net).encode();
    let facts: Vec<u8> = (0..300u32).map(|i| (i % 251) as u8).collect();
    (weights, facts)
}

/// **The container is its sections and its headers, and `V` is that length.** No tolerance: the file length,
/// `bytes()` and the sum of the parts are one number.
#[test]
fn the_container_is_its_sections_and_its_headers() {
    let cfg = Config::new(16, 1, 2, 32, 8);
    let (weights, facts) = store_and_table(cfg);
    let mut container = Container::new();
    container.push("weights", weights.clone()).expect("a fresh name");
    container.push("facts", facts.clone()).expect("a fresh name");

    let file = container.encode();
    assert_eq!(file.len(), container.bytes(), "the file and V are one number");
    assert_eq!(container.payload(), weights.len() + facts.len(), "the payload is the sections");
    assert_eq!(container.bits(), (file.len() * labeed::BITS) as f64, "8V, in bits");
    assert_eq!(
        container.bytes(),
        CONTAINER_MAGIC.len() + 8 + (16 + "weights".len() + weights.len()) + (16 + "facts".len() + facts.len()),
        "the header and every section header are counted"
    );
    // A header is priced, so a container is never shorter than its payload.
    assert!(container.bytes() > container.payload(), "the headers are not free");
}

/// **A container read back is the container written**, section for section, and the weights section is a
/// store that still decodes.
#[test]
fn a_container_round_trips_and_its_weights_still_decode() {
    let cfg = Config::new(16, 1, 2, 32, 8);
    let (weights, facts) = store_and_table(cfg);
    let mut container = Container::new();
    container.push("weights", weights.clone()).expect("a fresh name");
    container.push("facts", facts.clone()).expect("a fresh name");

    let read = Container::decode(&container.encode()).expect("the file this build wrote");
    assert_eq!(read.names(), vec!["weights", "facts"]);
    assert_eq!(read.section("weights"), Some(weights.as_slice()));
    assert_eq!(read.section("facts"), Some(facts.as_slice()));
    assert_eq!(read.section("nothing"), None);
    assert_eq!(read.bytes(), container.bytes());

    let store = Int8Store::decode(read.section("weights").expect("the weights are there")).expect("a store");
    assert_eq!(store.shipped(), cfg.bytes(), "the weights section is the store, and V is the container it ships in");

    // A name that is already in the container is refused rather than shadowed.
    assert!(container.push("weights", vec![0]).is_err());
    assert_eq!(Container::decode(b"labeed-int8 1\nnot a container").err(), Some(labeed::container::ContainerError::NotAContainer));
    let file = container.encode();
    assert_eq!(Container::decode(&file[..file.len() - 1]).err(), Some(labeed::container::ContainerError::Truncated));
    let mut longer = file.clone();
    longer.push(0);
    assert_eq!(Container::decode(&longer).err(), Some(labeed::container::ContainerError::Trailing));
}
