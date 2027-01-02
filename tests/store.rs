//! **One file, and the same store on both sides of it.**
//!
//! The round trip is bit for bit: every tensor, the step, the optimiser, and the fact table's rows come back
//! the same numbers, and `J` on a text is the same `J`. The refusals are the other half of the claim: a file
//! of another version, a file with the wrong magic, and a file that stops in the middle are reads that fail
//! with a reason instead of stores with a zero where a weight was.

use labeed::facts::Facts;
use labeed::store::{Store, VERSION};
use labeed::transformer::{self, Ablate, Adam, Config, Net};

const TEXT: &str = "tests/line/text.txt";

fn text() -> Vec<u8> {
    std::fs::read(TEXT).expect("the fixture is in the tree")
}

fn store() -> Store {
    let cfg = Config::new(16, 2, 4, 32, 8);
    let net = Net::new(cfg, 7);
    let mut adam = Adam::new(&net.tensors());
    adam.t = 1_350;
    let mut facts = Facts::new(4, 0.25);
    facts.insert(b"labe", b'e');
    facts.insert(b"abee", b'd');
    Store { net, step: 1_350, adam, facts }
}

/// **The bytes written and the bytes read back are the same store**, tensor for tensor and bit for bit, and
/// `J` on the same text is the same number.
#[test]
fn the_store_round_trips() {
    let before = store();
    let bytes = before.encode();
    let after = Store::decode(&bytes).expect("a store this build wrote is a store this build reads");
    assert_eq!(before.net.cfg, after.net.cfg);
    assert_eq!(before.step, after.step);
    assert_eq!(before.adam.t, after.adam.t);
    assert_eq!(before.adam.beta1, after.adam.beta1);
    for (id, (left, right)) in before.net.tensors().iter().zip(after.net.tensors().iter()).enumerate() {
        assert_eq!(left.len(), right.len(), "tensor {id}");
        for (at, (one, two)) in left.iter().zip(right.iter()).enumerate() {
            assert_eq!(one.to_bits(), two.to_bits(), "tensor {id} number {at}: {one} against {two}");
        }
    }
    for (id, (left, right)) in before.adam.m.iter().zip(after.adam.m.iter()).enumerate() {
        assert_eq!(left, right, "adam.m {id}");
    }
    for (id, (left, right)) in before.adam.v.iter().zip(after.adam.v.iter()).enumerate() {
        assert_eq!(left, right, "adam.v {id}");
    }
    assert_eq!(before.facts.rows, after.facts.rows);
    assert_eq!(before.facts.k, after.facts.k);
    assert_eq!(before.facts.sure, after.facts.sure);
    assert_eq!(after.facts.get(b"labe"), Some(b'e'));
    assert_eq!(after.facts.bytes(), before.facts.bytes());

    let text = text();
    let (h_before, n_before) = transformer::price_text(&before.net, &text, Ablate::None);
    let (h_after, n_after) = transformer::price_text(&after.net, &text, Ablate::None);
    assert_eq!(n_before, n_after);
    assert_eq!(h_before.to_bits(), h_after.to_bits(), "H {h_before} against {h_after}");
    let j_before = labeed::objective(h_before, transformer::positions(n_before), before.net.bytes() + before.facts.bytes(), before.net.cfg.vocab);
    let j_after = labeed::objective(h_after, transformer::positions(n_after), after.net.bytes() + after.facts.bytes(), after.net.cfg.vocab);
    assert_eq!(j_before.to_bits(), j_after.to_bits(), "J {j_before} against {j_after}");
}

/// **An older file is refused by version, not read as the layout that happens to line up.**
#[test]
fn another_version_is_refused() {
    let mut bytes = store().encode();
    let at = 8; // the magic is eight bytes and the version is the four after it.
    bytes[at..at + 4].copy_from_slice(&(VERSION + 1).to_le_bytes());
    let error = Store::decode(&bytes).expect_err("a version this build does not write is a version it does not read");
    let message = error.to_string();
    assert!(message.contains(&format!("version {}", VERSION + 1)), "{message}");
    assert!(message.contains("refusing"), "{message}");
}

/// **A file that is not this store, and a file that stops in the middle, are reads that fail.**
#[test]
fn the_wrong_file_is_refused() {
    let mut bytes = store().encode();
    bytes[0] = b'X';
    assert!(Store::decode(&bytes).is_err());
    let full = store().encode();
    let short = &full[..full.len() / 2];
    let error = Store::decode(short).expect_err("half a store is not a store");
    assert!(error.to_string().contains("memory.bin ends at"), "{error}");
    let mut extra = full.clone();
    extra.push(0);
    assert!(Store::decode(&extra).is_err(), "a file with bytes the store does not use is not this store");
}

/// **The file is a file.** What is written to a path is what is read from it, and the length is the store's.
#[test]
fn the_file_is_the_store() {
    let path = std::env::temp_dir().join("labeed-memory-test.bin");
    let path = path.to_str().expect("a path");
    let before = store();
    let written = before.save(path).expect("a path in the temporary directory is writable");
    let after = Store::load(path).expect("the file this test wrote is the file it reads");
    assert_eq!(written, std::fs::metadata(path).expect("the file exists").len() as usize);
    assert_eq!(after.step, before.step);
    assert_eq!(after.facts.rows, before.facts.rows);
    assert_eq!(after.net.tensors().len(), before.net.tensors().len());
    let _ = std::fs::remove_file(path);
}

/// **The optimiser's count and the walk's count are one count.** A store whose two numbers differ is refused
/// by name, because a resume would carry the wrong bias correction into every update.
#[test]
fn a_store_with_two_step_counts_is_refused() {
    let mut before = store();
    before.adam.t = 1_349;
    let bytes = before.encode();
    let error = Store::decode(&bytes).expect_err("a store written by two walks is not a store");
    let message = error.to_string();
    assert!(message.contains("step 1350"), "{message}");
    assert!(message.contains("adam.t 1349"), "{message}");
}
