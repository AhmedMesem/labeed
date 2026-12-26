//! The reference ladder, on a command line.
//!
//! `measure` is the ladder every number in this tree is quoted against: it builds the
//! table from the training text and prices the test text position by position. This
//! binary is the entry point it did not have. Nothing here chooses a number; the
//! lengths, the start and the step come from the environment so a run can be repeated
//! exactly and its line compared to the one it is being compared to.
//!
//! ```text
//! TRAIN=... TEST=... LENGTHS=1,2,3,4,5,6,7,8 ./target/release/reference
//! TEST_BYTES=512 ./target/release/reference      # the ladder on the first 512 bytes
//! ```

use rutrix::hex::measure;

fn main() {
    let path = |name: &str, fallback: &str| -> String {
        std::env::var(name).unwrap_or_else(|_| fallback.to_string())
    };
    let train_path = path("TRAIN", "/downloads/arabic_train_clean.txt");
    let test_path = path("TEST", "/downloads/arabic_test_clean.txt");
    let lengths: Vec<usize> = path("LENGTHS", "1,2,3,4,5,6,7,8")
        .split(',')
        .filter_map(|piece| piece.trim().parse().ok())
        .collect();
    let start: usize = path("START", "0").parse().unwrap_or(0);
    let stride: usize = path("STRIDE", "1").parse().unwrap_or(1);
    let split = path("SPLIT", "clean");
    let train = std::fs::read(&train_path).expect("the training text");
    let mut test = std::fs::read(&test_path).expect("the test text");
    if let Some(limit) = std::env::var("TEST_BYTES").ok().and_then(|v| v.parse::<usize>().ok()) {
        test.truncate(limit);
    }
    let line = measure(&train, &test, &lengths, start, stride, &split);
    println!("{}|{}|{}|measured", line.text(), train_path, test_path);
}
