//! The reference ladder, as a command: the table built from the training text and priced on the test
//! text position by position, which is the ladder every number in this tree is quoted against. This is
//! the harness that was src/bin/reference.rs, kept line for line.

use rutrix::hex::measure;

use crate::flags::Flags;
use crate::say;
use crate::util::read;

pub fn run(flags: &Flags) -> Result<bool, String> {
    let train_path = flags.value("train").unwrap_or("/downloads/arabic_train_clean.txt");
    let test_path = flags.value("test").unwrap_or("/downloads/arabic_test_clean.txt");
    let lengths: Vec<usize> = flags
        .value("lengths")
        .unwrap_or("1,2,3,4,5,6,7,8")
        .split(',')
        .filter_map(|piece| piece.trim().parse().ok())
        .collect();
    let start = flags.number("start", 0)?;
    let stride = flags.number("stride", 1)?;
    let split = flags.value("split").unwrap_or("clean");
    let train = read(train_path)?;
    let mut test = read(test_path)?;
    if let Some(limit) = flags.value("test-bytes") {
        let limit: usize = limit.parse().map_err(|_| format!("--test-bytes {limit} is not a number"))?;
        test.truncate(limit);
    }
    let line = measure(&train, &test, &lengths, start, stride, split);
    say!("{}|{}|{}|measured", line.text(), train_path, test_path);
    Ok(true)
}
