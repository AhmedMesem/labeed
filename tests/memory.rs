//! **Does the file the run writes make the next run better?**
//!
//! `net` loads `WEIGHTS` if it is there and saves it when the run ends, so `memory.bin` is the whole memory of the model
//! across runs. These checks are what makes a measurement of it possible: the file the run writes is the file the next run
//! reads, the same set twice with nothing carried is the same run, and the two arms on one set are the same set with the
//! same store.
//!
//! What they do not say is which arm is better. That is the number the set prints and it goes in the report with the line
//! it came from; a test that asserts one arm wins is a test that fails the day the model improves.

use std::path::Path;
use std::process::Command;

/// **A run with the lesson's own rate named**, so a read back can be a read and not a second lesson.
fn run_quiet(weights: &Path, seed: &str, set: &str, rate: Option<&str>, lr: Option<&str>) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_net"));
    command
        .env("SET", set)
        .env("SEED", seed)
        .env("WEIGHTS", weights)
        .env_remove("HARD")
        .env_remove("SCORER");
    if let Some(rate) = rate {
        command.env("RATE", rate);
    }
    if let Some(lr) = lr {
        command.env("LR", lr);
    }
    let out = command.output().expect("the binary runs");
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let mut run = Run::default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("WEIGHTS|") {
            let cells: Vec<&str> = rest.split('|').collect();
            match cells[1] {
                "fresh" => run.fresh = true,
                kind @ ("loaded" | "saved") => {
                    let bytes: usize = cells[2]
                        .split_whitespace()
                        .next()
                        .and_then(|number| number.parse().ok())
                        .unwrap_or_else(|| panic!("the {kind} line has no byte count: {line}"));
                    if kind == "loaded" {
                        run.loaded = Some(bytes);
                    } else {
                        run.saved = Some(bytes);
                    }
                }
                "not saved" => {}
                other => panic!("a WEIGHTS line this file does not know: {other} in {line}"),
            }
        }
        if let Some(rest) = line.strip_prefix("TRAIN-END|") {
            let count = |key: &str| -> usize {
                rest.split('|')
                    .find_map(|cell| cell.strip_prefix(&format!("{key} ")))
                    .unwrap_or_else(|| panic!("no `{key}` on the line: {line}"))
                    .parse()
                    .unwrap_or_else(|_| panic!("the `{key}` cell is not a number: {line}"))
            };
            run.problems = count("problems");
            run.taught = count("taught");
            run.model_solved = count("model solved");
        }
        if let Some(rest) = line.strip_prefix("J-CUMULATIVE|") {
            let cell = |key: &str| -> f64 {
                rest.split('|')
                    .find_map(|cell| cell.strip_prefix(&format!("{key} ")))
                    .unwrap_or_else(|| panic!("no `{key}` on the line: {line}"))
                    .parse()
                    .unwrap_or_else(|_| panic!("the `{key}` cell is not a number: {line}"))
            };
            run.charge = cell("8V once");
            run.j = cell("J-CUMULATIVE");
        }
    }
    run
}

/// One run of the set, and the numbers this file reads.
#[derive(Default)]
struct Run {
    fresh: bool,
    saved: Option<usize>,
    loaded: Option<usize>,
    problems: usize,
    taught: usize,
    model_solved: usize,
    charge: f64,
    j: f64,
}

/// **A run of `net` on the easy set.** `rate = 0` freezes the weights, so two arms that differ only in the file differ only
/// in the memory.
fn run(weights: &Path, seed: &str, set: &str, rate: Option<&str>) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_net"));
    command
        .env("SET", set)
        .env("SEED", seed)
        .env("WEIGHTS", weights)
        .env_remove("HARD")
        .env_remove("SCORER");
    if let Some(rate) = rate {
        command.env("RATE", rate);
    }
    let out = command.output().expect("the binary runs");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    let mut run = Run::default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("WEIGHTS|") {
            // `WEIGHTS|set easy|loaded|50 bytes|400 bits|"path"|sha ...|measured`, and `fresh` in place of the count.
            let cells: Vec<&str> = rest.split('|').collect();
            match cells[1] {
                "fresh" => run.fresh = true,
                kind @ ("loaded" | "saved") => {
                    let bytes: usize = cells[2]
                        .split_whitespace()
                        .next()
                        .and_then(|number| number.parse().ok())
                        .unwrap_or_else(|| panic!("the {kind} line has no byte count: {line}"));
                    if kind == "loaded" {
                        run.loaded = Some(bytes);
                    } else {
                        run.saved = Some(bytes);
                    }
                }
                // **A run that could not write says so**, and the file it started with is the one it still has.
                "not saved" => {}
                other => panic!("a WEIGHTS line this file does not know: {other} in {line}"),
            }
        }
        if let Some(rest) = line.strip_prefix("J-CUMULATIVE|") {
            // The set's line is the last one: the run prints it again after every problem.
            let cell = |key: &str| -> f64 {
                rest.split('|')
                    .find_map(|cell| cell.strip_prefix(&format!("{key} ")))
                    .unwrap_or_else(|| panic!("no `{key}` on the line: {line}"))
                    .split_whitespace()
                    .next()
                    .expect("a number")
                    .parse()
                    .unwrap_or_else(|_| panic!("`{key}` is not a number: {line}"))
            };
            run.problems = cell("problems") as usize;
            run.taught = cell("taught") as usize;
            run.model_solved = cell("model solved") as usize;
            run.charge = cell("8V once");
            run.j = cell("J-CUMULATIVE");
        }
    }
    run
}

fn dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).expect("a directory");
    dir
}

#[test]
fn the_file_the_run_writes_is_the_file_the_next_run_reads() {
    let dir = dir("labeed-memory-round-trip");
    let path = dir.join("m.bin");
    let _ = std::fs::remove_file(&path);
    let wrote = run(&path, "1", "40", None);
    assert!(wrote.fresh, "a run with no file did not say it started fresh");
    let saved = wrote.saved.expect("the run saved no weights");
    assert_eq!(
        std::fs::metadata(&path).expect("the file").len() as usize,
        saved,
        "the bytes on disk are not the bytes the run said it wrote"
    );
    // **The store is the file.** `8V once` is what the set is charged for carrying the model, and it is the file's own
    // length at eight bits a byte - a store charged for less than it takes is a store nobody ships.
    assert_eq!(wrote.charge, saved as f64 * 8.0, "the charge is not the file's bytes at eight bits each");
    // **Read back with the learning rate at zero**, so the second run writes the numbers it read: a run that learns may
    // grow a unit or prune a weight, and then a different size is the lesson and not the file.
    // **Read back with the lesson's rate at zero too**: the floor lesson is given on every run, and a scorer taught
    // twice is a different table and a different size - the round trip is the file, not the lesson.
    let read = run_quiet(&path, "1", "40", Some("0"), Some("0"));
    assert_eq!(read.loaded, Some(saved), "the next run did not read the bytes the first one wrote");
    assert_eq!(read.saved, Some(saved), "reading the file and writing it back changed its size");
}

#[test]
fn the_same_set_twice_with_nothing_carried_is_the_same_run() {
    let dir = dir("labeed-memory-twice");
    let first_path = dir.join("a.bin");
    let second_path = dir.join("b.bin");
    let _ = std::fs::remove_file(&first_path);
    let _ = std::fs::remove_file(&second_path);
    let first = run(&first_path, "1", "40", None);
    let second = run(&second_path, "1", "40", None);
    assert!(first.fresh && second.fresh, "one of the two runs found a file to load");
    assert_eq!(first.taught, second.taught, "two runs of one set taught different numbers");
    assert_eq!(first.model_solved, second.model_solved, "two runs of one set solved different numbers");
    assert_eq!(first.j.to_bits(), second.j.to_bits(), "two runs of one set printed two J's");
}

/// **The same set twice: with the memory carried and without it.** The first arm runs with no file and writes one; the
/// second reads it back with the learning rate at zero, so the only thing that differs between the arms is the file. The
/// numbers are printed by the test and asserted nowhere beyond the set and the store: which arm wins is the measurement,
/// and a test that holds it holds the model where it is.
#[test]
fn the_same_set_twice_with_memory_carried_and_without() {
    let dir = dir("labeed-memory-two-arms");
    let path = dir.join("m.bin");
    let _ = std::fs::remove_file(&path);
    let trained = run(&path, "1", "40", None);
    assert!(trained.fresh, "the training arm did not start fresh");
    // **The carried arm reads and does not learn**: the floor lesson is given on every run, and a scorer taught twice is
    // a different table and a different store, which would be a comparison of two files and not of the same one.
    let carried = run_quiet(&path, "1", "40", Some("0"), Some("0"));
    assert_eq!(carried.loaded, trained.saved, "the carried arm did not read what the training arm wrote");
    assert_eq!(carried.problems, trained.problems, "the two arms ran different sets");
    assert_eq!(carried.charge, trained.charge, "the carried model is charged a different store");
    println!(
        "MEMORY|set 40|carried taught {} solved {} J {:.4}|without taught {} solved {} J {:.4}|the store {:.0} bits both ways",
        carried.taught, carried.model_solved, carried.j, trained.taught, trained.model_solved, trained.j, carried.charge
    );
}

/// **A lesson reaches the weights the file carries.** Every problem the run teaches prints `weights moved`, and the sum
/// over a set is the lesson that landed. A set whose lessons all moved nothing is a file that carries a model nobody
/// taught, which is what the run did while the lesson was skipped whenever a scorer was ranked above the model. The
/// second arm runs the same set with the learning rate at zero, so the two files differ in the lesson and in nothing else.
#[test]
fn a_lesson_reaches_the_file() {
    let dir = dir("labeed-memory-lesson");
    let taught_path = dir.join("taught.bin");
    let frozen_path = dir.join("frozen.bin");
    let _ = std::fs::remove_file(&taught_path);
    let _ = std::fs::remove_file(&frozen_path);
    let moved = moved_weights(&taught_path, "1", "40", Some("1"));
    assert!(moved > 0.0, "no lesson moved a weight: the run taught the model nothing ({moved:.6} moved)");
    let frozen = moved_weights(&frozen_path, "1", "40", Some("0"));
    assert_eq!(frozen, 0.0, "a run with the rate at zero moved {frozen:.6} of weights");
    let taught = std::fs::read(&taught_path).expect("the taught run wrote no file");
    let still = std::fs::read(&frozen_path).expect("the frozen run wrote no file");
    assert!(taught != still, "the lesson moved a weight and the file it wrote did not change");
}

/// **The weights a run moved**, summed over the `UPDATE|` lines it printed: the cell after `delta`.
fn moved_weights(weights: &Path, seed: &str, set: &str, rate: Option<&str>) -> f64 {
    let mut command = Command::new(env!("CARGO_BIN_EXE_net"));
    command
        .env("SET", set)
        .env("SEED", seed)
        .env("WEIGHTS", weights)
        .env_remove("HARD")
        .env_remove("SCORER");
    if let Some(rate) = rate {
        command.env("RATE", rate);
    }
    let out = command.output().expect("the binary runs");
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let mut total = 0.0f64;
    let mut read = 0usize;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("UPDATE|") else { continue };
        let Some(cell) = rest.split('|').find_map(|cell| cell.strip_prefix("weights moved ")) else { continue };
        total += cell.parse::<f64>().unwrap_or_else(|_| panic!("the moved cell is not a number: {line}"));
        read += 1;
    }
    assert!(read > 0, "the run printed no UPDATE line to read");
    total
}

/// **The file keeps what the pass learned.** A training pass ends with a model of some size; the file is that model
/// written on the grid a byte holds and read back, so the two norms are the number that says whether saving and
/// pruning ate the lesson. Measured over ten seeds the file kept 99.45% to 102.03% of the pass's own norm. A coarser
/// grid loses much more, which is what this check is for: it fails the day the file starts dropping what was learned.
#[test]
fn the_file_keeps_what_the_pass_learned() {
    let dir = dir("labeed-memory-kept");
    let path = dir.join("kept.bin");
    let _ = std::fs::remove_file(&path);
    let ended = norms(&path, "1", "60", Some("1")).1;
    assert!(ended > 0.0, "the training pass ended with a model of size {ended}");
    let (read, _) = norms(&path, "1", "60", Some("0"));
    let kept = read / ended;
    println!("MEMORY-KEPT|the pass ended at {ended:.6}|the file read back at {read:.6}|kept {:.4}%", kept * 100.0);
    assert!(
        (0.95..=1.05).contains(&kept),
        "the file kept {:.4}% of the pass's norm ({read:.6} of {ended:.6})",
        kept * 100.0
    );
}

/// **The norm a run starts and ends with**, from its own `UPDATE-END` line: what it loaded and what it left behind.
fn norms(weights: &Path, seed: &str, set: &str, rate: Option<&str>) -> (f64, f64) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_net"));
    command
        .env("SET", set)
        .env("SEED", seed)
        .env("WEIGHTS", weights)
        .env_remove("HARD")
        .env_remove("SCORER");
    if let Some(rate) = rate {
        command.env("RATE", rate);
    }
    let out = command.output().expect("the binary runs");
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let line = text
        .lines()
        .find(|line| line.starts_with("UPDATE-END|"))
        .unwrap_or_else(|| panic!("the run printed no UPDATE-END line"));
    let cell = |prefix: &str| -> f64 {
        line.split('|')
            .find_map(|cell| cell.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("the UPDATE-END line has no `{prefix}` cell: {line}"))
            .parse()
            .unwrap_or_else(|_| panic!("the `{prefix}` cell is not a number: {line}"))
    };
    (cell("norm start "), cell("norm end "))
}

/// **The scorer's lesson is carried in the same file.** The model that learns the order is taught before the set, and a
/// run that does not write it pays for the same lesson again. The pass prints the size it ended at, and the next run
/// prints the size it read back; the two are the same ratio the model itself is held to.
#[test]
fn the_scorers_lesson_is_carried_in_the_file() {
    let dir = dir("labeed-memory-scorer");
    let path = dir.join("s.bin");
    let _ = std::fs::remove_file(&path);
    let (ended, wrote) = scorer_norm(&path, "1", "60", Some("1"), "SCORER-END|");
    assert!(ended > 0.0, "the pass ended with a scorer of size {ended}");
    assert!(wrote > 0, "the pass wrote no scorer section: {wrote} bytes");
    let (loaded, read) = scorer_norm(&path, "1", "60", Some("1"), "SCORER|");
    assert_eq!(read, wrote, "the next run read a section of {read} bytes and the pass wrote {wrote}");
    let kept = loaded / ended;
    println!("SCORER-KEPT|the pass ended at {ended:.6}|the file read back at {loaded:.6}|kept {:.4}%", kept * 100.0);
    assert!(
        (0.95..=1.05).contains(&kept),
        "the file kept {:.4}% of the scorer's norm ({loaded:.6} of {ended:.6})",
        kept * 100.0
    );
}

/// **The scorer's norm and the section's size**, from the line the run prints: `SCORER|` for what it read and
/// `SCORER-END|` for what the pass left.
fn scorer_norm(weights: &Path, seed: &str, set: &str, rate: Option<&str>, prefix: &str) -> (f64, usize) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_net"));
    command
        .env("SET", set)
        .env("SEED", seed)
        .env("WEIGHTS", weights)
        .env_remove("HARD")
        .env_remove("SCORER");
    if let Some(rate) = rate {
        command.env("RATE", rate);
    }
    let out = command.output().expect("the binary runs");
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let line = text
        .lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("the run printed no `{prefix}` line"));
    let cell = |prefix: &str| -> f64 {
        line.split('|')
            .find_map(|cell| cell.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("the line has no `{prefix}` cell: {line}"))
            .parse()
            .unwrap_or_else(|_| panic!("the `{prefix}` cell is not a number: {line}"))
    };
    let bytes = line
        .split('|')
        .find_map(|cell| cell.strip_suffix(" weights"))
        .and_then(|count| count.trim().parse().ok())
        .unwrap_or_else(|| panic!("the line has no weight count: {line}"));
    (cell("norm "), bytes)
}

/// **The lesson improves the order, and not only the size.** `norm` says the weights moved; the order says whether the
/// moves the model puts first are the ones the floor took. Two readings of the same order: the top one, and the whole
/// order - the pairs of the twenty-four moves the model put the wrong way round against the order the moves themselves
/// leave the state in. A lesson that raises the first and lowers the second is a lesson; a lesson that moves the weights
/// and leaves both where they were is a size.
#[test]
fn the_lesson_improves_the_order_and_not_only_the_size() {
    let dir = dir("labeed-memory-order");
    let path = dir.join("o.bin");
    let still_path = dir.join("still.bin");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&still_path);
    let (before, after) = lesson_order(&path, "1", "60", "1", "0.05");
    println!(
        "LESSON-ORDER|before hit@1 {:.4} distance {:.4}|after hit@1 {:.4} distance {:.4}",
        before.0, before.1, after.0, after.1
    );
    assert!(
        after.0 > before.0,
        "the lesson left hit@1 at {:.4} from {:.4}: the order did not improve at the top",
        after.0, before.0
    );
    assert!(
        after.1 < before.1,
        "the lesson left the whole order at {:.4} from {:.4}: the pairs did not come down",
        after.1, before.1
    );
    // **The teeth**: the same run with the lesson's own rate at zero is the same order on both sides of it, so a run that
    // reports an improvement with no lesson is reading something else.
    let (still_before, still_after) = lesson_order(&still_path, "1", "60", "1", "0");
    assert_eq!(
        still_before.0.to_bits(),
        still_after.0.to_bits(),
        "a lesson at rate zero moved hit@1 from {:.4} to {:.4}",
        still_before.0,
        still_after.0
    );
    assert_eq!(
        still_before.1.to_bits(),
        still_after.1.to_bits(),
        "a lesson at rate zero moved the whole order from {:.4} to {:.4}",
        still_before.1,
        still_after.1
    );
}

/// **The order either side of the lesson**, from the two `LESSON-ORDER|` lines: `hit@1` and the whole-order distance.
fn lesson_order(weights: &Path, seed: &str, set: &str, rate: &str, lr: &str) -> ((f64, f64), (f64, f64)) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_net"));
    command
        .env("SET", set)
        .env("SEED", seed)
        .env("WEIGHTS", weights)
        .env("RATE", rate)
        .env("LR", lr)
        .env_remove("HARD");
    let out = command.output().expect("the binary runs");
    assert!(out.status.success(), "the run failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let read = |when: &str| -> (f64, f64) {
        let line = text
            .lines()
            .find(|line| line.starts_with("LESSON-ORDER|") && line.contains(when))
            .unwrap_or_else(|| panic!("the run printed no `{when}` order line"));
        let cell = |prefix: &str| -> f64 {
            line.split('|')
                .find_map(|cell| cell.strip_prefix(prefix))
                .unwrap_or_else(|| panic!("the line has no `{prefix}` cell: {line}"))
                .split_whitespace()
                .next()
                .and_then(|number| number.trim_matches(|c| c == '(' || c == ')').parse().ok())
                .unwrap_or_else(|| panic!("the `{prefix}` cell is not a number: {line}"))
        };
        // `hit@1 88 (0.1956)` - the ratio in the bracket, and the distance after its own label.
        let ratio = line
            .split("hit@1 ")
            .nth(1)
            .and_then(|rest| rest.split('(').nth(1))
            .and_then(|rest| rest.split(')').next())
            .and_then(|number| number.parse().ok())
            .unwrap_or_else(|| panic!("the line has no hit@1 ratio: {line}"));
        (ratio, cell("whole order distance "))
    };
    (read("before the lesson"), read("after the lesson"))
}

/// **A write that fails leaves the file that was there.** The bytes go to `memory.bin.tmp` and replace `memory.bin` by a
/// rename, so the old model is whole until the new one is whole; a directory where the temporary file goes is a write
/// that cannot start, and the file it started with has to load the numbers it had.
#[test]
fn a_write_that_fails_leaves_the_file_that_was_there() {
    let dir = dir("labeed-memory-atomic");
    let path = dir.join("memory.bin");
    let temporary = dir.join("memory.bin.tmp");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&temporary);
    let first = run(&path, "1", "40", Some("1"));
    let before = std::fs::read(&path).expect("the first run wrote no file");
    assert_eq!(before.len(), first.saved.expect("the first run reported no save"));
    // **The temporary file's place taken by a directory**: the write cannot start, and the run says so.
    std::fs::create_dir_all(&temporary).expect("the directory");
    let second = run(&path, "1", "40", Some("1"));
    assert!(second.saved.is_none(), "a run whose temporary file could not be made reported a save");
    let after = std::fs::read(&path).expect("the file");
    assert_eq!(before, after, "a failed write changed the file it started with");
    std::fs::remove_dir_all(&temporary).expect("the directory is cleaned up");
    let read = run(&path, "1", "40", Some("0"));
    assert_eq!(read.loaded, Some(before.len()), "the file that survived does not load back");
}

/// **The file carries no number twice.** Every number the model and the scorer hold is written once, in a table, and the
/// file carries a place into that table instead of the number. This reads the table out of the file on its own and holds
/// it to that: no value appears twice, and every place points inside it.
#[test]
fn the_file_carries_no_number_twice() {
    let dir = dir("labeed-memory-table");
    let path = dir.join("t.bin");
    let _ = std::fs::remove_file(&path);
    let wrote = run(&path, "1", "40", Some("1"));
    let bytes = std::fs::read(&path).expect("the file");
    assert_eq!(Some(bytes.len()), wrote.saved, "the file is not the size the run reported");
    // **The header, read the way the format says it is**: the magic, the unit count, the mask, and the count of the table.
    let units = bytes[4] as usize;
    let total = units * 9 + units + 11 * units + 11;
    let mut at = 5 + total.div_ceil(8);
    let raw = bytes[at];
    at += 1;
    let distinct = if raw == 0 { 256 } else { raw as usize };
    let bits = if distinct <= 1 { 1 } else { (distinct - 1).ilog2() as usize + 1 };
    let live = (0..total).filter(|place| (bytes[5 + place / 8] >> (place % 8)) & 1 == 0).count();
    at += (live * bits).div_ceil(8);
    if bytes[at..].starts_with(b"LBDS") {
        at += 4;
        let shape = [bytes[at] as usize, bytes[at + 1] as usize, bytes[at + 2] as usize];
        at += 3;
        let count = shape[0] * shape[1] + shape[0] + shape[0] * shape[2] + shape[2];
        at += (count * bits).div_ceil(8);
    }
    let table = &bytes[at..at + distinct];
    assert_eq!(table.len(), distinct, "the table is not the length its count says");
    let mut seen = std::collections::BTreeSet::new();
    for value in table {
        assert!(seen.insert(*value), "the number {value} is in the table twice");
    }
    assert_eq!(at + distinct + 1, bytes.len(), "the file is not the header, the places, the table and the check byte");
}

/// **A file with a byte out of place is refused.** The last byte is the exclusive-or of everything before it, so a model
/// that lost a byte or gained one is not read as a model that learned something else.
#[test]
fn a_file_with_a_byte_out_of_place_is_refused() {
    let dir = dir("labeed-memory-torn");
    let path = dir.join("t.bin");
    let _ = std::fs::remove_file(&path);
    let wrote = run(&path, "1", "40", Some("1"));
    let good = std::fs::read(&path).expect("the file");
    assert_eq!(Some(good.len()), wrote.saved);
    let mut torn = good.clone();
    let at = torn.len() / 2;
    torn[at] ^= 0x01;
    std::fs::write(&path, &torn).expect("the torn file");
    let read = run_quiet(&path, "1", "40", Some("0"), Some("0"));
    assert!(read.fresh, "a file with a byte out of place was read as a model");
    // **The same file, whole again, is read**: the refusal is the byte and not the path.
    std::fs::write(&path, &good).expect("the file back");
    let read = run_quiet(&path, "1", "40", Some("0"), Some("0"));
    assert!(!read.fresh, "the whole file was refused as well");
    assert_eq!(read.loaded, Some(good.len()), "the whole file does not load at its size");
}
