//! **Every fault this tree had was two numbers that disagreed, printed on two lines nobody held together.** A counter that
//! walked an empty table, a key that was set and inert, a store packed at one row width and read at another: none of them
//! needed a reader to understand the code, they needed one line to be checked against another. This file is that check.
//!
//! Five contradictions, each on a real run of the binary and none of them on the source:
//!
//! 1. `V` is the same number in `CONFIG`, in `PACK` and in `LOADSIZE`, and it is the sum of the fields' own lengths.
//! 2. The file the walk is saved to is the size the header says it is, and the header is the fields plus its own two words.
//! 3. The positions a price counts are the positions the text has: `N` is one less than the characters, `SPEAK` prices
//!    one less than the symbols it drew.
//! 4. A key written at the value it already defaults to changes nothing: a switch read by existence where another path
//!    reads it by value is one key with two meanings, and `PLACEOFF=0` was on in one place and off in the other.
//! 5. A switch the mode line prints as on changes the run when it is flipped: a switch that prints `1` and changes no
//!    number is the worst of the five, because the line that reports it is the only evidence there is.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The learning text: short, and with spaces in it, because `SPACEWORD` is one of the switches and a text of one letter
/// has no words to segment.
const TRAIN: &str = "the cat sat on the mat the cat sat on the mat the dog ran to the cat and the cat ran to the mat";

/// The price text, the same shape and shorter, so a position is cheap to count by hand.
const EVAL: &str = "the cat sat on the mat the dog ran";

/// **One cell of a measured line.** A line is `TAG|key value|key value|...`, and a key is one word or two: `V active` and
/// `packed cells` are keys, and a reader that split on the first space would file them under `V` and `packed`.
fn cells(line: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for cell in line.split('|').skip(1) {
        let mut words = cell.splitn(3, ' ');
        let Some(first) = words.next() else { continue };
        let second = words.next();
        let rest = words.next();
        match (second, rest) {
            (Some(second), Some(rest)) if second.chars().next().is_some_and(|c| c.is_alphabetic()) => {
                map.insert(format!("{first}_{second}"), rest.to_string());
            }
            (Some(second), None) => {
                map.insert(first.to_string(), second.to_string());
            }
            (Some(second), Some(rest)) => {
                map.insert(first.to_string(), format!("{second} {rest}"));
            }
            (None, _) => {
                map.insert(first.to_string(), String::new());
            }
        }
    }
    map
}

/// Every line of a run with the given tag, parsed.
fn lines(out: &str, tag: &str) -> Vec<BTreeMap<String, String>> {
    out.lines().filter(|line| line.starts_with(&format!("{tag}|"))).map(cells).collect()
}

/// The one line of a run with the given tag. A run may print it more than once - `ground()` loads where `main()` loaded -
/// and two prints of one number that disagree are the contradiction this file is for, so they are held against each other
/// rather than dropped.
fn line(out: &str, tag: &str) -> BTreeMap<String, String> {
    let found = lines(out, tag);
    assert!(!found.is_empty(), "the run printed no {tag} line:\n{out}");
    let first = found[0].clone();
    for other in &found[1..] {
        assert_eq!(other, &first, "the run printed {tag} twice and the two do not agree");
    }
    first
}

/// **The one raw line of a run with the given tag.** A cell holding more than one `KEY=VALUE` cannot be read back out of
/// the parsed map, so the two checks that read the mode line take it from the line itself.
fn raw_line(out: &str, tag: &str) -> String {
    let found: Vec<&str> = out.lines().filter(|line| line.starts_with(&format!("{tag}|"))).collect();
    assert!(!found.is_empty(), "the run printed no {tag} line:\n{out}");
    found[0].to_string()
}

fn number_of(map: &BTreeMap<String, String>, key: &str) -> usize {
    map.get(key)
        .unwrap_or_else(|| panic!("the line has no `{key}`: {map:?}"))
        .replace(',', "")
        .parse()
        .unwrap_or_else(|_| panic!("`{key}` is not a count: {map:?}"))
}

/// **A run of the binary, on the small ground, with the keys the caller adds.** The ground is the same in every run here so
/// that two runs differ only in the keys that were set, which is what a contradiction between two lines needs.
fn run(dir: &Path, extra: &[(&str, &str)]) -> String {
    run_text(dir, TRAIN, EVAL, extra)
}

/// The same run on a text the caller names. `SPEAK` is checked on a text with no spaces in it, because a position is a
/// symbol with a successor and a segmentation into words leaves the last symbol of every word unpriced.
fn run_text(dir: &Path, train: &str, price: &str, extra: &[(&str, &str)]) -> String {
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::write(&corpus, train).expect("the learning text");
    std::fs::write(&eval, price).expect("the price text");
    let mut command = Command::new(env!("CARGO_BIN_EXE_hier"));
    command
        .env("CORPUS", &corpus)
        .env("EVAL", &eval)
        .env("STEPS", "2")
        .env("EVAL_CHARS", "64")
        .env("EVAL_AT", "2")
        .env("D", "8")
        .env("FF", "8")
        .env("MAXLEN", "8")
        .env("WINDOW", "2")
        .env("GROUND_D", "8")
        .env("SAY", "8");
    for (key, value) in extra {
        command.env(key, value);
    }
    let out = command.output().expect("the binary runs");
    assert!(
        out.status.success(),
        "the run came back {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr).trim().lines().last().unwrap_or("")
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    dir
}

/// **A run with its wall clock taken out.** `seconds` is the one cell that is not a function of the walk, so two runs that
/// differ only in how long they took are the same run and a check that compared the whole line would fail on a machine
/// that was busy.
fn timed_out(out: &str) -> String {
    out.lines()
        .map(|line| {
            line.split('|')
                .filter(|cell| !cell.starts_with("seconds "))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// **1. One `V`, said three times.** The shape the run builds, the store it packs, and the header it saves are three
/// answers to one question, and a field the struct carries and one of them does not count is the defect this tree had at a
/// second layer: `PACK` said nine fields where the file carried twenty-three, and the run read its own store at the wrong
/// row width and panicked instead of saying so.
#[test]
fn v_is_the_same_number_in_the_shape_the_store_and_the_file() {
    let dir = dir("rutrix-contradictions-v");
    let walk = dir.join("walk.bin");
    let walk = walk.to_str().expect("a path");
    let saved = run(&dir, &[("SAVE", walk)]);
    let loaded = run(&dir, &[("STEPS", "0"), ("LOAD", walk)]);

    let config = line(&saved, "CONFIG");
    let loss = line(&saved, "LOSS");
    let pack = line(&saved, "PACK");
    let size = line(&loaded, "LOADSIZE");

    let v = number_of(&config, "V");
    assert_eq!(number_of(&loss, "V"), v, "`LOSS` counts a V the shape does not build");
    assert_eq!(number_of(&pack, "V"), v, "`PACK` counts a V the shape does not build");
    assert_eq!(number_of(&size, "values"), v, "the file carries a V the shape does not build");
    assert_eq!(
        number_of(&loss, "V_active") + number_of(&config, "dormant"),
        v,
        "the active count and the dormant count do not add up to V"
    );
    assert_eq!(
        number_of(&pack, "packed_cells") + number_of(&pack, "loose_cells"),
        v,
        "the packed cells and the loose cells do not add up to V"
    );
    assert_eq!(
        number_of(&pack, "fields"),
        number_of(&size, "fields"),
        "the store packs a number of fields the file does not carry"
    );
}

/// **2. The file is the size its own header claims.** A saved walk read at another size is a walk read across shapes, and
/// the run has no way to tell that from a walk that was saved under a different `d`.
#[test]
fn the_saved_file_is_the_size_the_header_claims() {
    let dir = dir("rutrix-contradictions-size");
    let walk = dir.join("walk.bin");
    let walk_text = walk.to_str().expect("a path");
    run(&dir, &[("SAVE", walk_text)]);
    let bytes = std::fs::metadata(&walk).expect("the saved walk").len() as usize;
    let size = line(&run(&dir, &[("STEPS", "0"), ("LOAD", walk_text)]), "LOADSIZE");
    assert_eq!(number_of(&size, "expected"), bytes, "the header's length is not the file's length");
    assert_eq!(number_of(&size, "actual"), bytes, "the bytes read are not the bytes on disk");
    assert_eq!(
        number_of(&size, "expected"),
        24 + 8 * number_of(&size, "values"),
        "the file is not its two header words plus eight bytes a value"
    );
}

/// **3. The positions are the text's positions.** A price counts one position per symbol that has a successor, so a text of
/// `n` characters has `n - 1`, and a line that prints `n` beside a number divided by something else cannot be read back.
#[test]
fn the_positions_a_price_counts_are_the_positions_the_text_has() {
    let dir = dir("rutrix-contradictions-positions");
    let walk = dir.join("walk.bin");
    let walk_text = walk.to_str().expect("a path");
    let saved = run(&dir, &[("SAVE", walk_text)]);
    let loss = line(&saved, "LOSS");
    assert_eq!(
        number_of(&loss, "N"),
        EVAL.chars().count() - 1,
        "`LOSS` counts a position the price text does not have"
    );
    assert_eq!(
        number_of(&line(&saved, "HIERPRICE"), "positions"),
        number_of(&loss, "N"),
        "the walk prices a different number of positions than the loss line reports"
    );

    // A text of one word, so the drawn run is one word and every symbol but the last has a successor. The walk is saved
    // from that same text: a file carries its alphabet in the header, and a walk learned on one alphabet is not the walk
    // this run speaks from.
    const ONE_WORD: &str = "abcdabcdabcdabcdabcdabcdabcdabcd";
    const ONE_WORD_PRICE: &str = "abcdabcdabcdabcd";
    let plain_walk = dir.join("one-word.bin");
    let plain_walk_text = plain_walk.to_str().expect("a path");
    run_text(&dir, ONE_WORD, ONE_WORD_PRICE, &[("SAVE", plain_walk_text)]);
    let spoken = run_text(
        &dir,
        ONE_WORD,
        ONE_WORD_PRICE,
        &[("STEPS", "0"), ("LOAD", plain_walk_text), ("HALLUC", "1"), ("SAY", "8")],
    );
    let speaks = lines(&spoken, "SPEAK");
    assert!(!speaks.is_empty(), "the run spoke no line:\n{spoken}");
    for speak in speaks {
        assert_eq!(
            number_of(&speak, "priced_positions"),
            number_of(&speak, "symbols") - 1,
            "`SPEAK` prices a number of positions its own symbol count does not allow"
        );
    }
}

/// **4. A key at its own default changes nothing.** `PLACEOFF`, `CODEPLACE` and `CODE5` were read by value in the speaking
/// path and by existence in the training one, so `PLACEOFF=0` was off in a run that spoke and on in a run that learned: one
/// key, two meanings, and no line anywhere that compared them.
#[test]
fn a_switch_at_its_own_default_changes_nothing() {
    let dir = dir("rutrix-contradictions-default");
    let plain = timed_out(&run(&dir, &[]));
    for key in ["PLACEOFF", "CODEPLACE", "CODE5"] {
        assert_eq!(
            plain,
            timed_out(&run(&dir, &[(key, "0")])),
            "`{key}=0` is not the same run as `{key}` unset"
        );
    }
}

/// **5. A switch the mode line prints as on changes the run.** This is the one that mattered most: `PLACEOFF`, `CODEPLACE`
/// and `CODE5` were set in a function every speaking path returned before, so the line reported them on and the numbers
/// under it were the numbers of a run that never read them. A switch that is printed has to be a switch that acts.
#[test]
fn a_switch_printed_in_the_mode_line_changes_the_run() {
    let dir = dir("rutrix-contradictions-mode");
    let walk = dir.join("walk.bin");
    let walk_text = walk.to_str().expect("a path");
    let saved = run(&dir, &[("SAVE", walk_text)]);
    let loss = line(&saved, "LOSS");
    // The mode cell is read out of the raw line: it holds more than one `KEY=VALUE` in one cell, and a parser that keys
    // cells on their first word reads `mode SPACEWORD=1 ESCAPE=0` as one key named `mode_SPACEWORD=1`.
    let raw = raw_line(&saved, "LOSS");
    let mode_cell = raw
        .split('|')
        .find(|cell| cell.starts_with("mode "))
        .unwrap_or_else(|| panic!("the loss line has no mode cell: {raw}"));
    let printed: Vec<String> = mode_cell["mode ".len()..].split_whitespace().map(str::to_string).collect();
    assert!(!printed.is_empty(), "the mode line names no switch: {loss:?}");

    for switch in printed {
        let Some((key, value)) = switch.split_once('=') else { continue };
        // Only the switches whose two values are the two a switch has: a mode with three values is a mode, not a switch.
        if value != "0" && value != "1" {
            continue;
        }
        let flipped = if value == "1" { "0" } else { "1" };
        let other = run(&dir, &[("SAVE", walk_text), (key, flipped)]);
        let without_mode = |out: &str| -> String {
            out.lines()
                .map(|line| {
                    line.split('|')
                        .filter(|cell| !cell.contains("mode "))
                        .collect::<Vec<_>>()
                        .join("|")
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_ne!(
            timed_out(&without_mode(&saved)),
            timed_out(&without_mode(&other)),
            "`{key}` is printed in the mode line and `{key}={flipped}` changes no number in the run"
        );
    }
}

/// **6. A switch is a value, not a presence.** `std::env::var("HALLUC").is_ok()` is `true` for `HALLUC=0`, so the key read
/// `0` and ran the whole pass behind it: `HALLUC=0` built the hallucination run, called `forward` over the whole text and
/// held 1.35 GB. Three keys had that shape and all three were found by eye, not by a line. This is the line.
///
/// The read is found on the source because the fault is a shape and not a number: a check that ran the keys would have to
/// know, for each one, what a run at `0` is supposed to look like, and the answer for a flag is "the same as unset", which
/// is the second half of this test.
#[test]
fn no_switch_is_read_by_existence() {
    let mut files: Vec<String> = Vec::new();
    sources(Path::new("src"), &mut files);
    assert!(files.len() > 5, "the tree was not walked: {files:?}");
    let mut found: Vec<String> = Vec::new();
    for file in &files {
        let source = std::fs::read_to_string(file).expect("a source file");
        for (at, _) in source.match_indices("std::env::var(\"") {
            let line = source[..at].lines().count();
            let after = &source[at + "std::env::var(\"".len()..];
            let Some(close) = after.find('"') else { continue };
            let key = &after[..close];
            let tail = &after[close..];
            let end = tail.len().min(48);
            for shape in [".is_ok()", ".is_some()", ".is_err()"] {
                if tail[..end].contains(shape) {
                    found.push(format!("{file}:{line} {key}{shape}"));
                }
            }
        }
        for (at, _) in source.match_indices("std::env::var_os(") {
            let line = source[..at].lines().count();
            found.push(format!("{file}:{line} var_os"));
        }
        // **The same fault spelled `if let Ok(path)`.** A path key read that way is on when it is present, so `LOAD=0` reads
        // a file named `0` and `ROWPROBE=0` wrote a probe and returned before the price. Presence is not a value here either.
        for (at, _) in source.match_indices("if let Ok(") {
            let line = source[..at].lines().count();
            let end = (at + 120).min(source.len());
            if source[at..end].contains("std::env::var(") {
                found.push(format!("{file}:{line} if let Ok(env::var(..))"));
            }
        }
    }
    found.sort();
    found.dedup();
    assert!(found.is_empty(), "these switches are read by existence and a key set to `0` is off:\n{found:#?}");
}

/// Every `.rs` file under a directory, in a fixed order so a failure prints the same list twice.
fn sources(dir: &Path, out: &mut Vec<String>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|_| panic!("the directory {dir:?}"))
        .map(|entry| entry.expect("a directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            out.push(path.to_string_lossy().into_owned());
        }
    }
}

/// **8. One key, one fallback.** `CORPUS` defaulted to `corpus/train.txt` in four readers and to the empty string in two, so
/// a run that named no corpus read the real file where the price is taken and nothing at all in the pass that prints the
/// mixture. One key with two answers is a contradiction even when both lines are green, because neither line can see the
/// other. A path is read through `path_of`, which is the only place a fallback for a path is written.
#[test]
fn a_key_has_one_fallback() {
    let mut files: Vec<String> = Vec::new();
    sources(Path::new("src"), &mut files);
    let mut fallbacks: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut where_at: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut note = |key: &str, fallback: &str, file: &str, line: usize| {
        fallbacks.entry(key.to_string()).or_default().insert(fallback.to_string());
        where_at.entry((key.to_string(), fallback.to_string())).or_insert_with(|| format!("{file}:{line}"));
    };
    for file in &files {
        let source = std::fs::read_to_string(file).expect("a source file");
        for (at, _) in source.match_indices("path_of(\"") {
            let line = source[..at].lines().count();
            let rest = &source[at + "path_of(\"".len()..];
            let Some(key_end) = rest.find('"') else { continue };
            let key = &rest[..key_end];
            let after = &rest[key_end + 1..];
            let Some(open) = after.find('\"') else { continue };
            let tail = &after[open + 1..];
            let Some(close) = tail.find('"') else { continue };
            note(key, &tail[..close], file, line);
        }
        for (at, _) in source.match_indices("std::env::var(\"") {
            let line = source[..at].lines().count();
            let rest = &source[at + "std::env::var(\"".len()..];
            let Some(key_end) = rest.find('"') else { continue };
            let key = &rest[..key_end];
            let tail = &rest[key_end + 1..];
            let end = tail.len().min(80);
            if tail[..end].contains("unwrap_or_default()") {
                note(key, "", file, line);
            } else if let Some(open) = tail[..end].find("unwrap_or_else(|_| \"") {
                let after = &tail[open + "unwrap_or_else(|_| \"".len()..];
                if let Some(close) = after.find('"') {
                    note(key, &after[..close], file, line);
                }
            }
        }
    }
    // **`ALPHABET` is two keys wearing one name**, and it is not fixed here because the fix is a rename and a rename is a
    // decision: in `hier` it is a path to a file whose first line is the symbols, and in `ledger` it is a name that
    // `Alphabet::named` resolves (`latin`). One of the two has to move to its own key. Until it does this check names it
    // instead of passing it - and it still fails if a third fallback is added beside the two.
    const PENDING: [&str; 1] = ["ALPHABET"];
    let mut split: Vec<String> = Vec::new();
    for (key, seen) in fallbacks.iter().filter(|(_, seen)| seen.len() > 1) {
        let places: Vec<String> = seen.iter().filter_map(|f| where_at.get(&(key.clone(), f.clone())).cloned()).collect();
        if PENDING.contains(&key.as_str()) {
            assert_eq!(seen.len(), 2, "{key} has a third fallback: {seen:?} at {places:?}");
            continue;
        }
        split.push(format!("{key}: {seen:?} at {places:?}"));
    }
    assert!(split.is_empty(), "these keys are read with more than one fallback:\n{split:#?}");
}

/// **The same rule, run.** Every key read by existence was a flag whose declared default is empty, so setting it to `0` has
/// to be the same run as leaving it unset. This is what the source check above is protecting.
#[test]
fn a_flag_set_to_zero_is_the_same_run_as_unset() {
    let dir = dir("rutrix-contradictions-flags");
    let plain = timed_out(&run(&dir, &[]));
    for key in ["HALLUC", "CONF", "ZEROS", "ROWPROBE", "GRADCHECK", "VOLUME", "LYAP", "TIEAVG", "ALLOCS"] {
        assert_eq!(plain, timed_out(&run(&dir, &[(key, "0")])), "`{key}=0` is not the same run as `{key}` unset");
    }
}
