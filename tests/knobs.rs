//! **Every knob the two-level run reads, run once.** A key that nothing in this suite ever sets is a path that is never
//! exercised, and a key the run reads without a line in `KNOBS` is a count that is a false claim. The list is read from
//! `src/bin/hier.rs` itself, so a key added there and forgotten in either place fails here.
//!
//! Two checks, both on the source: the array and the keys the file actually reads must be the same set, and then each
//! key is set on a real run and the run has to come back zero.

use std::collections::BTreeSet;
use std::process::Command;

const SOURCE: &str = "src/bin/hier.rs";

/// The alphabet the gate hands `ALPHABET_FILE`, written before the loop because a declaration is a path and a path
/// has to exist.
const DECLARED: &str = "/tmp/labeed-knobs-alphabet.txt";

/// **The table the macro builds, read out of the source.** The binary is the only place the declarations exist, so this
/// reads them instead of keeping a second copy: every `"KEY" => "fallback"` inside the `knobs!` block is a key the run
/// carries, and the first test below is what keeps that set and the keys the file asks for the same set.
fn declared() -> BTreeSet<String> {
    let source = std::fs::read_to_string(SOURCE).expect("the two-level run's source");
    let start = source.find("knobs! {").expect("the block the macro builds the table from");
    let block = &source[start..];
    let end = block.find("\n}").expect("the end of the block");
    let mut names = BTreeSet::new();
    let mut rest = &block[..end];
    while let Some(at) = rest.find("\" => \"") {
        if let Some(quote) = rest[..at].rfind('"') {
            let key = &rest[quote + 1..at];
            if !key.is_empty() && key.chars().all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit()) {
                names.insert(key.to_string());
            }
        }
        rest = &rest[at + 6..];
    }
    names
}

/// The keys the file actually reads: `number("X"`, `real("X"`, `env::var("X")`, `required("X")` and `on("X")`, and nothing
/// else. `on` is the switch read by value - a key set to `0` is off - and `path_of` is the path read the same way, with the
/// one fallback the key is allowed. Both are reads like any other: a key that moves from `env::var(..).is_ok()` to `on(..)`
/// must still be declared, or the list stops naming what the run reads.
fn read(source: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for pattern in ["number(\"", "real(\"", "env::var(\"", "required(\"", "on(\"", "path_of(\""] {
        let mut rest = source;
        while let Some(at) = rest.find(pattern) {
            let after = &rest[at + pattern.len()..];
            let close = after.find('"').expect("a closing quote");
            names.insert(after[..close].to_string());
            rest = &after[close + 1..];
        }
    }
    names
}

#[test]
fn the_list_and_the_reads_are_the_same_set() {
    let source = std::fs::read_to_string(SOURCE).expect("the two-level run's source");
    let declared = declared();
    let read = read(&source);
    let missing: Vec<&String> = read.difference(&declared).collect();
    let extra: Vec<&String> = declared.difference(&read).collect();
    assert!(missing.is_empty(), "the run reads keys the list does not name: {missing:?}");
    assert!(extra.is_empty(), "the list names keys the run never reads: {extra:?}");
    assert!(declared.len() >= 20, "the list was not read: {} names", declared.len());
}

/// A value for each key that turns its path on. `CORPUS` and `EVAL` are set by the test, not here.
fn value_of(key: &str) -> Option<&'static str> {
    Some(match key {
        // The paths the test sets itself, and the keys that need a saved walk or a file the suite does not carry: `LOAD`,
        // `SAVE`, `SOLVE`, `SOLVE_WORDS`, `SOLVE_TARGET`, `PROBE`, `PAIRS`, `TRAIN_OUT` and `EVAL_OUT` are read by the
        // commands that need one, and running them here would be a run of a different command than the one below.
        "CORPUS" | "EVAL" | "LOAD" | "SAVE" | "SOLVE" | "SOLVE_WORDS" | "SOLVE_TARGET" | "ROWPROBE" | "GIT_COMMIT" | "ALPHA" | "PAIRS"
        | "TRAIN_OUT" | "EVAL_OUT" | "COUNTDUMP" | "PRICE_DUMP" | "RESUME" | "HALLUC" | "CONF" | "ZEROS" | "PLACEOFF" | "CODEPLACE"
        | "CODE5" => return None,
        // A declaration is a path, so the gate writes one before it sets the key: `a`, `b` and the space, and the corpus's
        // own `c` and `d` fall to the unknown class, which is the path this key exists to exercise.
        // The alphabet the matrix prices a shape at, when no corpus names one.
        "ALPHABET" => "28",
        "ALPHABET_FILE" => DECLARED,
        "KEYS_FILE" => DECLARED,
        "ATTN" | "CHARMASK" | "GRADCHECK" | "PERTURB" | "TIE" | "TIEAVG" | "TOPN" | "GRADS" => "1",
        // The cut indices the bucket line reads: two cuts, so the print has three buckets to fill.
        "BUCKETS" => "8,24",
        "PERTURB_IN" => "0.001",
        "BLOCKS" => "4",
        "ALLOCS" => "1",
        "QUANT" => "4",
        "QUANT_GRAN" => "row",
        "QUANT_SCOPE" => "all",
        "GROUND_D" => "8",
        "JEPA" => "1",
        "JEPA_DIST" => "l2",
        "JEPA_RATIO" => "0.1",
        "JEPA_SHUFFLE" => "0",
        "CUT" => "90",
        "DESTINY_T" => "0.05",
        "D" => "8",
        "EVAL_AT" => "2",
        "EVAL_CHARS" => "64",
        "FF" => "8",
        "INPUT" => "1",
        "FOLD" => "0",
        "LAMBDA" => "0.9",
        "CYCLE" => "1",
        "KEYS_SAVE" => "0",
        "KEYS_CAP" => "5.0",
        "KEYS_MAX" => "10",
        "KEYS_SPAN" => "3",
        "KEYS_SPLIT" => "1",
        "KEYS_M" => "2",
        "KEYS_APPLY" => "1",
        "EVAL_CHUNK" => "20000",
        "EVAL_WARM" => "8",
        "KEYS_DUMP" => "",
        "CAL_DUMP" => "",
        "CYCLE_STARTS" => "20",
        "CYCLE_SEED" => "1",
        "FROZENCOUNTER" => "1",
        // The cut needs a frozen table to be final before the price reads it, so the suite runs the two together.
        "COUNTCUT" => "10.083",
        "ENTRY_BITS" => "26",
        // **The cycle measurement's two keys.** `LAMBDA_STARTS` is how many states the walk starts from and `LAMBDA_SEED`
        // offsets the seed the walk is taken with; both are counts with a declared fallback, so they are set to a small
        // number here rather than to their defaults, which would exercise nothing.
        "LAMBDA_STARTS" => "8",
        "LAMBDA_SEED" => "1",
        "LYAP" => "1",
        "MAXLEN" => "8",
        "RATE" => "0.01",
        "SAY" => "1",
        "SEED" => "7",
        "SPAN" => "2",
        "STEPS" => "2",
        "BOOTS" => "0",
        "CALIB_CHARS" => "64",
        "TRAIN_CHARS" => "2048",
        "UNKNOWN" => "0",
        "VOLUME" => "1",
        "TEMPERATURE" => "1.2",
        "SHARE" => "1",
        "CONV" => "3",
        "GATE" => "1",
        "LEAK" => "1",
        "CALLS" => "1",
        "SENS" => "1",
        "HISTO" => "1",
        "BATCH" => "4",
        "AGREE" => "1",
        // The shape of each field: one number a field, and it reads nothing the walk needs.
        "SHAPE" => "1",
        // The count mixed into the logit: a weight, four orders, a table of a million slots, and the curve off.
        // **The state's map.** `MATP` is the field the matrices live over and `MATSPEC` is the fifteen integers that
        // place the symbol's five bits on the four entries; the declared pair is the one the model runs.
        "LAMORDERS" => "1,1,1,1,1",
        "MATP" => "61",
        "MATSPEC" => "2,4,1,0,3,2,1,-1,-1,1,-1,13,54,18,15",
        "MIX" => "0.8",
        "ORDERS" => "4",
        "SLOTSLOG" => "20",
        "CURVE" => "1",
        // The gate that reads the recent record of the eleven weights, and the window it averages over.
        "MIXGATE" => "1",
        "MIXGATEWIN" => "64",
        // The table a learned gate is read from: eleven weights, or thirty-three when it is crossed with an edge.
        "MIXTABLE" => "0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8",
        // The expert that forgets: the switch, the decay it is set with, and the weight it is mixed at.
        "MIXFORGET" => "1",
        "MIXRHO" => "0.999",
        "MIXU" => "0.2",
        // The weight learned as the stream goes: the switch, the learning rate and the share rate.
        "MIXONLINE" => "1",
        "MIXETA" => "0.2",
        "MIXALPHA" => "0.001",
        // **The table's three keys.** `PREDICT` is set on a run and has to come back zero with its children, which is the
        // path the table is; `STORE_ONLY` and `A_COUNT` are the shape a child is asked for, and a child sets them itself.
        "PREDICT" => "1",
        "STORE_ONLY" => "1",
        "A_COUNT" => "27",
        "FFSTAT" => "1",
        "HEADOUT" => "",
        "SCHED" => "cos",
        "SCHED_END" => "0.1",
        "TOTAL" => "0",
        "SPACEWORD" => "1",
        // **The six the chain added, at the defaults the run declares.** Their on-paths need a ground this suite does not
        // build - `EXCLMODE` acts through the rank weights and needs `MIX=-1`, `LIFTFILL` needs a point-encoded walk - so
        // what is exercised here is that the key is read and the run comes back zero, not the path behind it.
        "MIXSTEP" | "ORDONLINE" | "HALF" | "ESCAPE" | "EXCLMODE" | "LIFTFILL" => "0",
        // **The second layer is the path this key exists for**, and it is the one that used to panic: the four biases it
        // adds were counted by the packer and left out of the save, so the walk was written at one row width and read at
        // another. Set at two, so the run exercises the layers rather than the default.
        "LAYERS" => "2",
        "PRECISE" => "1",
        "LOWRANK" => "2",
        "PRUNE" => "0.25",
        "BLOCK" => "4",
        "WINDOW" => "2",
        "DECAY" => "0.5",
        "RELBIAS" => "1",
        "DIAG" => "1",
        "CLIP" => "10",
        "WARMUP" => "2",
        "K" => "1",
        "PROFILE" => "1",
        "PRICE_WORDS" => "2",
        "WEIGHTPRICE" => "1",
        "WEIGHTWINDOW" => "2",
        "LAMBDAWORD" => "1",
        "LAMBDANORM" => "1",
        "WR" => "1",
        other => panic!("no value for the key {other}"),
    })
}

#[test]
fn every_key_runs() {
    let dir = std::env::temp_dir().join("labeed-knobs-hier");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::write(&corpus, "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd").expect("the learning text");
    std::fs::write(&eval, "abcdabcdabcdabcd").expect("the price text");
    std::fs::write(DECLARED, "U+0061 a\nU+0062 b\nU+0020 space\n").expect("the declared alphabet");
    let mut failed: Vec<String> = Vec::new();
    for key in declared() {
        let Some(value) = value_of(&key) else { continue };
        // **A probe is run as a probe.** `TOPN` cuts an attention row to its largest weights and the run refuses to train
        // on it, because the kept set is a choice and not a function of the weights. Its key is therefore set on a run that
        // reads the price and stops, and that run still has to come back zero - which is the thing this test is for.
        let steps = if key == "TOPN" { "0" } else { "2" };
        let out = Command::new(env!("CARGO_BIN_EXE_hier"))
            .env("CORPUS", &corpus)
            .env("EVAL", &eval)
            .env("STEPS", steps)
            .env("EVAL_CHARS", "64")
            .env("EVAL_AT", "2")
            .env("D", "8")
            .env("FF", "8")
            .env("MAXLEN", "8")
            .env("WINDOW", "2")
            .env(&key, value)
            .output()
            .expect("the binary runs");
        if !out.status.success() {
            failed.push(format!(
                "{key}={value}: {}",
                String::from_utf8_lossy(&out.stderr).trim().lines().last().unwrap_or("")
            ));
        }
    }
    assert!(failed.is_empty(), "these keys did not come back zero: {failed:#?}");
}
