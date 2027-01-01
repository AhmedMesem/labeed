//! **Every named constant in the tree is measured or assumed.** A value that carries neither label reads as if it were
//! measured, which is the one thing a number in this tree is not allowed to do quietly.
//!
//! The rule is on the tree and not on one file: every `.rs` under `src/` is read, every `const` at its top level has to
//! be named in that file's `CLAIMS` (a choice whose value came from a measurement) or in its `ASSUMED` (a value no run
//! has picked, with the run that would pick it written above it), and a constant named in both fails as well - a value
//! cannot be known and believed at the same time. The lists are read from the source, so a constant added and forgotten
//! fails here rather than in a review.

use std::collections::BTreeSet;
use std::path::Path;

/// **The labels a file carries without a list of its own.** A file whose constants are a format and not a value a run
/// picked has nothing to measure, and a `const ASSUMED` that nothing reads is a list the compiler warns about; so the
/// label is written here, once, with the file and the name. A constant added anywhere in the tree and named neither in
/// its file's lists nor here fails the test below.
const REGISTRY: [&str; 59] = [
    "src/bin/commits/main.rs::LABELS",
    // The build's own identity: the commit, the time and the dirty flag that `build.rs` bakes in. A format, and not a
    // number a run picked.
    "src/bin/hier.rs::HEAD",
    "src/bin/hier.rs::BUILT",
    "src/bin/hier.rs::DIRTY",
    "src/bin/hier.rs::FLOOR",
    "src/bin/hier.rs::GAUSS",
    "src/compute.rs::HANDOFF",
    // The five names the five clocks are indexed by: a list of names, not a quantity the run reads.
    "src/compute.rs::SLOTS",
    "src/bin/hier.rs::KEPT_CHARACTERS",
    // A search's own shape, declared inside the function that reads it: the support bins and the edge buckets are
    // chosen and not measured, and the six `u` values the online experts are weighted on are a grid, not a fit.
    "src/bin/hier.rs::GRID",
    "src/bin/hier.rs::EDGES",
    "src/bin/hier.rs::ONLINE_US",
    // SHA-256's round constants: a constant of the standard, and nothing here picked it.
    "src/lib.rs::K",
    // Fixtures: the text a parser test reads, not a quantity any run reads.
    "src/bin/commits/main.rs::FULL",
    // **A threshold that says what a total is.** The product relation `J = a·b + 8·c` is about quantities in the
    // thousands of bits, and `A_TOTAL` is the line under which a term is a fraction of a quantity and not one. It is
    // chosen, not measured: one bit of tolerance on a `J` of `2.53` otherwise accepts three small numbers adding up to a
    // `J` they have nothing to do with, and the test that would pick it is that false positive.
    "src/bin/laws.rs::A_TOTAL",
    "src/bin/laws.rs::BROKEN",
    "src/bin/laws.rs::BARE",
    "src/bin/laws.rs::COLUMNS",
    "src/bin/hier.rs::PACKED_FIELDS",
    // The count table's own layout: the empty marker and the hash multiplier, a format and not a value a run picked.
    "src/bin/hier.rs::COUNT_EMPTY",
    "src/bin/hier.rs::COUNT_GOLD",
    "src/bin/hier.rs::KEPT_CONTEXT",
    // How many symbols a command that speaks says when `SAY` is not set: a display length, not a quantity a run picked,
    // and the two numbers are the two commands' own samples rather than two defaults for one read.
    "src/bin/hier.rs::SAY_DEFAULT",
    "src/bin/hier.rs::TALK_SAY",
    // How much of the text `CUT` keeps, on the same rule.
    "src/bin/hier.rs::CUT_DEFAULT",
    // The width of a pointer: a key, its symbol and the length it carries, added up from the store's own layout. It is
    // the shape of the entry and not a number a run picked - the run that would pick it is a measurement of the store's
    // real size, and the line prints the cost it is charged at so the shape is never read as a measurement.
    "src/bin/hier.rs::KEY_BITS",
    // **The worlds and moves that came in from the bench.** Their constants are the design of a world and the shape of a
    // search, not quantities a run picked: the bands, the days, the years, the step, the tilt, the two time constants and
    // the noise are the planet's specification; the powers and the shifts are the grids the extractor may draw from; the
    // buckets, the range, the step and the time constant are the shape the attention line was run at; `WIDEN` is how far a
    // node may open before it goes deeper; `FLOOR` keeps a division away from zero. `PROGRAM_BITS` and `ROUTINE_BITS` are
    // measured byte counts and are named in `kepler.rs`'s own `CLAIMS`, where the measurement that produced them is
    // written beside them.
    "src/bin/attention.rs::BUCKETS",
    "src/bin/attention.rs::RANGE",
    "src/bin/attention.rs::STEP",
    "src/bin/attention.rs::TAU",
    "src/bin/extract.rs::POWERS",
    "src/bin/extract.rs::SHIFTS",
    "src/bin/mcts.rs::WIDEN",
    "src/bin/planet.rs::DAYS",
    "src/bin/planet.rs::L",
    "src/bin/planet.rs::SIGMA",
    "src/bin/planet.rs::STEP",
    "src/bin/planet.rs::TAU_LAND",
    "src/bin/planet.rs::TAU_SEA",
    "src/bin/planet.rs::TILT",
    "src/bin/planet.rs::YEAR",
    "src/bin/planet.rs::YEARS",
    // **The same planet, in the second binary that builds it.** `planet_extract.rs` carries the world's specification -
    // the bands, the days, the years, the step, the tilt, the two time constants and the noise - at the same values as
    // `planet.rs`, and the line above says why those are a specification and not a measurement. The four below them are
    // the extractor's own grid: `HALVES` is the half-day resolution a lag is drawn from, `SHIFT_DAYS` the offsets a lag
    // may take, `COLUMNS` the four columns a law is built from, and `SUBSETS` the fifteen non-empty subsets of the three
    // that may move. A shape of the search, and no run picked it.
    "src/bin/planet_extract.rs::L",
    "src/bin/planet_extract.rs::DAYS",
    "src/bin/planet_extract.rs::YEARS",
    "src/bin/planet_extract.rs::STEP",
    "src/bin/planet_extract.rs::YEAR",
    "src/bin/planet_extract.rs::TILT",
    "src/bin/planet_extract.rs::SIGMA",
    "src/bin/planet_extract.rs::TAU_LAND",
    "src/bin/planet_extract.rs::TAU_SEA",
    "src/bin/planet_extract.rs::HALVES",
    "src/bin/planet_extract.rs::SHIFT_DAYS",
    "src/bin/planet_extract.rs::COLUMNS",
    "src/bin/planet_extract.rs::SUBSETS",
    "src/bin/shapes.rs::FLOOR",
    // The planets' and the moons' names: a label the lines print, not a quantity a run picked.
    "src/bin/extract.rs::NAMES",
    "src/bin/kepler.rs::NAMES",
    "src/bin/kepler.rs::MNAMES",
];

/// The names in a `const NAME: [&str; N] = [ ... ];` array of strings, or the empty set when the file has none.
fn names_in(source: &str, declaration: &str) -> BTreeSet<String> {
    let Some(start) = source.find(declaration) else {
        return BTreeSet::new();
    };
    let rest = &source[start..];
    let end = rest.find("];").expect("the end of the array");
    let mut names = BTreeSet::new();
    let mut rest = &rest[..end];
    while let Some(at) = rest.find('"') {
        let after = &rest[at + 1..];
        let close = after.find('"').expect("a closing quote");
        names.insert(after[..close].to_string());
        rest = &after[close + 1..];
    }
    names
}

/// Every `.rs` file under a directory, in a fixed order.
fn sources(at: &Path, into: &mut Vec<std::path::PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(at)
        .unwrap_or_else(|error| panic!("{}: {error}", at.display()))
        .map(|entry| entry.expect("an entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            sources(&path, into);
        } else if path.extension().is_some_and(|e| e == "rs") {
            into.push(path);
        }
    }
}

#[test]
fn every_named_constant_is_measured_or_assumed() {
    let mut files = Vec::new();
    sources(Path::new("src"), &mut files);
    assert!(files.len() >= 4, "the tree was not walked: {} files", files.len());
    // The lists themselves are not values the run reads.
    let lists: BTreeSet<String> = ["CLAIMS", "ASSUMED", "KNOBS"].iter().map(|s| s.to_string()).collect();
    let registry: BTreeSet<String> = REGISTRY.iter().map(|s| s.to_string()).collect();
    let mut counted = 0usize;
    let mut found: BTreeSet<String> = BTreeSet::new();
    let mut unlabelled: Vec<String> = Vec::new();
    let mut both: Vec<String> = Vec::new();
    for path in &files {
        let source = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let claims = names_in(&source, "const CLAIMS: [&str;");
        let assumed = names_in(&source, "const ASSUMED: [&str;");
        for line in source.lines() {
            // `pub const` is a constant of the tree as much as a private one, and a rule that reads only `const ` would
            // let every value in the library through unlabelled.
            // **A constant declared inside a function is a constant of the tree.** The scan read only a line that
            // started at column zero, so `GRID`, `EDGES` and `ONLINE_US` - three numbers a search is built on, declared
            // inside the function that reads them - were never counted and never labelled. The line is trimmed first,
            // and the name is what is checked, so where it is written stops being the question.
            let rest = line
                .trim_start()
                .strip_prefix("pub const ")
                .or_else(|| line.trim_start().strip_prefix("const "));
            let Some(rest) = rest else { continue };
            let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            if name.is_empty() || lists.contains(&name) {
                continue;
            }
            counted += 1;
            found.insert(format!("{}::{name}", path.display()));
            if registry.contains(&format!("{}::{name}", path.display())) {
                continue;
            }
            match (claims.contains(&name), assumed.contains(&name)) {
                (false, false) => unlabelled.push(format!("{}: {name}", path.display())),
                (true, true) => both.push(format!("{}: {name}", path.display())),
                _ => {}
            }
        }
    }
    assert!(counted >= 5, "the constants were not found: {counted} read");
    // **A registry line that names no constant is a line that guards nothing.** `hier.rs::SPAN` sat in the list and
    // `SPAN` is a function, so the entry read as a covered number while the number it named was a knob read inside
    // `span()` - a guard that says it looked where it did not.
    let ghosts: Vec<&String> = registry.iter().filter(|entry| !found.contains(*entry)).collect();
    assert!(ghosts.is_empty(), "these registry lines name no constant in the tree: {ghosts:#?}");
    assert!(
        unlabelled.is_empty(),
        "these constants carry neither label, so the counter counts them as measured: {unlabelled:#?}"
    );
    assert!(both.is_empty(), "these constants are named as measured and as assumed at once: {both:#?}");
}
