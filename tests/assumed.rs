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
const REGISTRY: [&str; 37] = [
    "src/bin/coverage/main.rs::BASE",
    "src/bin/commits/main.rs::LABELS",
    // The collector's fold table: a reading of what a character means, and not a quantity a run picked. What the run
    // measures about it is printed beside it - the characters folded and the symbols the fold did not name.
    "src/bin/ledger.rs::FOLD",
    // The floor a log and a division are taken against, and the normal's entropy factor `sqrt(2*pi*e)`: one is a guard
    // against a zero and the other is derived from the distribution, so neither is a number a run picked.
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
    // The count table's empty mark and its hash multiplier: a format and a spread, not a quantity a run reads.
    "src/bin/refmix.rs::EMPTY",
    "src/bin/refmix.rs::GOLD",
    // The table's capacity, which is the same kind of number as `src/bin/eisen.rs::SLOTS` above: the engine's memory
    // ceiling is the run that would choose it (todo-01M9Q0M2ZTF6RHQJPP4E7BTM6M), and until that run it is not picked.
    "src/bin/refmix.rs::SLOTS",
    // The odd multiplier the stream and the per-seed offset are built on: a constant of the generator, not a quantity a
    // run reads.
    "src/bin/verdict.rs::GOLD",
    // The width of a pointer: a key, its symbol and the length it carries, added up from the store's own layout. It is
    // the shape of the entry and not a number a run picked - the run that would pick it is a measurement of the store's
    // real size, and the line prints the cost it is charged at so the shape is never read as a measurement.
    "src/bin/hier.rs::KEY_BITS",
    // The bodies runner's three run parameters: the step, the stretch discarded before sampling, and the samples kept.
    // The runner reads all three and prints none of them, and no run has picked them - the run that would is a
    // convergence sweep per system, the step from the energy drift it prints against the tolerance, the transient from
    // the point each orbit settles onto its attractor, and the sample count from the autocorrelation length of the
    // series. Until that sweep exists they are not quantities a run picked, and `ASSUMED` in a binary that nothing
    // reads is a list the compiler warns about, so they are named here.
    "src/bin/bodies.rs::H",
    "src/bin/bodies.rs::TRANSIENT",
    "src/bin/bodies.rs::NSAMP",
    // The same three kinds of number the runner gained with its energy condition: the agreement tolerance of the
    // doubling loop, the local energy tolerance, and the refinement cap. They are the run's own inputs, printed nowhere
    // and picked by no run - the run that would pick them is the same convergence sweep as `H`, `TRANSIENT` and `NSAMP`
    // above, read against the cap and drift the runner now prints per system.
    "src/bin/bodies.rs::TOL",
    "src/bin/bodies.rs::E_TOL",
    "src/bin/bodies.rs::CAP",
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
