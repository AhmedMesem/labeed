//! **Every named constant is measured or assumed.** The counter prints how many of the model's values are believed and how
//! many are known, and a value that carries neither label is a belief that was not counted: it reads as if it were
//! measured, which is the one thing a number in this tree is not allowed to do quietly.
//!
//! The rule is that every `const` at the top level of `src/bin/block/mod.rs` is named in `CLAIMS` (a choice whose value
//! came from a measurement) or in `ASSUMED` (a value no run has picked, with the run that would pick it written above it).
//! The lists are read from the source, so a constant added and forgotten fails here rather than in a review.

use std::collections::BTreeSet;

/// The names in a `const NAME: [&str; N] = [ ... ];` array of strings, read from the source.
fn names_in(source: &str, declaration: &str) -> BTreeSet<String> {
    let start = source
        .find(declaration)
        .unwrap_or_else(|| panic!("{declaration} is in the source"));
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

#[test]
fn every_named_constant_is_measured_or_assumed() {
    let source = std::fs::read_to_string("src/bin/block/mod.rs").expect("the block's source");
    let claims = names_in(&source, "const CLAIMS: [&str;");
    let assumed = names_in(&source, "const ASSUMED: [&str;");
    // The lists themselves are not values the model reads.
    let lists: BTreeSet<String> = ["CLAIMS", "ASSUMED", "KNOBS"].iter().map(|s| s.to_string()).collect();
    let mut unlabelled: Vec<String> = Vec::new();
    let mut counted = 0usize;
    for line in source.lines() {
        let Some(rest) = line.strip_prefix("const ") else {
            continue;
        };
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() || lists.contains(&name) {
            continue;
        }
        counted += 1;
        if !claims.contains(&name) && !assumed.contains(&name) {
            unlabelled.push(name);
        }
    }
    assert!(counted >= 5, "the constants were not found: {counted} read");
    assert!(
        unlabelled.is_empty(),
        "these constants carry neither label, so the counter counts them as measured: {unlabelled:?}"
    );
}
