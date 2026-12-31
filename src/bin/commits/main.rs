//! **The protocol a content commit carries, checked rather than remembered.**
//!
//! Three lines belong in every commit that changes the tree: `ORIGIN:` where the pattern came from, `REASON:` why that
//! pattern worked and whether the same reason holds here, and `DROPPED:` what of the old example did not come with it.
//! A rule kept in a document is a rule nobody runs, so it is a command here and a step in `verify.yml`.
//!
//! **A path that exists is not an origin.** `ORIGIN:` is read as `<file>::<fn>@<sha>`: the commit is part of the
//! reference and not a decoration, because an origin that names a file and a function and no commit goes stale in
//! silence - the rename of this tree moved ten of them onto a path that no commit ever held and nothing failed. The
//! file has to be in the tree **at that sha** and the function's name has to be in the file there, so
//! `git cat-file -e <sha>:<path>` answers the first and `git show <sha>:<path>` the second. An `ORIGIN:` that names a
//! commit the repository does not have, or a file that commit does not have, is red: a reference to a file that was
//! deleted is a reference to nothing. `ORIGIN: standard - <reference>` is the other legitimate form, for a pattern
//! documented outside this tree: there is no function and no commit to find, so the reference only names itself.
//!
//! The walk is `rev-list --no-merges` over `RANGE`, `main..HEAD` when nothing says otherwise: GitHub writes a merge
//! commit's body and it carries no work of its own, so the protocol is about the commits that changed the tree.

use std::process::Command;

/// The three labels, in the order they are reported.
const LABELS: [&str; 3] = ["ORIGIN:", "REASON:", "DROPPED:"];

pub fn run() {
    let range = std::env::var("RANGE").unwrap_or_else(|_| "main..HEAD".to_string());
    let Some(listed) = git(&["rev-list", "--no-merges", &range]) else {
        eprintln!("commits: cannot walk {range}; RANGE wants a range like `main..HEAD`");
        std::process::exit(2);
    };
    let commits: Vec<&str> = listed.lines().map(str::trim).filter(|sha| !sha.is_empty()).collect();
    if commits.is_empty() {
        println!("PROTOCOL|range {range}|no content commit|0 missing a line");
        return;
    }
    let mut failed = 0;
    let mut checked = 0;
    let mut unresolved = 0;
    for sha in &commits {
        let body = git(&["log", "-1", "--format=%B", sha]).unwrap_or_default();
        // **The commit the reference names, not the commit that carries the line.** The question is whether the
        // origin existed where it says it did; asking the commit under test would make every reference true by
        // accident, which is the fault the rename found.
        let rev = |named: &str| git(&["rev-parse", "--verify", &format!("{named}^{{commit}}")]).is_some();
        let exists = |named: &str, path: &str| git(&["cat-file", "-e", &format!("{named}:{path}")]).is_some();
        let holds = |named: &str, path: &str, name: &str| {
            git(&["show", &format!("{named}:{path}")]).is_some_and(|text| text.contains(name))
        };
        let missing = missing(&body, &rev, &exists, &holds);
        // A `standard` reference is counted too: it is a reference the run read, and a guard that does not say how
        // many it read is a guard nobody knows is running.
        checked += 1;
        if missing.iter().any(|line| line.starts_with("ORIGIN:")) {
            unresolved += 1;
        }
        if missing.is_empty() {
            continue;
        }
        failed += 1;
        let short = &sha[..sha.len().min(8)];
        let subject = git(&["log", "-1", "--format=%s", sha]).unwrap_or_default();
        println!("{short} {} -> {}", subject.trim(), missing.join("; "));
    }
    println!(
        "ORIGIN|refs {checked}|resolved at the commit they name|{unresolved} not resolved|measured"
    );
    println!(
        "PROTOCOL|range {range}|{} commits|{failed} missing a line",
        commits.len()
    );
    if failed > 0 {
        std::process::exit(1);
    }
}

/// **What a commit body is missing.** The three labels are read off the body's own lines; `ORIGIN:` is read as
/// `<file>::<fn>` and handed to `exists` and `holds`, so the command asks git and a test asks closures with no
/// repository behind them.
fn missing(
    body: &str,
    rev: &dyn Fn(&str) -> bool,
    exists: &dyn Fn(&str, &str) -> bool,
    holds: &dyn Fn(&str, &str, &str) -> bool,
) -> Vec<String> {
    let mut missing: Vec<String> = Vec::new();
    let field = |label: &str| -> Option<String> {
        body.lines()
            .find_map(|line| line.trim_start().strip_prefix(label).map(|rest| rest.trim().to_string()))
    };
    match field(LABELS[0]) {
        None => missing.push("ORIGIN: (no line)".to_string()),
        Some(value) if value.is_empty() => missing.push("ORIGIN: (empty)".to_string()),
        Some(value) => {
            let first = value.split(',').next().unwrap_or("").trim();
            let word = first.split_whitespace().next().unwrap_or("");
            if clean(word) == "standard" {
                // A pattern documented outside this tree: there is no function to find, and the reference has to name
                // itself - `standard` alone is a word, not an origin.
                let rest = first[word.len().min(first.len())..].trim().trim_start_matches(['-', '—']).trim();
                if rest.is_empty() {
                    missing.push("ORIGIN: (says standard and does not name the reference)".to_string());
                }
            } else {
                // The `::` is looked for in the first token and not in the line: an `ORIGIN:` that goes on to
                // mention `std::env::var` in its description is talking about the pattern, not naming a function.
                let token = first.split_whitespace().next().unwrap_or("");
                match token.split_once("::") {
                    None => missing.push(format!(
                        "ORIGIN: ({} names a file and no `::<fn>`)",
                        clean(word)
                    )),
                    Some((path, rest)) => {
                        let path = clean(path);
                        let tail = rest.split_whitespace().next().unwrap_or("");
                        // The commit is read off the function token and not off the line, for the same reason the
                        // `::` is: an `ORIGIN:` that goes on to mention an `@` in its description is talking about
                        // the pattern, not naming a commit.
                        let (name, at) = match tail.rsplit_once('@') {
                            Some((name, at)) => (clean(name), Some(clean(at))),
                            None => (clean(tail), None),
                        };
                        if name.is_empty() {
                            missing.push(format!("ORIGIN: (the file {path} is there and no function is named)"));
                            return missing;
                        }
                        match at {
                            None => missing.push(format!(
                                "ORIGIN: ({path}::{name} names no `@<sha>`, so nothing says where it came from)"
                            )),
                            Some(at) if !rev(&at) => missing.push(format!(
                                "ORIGIN: ({path}::{name}@{at} - the repository has no commit {at})"
                            )),
                            Some(at) if !exists(&at, &path) => missing.push(format!(
                                "ORIGIN: (the file {path} is not in this tree at {at})"
                            )),
                            Some(at) if !holds(&at, &path, &name) => missing.push(format!(
                                "ORIGIN: (the file {path} is there at {at} and `{name}` is not in it)"
                            )),
                            Some(_) => {}
                        }
                    }
                }
            }
        }
    }
    for label in &LABELS[1..] {
        match field(label) {
            None => missing.push(format!("{label} (no line)")),
            Some(value) if value.is_empty() => missing.push(format!("{label} (empty)")),
            Some(_) => {}
        }
    }
    missing
}

/// **A path as a commit writes it.** The existing messages put a path in backticks and then keep talking around it
/// (`` `src/bin/block/mod.rs`, where the price runs ``), so the quoting and the punctuation that follows it are not
/// part of the path. A token that is still not a file after this is reported with the token that was read, because a
/// commit stopped for a spelling and not for a missing origin has to say which spelling.
fn clean(token: &str) -> String {
    let quoting = |c: char| matches!(c, '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '<' | '>');
    let trimmed = token.trim().trim_matches(quoting);
    // The possessive is a word around the path and not the path: `rutrix.rs`'s counts path is about `rutrix.rs`.
    let trimmed = trimmed.strip_suffix("'s").unwrap_or(trimmed);
    trimmed
        .trim_matches(quoting)
        .trim_end_matches([',', ';', ':', '.'])
        .trim()
        .to_string()
}

/// One git call, stdout on success and `None` on a non-zero exit. Nothing here reads a corpus or a measurement
/// setting: the walk is over the repository the command is run in.
fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// **The command as its own binary.** This check was a module of the model binary; the model binary is gone, so the
/// command the workflow runs stands alone.
fn main() {
    run();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A body that carries all three lines, with a file and a function the closures can say exist.
    const FULL: &str = "\
the subject

ORIGIN: `src/bin/rutrix.rs`::main@88cea42 - the subcommand dispatch this command is written like
REASON: the dispatch is one match and every arm calls a `run`, so a new command costs one arm
DROPPED: the model commands read a corpus from the environment; this one reads only the repository
";

    fn everything(_: &str) -> bool {
        true
    }

    fn nothing(_: &str) -> bool {
        false
    }

    fn file_everywhere(_: &str, _: &str) -> bool {
        true
    }

    fn file_nowhere(_: &str, _: &str) -> bool {
        false
    }

    fn holds_everything(_: &str, _: &str, _: &str) -> bool {
        true
    }

    fn holds_nothing(_: &str, _: &str, _: &str) -> bool {
        false
    }

    fn file_but_no_function(_: &str, _: &str, _: &str) -> bool {
        false
    }

    #[test]
    fn a_body_with_the_three_lines_has_nothing_missing() {
        assert!(missing(FULL, &everything, &file_everywhere, &holds_everything).is_empty(), "{:?}", missing(FULL, &everything, &file_everywhere, &holds_everything));
    }

    #[test]
    fn a_body_without_the_dropped_line_is_missing_it() {
        let body = FULL.replace("DROPPED:", "NOTE:");
        let said = missing(&body, &everything, &file_everywhere, &holds_everything);
        assert_eq!(said, vec!["DROPPED: (no line)".to_string()], "{said:?}");
    }

    #[test]
    fn a_label_with_nothing_after_it_is_missing_its_value() {
        let body = FULL.replace("REASON: the dispatch", "REASON:  \nthe dispatch");
        let said = missing(&body, &everything, &file_everywhere, &holds_everything);
        assert_eq!(said, vec!["REASON: (empty)".to_string()], "{said:?}");
    }

    #[test]
    fn a_file_that_is_not_in_the_tree_fails_and_the_token_is_named() {
        let said = missing(FULL, &everything, &file_nowhere, &holds_everything);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("src/bin/rutrix.rs") && said[0].contains("not in this tree"), "{said:?}");
    }

    #[test]
    fn a_file_that_is_there_without_the_function_in_it_fails() {
        let said = missing(FULL, &everything, &file_everywhere, &file_but_no_function);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("`main` is not in it"), "{said:?}");
    }

    #[test]
    fn a_backticked_path_with_a_comma_after_it_is_read_as_the_path() {
        let body = FULL.replace(
            "ORIGIN: `src/bin/rutrix.rs`::main@88cea42 - the subcommand dispatch this command is written like",
            "ORIGIN: `src/bin/rutrix.rs`::main@88cea42, and the coverage command is written the same way",
        );
        assert!(missing(&body, &everything, &file_everywhere, &holds_everything).is_empty(), "{:?}", missing(&body, &everything, &file_everywhere, &holds_everything));
    }

    #[test]
    fn only_the_first_of_several_paths_is_read() {
        let body = FULL.replace(
            "ORIGIN: `src/bin/rutrix.rs`::main@88cea42 - the subcommand dispatch this command is written like",
            "ORIGIN: src/bin/rutrix.rs::main@88cea42, src/bin/nowhere.rs::gone - the dispatch",
        );
        assert!(missing(&body, &everything, &file_everywhere, &holds_everything).is_empty(), "{:?}", missing(&body, &everything, &file_everywhere, &holds_everything));
    }

    #[test]
    fn a_path_with_no_function_named_fails() {
        let body = FULL.replace("ORIGIN: `src/bin/rutrix.rs`::main@88cea42 - the", "ORIGIN: src/bin/rutrix.rs@88cea42 - the");
        let said = missing(&body, &everything, &file_everywhere, &holds_everything);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("no `::<fn>`"), "{said:?}");
    }

    #[test]
    fn a_standard_origin_names_the_reference_it_is() {
        let body = FULL.replace(
            "ORIGIN: `src/bin/rutrix.rs`::main@88cea42 - the subcommand dispatch this command is written like",
            "ORIGIN: standard - the Rust API guidelines on error messages, C-GOOD-ERR",
        );
        assert!(missing(&body, &everything, &file_nowhere, &holds_nothing).is_empty(), "{:?}", missing(&body, &everything, &file_nowhere, &holds_nothing));
        let unnamed = body.replace("standard - the Rust API guidelines on error messages, C-GOOD-ERR", "standard");
        assert_eq!(
            missing(&unnamed, &everything, &file_nowhere, &holds_nothing),
            vec!["ORIGIN: (says standard and does not name the reference)".to_string()]
        );
    }

    #[test]
    fn the_token_reported_is_the_path_after_the_quotes_and_the_possessive() {
        let body = FULL.replace(
            "ORIGIN: `src/bin/rutrix.rs`::main@88cea42 - the subcommand dispatch this command is written like",
            "ORIGIN: `src/bin/nowhere.rs`'s counts path, which the dispatch is written like",
        );
        let said = missing(&body, &everything, &file_nowhere, &holds_nothing);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].starts_with("ORIGIN: (src/bin/nowhere.rs names a file"), "{said:?}");
    }

    #[test]
    fn a_reference_with_no_commit_is_missing_it() {
        let body = FULL.replace("`src/bin/rutrix.rs`::main@88cea42 - the", "`src/bin/rutrix.rs`::main - the");
        let said = missing(&body, &everything, &file_everywhere, &holds_everything);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("names no `@<sha>`"), "{said:?}");
    }

    #[test]
    fn a_commit_the_repository_does_not_have_is_red() {
        let said = missing(FULL, &nothing, &file_everywhere, &holds_everything);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("has no commit 88cea42"), "{said:?}");
    }

    #[test]
    fn a_merge_body_is_missing_all_three() {
        let said = missing(
            "Merge pull request #7 from AhmedMesem/lane/x\n\nthe title of the pull request\n",
            &everything,
            &file_everywhere,
            &holds_everything,
        );
        assert_eq!(said.len(), 3, "{said:?}");
    }
}
