//! **The alphabet is declared, and the declaration is what the run uses.** A run over one language could take its alphabet
//! from the text it read first. A run over two cannot: the set would be whatever the first `TRAIN_CHARS` characters held, so
//! a longer slice would be a bigger alphabet and two numbers on one model would be two numbers on two alphabets.
//!
//! Three things are checked here, and they are the three ways a declaration goes wrong: a symbol in the text that the
//! declaration does not name (it falls to the unknown class and the run continues), a declaration with no space (the walk
//! cuts words on the space and would silently cut them at the first symbol instead), and a declaration that already ends
//! with the unknown class (appending it again makes two rows for one character and moves every index after it).

use std::process::Command;

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
}

fn run(dir: &std::path::Path, text: &str, alphabet: Option<&std::path::Path>) -> Run {
    let corpus = dir.join("train.txt");
    let eval = dir.join("eval.txt");
    std::fs::write(&corpus, text).expect("the learning text");
    std::fs::write(&eval, "abababab").expect("the price text");
    let mut command = Command::new(env!("CARGO_BIN_EXE_hier"));
    command
        .env("CORPUS", &corpus)
        .env("EVAL", &eval)
        .env("STEPS", "0")
        .env("D", "8")
        .env("FF", "8")
        .env("MAXLEN", "8")
        .env("WINDOW", "2")
        .env("TRAIN_CHARS", "64")
        .env("EVAL_CHARS", "8");
    if let Some(path) = alphabet {
        command.env("ALPHABET_FILE", path);
    }
    let out = command.output().expect("the binary runs");
    Run {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).to_string(),
        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
    }
}

fn alphabet_of(stdout: &str) -> usize {
    let line = stdout.lines().find(|line| line.starts_with("SHAPE|")).expect("the shape line");
    line.split('|')
        .find_map(|field| field.strip_prefix("alphabet "))
        .expect("the alphabet count")
        .parse()
        .expect("a number")
}

#[test]
fn the_declared_set_is_the_alphabet_and_the_rest_is_unknown() {
    let dir = std::env::temp_dir().join("labeed-alphabet");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    // A set of three: `a`, `b` and the space. The text carries a `z` the declaration does not name.
    let declared = dir.join("alphabet.txt");
    std::fs::write(&declared, "U+0061 a\nU+0062 b\nU+0020 space\n# a comment line\n").expect("the declared set");
    let declared_run = run(&dir, "abab abab zbzb", Some(&declared));
    assert!(declared_run.ok, "{}", declared_run.stderr);
    assert_eq!(alphabet_of(&declared_run.stdout), 4, "three declared symbols and the unknown class");
    assert!(
        declared_run.stdout.contains("3 symbols declared"),
        "the run says which set it read: {}",
        declared_run.stdout
    );
    // The same text with no declaration: the slice's own characters, which is a different alphabet for the same text.
    let inherited = run(&dir, "abab abab zbzb", None);
    assert!(inherited.ok, "{}", inherited.stderr);
    assert_eq!(alphabet_of(&inherited.stdout), 5, "a, b, space and z, and the unknown class on top");
    assert!(!inherited.stdout.contains("symbols declared"), "{}", inherited.stdout);
}

#[test]
fn a_declaration_that_already_ends_with_the_unknown_class_gets_one_row() {
    let dir = std::env::temp_dir().join("labeed-alphabet-unknown");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    let declared = dir.join("alphabet.txt");
    std::fs::write(&declared, "U+0061\nU+0062\nU+0020\nU+FFFD\n").expect("the declared set");
    let out = run(&dir, "abab abab", Some(&declared));
    assert!(out.ok, "{}", out.stderr);
    assert_eq!(alphabet_of(&out.stdout), 4, "a, b, space and one unknown row, not two");
}

#[test]
fn a_declaration_with_no_space_is_refused() {
    let dir = std::env::temp_dir().join("labeed-alphabet-space");
    std::fs::create_dir_all(&dir).expect("a directory for the ground");
    let declared = dir.join("alphabet.txt");
    std::fs::write(&declared, "U+0061\nU+0062\n").expect("the declared set");
    let out = run(&dir, "abab abab", Some(&declared));
    assert!(!out.ok, "a set with no space is refused: {}", out.stdout);
    assert!(out.stderr.contains("no space"), "{}", out.stderr);
}
