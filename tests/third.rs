//! **The third ground, held to the binary that prints it.**
//!
//! `src/bin/third.rs` prices two arms on three grounds: `G_data` and `G_ask` from one source, and `G_third` from the same
//! law under a different source offset. The claims this file holds:
//!
//! 1. **The fit takes the source's offset** from `G_data`, and that is the offset the source was planted with.
//! 2. **The arm that wins on `G_data` and `G_ask` does not win on `G_third`**: the choice does not carry to a ground it was
//!    not priced on.
//! 3. **The control carries**: a third ground from the same source keeps the same winner, so the shift and not the price
//!    is what moved the choice.
//! 4. **Every price is its own arithmetic**: `J = steps·H + weights`, read off the printed `H`.

use std::process::Command;

/// One field of a measured line, by its name, up to the next `|`.
fn field(line: &str, name: &str) -> Option<String> {
    for cell in line.split('|').skip(1) {
        if let Some(rest) = cell.strip_prefix(name)
            && let Some(value) = rest.strip_prefix(' ')
        {
            return Some(value.to_string());
        }
    }
    None
}

/// The first number of a field, and a loud failure when the field is not there.
fn number(line: &str, name: &str) -> f64 {
    let raw = field(line, name).unwrap_or_else(|| panic!("no `{name}` in {line}"));
    let first = raw.split_whitespace().next().unwrap_or_else(|| panic!("`{name}` carries no value in {line}"));
    first.parse().unwrap_or_else(|_| panic!("`{name}` is not a number in {line}"))
}

fn lines() -> Vec<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_third")).output().expect("third runs");
    assert!(out.status.success(), "third exited with {}", out.status);
    String::from_utf8(out.stdout).expect("third prints utf-8").lines().map(str::to_string).collect()
}

fn tagged<'a>(lines: &'a [String], tag: &str) -> Vec<&'a str> {
    lines.iter().filter(|line| line.starts_with(&format!("{tag}|"))).map(String::as_str).collect()
}

/// **The fit takes the source's offset**, which is the one the source was planted with, and the two arms are the same law
/// with and without it.
#[test]
fn the_fit_takes_the_offset_of_the_source() {
    let lines = lines();
    let fit = tagged(&lines, "FIT").into_iter().next().expect("the fit row is printed");
    assert!(
        field(fit, "it is the offset of source 1:").as_deref() == Some("true"),
        "the fit did not recover the source's offset: {fit}"
    );
    let source = tagged(&lines, "SOURCE").into_iter().next().expect("the source row is printed");
    let fitted = field(fit, "the offset fitted on G_data");
    let planted = field(source, "offset of source 1");
    assert_eq!(fitted, planted, "the fitted offset is not the planted one: {fit}");
    let arms = tagged(&lines, "ARM");
    assert_eq!(arms.len(), 2, "two arms are priced");
    assert_eq!(number(arms[0], "weights"), 64.0, "the linear arm is the matrix and nothing else");
    assert_eq!(number(arms[1], "weights"), 72.0, "the affine arm adds one row of offset");
}

/// **The choice does not carry to the third ground**: the affine arm wins on `G_data` and `G_ask` and loses on `G_third`,
/// and the control shows the shift and not the price is what moved it.
#[test]
fn the_choice_made_on_two_grounds_does_not_carry_to_the_third() {
    let lines = lines();
    let verdict = tagged(&lines, "VERDICT").into_iter().next().expect("the verdict row is printed");
    assert!(
        field(verdict, "J on G_data picks").as_deref() == Some("affine, x -> A·x + b"),
        "the affine arm is not the winner on G_data: {verdict}"
    );
    assert!(
        field(verdict, "J on G_ask picks").as_deref() == Some("affine, x -> A·x + b"),
        "the affine arm is not the winner on G_ask: {verdict}"
    );
    assert!(
        field(verdict, "J on G_third picks").as_deref() == Some("linear, x -> A·x"),
        "the third ground did not flip the choice: {verdict}"
    );
    assert!(
        field(verdict, "so the choice made on the two grounds it was priced on").as_deref() == Some("does not carry to the third"),
        "the verdict does not say the choice fails to carry: {verdict}"
    );
    let control = tagged(&lines, "CONTROL").into_iter().next().expect("the control row is printed");
    assert!(
        field(control, "J on the same source's third ground picks").as_deref() == Some("affine, x -> A·x + b"),
        "the control does not keep the winner, so the flip is not attributable to the shift: {control}"
    );
}

/// **Every price is its own arithmetic**: `J = steps·H + weights`, and the `H` on each ground is the bits a step the arm
/// misses, so the linear arm misses the source's offset and the affine arm misses the other source's.
#[test]
fn every_price_is_its_own_arithmetic() {
    let lines = lines();
    let arms = tagged(&lines, "ARM");
    let linear = arms[0];
    let affine = arms[1];
    assert_eq!(number(linear, "H on G_data"), 3.0, "the linear arm misses the three bits of source 1's offset");
    assert_eq!(number(linear, "H on G_ask"), 3.0, "the linear arm misses the same three bits on the held-out half");
    assert_eq!(number(linear, "H on G_third"), 1.0, "the linear arm misses the one bit of source 2's offset");
    assert_eq!(number(affine, "H on G_data"), 0.0, "the affine arm fits its own source exactly");
    assert_eq!(number(affine, "H on G_ask"), 0.0, "the affine arm fits the held-out half of its own source");
    assert_eq!(number(affine, "H on G_third"), 2.0, "the affine arm carries source 1's offset into source 2");
    for arm in arms {
        let weights = number(arm, "weights");
        for ground in ["G_data", "G_ask", "G_third", "control"] {
            let h = number(arm, &format!("H on {ground}"));
            let j = number(arm, &format!("J on {ground}"));
            assert!(h >= 0.0 && j >= weights, "{arm} prices {ground} below its own weights");
        }
        let j_data = number(arm, "J on G_data");
        let h_data = number(arm, "H on G_data");
        // **The choice is one of the terms.** Two arms compete, so each pays `log2(2) = 1` bit for being the one
        // chosen; the price is `positions * H + weights + choice`, and a run that leaves the choice out is a model
        // nobody had to pick.
        assert!(
            (j_data - (64.0 * h_data + weights + 1.0)).abs() < 1e-6,
            "{arm} does not price G_data by steps, H and the choice"
        );
    }
}
