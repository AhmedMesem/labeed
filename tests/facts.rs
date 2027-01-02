//! **The table, the gate, and the bits it is priced in.**
//!
//! A row is written at the occurrence where it has paid for itself and not before, the store is `k + 1` a
//! row, and the row is read only where the model is unsure. Every claim here is a number the module
//! computes, so the test is the same arithmetic the run prints and not a description of it.

use labeed::facts::{row_bits, Facts};
use labeed::step;

const CONTEXT: &[u8] = b"labeed";

/// **A row is written at the occurrence its `ΔJ` turns negative**, and the gate says so at the one before.
#[test]
fn a_row_is_written_when_it_pays() {
    let mut facts = Facts::new(3, 1.0);
    let dv = facts.k + 1;
    // A model that spends eight bits on the context: the row saves `8 - row_bits(true)` a position and
    // costs `8*dv` bits, so it pays after `ceil(8*dv / (8 - row_bits(true)))` positions.
    let mut wrote_at = None;
    for at in 0..16 {
        let wrote = facts.observe(&CONTEXT[..3], b'x', 8.0, at, 0.0);
        if wrote {
            wrote_at = Some(at);
            break;
        }
    }
    let at = wrote_at.expect("a context the model spends eight bits on has to pay eventually");
    let pays_after = (8.0 * dv as f64 / (8.0 - row_bits(true))).ceil() as usize;
    assert_eq!(at + 1, pays_after, "the row was written at {at} and the law says after {pays_after} positions");
    assert_eq!(facts.written(), 1);
    assert_eq!(facts.bytes(), dv);
    assert_eq!(facts.get(&CONTEXT[..3]), Some(b'x'));
}

/// **The gate's four numbers are the law's arithmetic**: `(new - old) + 8·ΔV` is the `ΔJ` it was decided on.
#[test]
fn the_gate_is_the_arithmetic() {
    let mut facts = Facts::new(4, 1.0);
    for at in 0..8 {
        facts.observe(&CONTEXT[..4], b'x', 6.0, at, 0.0);
    }
    assert!(!facts.gates.is_empty());
    for gate in &facts.gates {
        assert_eq!(gate.dv, facts.k + 1);
        let dj = (gate.new - gate.old) + 8.0 * gate.dv as f64;
        assert!((dj - gate.dj).abs() < 1e-9, "{} against {dj}", gate.dj);
        assert_eq!(gate.wrote, gate.dj < 0.0, "{}", gate.line());
        assert!(gate.line().starts_with("GATE|") && gate.line().ends_with("|computed"), "{}", gate.line());
    }
}

/// **A context the model was never unsure about is never a row**, and a context seen once is never a row.
#[test]
fn nothing_is_written_without_evidence() {
    let mut facts = Facts::new(3, 0.25);
    // The read path: a wide margin is a model that knows, and the table does not answer.
    let bits = facts.read(&CONTEXT[..3], b'x', 1.0, 0.9);
    assert_eq!(bits, 1.0);
    assert_eq!(facts.answered, 0);
    assert_eq!(facts.saved, 0.0);
    // One occurrence is not evidence: the row has spent nothing and saved nothing.
    assert!(!facts.observe(&CONTEXT[..3], b'x', 0.5, 0, 0.1));
    assert_eq!(facts.written(), 0);
    assert_eq!(facts.bytes(), 0);
    assert_eq!(facts.refused, 1);
    // And a row that is wrong every time it is seen never pays, however often it is seen.
    let mut wrong = Facts::new(3, 1.0);
    for at in 0..64 {
        wrong.observe(&CONTEXT[..3], if at % 2 == 0 { b'x' } else { b'y' }, 0.25, at, 0.0);
    }
    assert_eq!(wrong.written(), 0, "a row that is wrong half the time costs more than the model it replaces");
}

/// **The read is the row's bits, and the saving is the model's bits minus the row's.**
#[test]
fn a_written_row_answers() {
    let mut facts = Facts::new(2, 1.0);
    let context = &CONTEXT[..2];
    while !facts.observe(context, b'x', 8.0, 0, 0.0) {}
    let bits = facts.read(context, b'x', 8.0, 0.0);
    assert!((bits - row_bits(true)).abs() < 1e-12);
    assert_eq!(facts.answered, 1);
    assert!((facts.saved - (8.0 - row_bits(true))).abs() < 1e-12);
    // A row that is wrong costs the large number, which is what makes the store honest.
    let wrong = facts.read(context, b'y', 8.0, 0.0);
    assert!(wrong > 15.0, "{wrong}");
    assert!(row_bits(false) > 15.0 && row_bits(true) < 0.01);
}

/// **The declaration pays the store and earns the reads**, so the balance is the table's own `ΔJ`.
#[test]
fn the_declaration_is_the_store_against_the_reads() {
    let mut facts = Facts::new(3, 1.0);
    let text = std::fs::read("tests/line/text.txt").expect("the fixture is in the tree");
    let context = &text[..3];
    for at in 0..8 {
        facts.observe(context, text[3], 8.0, at, 0.0);
    }
    facts.read(context, text[3], 8.0, 0.0);
    let balance = step::facttable::check(&facts, &text, 0);
    assert!((balance.pays - 8.0 * facts.bytes() as f64).abs() < 1e-9);
    assert!((balance.earns - facts.saved).abs() < 1e-9);
    assert!(step::facttable::line(&facts, &text, 0).starts_with("STEP|facttable|"));
}
