//! **The scorer held by tests that fail when the thing it is for is taken away.**

use labeed::scorer::{IN, MOVE_IN, STATE_IN, Scorer, moves};
use labeed::net::{Action, VARS};

fn state() -> [i64; VARS] {
    [2, 3, 0, 0]
}

fn output() -> [i64; VARS] {
    [5, 3, 0, 0]
}

#[test]
fn the_move_is_an_input_and_not_a_row() {
    // **No row per move**: the model holds one number per hidden unit and no table, and the move's bits are read beside
    // the state's, so the model is asked about the pair and not about the move on its own.
    let net = Scorer::new(0x5eed);
    assert_eq!(net.w2.len(), net.w1.len(), "one number out, one per unit, and no row per move");
    assert_eq!(IN, STATE_IN + MOVE_IN);
    assert_eq!(moves().len(), VARS * 2 * 3);
    let features = Scorer::features(&state(), &output(), 0, &Action::new(0, true, 3));
    assert_eq!(features.len(), IN);
    // The distortion: the state's part does not depend on the move, and the move's part does not depend on the state.
    let other = Scorer::features(&state(), &output(), 0, &Action::new(2, false, 1));
    assert_eq!(features[..STATE_IN], other[..STATE_IN], "the state reads the same whatever the move");
    assert_ne!(features[STATE_IN..], other[STATE_IN..], "the move reads differently for two moves");
}

#[test]
fn two_moves_in_one_state_get_two_numbers_and_one_move_gets_two_numbers_in_two_states() {
    let net = Scorer::new(0x5eed);
    let one = Action::new(0, true, 3);
    let two = Action::new(2, false, 1);
    assert_ne!(
        net.score(&state(), &output(), 0, &one),
        net.score(&state(), &output(), 0, &two),
        "two different moves in one state are told apart"
    );
    assert_ne!(
        net.score(&state(), &output(), 0, &one),
        net.score(&[7, 1, 4, 2], &output(), 0, &one),
        "the same move in two states is told apart"
    );
    // And the ranking is over all twenty-four, best first.
    let ranked = net.ranked(&state(), &output(), 0);
    assert_eq!(ranked.len(), moves().len());
    for pair in ranked.windows(2) {
        assert!(net.score(&state(), &output(), 0, &pair[0]) >= net.score(&state(), &output(), 0, &pair[1]) - 1e-12);
    }
}

#[test]
fn the_lesson_raises_the_move_it_was_shown_against_the_others() {
    let mut net = Scorer::new(0x5eed);
    let shown = Action::new(0, true, 3);
    let before = net.score(&state(), &output(), 0, &shown);
    let moved = net.learn(&state(), &output(), 0, &shown, 0.5);
    assert!(moved > 0.0, "the lesson moves the weights: {moved}");
    assert!(net.score(&state(), &output(), 0, &shown) > before, "the move it was shown is likelier in that state");
    // The distortion: a lesson on one state does not have to move the same move's number in another state the same way.
    let elsewhere = net.score(&[7, 1, 4, 2], &output(), 0, &shown);
    assert!(elsewhere.is_finite(), "the model still answers in a state it was not taught");
}

#[test]
fn the_model_is_paid_for_its_numbers_and_nothing_else() {
    let net = Scorer::new(7);
    assert_eq!(net.params(), net.w1.len() * IN + net.b1.len() + net.w2.len() + 1);
    assert_eq!(net.bytes(), (net.params() * 8).div_ceil(8));
    assert_eq!(net.each().len(), net.params(), "every number it carries is a number it pays for");
    let mut quantised = net.clone();
    quantised.quantise();
    for (value, was) in quantised.each().iter().zip(net.each().iter()) {
        assert!((value - was).abs() <= 1.0 / 8.0, "a number is written to the byte it costs");
    }
}
