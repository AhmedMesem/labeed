//! **The scorer held by tests that fail when the thing it is for is taken away.**

use labeed::scorer::{OUT, STATE_IN, Scorer, moves};
use labeed::net::{Action, VARS};

fn state() -> [i64; VARS] {
    [2, 3, 0, 0]
}

fn output() -> [i64; VARS] {
    [5, 3, 0, 0]
}

#[test]
fn the_move_is_a_row_and_not_an_input() {
    // **One row per move**: the model reads the state and nothing else, and the twenty-four moves are twenty-four numbers
    // it puts out. A shape that takes the move as an input has to be told which move it is scoring and spends its weights
    // on that instead of on the state; that shape capped at forty-four to fifty-five percent of the same questions.
    let net = Scorer::new(0x5eed);
    assert_eq!(net.w2.len(), net.w1.len(), "one row per hidden unit");
    assert_eq!(net.w2[0].len(), OUT, "and one number per move in that row");
    assert_eq!(OUT, moves().len(), "the outputs are the moves");
    let features = Scorer::features(&state(), &output(), 0, &Action::new(0, true, 3));
    assert_eq!(features.len(), STATE_IN, "the state's nine numbers and no move");
    // The distortion: the state's part does not depend on the move at all, because the move is not in it.
    let other = Scorer::features(&state(), &output(), 0, &Action::new(2, false, 1));
    assert_eq!(features, other, "the model reads one thing for one state whatever move is asked about");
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
    assert_eq!(net.params(), net.w1.len() * STATE_IN + net.b1.len() + net.w2.len() * OUT + OUT);
    assert_eq!(net.bytes(), (net.params() * 8).div_ceil(8));
    assert_eq!(net.each().len(), net.params(), "every number it carries is a number it pays for");
    let mut quantised = net.clone();
    quantised.quantise();
    for (value, was) in quantised.each().iter().zip(net.each().iter()) {
        assert!((value - was).abs() <= 1.0 / 8.0, "a number is written to the byte it costs");
    }
}
