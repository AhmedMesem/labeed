//! **The model held by tests that fail when the thing they hold is distorted.**
//!
//! Every function that enters a judgement has a test here: reading a state, running a chain, costing it, ranking the
//! actions, learning, and the flip that moves the weights.

use labeed::net::{Action, DIRS, HIDDEN, IN, Net, OUT, REPEATS, VARS, cost, reaches, run};

fn input() -> [i64; VARS] {
    [2, 3, 0, 0]
}

#[test]
fn an_action_moves_its_variable_and_a_chain_runs_in_order() {
    let chain = [Action::new(0, true, 3), Action::new(1, false, 2)];
    assert_eq!(run(&chain, &input()), [5, 1, 0, 0], "x[0] += 3, then x[1] -= 2");
    // The distortion: the direction is not decoration, and the count is the count.
    assert_ne!(run(&[Action::new(0, false, 3)], &input()), run(&[Action::new(0, true, 3)], &input()));
    assert_ne!(run(&[Action::new(0, true, 1)], &input()), run(&[Action::new(0, true, 2)], &input()));
    assert_eq!(run(&[], &input()), input(), "an empty chain changes nothing");
}

#[test]
fn a_chain_costs_its_steps_and_the_variables_it_touched() {
    let chain = [Action::new(0, true, 1), Action::new(0, false, 1), Action::new(2, true, 3)];
    assert_eq!(cost(&chain), (3, 2), "three steps, two variables - touching x[0] twice is one variable");
    assert_ne!(cost(&chain), (3, 3));
    assert_eq!(cost(&[]), (0, 0));
}

#[test]
fn the_model_reads_the_numbers_and_the_step_and_never_the_output() {
    let f = Net::features(&input(), 2);
    assert_eq!(f.len(), IN);
    assert!((f[0] - 2.0 / 8.0).abs() < 1e-12);
    assert!((f[VARS] - 2.0 / 8.0).abs() < 1e-12, "the step is in the features");
    assert_eq!(Net::features(&input(), 2), Net::features(&input(), 2));
    // The distortion: the step is part of the state, so two steps do not read the same.
    assert_ne!(Net::features(&input(), 2), Net::features(&input(), 3));
}

#[test]
fn every_action_is_ranked_and_the_top_one_has_the_highest_score() {
    let net = Net::new(0x5eed);
    let ranked = net.ranked(&input(), 0);
    assert_eq!(ranked.len(), VARS * 2 * REPEATS, "four variables, two directions, three counts");
    let top = net.score(&input(), 0, &ranked[0]);
    for action in &ranked[1..] {
        assert!(net.score(&input(), 0, action) <= top + 1e-12, "nothing outranks the first action");
    }
    // The distortion: a direction and its opposite do not score the same, or the ranking would be noise.
    assert_ne!(net.score(&input(), 0, &Action::new(0, true, 1)), net.score(&input(), 0, &Action::new(0, false, 1)));
}

#[test]
fn learning_raises_the_action_it_was_shown_and_the_flip_moves_the_weights() {
    let mut net = Net::new(0x5eed);
    let action = Action::new(0, true, 3);
    let before = net.score(&input(), 0, &action);
    let other = Action::new(2, false, 1);
    let other_before = net.score(&input(), 0, &other);
    let moved = net.learn(&input(), 0, &action, 1.0);
    assert!(moved > 0.0);
    assert!(net.score(&input(), 0, &action) > before, "the action it was shown is likelier in that state");
    assert!(net.score(&input(), 0, &other) < other_before, "and the share the others held went to it");
    // The distortion: a flip moves the weights, and the same seed moves them the same way.
    let mut one = Net::new(7);
    let mut two = Net::new(7);
    let held = one.w2[0][0];
    one.perturb(0.5, 11);
    two.perturb(0.5, 11);
    assert_ne!(one.w2[0][0], held, "a flip moves the weights");
    assert_eq!(one.w2[0][0], two.w2[0][0], "the same flip lands on the same weights");
}

#[test]
fn the_shape_this_tree_reports_is_one_action_and_it_reaches() {
    // The claim on the first problem: `x[0] += 3` reaches `[2,3,0,0] -> [5,3,0,0]` in one step and one variable.
    let chain = [Action::new(0, true, 3)];
    assert!(reaches(&chain, &input(), &[5, 3, 0, 0]));
    assert_eq!(cost(&chain), (1, 1));
    // The distortion: the same variable, one time too few, does not reach.
    assert!(!reaches(&[Action::new(0, true, 2)], &input(), &[5, 3, 0, 0]));
    assert_eq!(OUT, DIRS + REPEATS);
    assert_eq!(HIDDEN, 2, "the hidden layer the run builds, and it is small because the weights are paid for");
}

#[test]
fn the_weights_have_a_size_and_it_is_not_free() {
    let net = Net::new(1);
    let params = HIDDEN * IN + HIDDEN + OUT * HIDDEN + OUT;
    assert_eq!(net.size(), params * 8, "every weight and bias, eight bytes each");
    assert_ne!(net.size(), 0);
    // The distortion: the size follows the parameters, so a net with another hidden unit is not the same price.
    assert_ne!(net.size(), (params + 1) * 8);
}

#[test]
fn a_model_that_wins_steps_but_carries_more_weights_loses_on_j() {
    use labeed::net::judge;
    // A small model answering in two steps against a large one answering in one.
    let (_, _, _, small) = judge(2, 2, 100, 64);
    let (_, _, _, large) = judge(1, 1, 5000, 64);
    assert!(small < large, "the weights are paid for, so the big model does not win by answering shorter");
    // The distortion: on the steps alone the large model wins, and the 8V term is what turns that into a loss.
    let large_steps = 1 + 1;
    let small_steps = 2 + 2;
    assert!(large_steps < small_steps, "the large model is the cheaper one before the weights are counted");
    assert!(large >= small, "and the dearer one after them");
    let (price, weights, selection, j) = judge(2, 2, 100, 64);
    assert_eq!(price, 4.0);
    assert_eq!(weights, 800.0);
    assert!((selection - 6.0).abs() < 1e-12, "log2 of sixty-four");
    assert!((j - (4.0 + 800.0 + 6.0)).abs() < 1e-12, "J is its three terms added");
}

#[test]
fn a_run_that_saved_its_weights_hands_them_to_the_next_run() {
    let path = std::env::temp_dir().join("labeed-weights-test.bin");
    let _ = std::fs::remove_file(&path);
    // The first run: a model that learns on one move and writes itself down.
    let mut first = Net::new(0x5eed);
    let action = Action::new(0, true, 3);
    first.learn(&input(), 0, &action, 1.0);
    let saved = first.save(&path).expect("the weights are written");
    assert_eq!(saved, first.size());
    // The second run: it has to start from those weights and not from a fresh draw.
    let second = Net::load(&path).expect("the weights are read back");
    assert_eq!(second.w2, first.w2, "every weight comes back as it went in");
    assert_eq!(second.b2, first.b2);
    assert_ne!(second.w2, Net::new(0x5eed).w2, "and what comes back is not a fresh model");
    assert!((second.score(&input(), 0, &action) - first.score(&input(), 0, &action)).abs() < 1e-12);
    // The distortion: a file that is not a weights file is a fresh start and not a guess.
    std::fs::write(&path, b"not weights at all").expect("write");
    assert!(Net::load(&path).is_none(), "a file that is not weights is refused");
    let _ = std::fs::remove_file(&path);
}
