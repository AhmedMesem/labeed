//! **The model held by tests that fail when the thing they hold is distorted.**
//!
//! Every function that enters a judgement has a test here: reading a state, running a chain, costing it, ranking the
//! actions, learning, and the flip that moves the weights.

use labeed::net::{Action, DIRS, GRAIN, HIDDEN, IN, Net, OUT, REPEATS, VARS, cost, reaches, run};

fn input() -> [i64; VARS] {
    [2, 3, 0, 0]
}

/// **The target the model is asked towards.** It is an input now: the difference between the numbers and this is what a
/// rule can be read from, and the surface is kept beside it.
fn target() -> [i64; VARS] {
    [5, 3, 0, 0]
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
fn the_model_reads_the_numbers_the_difference_to_the_target_and_the_step() {
    let f = Net::features(&input(), &target(), 2);
    assert_eq!(f.len(), IN);
    assert_eq!(IN, 2 * VARS + 1, "the numbers, the differences, and the step");
    assert!((f[0] - 2.0 / 8.0).abs() < 1e-12, "the numbers are read as they are");
    assert!((f[VARS] - 3.0 / 8.0).abs() < 1e-12, "and the difference to the target beside them");
    assert!((f[2 * VARS] - 2.0 / 8.0).abs() < 1e-12, "the step is in the features");
    assert_eq!(Net::features(&input(), &target(), 2), Net::features(&input(), &target(), 2));
    // The distortion: the step is part of the state, so two steps do not read the same, and a different target does not
    // read the same either - which is the whole point of putting it there.
    assert_ne!(Net::features(&input(), &target(), 2), Net::features(&input(), &target(), 3));
    assert_ne!(Net::features(&input(), &target(), 2), Net::features(&input(), &input(), 2));
    // **A shift of the surface leaves the difference exactly where it was**: the numbers move and the rule does not, so a
    // model that reads the difference is untouched by it.
    let moved = [2 + 16, 3 + 16, 16, 16];
    let moved_target = [5 + 16, 3 + 16, 16, 16];
    let shifted = Net::features(&moved, &moved_target, 2);
    for index in 0..VARS {
        assert!((shifted[VARS + index] - f[VARS + index]).abs() < 1e-12, "the difference is unchanged by the shift");
        assert!((shifted[index] - f[index] - 2.0).abs() < 1e-12, "and the surface is not");
    }
}

#[test]
fn every_action_is_ranked_and_the_top_one_has_the_highest_score() {
    let net = Net::new(0x5eed);
    let ranked = net.ranked(&input(), &target(), 0);
    assert_eq!(ranked.len(), VARS * 2 * REPEATS, "four variables, two directions, three counts");
    // **The number the ranking was made of travels with the move.** The order is that number's order, and the number is
    // the one `score` gives for the same state: a caller that reads the pair is reading what the sort read, and does not
    // ask the network for the same row again. `ranked` is the same order without the numbers.
    let scored = Net::ranked_of(&net.forward(&input(), &target(), 0));
    assert_eq!(scored.len(), ranked.len());
    for (at, (score, action)) in scored.iter().enumerate() {
        assert_eq!(*action, ranked[at], "the two readers give the same order");
        assert!((*score - net.score(&input(), &target(), 0, action)).abs() < 1e-12, "the ranking carries the score it sorted by");
        if at > 0 {
            assert!(scored[at - 1].0 >= *score - 1e-12, "nothing outranks the first action");
        }
    }
    // The distortion: a direction and its opposite do not score the same, or the ranking would be noise.
    assert_ne!(net.score(&input(), &target(), 0, &Action::new(0, true, 1)), net.score(&input(), &target(), 0, &Action::new(0, false, 1)));
}

#[test]
fn learning_raises_the_action_it_was_shown_and_the_flip_moves_the_weights() {
    let mut net = Net::new(0x5eed);
    let action = Action::new(0, true, 3);
    let before = net.score(&input(), &target(), 0, &action);
    let other = Action::new(2, false, 1);
    let other_before = net.score(&input(), &target(), 0, &other);
    let moved = net.learn(&input(), &target(), 0, &action, 1.0);
    assert!(moved > 0.0);
    assert!(net.score(&input(), &target(), 0, &action) > before, "the action it was shown is likelier in that state");
    assert!(net.score(&input(), &target(), 0, &other) < other_before, "and the share the others held went to it");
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
    assert_eq!(net.params(), params, "every weight and bias is one number");
    assert_eq!(net.bits(), params * labeed::net::BITS, "each one costs its bits and no more");
    // **The file is a table and the places into it, not one byte a number**: the magic, the unit count, the mask, the
    // count of the table, the places, the table itself and the byte that says the file arrived. The table can only save,
    // so the file is never dearer than one byte a number plus its header - and never cheaper than the header alone.
    let flat = 5 + params.div_ceil(8) + params;
    assert!(
        net.bytes() <= flat,
        "the table adds bytes to a file of {} numbers: {} against {flat}",
        params,
        net.bytes()
    );
    assert!(
        net.bytes() >= 5 + params.div_ceil(8) + 2,
        "the file is smaller than its own header and the count of the table: {}",
        net.bytes()
    );
    assert_eq!(net.bits(), params * 8, "a weight costs a byte and not the eight a float would");
    // The distortion: one more number can cost a place and not a byte, so the size is at most a byte more and never less.
    let bigger = Net::new(2);
    assert!(bigger.bytes() >= net.bytes(), "a model of another seed costs less than the first: {} against {}", bigger.bytes(), net.bytes());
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
    assert_eq!(price, 4.0, "price is the steps plus the variables");
    assert_eq!(weights, 100.0, "and 8V is the model's bits, counted once");
    assert!((selection - 6.0).abs() < 1e-12, "log2 of sixty-four");
    assert!((j - (4.0 + 100.0 + 6.0)).abs() < 1e-12, "J is its three terms added");
}

#[test]
fn pruning_drops_a_number_that_is_nothing_and_keeps_one_that_is_used() {
    let mut net = Net::new(0x5eed);
    let before = net.params();
    // A number that is nothing is a number that is not carried.
    net.w1[0][0] = 0.0;
    net.dead[0] = false;
    let dropped = net.prune();
    assert!(dropped >= 1, "a number that is nothing is not carried");
    assert!(net.dead[0], "the number that was set to nothing is the one that went");
    assert!(net.params() < before, "and the model is smaller for it");
    // A number that is used stays: nothing still carried is below the grain, and nothing dropped is above it.
    for (at, dead) in net.dead.iter().enumerate() {
        let value = net.w1.iter().flatten().chain(net.b1.iter()).chain(net.w2.iter().flatten()).chain(net.b2.iter()).nth(at).copied().unwrap_or(0.0);
        if *dead {
            assert_eq!(value, 0.0, "a number that is not carried is at nothing");
        } else {
            assert!((value * GRAIN).round().abs() >= 1.0, "a number that is carried is one the answer can use");
        }
    }
    // The distortion: a prune that took a number the answer uses would leave a carried number below the grain, and the
    // loop above would not be silent about it.
    let mut used = net.w1[0][1];
    used += 1.0;
    net.w1[0][1] = used;
    net.dead[1] = false;
    assert_eq!(net.prune(), 0, "a number that is used is not pruned");
    assert!(!net.dead[1]);
}

#[test]
fn a_failed_problem_grows_the_model_and_a_used_number_stays() {
    let mut net = Net::new(0x5eed);
    let before = net.params();
    let units = net.units();
    // A problem the model cannot answer adds one hidden unit, wired to every input and to every action.
    net.grow(7);
    assert_eq!(net.units(), units + 1, "one more unit");
    assert_eq!(net.params(), before + IN + 1 + OUT, "and the numbers it needs to be one");
    assert_eq!(net.dead.len(), net.total(), "the mask covers every number");
    assert!(net.dead.iter().all(|dead| !*dead), "and the new unit starts carried");
    // The answer still runs: a grown model scores an action.
    let score = net.score(&input(), &target(), 0, &Action::new(0, true, 3));
    assert!(score.is_finite(), "a grown model still answers");
    // The distortion: a prune after a grow takes only numbers that quantise to nothing, so the mask stayed aligned with
    // the numbers and no used number was dropped with the new unit.
    net.prune();
    for (at, dead) in net.dead.iter().enumerate() {
        let value = net.w1.iter().flatten().chain(net.b1.iter()).chain(net.w2.iter().flatten()).chain(net.b2.iter()).nth(at).copied().unwrap_or(0.0);
        assert!(!*dead || value == 0.0, "a number that is not carried is at nothing");
        assert!(*dead || (value * GRAIN).round().abs() >= 1.0, "and a number that is carried can be used");
    }
}

#[test]
fn a_curve_is_read_at_its_two_ends() {
    use labeed::net::ends;
    // A curve that falls: the last window is cheaper than the first.
    let falling: Vec<f64> = (0..100).map(|at| 10.0 - at as f64 / 20.0).collect();
    let (first, last) = ends(&falling, 50).expect("two windows");
    assert!(last < first, "the last fifty are cheaper");
    // The distortion: a mean over the whole curve hides it, because the middle is neither end.
    let whole = falling.iter().sum::<f64>() / 100.0;
    assert!(whole > last && whole < first, "the whole curve's mean sits between the two ends");
    // A curve with no second window is not a curve.
    assert!(ends(&falling, 51).is_none(), "there is no second window to compare");
    assert!(ends(&[], 50).is_none());
}

#[test]
fn the_model_is_paid_for_once_and_not_on_every_problem() {
    use labeed::net::cumulative;
    let prices = [2.0, 6.0, 5.0];
    let selections = [1.0, 2.0, 3.0];
    let once = cumulative(&prices, &selections, 45);
    assert!((once - (13.0 + 45.0 + 6.0)).abs() < 1e-12, "the prices, the weights once, the searches");
    // The distortion: charging the model on every problem is what the number exists to avoid.
    let each = prices.iter().sum::<f64>() + 45.0 * prices.len() as f64 + selections.iter().sum::<f64>();
    assert!(each > once, "a model charged per problem is charged for one model");
    // And a bigger model is dearer by its own bits and no more.
    assert!((cumulative(&prices, &selections, 90) - once - 45.0).abs() < 1e-12);
}

#[test]
fn a_run_that_saved_its_weights_hands_them_to_the_next_run() {
    let path = std::env::temp_dir().join("labeed-weights-test.bin");
    let _ = std::fs::remove_file(&path);
    // The first run: a model that learns on one move and writes itself down.
    let mut first = Net::new(0x5eed);
    let action = Action::new(0, true, 3);
    first.learn(&input(), &target(), 0, &action, 1.0);
    let saved = first.save(&path).expect("the weights are written");
    assert_eq!(saved, first.bytes(), "the file is the bits the model costs");
    // The second run: it has to start from those weights and not from a fresh draw.
    let second = Net::load(&path).expect("the weights are read back");
    for (row, source) in second.w2.iter().zip(first.w2.iter()) {
        for (value, from) in row.iter().zip(source.iter()) {
            let written = (from.clamp(-127.0 / GRAIN, 127.0 / GRAIN) * GRAIN).round() / GRAIN;
            assert_eq!(*value, written, "every weight comes back as the byte it was written as");
            assert!((value - from).abs() <= 1.0 / GRAIN, "and the byte is within its own step of what went in");
        }
    }
    assert_eq!(second.b2.len(), first.b2.len());
    // **Written down twice is the same model**: what was read is what a further run would write again.
    let again = std::env::temp_dir().join("labeed-weights-test-2.bin");
    second.save(&again).expect("the weights are written again");
    let third = Net::load(&again).expect("and read again");
    assert_eq!(third.w2, second.w2);
    assert_eq!(third.b2, second.b2);
    // The distortion: a load that quietly returns a fresh model is a different model, so the test is a test.
    let fresh = Net::new(0x5eed);
    assert_ne!(second.w2, fresh.w2, "and what comes back is not a fresh model");
    assert_ne!(second.b2, fresh.b2);
    // The distortion: a file that is not a weights file is a fresh start and not a guess.
    std::fs::write(&path, b"not weights at all").expect("write");
    assert!(Net::load(&path).is_none(), "a file that is not weights is refused");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&again);
}

#[test]
fn the_space_is_twenty_four_actions_and_every_one_of_them_is_different() {
    // **The number the run prints as `actions per state` is this one**, and it is the size of what the model chooses
    // between: four variables, two directions, three counts. A count of the moves a single chain credited is a different
    // number and is bounded by the chain, so the two are never read as each other.
    assert_eq!(VARS * 2 * REPEATS, 24, "four variables, two directions, three counts");
    assert_eq!(OUT, DIRS + REPEATS, "the scores are the two heads together");
    let net = Net::new(0x5eed);
    for step in 0..4 {
        let ranked = net.ranked(&input(), &target(), step);
        assert_eq!(ranked.len(), VARS * 2 * REPEATS, "every state offers the whole space");
        let mut seen: Vec<(usize, bool, i64)> = Vec::new();
        for action in &ranked {
            let key = (action.var, action.up, action.times);
            assert!(!seen.contains(&key), "the same action twice is one action and not two");
            seen.push(key);
        }
        assert_eq!(seen.len(), 24, "twenty-four different actions and not twenty-four entries");
        // The distortion: the ranking is the score's order, so a ranking that is not sorted is a ranking of something else.
        for pair in ranked.windows(2) {
            assert!(
                net.score(&input(), &target(), step, &pair[0]) >= net.score(&input(), &target(), step, &pair[1]),
                "the ranked order is the score's order"
            );
        }
    }
    // The distortion: two different actions do not score the same by accident of the heads being added, and an action's
    // score is its direction's score plus its count's score and nothing else.
    let out = net.forward(&input(), &target(), 0);
    for action in net.ranked(&input(), &target(), 0) {
        let direction = action.var * 2 + usize::from(!action.up);
        let count = (action.times.clamp(1, REPEATS as i64) - 1) as usize;
        assert!((net.score(&input(), &target(), 0, &action) - (out[direction] + out[DIRS + count])).abs() < 1e-12);
    }
}

#[test]
fn the_ceiling_holds_the_learned_norm_and_leaves_the_first_layer_alone() {
    let mut net = Net::new(0x5eed);
    let first = net.w1.clone();
    let fresh = net.learned_norm();
    assert!(fresh > 1.0 && fresh < 2.0, "the fresh second layer has a size of its own: {fresh}");
    let scale = net.bound(1.0);
    assert!(scale < 1.0, "a ceiling under the model's size binds");
    assert!((net.learned_norm() - 1.0).abs() < 1e-9, "and leaves it at the ceiling");
    assert_eq!(net.w1, first, "the first layer is not the lesson's and is not scaled with it");
    // The distortion: a ceiling the model is already under moves nothing, and zero is off.
    let mut under = Net::new(0x5eed);
    let held = under.w2.clone();
    assert_eq!(under.bound(100.0), 1.0, "a ceiling above the model does not bind");
    assert_eq!(under.w2, held, "and no weight moved");
    assert_eq!(under.bound(0.0), 1.0, "zero is the ceiling turned off");
    assert_eq!(under.w2, held);
}

#[test]
fn the_prior_names_many_moves_until_the_learned_part_grows() {
    let net = Net::new(0x5eed);
    let flat = net.prior(&input(), &target(), 0);
    assert!(flat.moves >= 20, "a fresh model spreads its prior over the moves: {}", flat.moves);
    assert!(flat.largest < 0.1, "and no move holds much of it: {}", flat.largest);
    assert!(flat.effective > 15.0, "so the prior is worth many moves: {}", flat.effective);
    // The distortion: the same weights at a larger learned size name fewer moves and put more on one of them. This is a
    // relationship and not a number: a threshold picked off one draw of the weights stops meaning anything the moment the
    // draw changes, and the property being tested is the direction, not where the curve happens to sit.
    let mut last = flat.largest;
    let mut sharp_moves = flat.moves;
    for scale in [20.0, 200.0, 2000.0] {
        let sharp = net.scaled(scale).prior(&input(), &target(), 0);
        assert!(sharp.largest > last, "a bigger second layer concentrates the prior: {} at {scale}", sharp.largest);
        assert!(sharp.moves <= sharp_moves, "and the moves it still names do not grow: {} at {scale}", sharp.moves);
        last = sharp.largest;
        sharp_moves = sharp.moves;
    }
    // A prior that is exactly flat is one the search cannot order, and it reads as twenty-four moves.
    assert!(flat.moves <= VARS * 2 * REPEATS);
}

#[test]
fn a_number_a_lesson_moves_is_carried_after_a_prune() {
    // **The mask follows the weights.** A prune takes the numbers that quantise to nothing, and a lesson that later moves
    // one of them has made it something: a number that is moved and still marked dead is a number the model does not pay
    // for and does not write, so the move is lost and the model cannot hear the lesson it was given.
    let mut net = Net::new(0x5eed);
    let action = Action::new(0, true, 3);
    let units = net.units();
    // w2[1][0] is on a row the lesson for this move touches, so the lesson is certain to move it.
    let at = units * IN + units + units;
    net.w2[1][0] = 0.0;
    net.dead[at] = false;
    assert!(net.prune() >= 1, "a number that is nothing is dropped");
    assert!(net.dead[at], "the number set to nothing is the one that went");
    let carried = net.params();
    // The lesson moves it.
    let moved = net.learn(&[2, 3, 0, 0], &[5, 3, 0, 0], 0, &action, 8.0);
    assert!(moved > 0.0, "the lesson moved {moved:.6}");
    assert!(
        !net.dead[at],
        "the lesson moved w2[1][0] to {:.4} and the mask still drops it",
        net.w2[1][0]
    );
    assert!(net.params() > carried, "and the model pays for it again");
    assert!((net.w2[1][0] * GRAIN).round().abs() >= 1.0, "it is above the grain, so the answer can use it");
    // The distortion: the byte round trip carries it, so the next run starts with the number the lesson made.
    let path = std::env::temp_dir().join("labeed-mask-test.bin");
    let _ = std::fs::remove_file(&path);
    net.save(&path).expect("the weights are written");
    let back = Net::load(&path).expect("and read back");
    assert!((back.w2[1][0] - net.w2[1][0]).abs() <= 1.0 / GRAIN, "the number is in the file and not a zero");
}
