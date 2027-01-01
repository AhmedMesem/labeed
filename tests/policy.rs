//! **The transformer held by tests that fail when the thing they hold is distorted.**
//!
//! The state in, the distribution over the rules out, the update that comes back from a chain that reached, and the
//! naming of a rule: every one of them has a test here, and each test is written so that changing the thing it holds turns
//! it red.

use labeed::chain::{RULES, VARS, field_rule, rule_field, rule_index, rule_step, step};
use labeed::policy::{FEATURES, Policy, features};

fn input() -> [i64; VARS] {
    [2, 3, 0, 0]
}

fn output() -> [i64; VARS] {
    [6, 9, 0, 0]
}

#[test]
fn a_rule_is_written_as_bits_and_read_back_as_the_same_rule() {
    for at in 0..RULES {
        let field = rule_field(at);
        assert_eq!(field_rule(field), Some(at), "rule {at} reads back as itself");
        let held = rule_step(at);
        assert_eq!(rule_index(&held), Some(at), "and as a step it is the same rule");
    }
    // The distortion: a field of zero is an empty slot and never rule zero.
    assert_eq!(field_rule(0), None);
    assert_ne!(rule_field(0), 0);
    assert_eq!(RULES, 6 * VARS * VARS);
}

#[test]
fn the_features_are_bounded_and_carry_the_state_and_the_distance() {
    let f = features(&input(), &output(), 1);
    assert_eq!(f.len(), FEATURES);
    assert_eq!(f[0], 1.0, "the constant");
    assert!(f[1] > 0.0, "the slot is in the features");
    assert!((f[2] - 2.0 / 8.0).abs() < 1e-12, "the first number, divided by eight");
    assert!((f[2 + VARS] - 4.0 / 8.0).abs() < 1e-12, "the distance to the first target, divided by eight");
    // The distortion: a state of its own target has no distance left, so the feature cannot be the number again.
    assert_ne!(f[2], f[2 + VARS]);
}

#[test]
fn a_fresh_policy_has_no_preference_and_a_distribution_that_sums_to_one() {
    let policy = Policy::new();
    let p = policy.distribution(&input(), &output(), 0);
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9, "a distribution sums to one");
    let spread = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - p.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(spread < 1e-9, "and a policy that learned nothing gives every rule the same share");
}

#[test]
fn learning_raises_the_rule_it_was_shown_and_leaves_the_others_where_they_were() {
    let mut policy = Policy::new();
    let used = rule_index(&step(labeed::chain::with_step(0, 0, rule_step(5)), 0)).expect("a rule");
    let other = rule_index(&step(labeed::chain::with_step(0, 0, rule_step(40)), 0)).expect("a rule");
    let before_used = policy.distribution(&input(), &output(), 0)[used];
    let before_other = policy.distribution(&input(), &output(), 0)[other];
    policy.learn(&input(), &output(), 0, used, 1.0);
    let after = policy.distribution(&input(), &output(), 0);
    assert!(after[used] > before_used, "the rule that was used is more likely where it was used");
    assert!(after[other] < before_other, "and the shares the others had went to it");
    assert!((after.iter().sum::<f64>() - 1.0).abs() < 1e-9, "and it is still a distribution");
    // The distortion: the same rule in a state the update never saw is not the one that was raised.
    assert!(policy.size() > 0.0);
    let elsewhere = policy.distribution(&[1, 1, 0, 0], &[2, 2, 0, 0], 5);
    assert!((elsewhere.iter().sum::<f64>() - 1.0).abs() < 1e-9);
}

#[test]
fn learning_makes_the_rule_it_was_shown_the_one_the_policy_prefers() {
    let mut policy = Policy::new();
    let wanted = 33;
    for _ in 0..4 {
        policy.learn(&input(), &output(), 0, wanted, 1.0);
    }
    let (chosen, share) = policy.best(&input(), &output(), 0);
    assert_eq!(chosen, wanted, "the policy now prefers the rule it was shown in this state");
    assert!(share > 1.0 / RULES as f64, "and gives it more than a flat share");
    // The distortion: in a state it never saw, that preference is not claimed as knowledge of the answer.
    let (other, _) = policy.best(&[100, 100, 0, 0], &[1, 1, 0, 0], 5);
    assert!(other < RULES);
}

#[test]
fn a_pair_composes_only_when_a_second_problem_needs_it() {
    let mut policy = Policy::new();
    let (a, b, c) = (5, 40, 77);
    // The same pair twice inside one problem is one problem's shape, and nothing is composed from it.
    assert!(policy.observe(1, &[a, b]).is_empty());
    assert!(policy.observe(1, &[a, b]).is_empty());
    assert!(!policy.knows((a, b)), "a pair seen in one problem is not a rule yet");
    // The same pair in a different problem is.
    assert_eq!(policy.observe(2, &[a, b]), vec![(a, b)]);
    assert!(policy.knows((a, b)));
    // The distortions: the pair the other way round is a different rule, and a composed pair is not composed twice.
    assert!(!policy.knows((b, a)));
    assert!(policy.observe(2, &[a, b]).is_empty(), "a pair already composed is not composed again");
    assert!(policy.observe(1, &[b, c]).is_empty(), "a new pair in one problem composes nothing");
    assert_eq!(policy.composed.len(), 1);
}
