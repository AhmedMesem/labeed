//! **The pattern search: hill climbing over one-bit flips of a pattern set, every value measured and none guessed.**
//!
//! The state is a set of patterns (see `labeed::pattern`). A move flips one bit: a byte of a pattern, a hole, or a bit of
//! the byte the pattern says. A move's value is `J` on the text the run was given, measured through the same `objective`
//! every other run in this tree is judged by, so the search spends its time measuring and not sampling.
//!
//! **The baseline is the empty set**: no pattern live, the fallback repeats the last context byte, and `V` is zero bytes.
//! That is the model a pattern has to pay for itself against, and it is the honest one - the pattern set is not compared
//! to a counted bigram here, because a bigram is a table and this tree's question is whether a small set of shapes buys
//! what a table buys.
//!
//! **It stops when no flip it tried lowers `J`**, and it says on its last line how many flips it tried and how many
//! states it measured. `M` is the size of the set of distinct states, so the choice the run made is paid for in `J` by
//! the same term every other run pays.

use labeed::pattern::{BITS_PER, PATTERNS, State, empty, flip, legal, price, seed, store};
use labeed::{objective};
use labeed::pattern::{Pattern, with_pattern};
use std::collections::HashMap;
use std::collections::HashSet;
use std::process::ExitCode;

/// **A flip the round is holding**: its `J`, the state, the pattern and bit that made it, its `H`, its store, the
/// positions a pattern answered, and the `M` it was measured at. Named so the round's bookkeeping is one line.
type Best = (f64, State, usize, usize, f64, usize, usize, usize);

fn main() -> ExitCode {
    let path = std::env::var("CORPUS").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let text = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(reason) => {
            eprintln!("{path}: {reason}");
            return ExitCode::from(2);
        }
    };
    let take: usize = std::env::var("BYTES").ok().and_then(|value| value.parse().ok()).unwrap_or(text.len());
    let text = &text[..take.min(text.len())];
    let per_round: usize = std::env::var("FLIPS").ok().and_then(|value| value.parse().ok()).unwrap_or(128);
    let budget: usize = std::env::var("ROUNDS").ok().and_then(|value| value.parse().ok()).unwrap_or(64);
    let sha = env!("LABEED_HEAD");

    // **The baseline: no pattern at all.** Its store is zero bytes, so its `J` is `H·N` and nothing else, and every
    // pattern the search adds has to buy back its own bits.
    let base_state = empty();
    let (base_h, n, _) = price(&base_state, text);
    let base_v = store(&base_state);
    let base_j = objective(base_h, n, base_v, 1);
    println!(
        "BASELINE|empty set, fallback repeats the last byte|H {base_h:.6}|V {base_v} bytes|N {n}|J {base_j:.4}|patterns 0 of {PATTERNS}|bits a pattern {BITS_PER}|sha {sha}|measured"
    );

    // **The start: the `PATTERNS` most frequent six-byte contexts, every byte named.** A pattern is only worth anything
    // once it names most of its context, and a hill climb that moves one bit cannot cross from a pattern that names one
    // byte to a pattern that names six - every step between them is worse than the fallback. So the start is specific
    // and the search's move is the other direction: clearing a hole generalises a pattern, and one bit does that. The
    // start is computed from the text and costs the same bits in the store as any other state of the same size.
    let mut state: State = seed(&start(text), text);
    let (mut h, _, mut fires) = price(&state, text);
    let mut v = store(&state);
    // **The start's own `J`, at the one state measured so far.** The baseline's `J` is a different state and is printed
    // on its own line; carrying it here would be a number about one state printed on another state's line.
    let mut j = objective(h, n, v, 1);
    let mut m: usize = 1;
    let mut seen: HashSet<State> = HashSet::new();
    seen.insert(state);
    println!(
        "START|live {}|H {h:.6}|V {v} bytes|N {n}|M 1|J {j:.4}|fires {fires}|sha {sha}|measured",
        live(&state)
    );

    let mut rounds = 0usize;
    let mut tried = 0usize;
    loop {
        if rounds >= budget {
            println!("STOP|round budget spent|rounds {rounds}|flips tried {tried}|sha {sha}|measured");
            break;
        }
        let moves = legal(&state);
        if moves.is_empty() {
            println!("STOP|no legal flip exists|rounds {rounds}|sha {sha}|measured");
            break;
        }
        // **A stride through the legal moves, not a random draw**: the same text and the same state give the same set of
        // flips on every run, so a difference between two runs is the state and not the sampler.
        let stride = (moves.len() / per_round.max(1)).max(1);
        let mut best: Option<Best> = None;
        for step in 0..per_round {
            let at = (step * stride) % moves.len();
            let (i, bit) = moves[at];
            let next = seed(&flip(&state, i, bit), text);
            let (next_h, _, next_fires) = price(&next, text);
            let next_v = store(&next);
            seen.insert(next);
            let next_m = seen.len();
            let next_j = objective(next_h, n, next_v, next_m);
            tried += 1;
            if next_j < j && best.as_ref().map(|held| next_j < held.0).unwrap_or(true) {
                best = Some((next_j, next, i, bit, next_h, next_v, next_fires, next_m));
            }
        }
        let Some((next_j, next, i, bit, next_h, next_v, next_fires, next_m)) = best else {
            println!(
                "STOP|no flip tried lowers J {j:.4}|rounds {rounds}|flips tried {tried}|states measured {m}|sha {sha}|measured"
            );
            break;
        };
        rounds += 1;
        // **The `M` the state was measured at, and not the size the set has grown to since.** The `J` on this line was
        // computed at `next_m`; printing a `select` from a larger `M` would be a second arithmetic on the same line.
        m = next_m;
        let prediction = objective(next_h, n, next_v, 1);
        let selection = (m.max(1) as f64).log2();
        debug_assert!((prediction + selection - next_j).abs() < 1e-9, "the printed J is the state's J");
        println!(
            "ROUND|{rounds}|pattern {i}|bit {bit}|live {}|H {next_h:.6}|V {next_v} bytes|N {n}|M {m}|predict {prediction:.4}|select {selection:.4}|J {next_j:.4}|fires {next_fires}|sha {sha}|measured",
            live(&next)
        );
        state = next;
        h = next_h;
        v = next_v;
        j = next_j;
        fires = next_fires;
    }

    let prediction = objective(h, n, v, 1);
    let selection = (m.max(1) as f64).log2();
    println!(
        "BEST|live {}|H {h:.6}|V {v} bytes|N {n}|M {m}|predict {prediction:.4}|select {selection:.4}|J {j:.4}|fires {fires}|baseline H {base_h:.6}|baseline J {base_j:.4}|lower H {}|lower J {}|rounds {rounds}|flips tried {tried}|sha {sha}|measured",
        live(&state),
        h < base_h,
        j < base_j
    );
    ExitCode::SUCCESS
}

/// **The starting state: the most frequent six-byte contexts in the text, every byte named.** Ties break on the context
/// bytes themselves so that the same text gives the same start on every run.
fn start(text: &[u8]) -> State {
    let mut counts: HashMap<[u8; labeed::pattern::WIDTH], u32> = HashMap::new();
    if text.len() > labeed::pattern::WIDTH {
        for at in labeed::pattern::WIDTH..text.len() {
            let mut context = [0u8; labeed::pattern::WIDTH];
            context.copy_from_slice(&text[at - labeed::pattern::WIDTH..at]);
            *counts.entry(context).or_insert(0) += 1;
        }
    }
    let mut held: Vec<([u8; labeed::pattern::WIDTH], u32)> = counts.into_iter().collect();
    held.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut state = empty();
    for (i, (context, _)) in held.into_iter().take(PATTERNS).enumerate() {
        state = with_pattern(&state, i, Pattern { bytes: context, holes: 0, says: 0 });
    }
    state
}

/// How many patterns are live, which is what the store is charged on.
fn live(state: &State) -> usize {
    (0..PATTERNS).filter(|&i| labeed::pattern::pattern(state, i).holes != labeed::pattern::ALL_HOLES).count()
}
