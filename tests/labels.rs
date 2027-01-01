//! **A label is checked against the lines it summarises.** A number that keeps its name and changes its meaning passes
//! every test that reads the name, so each summary here is recomputed from the per-problem lines of the same run.

use std::process::Command;
use std::sync::OnceLock;

/// The run the checks read, made once: two tests over one 0.15 s run and not two runs.
fn lines() -> &'static Vec<String> {
    static RUN: OnceLock<Vec<String>> = OnceLock::new();
    RUN.get_or_init(|| {
        let weights = std::env::temp_dir().join("labels-weights.bin");
        let _ = std::fs::remove_file(&weights);
        let run = Command::new(env!("CARGO_BIN_EXE_net"))
            .env("SET", "20")
            .env("NODES", "200")
            .env("TRIES", "50")
            .env("WEIGHTS", &weights)
            .output()
            .expect("the run starts");
        String::from_utf8(run.stdout).expect("the run prints text").lines().map(String::from).collect()
    })
}

fn get<'a>(line: &'a str, key: &str) -> &'a str {
    line.split('|')
        .skip(1)
        .find_map(|field| field.strip_prefix(key).and_then(|rest| rest.strip_prefix(' ')))
        .unwrap_or_else(|| panic!("no `{key}` on {line}"))
}

/// The `J-PROBLEM` a per-problem line carries, whether the run found an answer or not.
fn j_problem(value: &str) -> f64 {
    value.rsplit_once("J-PROBLEM ").expect("every answer carries its J-PROBLEM").1.parse().unwrap()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap());
    if sorted.len() % 2 == 1 { sorted[sorted.len() / 2] } else { (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0 }
}

fn summary(prefix: &str) -> &'static str {
    lines().iter().find(|line| line.as_str().starts_with(prefix)).map(String::as_str).unwrap_or_else(|| panic!("{prefix} is printed"))
}

#[test]
fn taught_counts_lessons_and_model_solved_counts_the_model_alone() {
    let model: Vec<&str> = lines().iter().map(String::as_str).filter(|line| line.starts_with("MODEL|")).collect();
    let lessons = lines().iter().filter(|line| line.starts_with("UPDATE|")).count();
    let alone = model.iter().copied().filter(|line| !get(line, "before").contains("NOTFOUND")).count();
    let end = summary("UPDATE-END|");
    let cumulative = lines().iter().rev().find(|line| line.as_str().starts_with("J-CUMULATIVE|")).map(String::as_str).expect("J-CUMULATIVE is printed");
    let taught: usize = get(end, "taught").parse().unwrap();
    assert_eq!(taught, lessons, "taught counts one lesson per UPDATE line");
    assert_eq!(taught, model.len(), "and one MODEL line per lesson");
    assert_eq!(taught, get(cumulative, "taught").parse::<usize>().unwrap(), "one number, one name");
    assert_eq!(alone, get(end, "model solved").parse::<usize>().unwrap(), "model solved counts the MODEL lines the model reached alone");
    assert_eq!(alone, get(cumulative, "model solved").parse::<usize>().unwrap(), "one number, one name");
    assert_eq!(get(cumulative, "problems"), "20");
}

#[test]
fn the_held_out_mean_and_median_are_the_numbers_they_name() {
    let held: Vec<&str> = lines().iter().map(String::as_str).filter(|line| line.starts_with("HELD|")).collect();
    let learned: Vec<f64> = held.iter().copied().map(|line| j_problem(get(line, "learned"))).collect();
    let plain: Vec<f64> = held.iter().copied().map(|line| j_problem(get(line, "plain"))).collect();
    let end = summary("HELD-END|");
    // The line carries four decimals, so the recomputed number is compared at that width and not tighter.
    let near = |name: &str, computed: f64| {
        let printed: f64 = get(end, name).split(' ').next().unwrap().parse().unwrap();
        assert!((printed - computed).abs() < 2e-3, "{name} is {printed} and the per-problem lines say {computed}");
    };
    near("mean learned", mean(&learned));
    near("mean plain", mean(&plain));
    near("median learned", median(&learned));
    near("median plain", median(&plain));
    let count: usize = get(end, "held").split(' ').nth(1).unwrap().parse().unwrap();
    assert_eq!(held.len(), count, "one HELD line per held-out problem");
}

/// **A line does not print one name twice.** Two fields carrying the same word are two numbers a reader has to choose
/// between with nothing to choose by, which is how `J-CUMULATIVE` came to be printed twice on one line.
#[test]
fn no_line_carries_the_same_field_name_twice() {
    for line in lines() {
        let mut names: Vec<&str> = Vec::new();
        for field in line.split('|').skip(2) {
            // **A field's name is the field with its value taken off**: the value is the last word when it reads as a
            // number, so `taught 3` names `taught`, `8V once 304.0000` names `8V once`, and a bare marker like `set` at
            // the end of a line names itself and nothing else.
            let name = match field.rsplit_once(' ') {
                Some((head, value)) if value.parse::<f64>().is_ok() => head,
                _ => field,
            };
            if names.contains(&name) {
                panic!("`{name}` is printed twice on {line}");
            }
            names.push(name);
        }
    }
}
