//! A training run, on a command line.
//!
//! Reads articles from a Wikipedia and trains the counter on them as they arrive.
//! Nothing is kept but the counts: there is no corpus file, no temporary file and
//! no cache, and the checkpoint holds a symbol and a count for each row.
//!
//! ```text
//! cargo run --release -p rutrix --bin wiki -- --language ar --articles 200
//! cargo run --release -p rutrix --bin wiki -- --language en --articles 500 --order 8
//! cargo run --release -p rutrix --bin wiki -- --checkpoint ~/run.ckpt --articles 1000
//! ```
//!
//! The run is stopped with Ctrl-C or by its article count, and either way the
//! checkpoint it printed is the one the next run continues from. `--api` points
//! the client at another server, which is how the loop is tested without a network.

use std::time::Duration;

use rutrix::wiki::{Plan, default_checkpoint, endpoint, run};

fn main() {
    let mut plan = Plan::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_default();
        match arg.as_str() {
            "--language" | "-l" => {
                plan.language = value();
                plan.checkpoint = default_checkpoint(&plan.language);
            }
            "--articles" | "-n" => plan.articles = value().parse().unwrap_or(plan.articles),
            "--order" => plan.order = value().parse().unwrap_or(plan.order),
            "--cap" => plan.cap = value().parse().unwrap_or(plan.cap),
            "--interval-ms" => {
                plan.interval = Duration::from_millis(value().parse().unwrap_or(1000));
            }
            "--held-out-every" => plan.held_out_every = value().parse().unwrap_or(plan.held_out_every),
            "--save-every" => plan.save_every = value().parse().unwrap_or(plan.save_every),
            "--max-failures" => plan.max_failures = value().parse().unwrap_or(plan.max_failures),
            "--deadline-s" => plan.deadline = Duration::from_secs(value().parse().unwrap_or(45)),
            "--checkpoint" => plan.checkpoint = value(),
            "--api" => plan.api = value(),
            "--agent" => plan.agent = value(),
            "--help" | "-h" => {
                println!("{}", help());
                return;
            }
            other => {
                eprintln!("unknown option {other}\n\n{}", help());
                std::process::exit(2);
            }
        }
    }
    println!("PLAN|{}", endpoint(&plan));
    println!(
        "PLAN|{} articles|order {}|{} contexts at most|{} ms between requests|every {}th article held out|checkpoint {}",
        plan.articles, plan.order, plan.cap, plan.interval.as_millis(), plan.held_out_every, plan.checkpoint
    );
    match run(&plan) {
        Ok(report) => {
            println!("{}", report.summary());
            println!("{}", report.line());
        }
        Err(e) => {
            eprintln!("the run stopped: {e}");
            std::process::exit(1);
        }
    }
}

fn help() -> String {
    "a training run on a Wikipedia\n\n\
     --language, -l      the wiki's language code, ar by default\n\
     --articles, -n      how many articles to read, 200 by default\n\
     --order             the counter's order in bytes, 6 by default\n\
     --cap               how many contexts it keeps, 4194304 by default\n\
     --interval-ms       the least time between two requests, 1000 by default\n\
     --held-out-every    every nth article is read and never trained on, 8 by default\n\
     --save-every        write the checkpoint every n articles, 16 by default\n\
     --max-failures      stop after this many failed requests in a row, 8 by default\n\
     --deadline-s        the deadline for one request, 45 by default\n\
     --checkpoint        where the counts are written, under ~/.local/share/rutrix by default\n\
     --api               call this url instead of the one built for the language\n\
     --agent             the User-Agent sent with every request\n"
        .to_string()
}
