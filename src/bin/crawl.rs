//! A crawl, on a command line.
//!
//! Starts at a seed, reads the pages it is allowed to read, strips each one to text
//! as it arrives and trains the counter on it. Nothing is written down but the
//! counts: the checkpoint holds a symbol and a count per row, not a page.
//!
//! ```text
//! cargo run --release --bin crawl -- --seed https://en.wikipedia.org/wiki/Web_crawler
//! cargo run --release --bin crawl -- --seed https://example.org --pages 20 --depth 2
//! ```

use std::time::Duration;

use rutrix::crawl::{Plan, run};

fn main() {
    let mut plan = Plan::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_default();
        match arg.as_str() {
            "--seed" | "-s" => plan.seeds.push(value()),
            "--pages" | "-n" => plan.pages = value().parse().unwrap_or(plan.pages),
            "--depth" => plan.depth = value().parse().unwrap_or(plan.depth),
            "--interval-ms" => plan.interval = Duration::from_millis(value().parse().unwrap_or(1000)),
            "--held-out-every" => plan.held_out_every = value().parse().unwrap_or(plan.held_out_every),
            "--order" => plan.order = value().parse().unwrap_or(plan.order),
            "--cap" => plan.cap = value().parse().unwrap_or(plan.cap),
            "--save-every" => plan.save_every = value().parse().unwrap_or(plan.save_every),
            "--max-failures" => plan.max_failures = value().parse().unwrap_or(plan.max_failures),
            "--deadline-s" => plan.deadline = Duration::from_secs(value().parse().unwrap_or(30)),
            "--max-bytes" => plan.max_bytes = value().parse().unwrap_or(plan.max_bytes),
            "--checkpoint" => plan.checkpoint = value(),
            "--agent" => plan.agent = value(),
            "--help" | "-h" => {
                println!(
                    "a crawl that trains the counter on what it reads\n\n\
                     --seed, -s          the url to start from, repeatable\n\
                     --pages, -n         how many pages to read, 40 by default\n\
                     --depth             how far to follow a link, 1 by default\n\
                     --interval-ms       the least time between two requests to one host, 1000\n\
                     --held-out-every    every nth page is read and never trained on, 8\n\
                     --order             the counter's order in bytes, 6\n\
                     --cap               how many contexts it keeps, 4194304\n\
                     --save-every        write the checkpoint every n pages, 16\n\
                     --max-failures      stop after this many failed requests in a row, 6\n\
                     --deadline-s        the deadline for one request, 30\n\
                     --max-bytes         the cap on one reply, 8388608\n\
                     --checkpoint        where the counts are written\n\
                     --agent             the User-Agent sent with every request"
                );
                return;
            }
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(2);
            }
        }
    }
    if plan.seeds.is_empty() {
        eprintln!("a crawl needs a seed: --seed https://...");
        std::process::exit(2);
    }
    println!("PLAN|{} pages at most|depth {}|{} ms between requests to a host|checkpoint {}", plan.pages, plan.depth, plan.interval.as_millis(), plan.checkpoint);
    match run(&plan) {
        Ok(report) => {
            for (why, count) in report.reasons() {
                println!("REASON|{count}|{why}");
            }
            println!("{}", report.line());
        }
        Err(e) => {
            eprintln!("the crawl stopped: {e}");
            std::process::exit(1);
        }
    }
}
