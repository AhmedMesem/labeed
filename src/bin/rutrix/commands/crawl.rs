//! A crawl, on a command line: a seed, the pages it is allowed to read, and the counter trained on what
//! arrives. This is the harness that was src/bin/crawl.rs, kept line for line, including its help text
//! and its exit codes.

use std::time::Duration;

use rutrix::crawl::{run as crawl_run, Plan};

use crate::flags::Flags;
use crate::say;

const HELP: &str = "a crawl that trains the counter on what it reads\n\n\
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
--agent             the User-Agent sent with every request";

pub fn run(flags: &Flags) -> Result<bool, String> {
    flags.only(&[
        "seed", "s", "pages", "n", "depth", "interval-ms", "held-out-every", "order", "cap", "save-every",
        "max-failures", "deadline-s", "max-bytes", "checkpoint", "agent", "help", "h",
    ])?;
    if flags.switch("help") || flags.switch("h") {
        say!("{HELP}");
        return Ok(true);
    }
    let mut plan = Plan::default();
    for seed in flags.all("seed") {
        plan.seeds.push(seed.to_string());
    }
    for seed in flags.all("s") {
        plan.seeds.push(seed.to_string());
    }
    plan.pages = flags.number("pages", plan.pages)?;
    plan.depth = flags.number("depth", plan.depth)?;
    plan.interval = Duration::from_millis(flags.number("interval-ms", plan.interval.as_millis() as usize)? as u64);
    plan.held_out_every = flags.number("held-out-every", plan.held_out_every)?;
    plan.order = flags.number("order", plan.order)?;
    plan.cap = flags.number("cap", plan.cap)?;
    plan.save_every = flags.number("save-every", plan.save_every)?;
    plan.max_failures = flags.number("max-failures", plan.max_failures)?;
    plan.deadline = Duration::from_secs(flags.number("deadline-s", plan.deadline.as_secs() as usize)? as u64);
    plan.max_bytes = flags.number("max-bytes", plan.max_bytes as usize)? as u64;
    if let Some(checkpoint) = flags.value("checkpoint") {
        plan.checkpoint = checkpoint.to_string();
    }
    if let Some(agent) = flags.value("agent") {
        plan.agent = agent.to_string();
    }
    if plan.seeds.is_empty() {
        return Err("a crawl needs a seed: --seed https://...".to_string());
    }
    say!(
        "PLAN|{} pages at most|depth {}|{} ms between requests to a host|checkpoint {}",
        plan.pages,
        plan.depth,
        plan.interval.as_millis(),
        plan.checkpoint
    );
    match crawl_run(&plan) {
        Ok(report) => {
            for (why, count) in report.reasons() {
                say!("REASON|{count}|{why}");
            }
            say!("{}", report.line());
            Ok(true)
        }
        Err(error) => {
            eprintln!("the crawl stopped: {error}");
            Ok(false)
        }
    }
}
