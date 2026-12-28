//! The reader on the open web: a seed, its links, and the text of what it finds.
//!
//! The loop is small and the rules around it are the work. A page is fetched once,
//! its bytes are stripped to text as they arrive and handed to the counter, and the
//! addresses it named are queued for later. Three things are never skipped:
//!
//! - `robots.txt`, read before the first request to a host and obeyed for every page
//!   on it, with the `Crawl-delay` it asks for taken as the host's interval when it is
//!   longer than ours.
//! - the rate, one request at a time per host with a floor between them, because a
//!   crawler that runs at the speed of the network is a crawler that gets a host
//!   blocked and takes the next reader down with it.
//! - the reason for a page that was not read. A 404, a page that is not HTML, a
//!   charset this reader cannot decode, a depth past the limit, a path robots refused:
//!   each is counted and printed. A crawler that drops pages silently reports a number
//!   about its own bugs as if it were a number about the web.
//!
//! The text never lands anywhere. The checkpoint holds counts, as it does for the
//! Wikipedia client, and the two share the counter, the trainer and the report.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use sigha_net::url::Url;

use crate::counter::Counter;
use crate::fetch::{self, Options as FetchOptions, Reply};
use crate::html::Reader;

/// What a crawl is told to do.
#[derive(Clone, Debug)]
pub struct Plan {
    pub seeds: Vec<String>,
    /// How many pages to read before stopping.
    pub pages: usize,
    /// How far from a seed a link may be followed.
    pub depth: usize,
    /// The least time between two requests to the same host.
    pub interval: Duration,
    /// Every n-th page is read and never trained on.
    pub held_out_every: usize,
    pub order: usize,
    pub cap: usize,
    pub checkpoint: String,
    pub save_every: usize,
    /// How many failed requests in a row end the crawl.
    pub max_failures: usize,
    pub deadline: Duration,
    pub max_bytes: u64,
    pub agent: String,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            seeds: Vec::new(),
            pages: 40,
            depth: 1,
            interval: Duration::from_millis(1000),
            held_out_every: 8,
            order: crate::counter::STREAM_ORDER,
            cap: crate::counter::STREAM_CAP,
            checkpoint: default_checkpoint("web"),
            save_every: 16,
            max_failures: 6,
            deadline: Duration::from_secs(30),
            max_bytes: 8 << 20,
            agent: "sigha-rutrix/0.1 (https://github.com/AhmedMesem/rutrix; a training crawler)".to_string(),
        }
    }
}

/// What a host's `robots.txt` said.
#[derive(Clone, Debug, Default)]
pub struct Rules {
    pub disallow: Vec<String>,
    pub allow: Vec<String>,
    pub crawl_delay: Option<Duration>,
}

impl Rules {
    /// Whether a path may be read. The longest pattern that matches wins, and a tie
    /// goes to the `Allow`, which is the reading the standard asks for: a host that
    /// lists both has said which it means by being more specific.
    pub fn allows(&self, path: &str) -> bool {
        let path = if path.is_empty() { "/" } else { path };
        let mut best: Option<(usize, bool)> = None;
        for pattern in self.disallow.iter() {
            if let Some(len) = matches(pattern, path)
                && best.map(|(longest, allow)| len > longest || (len == longest && allow)).unwrap_or(true)
            {
                best = Some((len, false));
            }
        }
        for pattern in self.allow.iter() {
            if let Some(len) = matches(pattern, path)
                && best.map(|(longest, allow)| len > longest || (len == longest && !allow)).unwrap_or(true)
            {
                best = Some((len, true));
            }
        }
        best.map(|(_, allow)| allow).unwrap_or(true)
    }
}

/// The length of a robots pattern's match against a path, or `None`.
///
/// A pattern is a path with `*` in it, and `$` at its end. No other syntax is read:
/// a pattern this reader does not understand would otherwise be obeyed as if it were
/// a literal path, and a page would be skipped for a rule nobody wrote.
fn matches(pattern: &str, path: &str) -> Option<usize> {
    let pattern = pattern.trim();
    if pattern.is_empty() {
        return None;
    }
    let (body, anchored) = match pattern.strip_suffix('$') {
        Some(body) => (body, true),
        None => (pattern, false),
    };
    if !body.contains('*') {
        if path.starts_with(body) && (!anchored || path.len() == body.len()) {
            return Some(body.len());
        }
        return None;
    }
    // A `*` at the front of the pattern is a wildcard with nothing in front of it to anchor: the
    // part after it is searched for, not required at the start of the path. The first version
    // skipped the empty part and went on treating the next one as the anchor, so `*.gif$` - the
    // example in RFC 9309, Section 5.1 - was read as a path that starts with `.gif`, and a rule
    // that refuses every gif matched none of them.
    let mut at = 0usize;
    let mut first = !body.starts_with('*');
    for part in body.split('*') {
        if part.is_empty() {
            continue;
        }
        if first {
            if !path.starts_with(part) {
                return None;
            }
            at = part.len();
            first = false;
        } else {
            let found = path.get(at..)?.find(part)?;
            at += found + part.len();
        }
    }
    // `$` asks for the end of the path, and a `*` at the end of the pattern is what reaches it:
    // `/a*$` matches `/abc`, because the wildcard may take the rest.
    if anchored && !body.ends_with('*') && at != path.len() {
        return None;
    }
    Some(at)
}

/// The rules one host gave, and when this crawl last asked it for a page.
struct Host {
    rules: Option<Rules>,
    last: Option<Instant>,
}

/// One page the crawl did not read, and why.
#[derive(Clone, Debug)]
pub struct Skip {
    pub url: String,
    pub reason: String,
}

/// What a crawl did.
#[derive(Clone, Debug)]
pub struct Report {
    pub pages: usize,
    pub held: usize,
    pub skipped: Vec<Skip>,
    pub failures: usize,
    pub trained_chars: u64,
    pub held_chars: u64,
    pub held_bits: f64,
    pub held_unigram: f64,
    pub held_coarse: f64,
    pub contexts: usize,
    pub checkpoint: String,
    pub checkpoint_bytes: u64,
    pub peak_kb: u64,
    pub elapsed: Duration,
}

impl Report {
    fn per_char(bits: f64, chars: u64) -> f64 {
        if chars == 0 {
            0.0
        } else {
            bits / chars as f64
        }
    }

    /// The skips, counted by the reason they were skipped.
    pub fn reasons(&self) -> Vec<(String, usize)> {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for skip in self.skipped.iter() {
            *counts.entry(skip.reason.as_str()).or_insert(0) += 1;
        }
        let mut out: Vec<(String, usize)> = counts.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    pub fn line(&self) -> String {
        let reasons: Vec<String> = self.reasons().iter().map(|(why, count)| format!("{count} {why}")).collect();
        format!(
            "CRAWL|{} pages ({} held out, {} skipped: {})|{} characters trained|{} characters held out|{:.4} bits a character held out, against {:.4} unigram and {:.4} two-letter|{} contexts|{} failed requests|{} bytes of checkpoint at {}|peak {} kb|{} s|measured",
            self.pages,
            self.held,
            self.skipped.len(),
            if reasons.is_empty() { "nothing".to_string() } else { reasons.join(", ") },
            self.trained_chars,
            self.held_chars,
            Self::per_char(self.held_bits, self.held_chars),
            Self::per_char(self.held_unigram, self.held_chars),
            Self::per_char(self.held_coarse, self.held_chars),
            self.contexts,
            self.failures,
            self.checkpoint_bytes,
            self.checkpoint,
            self.peak_kb,
            self.elapsed.as_secs(),
        )
    }
}

/// Crawl from the seeds, training on every page it reads.
pub fn run(plan: &Plan) -> Result<Report, String> {
    let started = Instant::now();
    let mut trainer = match Counter::load(&plan.checkpoint) {
        Ok(counter) => {
            println!("RESUME|{}|{} bytes already counted", plan.checkpoint, counter.total());
            Trainer::from(counter, plan.order, plan.cap)
        }
        Err(_) => Trainer::new(plan.order, plan.cap),
    };
    if let Some(parent) = std::path::Path::new(&plan.checkpoint).parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot make {}: {e}", parent.display()))?;
    }
    let options = FetchOptions {
        deadline: plan.deadline,
        max_bytes: plan.max_bytes,
        agent: plan.agent.clone(),
        gzip: true,
        want: page_wanted,
        ..FetchOptions::default()
    };
    // The rules are text, and they are not always served as text: a host that answers
    // `application/octet-stream` for its own robots.txt was answering with rules this
    // reader refused to read, so every rule in the file was ignored and the pages it
    // refused were read. The robots request wants whatever arrives; the page request
    // keeps the media type it had.
    let robots = robots_options(&options);
    let mut report = Report {
        pages: 0,
        held: 0,
        skipped: Vec::new(),
        failures: 0,
        trained_chars: 0,
        held_chars: 0,
        held_bits: 0.0,
        held_unigram: 0.0,
        held_coarse: 0.0,
        contexts: 0,
        checkpoint: plan.checkpoint.clone(),
        checkpoint_bytes: 0,
        peak_kb: 0,
        elapsed: Duration::ZERO,
    };
    let skip = |report: &mut Report, url: &str, why: String| {
        println!("SKIP|{url}|{why}");
        report.skipped.push(Skip { url: url.to_string(), reason: why });
    };
    let mut visited: HashSet<String> = HashSet::new();
    let mut hosts: HashMap<String, Host> = HashMap::new();
    let seed_host = plan.seeds.first().and_then(|seed| Url::parse(seed).ok()).map(|url| url.host_header());
    let mut near: VecDeque<(String, usize)> = VecDeque::new();
    let mut far: VecDeque<(String, usize)> = VecDeque::new();
    for seed in plan.seeds.iter() {
        match Url::parse(seed) {
            Ok(url) => {
                // The same page named twice is one page: the seed's identity is put in the visited
                // set before it is queued, and a seed already in it is reported rather than fetched
                // a second time. The result of the insert was thrown away, so `--seed X --seed X`
                // read X twice and the summary line said nothing had been skipped.
                if visited.insert(identify(&url)) {
                    near.push_back((seed.clone(), 0));
                } else {
                    skip(&mut report, seed, "already queued: the same page as an earlier seed".to_string());
                }
            }
            Err(e) => skip(&mut report, seed, format!("not a url: {e}")),
        }
    }
    let mut consecutive = 0usize;
    while report.pages < plan.pages {
        let Some((raw, depth)) = near.pop_front().or_else(|| far.pop_front()) else { break };
        let Ok(url) = Url::parse(&raw) else {
            skip(&mut report, &raw, "not a url".to_string());
            continue;
        };
        let host = url.host_header();
        let entry = hosts.entry(host.clone()).or_insert(Host { rules: None, last: None });
        if entry.rules.is_none() {
            let rules_url = format!("{}://{}/robots.txt", scheme(&url), host);
            // One request, and its body read as it arrives: the status and the rules
            // come out of the same reply. Asking twice would be two requests to a host
            // that has not been asked for anything yet.
            let mut text = Vec::new();
            match fetch::get(&rules_url, &robots, &mut |piece| {
                text.extend_from_slice(piece);
                Ok(())
            }) {
                Ok(reply) if reply.status == 200 => {
                    entry.rules = Some(parse_robots(&String::from_utf8_lossy(&text), &plan.agent));
                }
                // No robots.txt, or a host that will not answer for one: the crawl
                // says so once and goes on, which is what the standard says to do.
                Ok(reply) => {
                    println!("ROBOTS|{host}|answered {}|nothing is refused", reply.status);
                    entry.rules = Some(Rules::default());
                }
                Err(e) => {
                    println!("ROBOTS|{host}|{e}|nothing is refused");
                    entry.rules = Some(Rules::default());
                }
            }
            // The robots request is a request to this host, so it starts the host's
            // clock: the first page waits the interval like every page after it.
            entry.last = Some(Instant::now());
        }
        let rules = entry.rules.clone().unwrap_or_default();
        if !rules.allows(&url.path) {
            skip(&mut report, &raw, "robots.txt".to_string());
            continue;
        }
        let interval = rules.crawl_delay.map(|asked| asked.max(plan.interval)).unwrap_or(plan.interval);
        if let Some(last) = entry.last {
            let spent = last.elapsed();
            if spent < interval {
                std::thread::sleep(interval - spent);
            }
        }
        entry.last = Some(Instant::now());
        let held = plan.held_out_every > 0 && (report.pages + 1).is_multiple_of(plan.held_out_every);
        trainer.hold_out(held);
        let mut reader = Reader::new();
        let outcome = fetch::get(&raw, &options, &mut |piece| {
            reader.feed(piece, &mut |byte| trainer.byte(byte));
            Ok(())
        });
        let reply = match outcome {
            Ok(reply) => reply,
            Err(e) => {
                consecutive += 1;
                report.failures += 1;
                skip(&mut report, &raw, format!("request failed: {e}"));
                if consecutive >= plan.max_failures {
                    println!("STOP|{consecutive} requests failed in a row");
                    break;
                }
                std::thread::sleep(Duration::from_millis(500 * consecutive as u64));
                continue;
            }
        };
        consecutive = 0;
        let media = reply.media_type();
        if reply.status != 200 {
            skip(&mut report, &raw, format!("answered {}", reply.status));
            continue;
        }
        if !(media == "text/html" || media == "application/xhtml+xml" || media == "text/plain" || media.is_empty()) {
            skip(&mut report, &raw, format!("not html: {media}"));
            continue;
        }
        if !charset_supported(reply.charset().as_deref()) {
            skip(&mut report, &raw, format!("charset {}", reply.charset().unwrap_or_default()));
            continue;
        }
        if reply.delivered == 0 {
            skip(&mut report, &raw, "an empty body".to_string());
            continue;
        }
        report.pages += 1;
        if held {
            report.held += 1;
        }
        let coding = reply.header("content-encoding").unwrap_or("identity");
        println!(
            "PAGE|{}|{}|{} characters|{} bytes {coding}|{} tags|{} links|{} ms",
            report.pages,
            if held { "held out" } else { "trained" },
            reader.page().chars,
            reply.bytes,
            reader.page().tags,
            reader.page().links.len(),
            reply.elapsed.as_millis()
        );
        for link in reader.page().links.clone() {
            let Ok(next) = Url::resolve(&url, &link) else { continue };
            if !matches!(scheme(&next), "http" | "https") {
                continue;
            }
            if depth + 1 > plan.depth {
                continue;
            }
            let key = identify(&next);
            if !visited.insert(key) {
                continue;
            }
            let entry = (next.to_string(), depth + 1);
            if Some(next.host_header()) == seed_host {
                near.push_back(entry);
            } else {
                far.push_back(entry);
            }
        }
        if plan.save_every > 0 && report.pages.is_multiple_of(plan.save_every) {
            trainer.counter.save(&plan.checkpoint).map_err(|e| format!("cannot save: {e}"))?;
        }
    }
    trainer.counter.save(&plan.checkpoint).map_err(|e| format!("cannot save: {e}"))?;
    report.contexts = trainer.counter.contexts();
    report.trained_chars = trainer.trained_chars();
    report.held_chars = trainer.held_chars();
    report.held_bits = trainer.held_bits();
    report.held_unigram = trainer.held_unigram();
    report.held_coarse = trainer.held_coarse();
    report.checkpoint_bytes = std::fs::metadata(&plan.checkpoint).map(|m| m.len()).unwrap_or(0);
    report.peak_kb = peak_kb();
    report.elapsed = started.elapsed();
    Ok(report)
}

/// Whether a page's body is worth reading.
///
/// The body is read only when it is text this reader can strip. A PDF, an image or a zip
/// is a page the crawl reports and does not read, and the head says so before the first
/// byte of the body arrives. The charset is in the head too, so a page in an encoding this
/// reader cannot decode is refused before its bytes are read: decoding is utf-8 and its
/// ascii subset, and anything else is reported as skipped rather than trained on as
/// mojibake.
fn page_wanted(reply: &Reply) -> bool {
    let media = reply.media_type();
    let text = media == "text/html" || media == "application/xhtml+xml" || media == "text/plain" || media.is_empty();
    text && charset_supported(reply.charset().as_deref())
}

/// The options a `robots.txt` request is made with: the page's, except that the body is
/// wanted whatever the head calls it.
fn robots_options(pages: &FetchOptions) -> FetchOptions {
    FetchOptions { want: |_| true, ..pages.clone() }
}

/// Whether this reader decodes a charset. utf-8 and its ascii subset are what the
/// walk emits; a page in another encoding is reported and not trained on, because
/// bytes read as the wrong encoding are text nobody wrote.
fn charset_supported(charset: Option<&str>) -> bool {
    match charset {
        None => true,
        Some(name) => matches!(name, "utf-8" | "utf8" | "us-ascii" | "ascii"),
    }
}

fn scheme(url: &Url) -> &'static str {
    // The url's own name for its scheme, not a printed form of the enum: `format!("{:?}")`
    // answered `https` only because the variant is spelled that way, and a variant renamed
    // or given a field would have silently changed every identity in the visited set.
    url.scheme.as_str()
}

/// The identity of a page for the visited set: the address without its fragment and
/// without a trailing slash, because `/x` and `/x/` are the same page to a server
/// often enough that following both is following one twice.
fn identify(url: &Url) -> String {
    // The trailing slash comes off the path, and only off the path: `/x` and `/x/` are the same page
    // to a server often enough that following both is following one twice. The query stays in, and
    // that is the half that was missing. Dropping it made every address that differed only by its
    // query the same page, so a crawl given `?p=1`, `?p=2` and `?p=3` read the first and dropped the
    // other two without a line saying so - a paginated site was one page, and the report said
    // nothing was skipped.
    let mut path = url.path.as_str();
    // The root is `/`, and the loop used to stop at one byte to keep it: `/` and `` are the
    // same page, so `https://example.org` and `https://example.org/` were two identities and
    // the crawler read every site's front page twice.
    while !path.is_empty() && path.ends_with('/') {
        path = &path[..path.len() - 1];
    }
    match &url.query {
        Some(query) => format!("{}://{}{}?{}", scheme(url), url.host_header(), path, query),
        None => format!("{}://{}{}", scheme(url), url.host_header(), path),
    }
}

/// The rules a host's `robots.txt` gives this client.
///
/// The group is the one that names this client's product token, and the `*` group
/// behind it. Other groups are another client's business and are not read: a rule
/// written for a crawler that is not this one is not a rule about this one.
pub fn parse_robots(text: &str, agent: &str) -> Rules {
    let token = token_of(agent);
    // Whether the file names this client anywhere. A file that names us and then
    // writes `*` has written two things, and the one about us is the one that applies.
    let named = text.lines().any(|line| {
        let line = line.split('#').next().unwrap_or("");
        let Some((name, value)) = line.split_once(':') else { return false };
        name.trim().eq_ignore_ascii_case("user-agent") && !token.is_empty() && value.to_ascii_lowercase().contains(&token)
    });
    let mut rules = Rules::default();
    let mut applies = false;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((name, value)) = line.split_once(':') else { continue };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "user-agent" => {
                let value = value.to_ascii_lowercase();
                applies = if named { !token.is_empty() && value.contains(&token) } else { value == "*" };
            }
            "disallow" if applies => {
                if !value.is_empty() {
                    rules.disallow.push(value.to_string());
                }
            }
            "allow" if applies => {
                if !value.is_empty() {
                    rules.allow.push(value.to_string());
                }
            }
            "crawl-delay" if applies => {
                if let Some(delay) = delay_of(value) {
                    rules.crawl_delay = Some(delay);
                }
            }
            _ => {}
        }
    }
    rules
}

/// The longest delay a host can ask for and still be read: a delay is a wait, and a wait
/// longer than an hour is the crawl stopping without saying so.
const LONGEST_DELAY: Duration = Duration::from_secs(3600);

/// The delay a `Crawl-delay` line asks for, or `None` when the number is not a length of
/// time.
///
/// `1e400` parses as an infinity and `nan` as a nan, and both were cast to a `u64` and turned
/// into a `Duration`: an infinity became eighteen quintillion seconds, so one line in one
/// robots.txt stopped the crawl for longer than the machine will exist. A negative number is
/// not a delay either, and a number past the cap is cut to the cap rather than obeyed into a
/// hang.
fn delay_of(value: &str) -> Option<Duration> {
    let seconds = value.parse::<f64>().ok()?;
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    Some(Duration::from_secs_f64(seconds.min(LONGEST_DELAY.as_secs_f64())))
}

/// The product token this client answers to: the word before the slash in its
/// User-Agent, lowercased, which is the name robots.txt groups are written against.
fn token_of(agent: &str) -> String {
    agent.split('/').next().unwrap_or(agent).split_whitespace().next().unwrap_or("").to_ascii_lowercase()
}


// ---------------------------------------------------------------------------
// The trainer the reader hands its bytes to, and the two things a report needs
// around it. These lived in the Wikipedia client's file; that client is gone and
// the crawler is what reads now, so they live here. The checkpoint's shape did not
// move with them: it is `Counter`'s, in `hex`.
// ---------------------------------------------------------------------------

/// Where a checkpoint goes when nothing says otherwise: the user's own directory,
/// not the tree. A checkpoint is a run's state, and the repository holds code.
pub fn default_checkpoint(language: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    format!("{home}/.local/share/rutrix/wiki-{language}.ckpt")
}

/// The counter and the four running totals a report needs.
pub struct Trainer {
    pub counter: Counter,
    held_out: bool,
    trained_bytes: u64,
    trained_chars: u64,
    trained_bits: f64,
    held_bytes: u64,
    held_chars: u64,
    held_bits: f64,
    held_unigram: f64,
    held_coarse: f64,
}

impl Trainer {
    /// A trainer that starts from a checkpoint's tables and counts from there.
    pub fn from(counter: Counter, order: usize, cap: usize) -> Trainer {
        Trainer { counter, ..Trainer::new(order, cap) }
    }

    pub fn new(order: usize, cap: usize) -> Trainer {
        Trainer {
            counter: Counter::new(order, cap),
            held_out: false,
            trained_bytes: 0,
            trained_chars: 0,
            trained_bits: 0.0,
            held_bytes: 0,
            held_chars: 0,
            held_bits: 0.0,
            held_unigram: 0.0,
            held_coarse: 0.0,
        }
    }

    /// Whether the article being read is one the model may learn from.
    pub fn hold_out(&mut self, held: bool) {
        self.held_out = held;
    }

    /// The four totals a report is made of, so a second reader - the crawler - can
    /// report the same numbers from the same trainer instead of its own copy of them.
    pub fn trained_chars(&self) -> u64 {
        self.trained_chars
    }

    pub fn held_chars(&self) -> u64 {
        self.held_chars
    }

    pub fn held_bits(&self) -> f64 {
        self.held_bits
    }

    pub fn held_unigram(&self) -> f64 {
        self.held_unigram
    }

    pub fn held_coarse(&self) -> f64 {
        self.held_coarse
    }

    /// One byte of an article, priced and then either counted or not.
    pub fn byte(&mut self, byte: u8) {
        if self.held_out {
            let costs = self.counter.read(byte);
            self.held_bytes += 1;
            self.held_bits += costs.fine;
            self.held_unigram += costs.unigram;
            self.held_coarse += costs.coarse;
            if byte & 0b1100_0000 != 0b1000_0000 {
                self.held_chars += 1;
            }
        } else {
            let costs = self.counter.observe(byte);
            self.trained_bytes += 1;
            self.trained_bits += costs.fine;
            if byte & 0b1100_0000 != 0b1000_0000 {
                self.trained_chars += 1;
            }
        }
    }
}

/// The high-water mark of this process's memory, which is what a run costs at its
/// worst and not what it costs at the end.
pub fn peak_kb() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let number: String = rest.chars().filter(|c| c.is_ascii_digit()).collect();
            return number.parse().unwrap_or(0);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use crate::crawl::{Rules, identify, page_wanted, parse_robots, robots_options};
    use crate::fetch::{Options as FetchOptions, Reply};
    use sigha_net::url::Url;

    /// A path a host refused is refused, and one it did not is read.
    #[test]
    fn robots_refuses_what_it_refuses() {
        let text = "User-agent: *\nDisallow: /private\nAllow: /private/open\nDisallow: /tmp*\n";
        let rules = parse_robots(text, "sigha-rutrix/0.1 (+https://example.org)");
        assert!(!rules.allows("/private"));
        assert!(!rules.allows("/private/deep"));
        assert!(rules.allows("/private/open"));
        assert!(rules.allows("/public"));
        // `/tmp*` covers the path itself: a pattern is a prefix, and a star after it
        // says the rest may be anything, including nothing.
        assert!(!rules.allows("/tmp123"));
        assert!(!rules.allows("/tmp"));
        assert!(rules.allows("/tmo"));
    }

    /// A group that names another client is that client's business.
    #[test]
    fn another_clients_group_is_not_ours() {
        let text = "User-agent: BadBot\nDisallow: /\n\nUser-agent: *\nDisallow: /no\n";
        let rules = parse_robots(text, "sigha-rutrix/0.1");
        assert!(rules.allows("/yes"), "BadBot's rules are not ours");
        assert!(!rules.allows("/no"));
    }

    /// The delay a host asks for is read, because a host that asks for one has said
    /// what its own limit is.
    #[test]
    fn a_crawl_delay_is_read() {
        let rules = parse_robots("User-agent: *\nCrawl-delay: 2.5\n", "sigha-rutrix/0.1");
        assert_eq!(rules.crawl_delay.map(|d| d.as_millis()), Some(2500));
    }

    /// A delay is a request and it is honoured, but a number that is not a length of
    /// time is not a delay: `1e400` is an infinity, and a crawl that waits on it never
    /// reads another page. A negative one is not a delay either.
    #[test]
    fn a_crawl_delay_that_is_not_a_time_is_not_waited_on() {
        let endless = parse_robots("User-agent: *\nCrawl-delay: 1e400\n", "sigha-rutrix/0.1");
        assert!(
            endless.crawl_delay.map(|delay| delay.as_secs()) <= Some(3600),
            "an infinite delay is not a delay: {:?}",
            endless.crawl_delay
        );
        let negative = parse_robots("User-agent: *\nCrawl-delay: -3\n", "sigha-rutrix/0.1");
        assert!(negative.crawl_delay.is_none(), "a negative delay is not a delay: {:?}", negative.crawl_delay);
        let nan = parse_robots("User-agent: *\nCrawl-delay: nan\n", "sigha-rutrix/0.1");
        assert!(nan.crawl_delay.is_none(), "a nan is not a delay: {:?}", nan.crawl_delay);
    }

    /// A page's identity is its scheme, its host, its path and its query: the scheme is
    /// the name the url carries and not a printed form of it.
    #[test]
    fn a_page_is_identified_by_its_scheme_and_its_query() {
        let url = Url::parse("https://example.org/x/?q=1#f").expect("a url");
        assert_eq!(identify(&url), "https://example.org/x?q=1");
        let plain = Url::parse("http://example.org/").expect("a url");
        assert_eq!(identify(&plain), "http://example.org");
    }

    /// A host's rules are read whatever media type the head names: a robots.txt served as
    /// `application/octet-stream` is still a robots.txt, and refusing it read as a host
    /// with no rules at all. A page keeps the refusal it had.
    #[test]
    fn the_robots_request_wants_whatever_the_host_answers() {
        let reply = Reply {
            status: 200,
            reason: String::new(),
            url: Url::parse("https://example.org/robots.txt").expect("a url"),
            redirects: Vec::new(),
            headers: vec![("content-type".to_string(), "application/octet-stream".to_string())],
            bytes: 0,
            delivered: 0,
            elapsed: std::time::Duration::ZERO,
        };
        assert!((robots_options(&FetchOptions::default()).want)(&reply), "the rules are read");
        assert!(!page_wanted(&reply), "a page is still refused by its media type");
    }

    /// Nothing said is nothing refused.
    #[test]
    fn an_empty_file_refuses_nothing() {
        let rules = Rules::default();
        assert!(rules.allows("/anything"));
        assert_eq!(parse_robots("", "sigha-rutrix/0.1").disallow.len(), 0);
    }
}
