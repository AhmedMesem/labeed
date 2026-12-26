//! Training on the internet: Wikipedia read as a stream of characters.
//!
//! The text never lands anywhere. A request is opened, the reply's bytes are
//! framed by `sigha-net` as they arrive, the JSON string that carries one
//! article's plain text is decoded as it passes, and each character goes
//! straight into [`Counter`]: priced before it is counted, then counted. There is
//! no corpus file, no temporary file and no cache, and the only thing this module
//! writes is the checkpoint, which holds counts and not text.
//!
//! Three things a run has to be able to say, and this one does:
//!
//! - what it read and how fast: articles, characters, requests, and the wall
//!   clock they were read in.
//! - what the model is worth: bits a character on the text it trained on, and on
//!   text it never trained on. Every eighth article is held out of the training
//!   and only read, so the held-out number is about articles this run has never
//!   seen. The same read reports the unigram and the two-letter row on those same
//!   characters, because a number with no scale is not a measurement.
//! - that a dropped connection is not the end of the run: a request that fails
//!   is counted, waited out and retried, and the articles already read are in the
//!   tables and in the checkpoint.
//!
//! The rate is part of the client and not an afterthought. One request at a time,
//! a minimum interval between them, `maxlag` on every request so a busy server
//! answers with a wait instead of work, `Retry-After` honoured when it arrives,
//! and a User-Agent that names this program and where it lives, because the API's
//! terms ask to know who is calling.

use std::time::{Duration, Instant};

use sigha_net::{Error, Options, Streamed, stream};

use crate::hex::{Counter, STREAM_CAP, STREAM_ORDER};

/// What a run is told to do.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The wiki's language code: `ar`, `en`, and so on.
    pub language: String,
    /// How many articles to read before stopping.
    pub articles: usize,
    /// The least time between two requests. One request a second is the floor this
    /// client keeps to: the API is a shared service, and a trainer that hammers it
    /// is a trainer that gets the client blocked.
    pub interval: Duration,
    /// Every n-th article is held out of the training and only read.
    pub held_out_every: usize,
    /// The counter's order, in bytes.
    pub order: usize,
    /// How many fine contexts the counter keeps.
    pub cap: usize,
    /// Where the checkpoint lives.
    pub checkpoint: String,
    /// Write the checkpoint every n articles.
    pub save_every: usize,
    /// How many requests in a row may fail before the run stops.
    pub max_failures: usize,
    /// The deadline for one request.
    pub deadline: Duration,
    /// A whole URL to call instead of the one built for `language`. A test points
    /// this at its own server; a run leaves it empty.
    pub api: String,
    /// The client's User-Agent, which names the program and where it lives.
    pub agent: String,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            language: "ar".to_string(),
            articles: 200,
            interval: Duration::from_millis(1000),
            held_out_every: 8,
            order: STREAM_ORDER,
            cap: STREAM_CAP,
            checkpoint: default_checkpoint("ar"),
            save_every: 16,
            max_failures: 8,
            deadline: Duration::from_secs(45),
            api: String::new(),
            agent: "sigha-rutrix/0.1 (https://github.com/sigha-app/Sigha; training client)".to_string(),
        }
    }
}

/// Where a checkpoint goes when nothing says otherwise: the user's own directory,
/// not the tree. A checkpoint is a run's state, and the repository holds code.
pub fn default_checkpoint(language: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    format!("{home}/.local/share/rutrix/wiki-{language}.ckpt")
}

/// The request one article comes back in.
///
/// `explaintext` is the whole point: the API answers with the article's text and
/// no markup. `exlimit=1` because a whole-article extract is one page per request
/// whatever is asked for, and asking for more only gets the answer lowered with a
/// warning. `formatversion=2` because the older shape wraps the page list in an
/// object keyed by page id, and a key that is an id is a key a reader has to
/// iterate.
pub fn endpoint(plan: &Plan) -> String {
    if !plan.api.is_empty() {
        return plan.api.clone();
    }
    format!(
        "https://{}.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&generator=random&grnnamespace=0&grnlimit=1&prop=extracts&explaintext=1&exlimit=1&exsectionformat=plain&maxlag=5",
        plan.language
    )
}

/// One article's text, decoded as it passes.
///
/// This is not a JSON parser and does not want to be one: it looks for the one
/// field it needs and hands out its characters. Everything before that field is
/// skipped a byte at a time, and everything after the string ends is dropped,
/// which is what makes it work on a reply that has not finished arriving.
pub struct Extracts {
    /// The last eleven bytes, which is the longest key this looks for.
    probe: Vec<u8>,
    state: State,
    /// A decoded `\u` escape's high surrogate, waiting for the low one.
    high: Option<u32>,
    /// Bytes handed out, and characters, so a run can say what it read.
    bytes: u64,
    chars: u64,
    started: bool,
    finished: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// Looking for `"extract":"`.
    Seek,
    /// Inside the string.
    Value,
    /// Just read a backslash.
    Escape,
    /// Inside `\u`, with how many hex digits are in hand.
    Unicode(u32, u32),
    /// The string ended; the rest of the reply is not this module's business.
    Done,
}

const KEY: &[u8] = b"\"extract\":\"";

impl Default for Extracts {
    fn default() -> Extracts {
        Extracts::new()
    }
}

impl Extracts {
    pub fn new() -> Extracts {
        Extracts {
            probe: Vec::with_capacity(KEY.len()),
            state: State::Seek,
            high: None,
            bytes: 0,
            chars: 0,
            started: false,
            finished: false,
        }
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn chars(&self) -> u64 {
        self.chars
    }

    /// Whether an extract was found at all. A reply that carries none - a page with
    /// no text, or an error object - says so instead of passing for an empty
    /// article.
    pub fn started(&self) -> bool {
        self.started
    }

    pub fn finished(&self) -> bool {
        self.finished
    }

    /// Decode a piece of the reply, handing each byte of the article's text to
    /// `out`. The state carries across pieces, so the answer does not depend on
    /// where the network happened to split the reply.
    pub fn feed(&mut self, piece: &[u8], out: &mut impl FnMut(u8)) {
        for byte in piece.iter().copied() {
            match self.state {
                State::Seek => {
                    self.probe.push(byte);
                    if self.probe.len() > KEY.len() {
                        self.probe.remove(0);
                    }
                    if self.probe.as_slice() == KEY {
                        self.probe.clear();
                        self.state = State::Value;
                        self.started = true;
                    }
                }
                State::Value => match byte {
                    b'"' => {
                        self.state = State::Done;
                        self.finished = true;
                        self.flush_high(out);
                    }
                    b'\\' => self.state = State::Escape,
                    _ => self.take(byte, out),
                },
                State::Escape => {
                    self.state = State::Value;
                    let decoded = match byte {
                        b'n' => Some(b'\n'),
                        b't' => Some(b'\t'),
                        b'r' => Some(b'\r'),
                        b'b' => Some(0x08),
                        b'f' => Some(0x0c),
                        b'/' => Some(b'/'),
                        b'"' => Some(b'"'),
                        b'\\' => Some(b'\\'),
                        b'u' => {
                            self.state = State::Unicode(0, 0);
                            None
                        }
                        _ => Some(byte),
                    };
                    if let Some(decoded) = decoded {
                        self.take(decoded, out);
                    }
                }
                State::Unicode(value, digits) => {
                    // Every branch here ends the byte and not the piece: a `return`
                    // would drop the rest of the reply that arrived with it, and the
                    // answer would depend on where the network split it.
                    let Some(digit) = (byte as char).to_digit(16) else {
                        // Not a hex digit: the escape was malformed, and the honest
                        // thing is to keep the byte that did arrive and go on.
                        self.state = State::Value;
                        self.take(byte, out);
                        continue;
                    };
                    let value = value * 16 + digit;
                    let digits = digits + 1;
                    if digits < 4 {
                        self.state = State::Unicode(value, digits);
                        continue;
                    }
                    self.state = State::Value;
                    if (0xD800..0xDC00).contains(&value) {
                        // A high surrogate on its own is not a character: it waits for
                        // the low one, and a reply that never sends it is dropped.
                        self.flush_high(out);
                        self.high = Some(value);
                        continue;
                    }
                    if (0xDC00..0xE000).contains(&value) {
                        if let Some(high) = self.high.take() {
                            let combined = 0x10000 + ((high - 0xD800) << 10) + (value - 0xDC00);
                            self.push_char(combined, out);
                        }
                        continue;
                    }
                    self.flush_high(out);
                    self.push_char(value, out);
                }
                State::Done => {}
            }
        }
    }

    /// A high surrogate that was never paired, written the way a decoder that has
    /// given up writes one.
    fn flush_high(&mut self, out: &mut impl FnMut(u8)) {
        if let Some(high) = self.high.take() {
            self.push_char(high, out);
        }
    }

    fn push_char(&mut self, code: u32, out: &mut impl FnMut(u8)) {
        let mut buffer = [0u8; 4];
        let text = char::from_u32(code).unwrap_or('\u{fffd}');
        let encoded = text.encode_utf8(&mut buffer);
        for byte in encoded.as_bytes().iter().copied() {
            self.take(byte, out);
        }
    }

    fn take(&mut self, byte: u8, out: &mut impl FnMut(u8)) {
        self.bytes += 1;
        // A byte that does not continue a sequence is the first byte of one, and
        // that is what a character is in utf-8.
        if byte & 0b1100_0000 != 0b1000_0000 {
            self.chars += 1;
        }
        out(byte);
    }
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

/// The least time between two requests, and the wait a server asks for.
struct Rate {
    interval: Duration,
    last: Option<Instant>,
}

impl Rate {
    fn new(interval: Duration) -> Rate {
        Rate { interval, last: None }
    }

    fn wait(&mut self) {
        if let Some(last) = self.last {
            let spent = last.elapsed();
            if spent < self.interval {
                std::thread::sleep(self.interval - spent);
            }
        }
        self.last = Some(Instant::now());
    }

    /// Wait what the server asked for, or the client's own interval when that is
    /// longer. The wait is the gap, so the next request does not add another one.
    fn hold_off(&mut self, asked: Duration) {
        std::thread::sleep(asked.max(self.interval));
        self.last = None;
    }
}

/// What a run did, in the numbers a person can check.
#[derive(Clone, Debug)]
pub struct Report {
    pub language: String,
    pub articles: usize,
    pub held_articles: usize,
    pub empty: usize,
    pub requests: usize,
    pub failures: usize,
    pub trained_bytes: u64,
    pub trained_chars: u64,
    pub held_bytes: u64,
    pub held_chars: u64,
    pub trained_bits: f64,
    pub held_bits: f64,
    pub held_unigram: f64,
    pub held_coarse: f64,
    pub contexts: usize,
    pub refused: u64,
    pub resumed_at: u64,
    pub checkpoint: String,
    pub checkpoint_bytes: u64,
    pub peak_kb: u64,
    pub elapsed: Duration,
}

impl Report {
    /// Bits a character, or zero when nothing was read.
    fn per_char(bits: f64, chars: u64) -> f64 {
        if chars == 0 {
            0.0
        } else {
            bits / chars as f64
        }
    }

    /// The line a run prints: one line, every number named, and the words
    /// `measured` at the end of the ones this run measured rather than estimated.
    pub fn line(&self) -> String {
        format!(
            "WIKI|{}|{} articles ({} held out, {} with no text)|{} characters trained ({} bytes)|{} requests, {} failed|{:.4} bits a character trained|{:.4} bits a character held out, against {:.4} unigram and {:.4} two-letter|{} contexts, {} refused|{} bytes of checkpoint at {}|peak {} kb|{} s|measured",
            self.language,
            self.articles,
            self.held_articles,
            self.empty,
            self.trained_chars,
            self.trained_bytes,
            self.requests,
            self.failures,
            Self::per_char(self.trained_bits, self.trained_chars),
            Self::per_char(self.held_bits, self.held_chars),
            Self::per_char(self.held_unigram, self.held_chars),
            Self::per_char(self.held_coarse, self.held_chars),
            self.contexts,
            self.refused,
            self.checkpoint_bytes,
            self.checkpoint,
            self.peak_kb,
            self.elapsed.as_secs(),
        )
    }

    /// The same numbers as sentences, for a person reading the end of a run.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "read {} articles from {} wikipedia in {} s, {} characters, {} requests at least {:.0} ms apart\n",
            self.articles,
            self.language,
            self.elapsed.as_secs(),
            self.trained_chars,
            self.requests,
            if self.requests == 0 { 0.0 } else { self.elapsed.as_millis() as f64 / self.requests as f64 }
        ));
        out.push_str(&format!(
            "held out {} articles: {:.4} bits a character against {:.4} for the unigram and {:.4} for the two-letter row, on {} characters it never trained on\n",
            self.held_articles,
            Self::per_char(self.held_bits, self.held_chars),
            Self::per_char(self.held_unigram, self.held_chars),
            Self::per_char(self.held_coarse, self.held_chars),
            self.held_chars
        ));
        out.push_str(&format!(
            "{} dropped requests survived, {} contexts, peak memory {} kb, checkpoint {} ({} bytes)\n",
            self.failures, self.contexts, self.peak_kb, self.checkpoint, self.checkpoint_bytes
        ));
        out
    }
}

/// Read articles and train on them until the plan is done.
///
/// A request that fails is not a run that failed: it is counted, waited out, and
/// the next one goes. Only `max_failures` in a row stop the loop, and the
/// checkpoint written before that stop is the one a later run continues from.
pub fn run(plan: &Plan) -> Result<Report, String> {
    let started = Instant::now();
    let mut trainer = match Counter::load(&plan.checkpoint) {
        Ok(counter) => {
            let trained = counter.total();
            println!(
                "RESUME|{}|{trained} bytes already counted|{} contexts",
                plan.checkpoint,
                counter.contexts()
            );
            Trainer::from(counter, plan.order, plan.cap)
        }
        Err(_) => Trainer::new(plan.order, plan.cap),
    };
    let resumed_at = trainer.counter.total();
    if let Some(parent) = std::path::Path::new(&plan.checkpoint).parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot make {}: {e}", parent.display()))?;
    }
    let options = Options {
        deadline: plan.deadline,
        max_bytes: 64 << 20,
        user_agent: plan.agent.clone(),
        ..Options::default()
    };
    let url = endpoint(plan);
    let mut rate = Rate::new(plan.interval);
    let mut report = Report {
        language: plan.language.clone(),
        articles: 0,
        held_articles: 0,
        empty: 0,
        requests: 0,
        failures: 0,
        trained_bytes: 0,
        trained_chars: 0,
        held_bytes: 0,
        held_chars: 0,
        trained_bits: 0.0,
        held_bits: 0.0,
        held_unigram: 0.0,
        held_coarse: 0.0,
        contexts: 0,
        refused: 0,
        resumed_at,
        checkpoint: plan.checkpoint.clone(),
        checkpoint_bytes: 0,
        peak_kb: 0,
        elapsed: Duration::ZERO,
    };
    let mut consecutive = 0usize;
    while report.articles < plan.articles {
        rate.wait();
        report.requests += 1;
        let mut extracts = Extracts::new();
        let held = plan.held_out_every > 0 && (report.articles + 1) % plan.held_out_every == 0;
        trainer.hold_out(held);
        let outcome: Result<Streamed, Error> = stream(&url, &options, &mut |piece| {
            extracts.feed(piece, &mut |byte| trainer.byte(byte));
            Ok(())
        });
        match outcome {
            Ok(got) => {
                consecutive = 0;
                if !extracts.started() {
                    report.empty += 1;
                    println!("EMPTY|{}|{} bytes of reply, no extract", report.articles + 1, got.bytes);
                }
                report.articles += 1;
                if held {
                    report.held_articles += 1;
                }
                println!(
                    "ARTICLE|{}|{}|{} characters|{} bytes|{} contexts|{} ms",
                    report.articles,
                    if held { "held out" } else { "trained" },
                    extracts.chars(),
                    extracts.bytes(),
                    trainer.counter.contexts(),
                    got.elapsed.as_millis()
                );
                if plan.save_every > 0 && report.articles % plan.save_every == 0 {
                    trainer.counter.save(&plan.checkpoint).map_err(|e| format!("cannot save: {e}"))?;
                }
            }
            Err(e) => {
                consecutive += 1;
                report.failures += 1;
                println!("DROPPED|{} in a row|{e}", consecutive);
                if consecutive >= plan.max_failures {
                    println!("STOP|{consecutive} requests failed in a row; the checkpoint is what a later run continues from");
                    break;
                }
                // What the server asked for when it said, and a growing wait when it
                // did not: a 503 with `Retry-After: 5` is a five second wait and not a
                // guess, and a connection that died has no opinion to honour.
                let asked = match &e {
                    Error::Status { retry_after: Some(seconds), .. } => Duration::from_secs(*seconds),
                    _ => Duration::from_millis(500 * consecutive as u64),
                };
                rate.hold_off(asked.min(Duration::from_secs(60)));
            }
        }
    }
    trainer.counter.save(&plan.checkpoint).map_err(|e| format!("cannot save: {e}"))?;
    report.contexts = trainer.counter.contexts();
    report.refused = trainer.counter.refused();
    report.trained_bytes = trainer.trained_bytes;
    report.trained_chars = trainer.trained_chars;
    report.trained_bits = trainer.trained_bits;
    report.held_bytes = trainer.held_bytes;
    report.held_chars = trainer.held_chars;
    report.held_bits = trainer.held_bits;
    report.held_unigram = trainer.held_unigram;
    report.held_coarse = trainer.held_coarse;
    report.checkpoint_bytes = std::fs::metadata(&plan.checkpoint).map(|m| m.len()).unwrap_or(0);
    report.peak_kb = peak_kb();
    report.elapsed = started.elapsed();
    Ok(report)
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
mod tests_extracts {
    use crate::wiki::Extracts;

    fn read(json: &[u8], piece: usize) -> (String, u64, u64, bool) {
        let mut extracts = Extracts::new();
        let mut out: Vec<u8> = Vec::new();
        for part in json.chunks(piece.max(1)) {
            extracts.feed(part, &mut |byte| out.push(byte));
        }
        (String::from_utf8_lossy(&out).to_string(), extracts.bytes(), extracts.chars(), extracts.started())
    }

    /// The text is the field's value and nothing else, and where the network split
    /// the reply cannot change a byte of it: the same document read in pieces of
    /// one byte and in one piece has to give the same answer.
    #[test]
    fn the_answer_does_not_depend_on_where_the_reply_was_split() {
        let json = br#"{"batchcomplete":true,"query":{"pages":[{"pageid":7,"title":"x","extract":"line one\nline two \"quoted\" \\ and \u0645\u0631\u062d\u0628\u0627 end"}]}}"#;
        let (whole, _, _, started) = read(json, json.len());
        assert!(started, "the field is there");
        assert_eq!(whole, "line one\nline two \"quoted\" \\ and مرحبا end");
        for piece in [1usize, 2, 3, 5, 7, 11, 13, 64] {
            let (split, _, _, _) = read(json, piece);
            assert_eq!(split, whole, "the same answer in pieces of {piece}");
        }
    }

    /// A reply with no extract is said to have none, and does not pass for an empty
    /// article: the difference is a page the API had no text for and a page whose
    /// text was empty, and a run that cannot tell them reports the wrong one.
    #[test]
    fn a_reply_without_the_field_says_so() {
        let json = br#"{"error":{"code":"maxlag","info":"Waiting for a database server"}}"#;
        let (text, _, _, started) = read(json, 4);
        assert_eq!(text, "");
        assert!(!started, "there is no extract in this reply");
    }

    /// A field that is not a string is not a field with no text: the reader keeps
    /// looking instead of taking the next quote as the start of the value.
    #[test]
    fn a_null_field_is_not_an_article() {
        let json = br#"{"extract":null,"other":"text"}"#;
        let (text, _, _, started) = read(json, 3);
        assert_eq!(text, "");
        assert!(!started);
    }

    /// The escapes a Wikipedia reply actually carries, including the pair a
    /// character outside the basic plane arrives as.
    #[test]
    fn the_escapes_decode() {
        let json = br#"{"extract":"\u0627\u0644\u0642\u0627\u0647\u0631\u0629 \ud83d\ude00 \t"}"#;
        let (text, _, chars, _) = read(json, 5);
        assert_eq!(text, "القاهرة 😀 \t");
        assert_eq!(chars, 11, "nine letters, a space, an emoji and a tab: {text:?}");
    }
}

#[cfg(test)]
mod tests_run {
    use crate::wiki::{Extracts, Plan};
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A server that answers the first request with a body cut short of the length
    /// it promised, the second with a 503 that asks for a one second wait, and every
    /// one after that with a whole reply. It is what a run meets on a bad line, and
    /// it is a sibling of the loop's own code, not the same code.
    /// The listener is bound before the thread starts, so a test never races its own
    /// server: a connection refused because the thread had not reached `accept` yet
    /// is a failure the loop counts, and it would make the count say something about
    /// the test machine rather than about the loop.
    fn serve(listener: TcpListener, articles: usize) -> std::thread::JoinHandle<usize> {
        std::thread::spawn(move || {
            let mut served = 0usize;
            for request in 0.. {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut head = [0u8; 2048];
                let _ = stream.read(&mut head);
                let body = format!(
                    "{{\"query\":{{\"pages\":[{{\"pageid\":{request},\"title\":\"t\",\"extract\":\"article number {request} of the test server, with enough text to train on\"}}]}}}}"
                );
                match request {
                    0 => {
                        // The length says how long the body is and the socket closes
                        // early: the framing fails, which is a dropped connection.
                        let cut = body.len() / 2;
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            &body[..cut]
                        );
                        let _ = stream.write_all(reply.as_bytes());
                    }
                    1 => {
                        let reply = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(reply.as_bytes());
                    }
                    _ => {
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(reply.as_bytes());
                        served += 1;
                        if served >= articles {
                            break;
                        }
                    }
                }
                let _ = stream.flush();
            }
            served
        })
    }

    /// The loop against that server: the cut body and the 503 are both survived,
    /// the run goes on, and the articles after them are trained on. The rate is
    /// one millisecond so the test is about the loop and not about waiting.
    #[test]
    fn a_dropped_connection_is_not_the_end_of_the_run() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a port");
        let port = listener.local_addr().expect("an address").port();
        let server = serve(listener, 2);
        let plan = Plan {
            api: format!("http://127.0.0.1:{port}/api.php"),
            articles: 2,
            interval: std::time::Duration::from_millis(1),
            held_out_every: 8,
            save_every: 0,
            checkpoint: std::env::temp_dir()
                .join("rutrix-wiki-drop-test.ckpt")
                .to_string_lossy()
                .to_string(),
            max_failures: 4,
            deadline: std::time::Duration::from_secs(5),
            ..Plan::default()
        };
        let _ = std::fs::remove_file(&plan.checkpoint);
        let report = crate::wiki::run(&plan).expect("the run finishes");
        assert_eq!(report.articles, 2, "two articles were read after the failures");
        assert_eq!(report.failures, 2, "the cut body and the 503 are both counted");
        assert!(report.trained_chars > 50, "the text arrived: {}", report.trained_chars);
        assert!(report.contexts > 0, "and it was counted");
        let _ = std::fs::remove_file(&plan.checkpoint);
        let _ = server.join();
    }

    /// A run that stops leaves a checkpoint, and the run after it starts from that
    /// checkpoint instead of from nothing.
    #[test]
    fn a_run_resumes_from_its_checkpoint() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a port");
        let port = listener.local_addr().expect("an address").port();
        let server = serve(listener, 2);
        let plan = Plan {
            api: format!("http://127.0.0.1:{port}/api.php"),
            articles: 1,
            interval: std::time::Duration::from_millis(1),
            save_every: 1,
            checkpoint: std::env::temp_dir()
                .join("rutrix-wiki-resume-test.ckpt")
                .to_string_lossy()
                .to_string(),
            max_failures: 4,
            deadline: std::time::Duration::from_secs(5),
            ..Plan::default()
        };
        let _ = std::fs::remove_file(&plan.checkpoint);
        let first = crate::wiki::run(&plan).expect("the first run finishes");
        let counted = first.trained_bytes;
        assert!(counted > 0);
        let second = crate::wiki::run(&plan).expect("the second run finishes");
        assert_eq!(second.resumed_at, counted, "the second run starts where the first stopped");
        assert!(second.contexts > 0);
        let _ = std::fs::remove_file(&plan.checkpoint);
        let _ = server.join();
    }

    /// The extract reader and the plan are the two halves a run is built from, and
    /// the URL a plan builds names the language it was given.
    #[test]
    fn the_endpoint_names_the_language() {
        let plan = Plan { language: "en".to_string(), ..Plan::default() };
        let url = crate::wiki::endpoint(&plan);
        assert!(url.starts_with("https://en.wikipedia.org/w/api.php?"), "{url}");
        assert!(url.contains("explaintext=1"), "{url}");
        assert!(url.contains("maxlag=5"), "{url}");
        let mut extracts = Extracts::new();
        extracts.feed(b"{\"extract\":\"x\"}", &mut |_| {});
        assert!(extracts.started());
    }
}
