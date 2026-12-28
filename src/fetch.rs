//! One request, with the reply's head kept and its body handed on.
//!
//! `sigha-net` has a `fetch` that answers with a url and the bytes, and a `stream`
//! that hands the body on but drops the head. A crawler needs both halves: the
//! head says what the bytes are (the content type, the charset, whether they are
//! compressed), and the body is what the model reads. This module is the request
//! written on the transport's own public pieces - the resolver, the socket, the
//! handshake, the request writer and the head reader - so nothing of the protocol
//! is written twice, and the one thing added is what a reader needs: the headers
//! and the coding.
//!
//! gzip is here because the web sends it whether or not it was asked for. The
//! request asks for it when the caller wants it, and a reply that arrives gzipped
//! is inflated before it reaches the caller; the inflate is `sigha-compress`, the
//! DEFLATE in this family of repositories, and the container around it is parsed
//! here. An inflated body is handed on in one piece rather than as it arrived,
//! because the decoder needs the stream: that is the one place this module holds a
//! whole body, and it is bounded by the same byte cap as every other reply.

use std::time::{Duration, Instant};

use sigha_net::crypto::tls;
use sigha_net::tcp::{Buf, Buffered, Conn, Deadline};
use sigha_net::url::{Scheme, Url};
use sigha_net::{Error, dns, http};

/// What a request is allowed to do.
#[derive(Clone, Debug)]
pub struct Options {
    pub deadline: Duration,
    pub max_bytes: u64,
    pub max_redirects: u8,
    /// The client's User-Agent. The web asks who is calling, and a client that does
    /// not say is a client that gets refused.
    pub agent: String,
    /// Whether to accept a gzip reply. Off means `identity` is asked for and a
    /// gzipped reply is refused by name, which is what the transport does on its own.
    pub gzip: bool,
    /// Whether the body is wanted at all, asked once the head is in hand.
    ///
    /// This is the difference between a crawler and a downloader: a page that is a
    /// PDF is a page whose bytes must not reach a reader that strips HTML, and the
    /// media type that says so is in the head, before a byte of the body is read. A
    /// body that is not wanted is never read, so the socket is closed with the reply
    /// unread and the caller reports the page as skipped.
    pub want: fn(&Reply) -> bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            deadline: Duration::from_secs(30),
            max_bytes: 8 << 20,
            max_redirects: 8,
            agent: "sigha-rutrix/0.1 (https://github.com/AhmedMesem/rutrix; a training crawler)".to_string(),
            gzip: true,
            want: |_| true,
        }
    }
}

/// The reply: everything but the body, which went to the sink.
#[derive(Clone, Debug)]
pub struct Reply {
    pub status: u16,
    pub reason: String,
    pub url: Url,
    pub redirects: Vec<Url>,
    pub headers: Vec<(String, String)>,
    /// Bytes as they came off the connection, before any decoding.
    pub bytes: u64,
    /// Bytes handed to the sink, after decoding.
    pub delivered: u64,
    pub elapsed: Duration,
}

impl Reply {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, value)| value.as_str())
    }

    /// The media type without its parameters: `text/html` out of
    /// `text/html; charset=utf-8`.
    pub fn media_type(&self) -> String {
        let raw = self.header("content-type").unwrap_or("");
        raw.split(';').next().unwrap_or("").trim().to_ascii_lowercase()
    }

    /// The charset the head names, if it names one.
    pub fn charset(&self) -> Option<String> {
        let raw = self.header("content-type")?;
        for part in raw.split(';').skip(1) {
            let part = part.trim();
            let Some((name, value)) = part.split_once('=') else { continue };
            if name.trim().eq_ignore_ascii_case("charset") {
                return Some(value.trim().trim_matches('"').to_ascii_lowercase());
            }
        }
        None
    }
}

/// One GET, following redirects, handing the body to `sink`.
pub fn get(raw: &str, opts: &Options, sink: &mut dyn FnMut(&[u8]) -> Result<(), Error>) -> Result<Reply, Error> {
    let started = Instant::now();
    let deadline = Deadline::new(opts.deadline);
    let mut reply = follow(raw, opts.max_redirects, |url| once(url, opts, &deadline, sink))?;
    reply.elapsed = started.elapsed();
    Ok(reply)
}

/// The redirect chain, walked: the reply that ended it, carrying the addresses it went
/// through on the way.
///
/// The chain is the reply's, and it used to be the loop's local: `Reply::redirects` was
/// declared, documented as the chain, and never written to, so every reply said it had gone
/// nowhere. The walk is a function of its own so the chain can be checked without a socket.
fn follow(
    raw: &str,
    max_redirects: u8,
    mut once: impl FnMut(&Url) -> Result<(Reply, Option<String>), Error>,
) -> Result<Reply, Error> {
    let mut url = Url::parse(raw)?;
    let mut redirects: Vec<Url> = Vec::new();
    loop {
        let (mut reply, location) = once(&url)?;
        let Some(location) = location else {
            reply.redirects = redirects;
            return Ok(reply);
        };
        if redirects.len() >= max_redirects as usize {
            return Err(Error::Redirect {
                detail: format!("more than {max_redirects} redirects in a row, the last one from {url}"),
            });
        }
        let next = Url::resolve(&url, &location)?;
        redirects.push(url);
        url = next;
    }
}

/// One request and its reply. The second half of the answer is the `Location` of a
/// redirect, which is the caller's to follow and not this function's.
fn once(
    url: &Url,
    opts: &Options,
    deadline: &Deadline,
    sink: &mut dyn FnMut(&[u8]) -> Result<(), Error>,
) -> Result<(Reply, Option<String>), Error> {
    let ips = dns::resolve(&url.host, deadline)?;
    let addrs: Vec<std::net::SocketAddr> = ips.iter().map(|ip| std::net::SocketAddr::new(*ip, url.port)).collect();
    let conn = Conn::open(&addrs, *deadline)?;
    let mut extra: Vec<(&str, String)> = Vec::new();
    extra.push(("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1".to_string()));
    if opts.gzip {
        extra.push(("Accept-Encoding", "gzip".to_string()));
    } else {
        extra.push(("Accept-Encoding", "identity".to_string()));
    }
    if url.scheme == Scheme::Https {
        let mut inner = Buffered::new(conn);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let handshaken = tls::connect(&mut inner, &url.host, now)?;
        let mut stream = Buf::new(tls::Secure::new(&mut inner, &handshaken.session));
        let answer = exchange(&mut stream, url, opts, &extra, sink)?;
        stream.inner_mut().close()?;
        return Ok(answer);
    }
    let mut stream = Buffered::new(conn);
    exchange(&mut stream, url, opts, &extra, sink)
}

/// The request, written here because one header has to be.
///
/// The transport's own writer sends `Accept-Encoding: identity` and nothing can
/// remove it, so a caller that asks for gzip through it sends the header twice and a
/// server reads the first one. The rest of the request is the same shape, and the
/// target and the host come from the same two functions the transport's writer uses,
/// so the line on the wire is the line it would have written.
fn send_request<S: sigha_net::tcp::Stream>(
    conn: &mut Buf<S>,
    url: &Url,
    extra: &[(&str, String)],
    agent: &str,
) -> Result<(), Error> {
    let mut request = String::with_capacity(256);
    request.push_str("GET ");
    request.push_str(&url.request_target());
    request.push_str(" HTTP/1.1\r\nHost: ");
    request.push_str(&url.host_header());
    request.push_str("\r\nUser-Agent: ");
    request.push_str(agent);
    request.push_str("\r\nConnection: close\r\n");
    for (name, value) in extra {
        if name.bytes().any(|b| b == b'\r' || b == b'\n' || b == b':')
            || value.bytes().any(|b| b == b'\r' || b == b'\n')
        {
            return Err(Error::Protocol { at: "the request", detail: format!("a header cannot be written as {name:?}") });
        }
        request.push_str(name);
        request.push_str(": ");
        request.push_str(value);
        request.push_str("\r\n");
    }
    if agent.bytes().any(|b| b == b'\r' || b == b'\n') {
        return Err(Error::Protocol { at: "the request", detail: "the user agent carries a line break".into() });
    }
    request.push_str("\r\n");
    conn.write_all(request.as_bytes())
}

fn exchange<S: sigha_net::tcp::Stream>(
    conn: &mut Buf<S>,
    url: &Url,
    opts: &Options,
    extra: &[(&str, String)],
    sink: &mut dyn FnMut(&[u8]) -> Result<(), Error>,
) -> Result<(Reply, Option<String>), Error> {
    send_request(conn, url, extra, &opts.agent)?;
    let head = http::read_head(conn)?;
    let mut reply = Reply {
        status: head.status,
        reason: head.reason.clone(),
        url: url.clone(),
        redirects: Vec::new(),
        headers: head.headers.clone(),
        bytes: 0,
        delivered: 0,
        elapsed: Duration::ZERO,
    };
    if matches!(head.status, 301 | 302 | 303 | 307 | 308) {
        let Some(location) = head.get("location") else {
            return Err(Error::Redirect { detail: format!("a {} reply carries no location", head.status) });
        };
        return Ok((reply, Some(location.to_string())));
    }
    if !(200..300).contains(&head.status) {
        // A 404 and a 500 are answers, not transport failures: the caller reports
        // them as pages it skipped and why, so they come back as a reply and not as
        // an error. Nothing is read from the body.
        return Ok((reply, None));
    }
    let gzipped = head
        .get("content-encoding")
        .map(|value| value.split(',').any(|coding| coding.trim().eq_ignore_ascii_case("gzip")))
        .unwrap_or(false);
    if gzipped && !opts.gzip {
        return Err(Error::Coding { detail: "the reply is gzipped and this request asked for identity".into() });
    }
    if !(opts.want)(&reply) {
        return Ok((reply, None));
    }
    if gzipped {
        // The decoder wants the stream, so this is the one body kept whole. It is
        // capped like every other reply, and the inflate is capped again, so a zip
        // bomb is refused rather than expanded.
        let mut compressed: Vec<u8> = Vec::new();
        http::read_body(conn, &head, opts.max_bytes, &mut compressed)?;
        reply.bytes = compressed.len() as u64;
        let plain = gunzip(&compressed, opts.max_bytes)?;
        reply.delivered = plain.len() as u64;
        sink(&plain)?;
        return Ok((reply, None));
    }
    let mut bytes = 0u64;
    http::read_body_stream(conn, &head, opts.max_bytes, &mut |piece| {
        bytes += piece.len() as u64;
        sink(piece)
    })?;
    reply.bytes = bytes;
    reply.delivered = bytes;
    Ok((reply, None))
}

/// The gzip container around a DEFLATE stream: a header that may carry a name and a
/// comment, the deflate data, and a trailer with the checksum of what came out.
///
/// The checksum is checked, not dropped: a body that inflates to the wrong bytes is
/// worse than one that fails, because it trains the model on nothing anybody wrote.
pub fn gunzip(data: &[u8], cap: u64) -> Result<Vec<u8>, Error> {
    let bad = |why: &str| Error::Coding { detail: format!("gzip: {why}") };
    if data.len() < 18 {
        return Err(bad("shorter than a header and a trailer"));
    }
    if data.get(..2) != Some(&[0x1f, 0x8b]) {
        return Err(bad("not a gzip stream"));
    }
    let method = *data.get(2).ok_or_else(|| bad("no method"))?;
    if method != 8 {
        return Err(bad("the method is not deflate"));
    }
    let flags = Flags(*data.get(3).ok_or_else(|| bad("no flags"))?);
    let mut at = 10usize;
    if flags.has(Flags::FEXTRA) {
        // FEXTRA: a little-endian length, then that many bytes.
        let low = *data.get(at).ok_or_else(|| bad("no extra length"))?;
        let high = *data.get(at + 1).ok_or_else(|| bad("no extra length"))?;
        at += 2 + u16::from_le_bytes([low, high]) as usize;
    }
    for (bit, what) in [(Flags::FNAME, "a name that never ends"), (Flags::FCOMMENT, "a comment that never ends")] {
        // A zero-terminated string each, and the terminator is the whole of the bound: a
        // stream that ends before it is a stream whose header has no end.
        if !flags.has(bit) {
            continue;
        }
        while *data.get(at).ok_or_else(|| bad(what))? != 0 {
            at += 1;
        }
        at += 1;
    }
    if flags.has(Flags::FHCRC) {
        at += 2;
    }
    // The trailer is eight bytes, so a stream with fewer than that left has no body and no
    // checksum, whatever its header said. This was `body.len() - 8` on a slice that could be
    // shorter: a subtraction that wraps in a release build and panics in a test one.
    let body = data.get(at..).filter(|body| body.len() >= 8).ok_or_else(|| bad("no trailer"))?;
    let (plain, trailer) = body.split_at(body.len() - 8);
    let limit = usize::try_from(cap.min(256 << 20)).unwrap_or(256 << 20);
    let out = sigha_compress::deflate::inflate::inflate_limited(plain, Some(limit))
        .map_err(|e| bad(e.message()))?;
    let want = u32::from_le_bytes(
        trailer.get(..4).and_then(|four| four.try_into().ok()).ok_or_else(|| bad("no checksum"))?,
    );
    let got = sigha_compress::deflate::crc::crc32(&out);
    if want != got {
        return Err(bad("the checksum does not match what it decoded to"));
    }
    Ok(out)
}

/// The gzip header's flags, as the format numbers them.
///
/// Only the four fields this reader has to walk past are named. FTEXT and the reserved bits
/// change nothing about where the body starts, so they are not read at all, and a bit that is
/// not named here is a bit the header may set and the reader may ignore.
#[derive(Clone, Copy)]
struct Flags(u8);

impl Flags {
    const FHCRC: u8 = 0x02;
    const FEXTRA: u8 = 0x04;
    const FNAME: u8 = 0x08;
    const FCOMMENT: u8 = 0x10;

    fn has(self, bit: u8) -> bool {
        self.0 & bit != 0
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use sigha_net::url::Url;

    use crate::fetch::{Reply, follow, gunzip};

    /// A reply with nothing in it but what the chain reads: the status and the address.
    fn answer(url: &Url, status: u16) -> Reply {
        Reply {
            status,
            reason: String::new(),
            url: url.clone(),
            redirects: Vec::new(),
            headers: Vec::new(),
            bytes: 0,
            delivered: 0,
            elapsed: Duration::ZERO,
        }
    }

    /// The chain a reply went through is part of the reply: a caller that reports a page
    /// has to be able to say where it was asked for and where it was answered.
    #[test]
    fn the_redirects_a_reply_went_through_are_kept() {
        let mut step = |url: &Url| {
            Ok(match url.path.as_str() {
                "/a" => (answer(url, 302), Some("/b".to_string())),
                "/b" => (answer(url, 301), Some("https://example.org/c".to_string())),
                _ => (answer(url, 200), None),
            })
        };
        let reply = follow("https://example.org/a", 8, &mut step).expect("the chain ends");
        assert_eq!(reply.status, 200);
        assert_eq!(reply.url.path, "/c");
        let walked: Vec<&str> = reply.redirects.iter().map(|url| url.path.as_str()).collect();
        assert_eq!(walked, ["/a", "/b"]);
    }

    /// A chain that never ends is refused at the limit it was given, not followed.
    #[test]
    fn a_chain_past_the_limit_is_refused() {
        let mut step = |url: &Url| Ok((answer(url, 302), Some("/again".to_string())));
        let error = follow("https://example.org/a", 2, &mut step).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("more than 2 redirects"), "{error}");
    }

    /// A gzip stream this module can check itself: the encoder in `sigha-compress`
    /// writes the DEFLATE, and the container is written here, so the check is of the
    /// reader and not of the writer agreeing with itself.
    fn wrap(payload: &[u8]) -> Vec<u8> {
        let deflated = sigha_compress::deflate::deflate::deflate(payload);
        let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
        out.extend_from_slice(&deflated);
        out.extend_from_slice(&sigha_compress::deflate::crc::crc32(payload).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out
    }

    #[test]
    fn a_gzip_body_comes_back_as_the_bytes_that_went_in() {
        let text = b"<html><body>the page, with a tag or two</body></html>";
        let wrapped = wrap(text);
        let out = gunzip(&wrapped, 1 << 20).expect("it inflates");
        assert_eq!(out, text);
    }

    /// A name in the header is a length the reader has to walk, and a reader that
    /// takes the first zero for the end of the header reads the name as data.
    #[test]
    fn a_header_with_a_name_is_walked_past() {
        let text = b"page";
        let deflated = sigha_compress::deflate::deflate::deflate(text);
        let mut out = vec![0x1f, 0x8b, 8, 0x08, 0, 0, 0, 0, 0, 255];
        out.extend_from_slice(b"page.html\0");
        out.extend_from_slice(&deflated);
        out.extend_from_slice(&sigha_compress::deflate::crc::crc32(text).to_le_bytes());
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        assert_eq!(gunzip(&out, 1 << 20).expect("it inflates"), text);
    }

    /// The checksum is the point: bytes that inflate but do not check are refused.
    #[test]
    fn a_body_that_inflates_to_the_wrong_bytes_is_refused() {
        let mut wrapped = wrap(b"the page");
        let last = wrapped.len() - 5;
        wrapped[last] ^= 0xff;
        let error = gunzip(&wrapped, 1 << 20).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("checksum"), "{error}");
    }

    /// A header field that runs to the end of the stream leaves no body and no trailer:
    /// the answer is an error, not an index past the end of what arrived.
    #[test]
    fn a_header_field_that_ends_early_is_refused() {
        // the header, FEXTRA set, a zero length, and nothing after it: eighteen bytes,
        // which is a header and a trailer's worth and not a body's
        let stream = [0x1f, 0x8b, 8, 0x04, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0];
        let error = gunzip(&stream, 1 << 20).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("trailer"), "{error}");
    }

    /// The same for a name: the field is walked past, and what is left is shorter than
    /// the trailer the stream promises.
    #[test]
    fn a_name_that_leaves_no_trailer_is_refused() {
        let mut stream = vec![0x1f, 0x8b, 8, 0x08, 0, 0, 0, 0, 0, 255];
        stream.extend_from_slice(b"page\0");
        stream.extend_from_slice(&[0, 0, 0]);
        let error = gunzip(&stream, 1 << 20).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("trailer"), "{error}");
    }

    /// Not a gzip stream at all is named as such, not decoded into rubbish.
    #[test]
    fn plain_bytes_are_refused_by_name() {
        let error = gunzip(b"<!doctype html><html>", 1 << 20).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("gzip"), "{error}");
    }
}
