//! A page read as text and as links, in one pass, as its bytes arrive.
//!
//! This is not an HTML parser and does not try to be one: a parser builds a tree,
//! and the model reads a stream. What it needs from the page is the words and the
//! addresses to go to next, and both come out of the same walk over the bytes.
//!
//! Two rules hold across the walk, and both exist because a page is not delivered
//! in one piece. The state is carried between calls, so where the network split the
//! reply cannot change a byte of the answer: a tag, an entity and a link all survive
//! being cut in half. And a thing that is not text is not handed on as text: the
//! inside of `script` and `style`, a comment, and the tag itself are dropped, while
//! a tag that ends a block becomes a space, so two words that were apart on the page
//! stay apart in the stream.

/// What one page gave: the text went to a sink as it was found, and the links are
/// collected here because the crawl needs all of them before it chooses one.
#[derive(Default)]
pub struct Page {
    /// The addresses `a href` named, in the order the page gave them, unresolved.
    pub links: Vec<String>,
    /// The charset the page declares for itself in a `meta`, if it does.
    pub charset: Option<String>,
    /// Bytes of text handed to the sink, and characters, so a run can say what it read.
    pub bytes: u64,
    pub chars: u64,
    /// Tags seen, which is the cheapest way to say "this was a page and not a blob".
    pub tags: u64,
    /// Whether the walk ended inside a tag: a page cut in the middle of one is a page
    /// whose tail was dropped, and the run says so rather than pretending.
    pub unfinished: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Text,
    /// Inside a tag, before its name.
    TagOpen,
    /// The tag's name.
    Name,
    /// Inside a tag, past its name: attributes, quoted values and the closing `>`.
    Inside,
    /// Inside an attribute value, with the quote that opened it.
    Quoted(u8),
    /// `<!` has been read: a comment if two dashes follow it, a declaration otherwise.
    Bang { dashes: u8 },
    /// A comment, with the last three bytes and whether anything has been read yet: `<!-->` closes
    /// a comment before it holds anything, and `-->` closes one that does.
    Comment { tail: [u8; 3], empty: bool },
    /// A doctype or another declaration: skipped to `>`.
    Skip,
    /// The body of a script or a style element, skipped to its closing tag.
    Raw,
    /// An entity, with what has been collected and whether it is a numeric one.
    Entity { buffer: [u8; 12], len: usize, numeric: bool },
}

pub struct Reader {
    state: State,
    /// The tag name being read, lowercased, so `script` is recognised whatever case
    /// the page writes it in.
    name: Vec<u8>,
    /// The raw element being skipped, `script` or `style`.
    raw: Vec<u8>,
    /// The attribute name being read, for `href` and `charset`.
    attribute: Vec<u8>,
    /// Whether the last byte was part of an attribute's name: a name is read letter
    /// by letter and only starts over when something else comes between them.
    naming: bool,
    /// The attribute value being read.
    value: Vec<u8>,
    /// Whether the tag being read is a closing one.
    closing: bool,
    /// The last byte of text handed on, so runs of whitespace collapse to one space.
    last: u8,
    page: Page,
}

impl Default for Reader {
    fn default() -> Reader {
        Reader::new()
    }
}

impl Reader {
    pub fn new() -> Reader {
        Reader {
            state: State::Text,
            name: Vec::new(),
            raw: Vec::new(),
            attribute: Vec::new(),
            naming: false,
            value: Vec::new(),
            closing: false,
            last: b' ',
            page: Page::default(),
        }
    }

    /// The page as far as it has been read.
    pub fn page(&self) -> &Page {
        &self.page
    }

    pub fn into_page(self) -> Page {
        self.page
    }

    /// Walk a piece of the page, handing text to `out` as it is found.
    pub fn feed(&mut self, piece: &[u8], out: &mut impl FnMut(u8)) {
        for byte in piece.iter().copied() {
            self.step(byte, out);
        }
    }

    fn step(&mut self, byte: u8, out: &mut impl FnMut(u8)) {
        match self.state {
            State::Text => {
                if byte == b'<' {
                    self.state = State::TagOpen;
                    self.name.clear();
                    self.closing = false;
                    self.attribute.clear();
                    self.value.clear();
                    return;
                }
                if byte == b'&' {
                    self.state = State::Entity { buffer: [0; 12], len: 0, numeric: false };
                    return;
                }
                self.text(byte, out);
            }
            State::TagOpen => match byte {
                b'!' => {
                    // A comment or a doctype: neither carries a word the model should read, but
                    // they do not end at the same place. `--` after the `!` is a comment and ends
                    // at `-->`; anything else is a declaration and ends at `>`.
                    self.state = State::Bang { dashes: 0 };
                }
                b'/' => {
                    self.closing = true;
                    self.state = State::Name;
                }
                b if b.is_ascii_alphabetic() => {
                    self.name.push(b.to_ascii_lowercase());
                    self.state = State::Name;
                }
                b'>' => {
                    self.block(out);
                    self.state = State::Text;
                }
                _ => {
                    // `<3`, `< `: not a tag. The `<` is text and the byte follows it.
                    self.text(b'<', out);
                    self.text(byte, out);
                    self.state = State::Text;
                }
            },
            State::Name => match byte {
                b if b.is_ascii_alphanumeric() || b == b'-' || b == b':' => self.name.push(b.to_ascii_lowercase()),
                b'>' => self.close_tag(out),
                _ => {
                    // The name ended and the attributes begin.
                    self.page.tags += 1;
                    if !self.closing && (self.name.as_slice() == b"script" || self.name.as_slice() == b"style") {
                        self.raw.clear();
                        self.raw.extend_from_slice(&self.name);
                        self.state = State::Raw;
                        return;
                    }
                    if self.closing {
                        self.block(out);
                    }
                    self.state = State::Inside;
                }
            },
            State::Inside => match byte {
                b'>' => self.close_tag(out),
                b'"' | b'\'' => {
                    self.value.clear();
                    self.state = State::Quoted(byte);
                }
                b if b.is_ascii_alphabetic() => {
                    if !self.naming {
                        self.attribute.clear();
                        self.naming = true;
                    }
                    self.attribute.push(b.to_ascii_lowercase());
                }
                _ => self.naming = false,
            },
            State::Quoted(quote) => {
                self.naming = false;
                if byte == quote {
                    self.attribute_done();
                    self.state = State::Inside;
                } else {
                    self.value.push(byte);
                }
            }
            State::Bang { dashes } => {
                if byte == b'-' {
                    if dashes == 0 {
                        self.state = State::Bang { dashes: 1 };
                    } else {
                        self.state = State::Comment { tail: [0; 3], empty: true };
                    }
                } else {
                    self.state = State::Skip;
                    self.step(byte, out);
                }
            }
            State::Comment { tail, empty } => {
                // `-->` ends a comment, and so does `--!>`. A `>` inside one is text of the
                // comment, not the end of it: ending at the first `>` put the rest of the comment
                // into the page as words nobody wrote.
                let next = [tail[1], tail[2], byte];
                if next == *b"-->" || next == *b"-!>" || (empty && byte == b'>') {
                    self.state = State::Text;
                } else {
                    self.state = State::Comment { tail: next, empty: false };
                }
            }
            State::Skip => {
                if byte == b'>' {
                    self.state = State::Text;
                }
            }
            State::Raw => {
                // The closing tag is the only thing that ends it, and it can arrive a
                // byte at a time: the last eight bytes are kept and compared. The comparison
                // ignores ASCII case, because a page writes `</SCRIPT` as readily as `</script`
                // and a close tag this reader does not recognise leaves it inside the element,
                // where every word after the script is dropped as script text.
                self.raw.push(byte);
                let tail = self.raw.len().saturating_sub(9);
                let end = self.raw.get(tail..).unwrap_or(&[]);
                if ends_with_ascii_case(end, b"</script") || ends_with_ascii_case(end, b"</style") {
                    self.state = State::Skip;
                    self.block(out);
                }
                if self.raw.len() > 4096 {
                    // A `<script` that never closes would otherwise hold the run's
                    // memory and never read a word. Keep the tail, drop the rest.
                    let keep = self.raw.len().saturating_sub(16);
                    self.raw.drain(..keep);
                }
            }
            State::Entity { mut buffer, mut len, mut numeric } => {
                let keep = byte != b';' && len < buffer.len() && (byte.is_ascii_alphanumeric() || byte == b'#');
                if keep {
                    if len == 0 && byte == b'#' {
                        numeric = true;
                    }
                    if let Some(slot) = buffer.get_mut(len) {
                        *slot = byte;
                    }
                    len += 1;
                    self.state = State::Entity { buffer, len, numeric };
                    return;
                }
                let text = buffer.get(..len).unwrap_or(&[]);
                self.state = State::Text;
                if byte != b';' {
                    // No semicolon: the entity was not one, and the bytes are text.
                    self.text(b'&', out);
                    for byte in text.iter().copied() {
                        self.text(byte, out);
                    }
                    self.step(byte, out);
                    return;
                }
                match decode_entity(text, numeric) {
                    Some(decoded) => {
                        for byte in decoded.as_bytes().iter().copied() {
                            self.text(byte, out);
                        }
                    }
                    None => {
                        self.text(b'&', out);
                        for byte in text.iter().copied() {
                            self.text(byte, out);
                        }
                        self.text(b';', out);
                    }
                }
            }
        }
    }

    fn close_tag(&mut self, out: &mut impl FnMut(u8)) {
        self.page.tags += 1;
        if !self.closing && (self.name.as_slice() == b"script" || self.name.as_slice() == b"style") {
            // `<script>` with no attribute at all: the name ends at the `>` and the
            // body still has to be skipped.
            self.raw.clear();
            self.raw.extend_from_slice(&self.name);
            self.state = State::Raw;
            return;
        }
        if self.closing {
            self.block(out);
        }
        self.state = State::Text;
    }

    /// An attribute's value, once its quote closed.
    fn attribute_done(&mut self) {
        let name = self.attribute.as_slice();
        if name == b"href"
            && self.name.as_slice() == b"a"
            && !self.closing
            && let Ok(text) = std::str::from_utf8(&self.value)
        {
            // An address carries its own escapes: `&amp;` in a query is a `&`, and a
            // crawler that keeps it asks the server for a page that does not exist.
            let text = decode_entities(text).trim().to_string();
            if !text.is_empty() && self.page.links.len() < 2000 {
                self.page.links.push(text);
            }
        }
        if name == b"charset"
            && self.page.charset.is_none()
            && let Ok(text) = std::str::from_utf8(&self.value)
        {
            self.page.charset = Some(text.trim().to_ascii_lowercase());
        }
        self.attribute.clear();
        self.value.clear();
    }

    /// A block ends: the next word does not run into this one.
    fn block(&mut self, out: &mut impl FnMut(u8)) {
        if self.last != b' ' {
            self.text(b' ', out);
        }
    }

    /// One byte of text, with runs of whitespace collapsed to one space.
    fn text(&mut self, byte: u8, out: &mut impl FnMut(u8)) {
        let byte = if byte == b'\n' || byte == b'\r' || byte == b'\t' || byte == 0x0b || byte == 0x0c {
            b' '
        } else {
            byte
        };
        if byte == b' ' && self.last == b' ' {
            return;
        }
        self.last = byte;
        self.page.bytes += 1;
        if byte & 0b1100_0000 != 0b1000_0000 {
            self.page.chars += 1;
        }
        out(byte);
    }

    /// Whether the walk ended in the middle of a tag, which is a page whose tail was
    /// dropped rather than read.
    pub fn mid_tag(&self) -> bool {
        !matches!(self.state, State::Text | State::Raw)
    }
}

/// Every entity in a string decoded, which is what an address needs before it is
/// asked for.
/// Whether `haystack` ends with `needle`, ignoring ASCII case.
fn ends_with_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len() && haystack[haystack.len() - needle.len()..].eq_ignore_ascii_case(needle)
}

fn decode_entities(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut at = 0usize;
    while at < bytes.len() {
        let Some(rest) = bytes.get(at..) else { break };
        if rest.first() == Some(&b'&')
            && let Some(end) = rest.iter().take(12).position(|b| *b == b';')
        {
            let name = rest.get(1..end).unwrap_or(&[]);
            let numeric = name.first() == Some(&b'#');
            if let Some(decoded) = decode_entity(name, numeric) {
                out.push_str(&decoded);
                at += end + 1;
                continue;
            }
        }
        let Some(character) = text.get(at..).and_then(|rest| rest.chars().next()) else { break };
        out.push(character);
        at += character.len_utf8();
    }
    out
}

/// The named entities a page carries in its prose, and the numeric form of any of
/// them. `None` means the bytes were not an entity, and the caller writes them out
/// as they came.
fn decode_entity(text: &[u8], numeric: bool) -> Option<String> {
    if numeric {
        let rest = text.strip_prefix(b"#")?;
        let value = if let Some(hex) = rest.strip_prefix(b"x").or_else(|| rest.strip_prefix(b"X")) {
            u32::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?
        } else {
            std::str::from_utf8(rest).ok()?.parse::<u32>().ok()?
        };
        // The format's numeric character reference end state: zero, a surrogate and anything past
        // the last code point are not characters, and the answer to each is the replacement
        // character. Zero is the one that reaches the corpus: `&#0;` was handed on as a NUL byte,
        // which is a symbol no page wrote and no model should be counting.
        let character = match value {
            0 | 0xD800..=0xDFFF | 0x110000.. => '\u{FFFD}',
            _ => char::from_u32(value).unwrap_or('\u{FFFD}'),
        };
        return Some(character.to_string());
    }
    let name = std::str::from_utf8(text).ok()?;
    let character = match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => ' ',
        "ndash" => '–',
        "mdash" => '—',
        "hellip" => '…',
        "rsquo" => '’',
        "lsquo" => '‘',
        "ldquo" => '“',
        "rdquo" => '”',
        "laquo" => '«',
        "raquo" => '»',
        "copy" => '©',
        "middot" => '·',
        "bull" => '•',
        "deg" => '°',
        "times" => '×',
        _ => return None,
    };
    Some(character.to_string())
}

#[cfg(test)]
mod tests {
    use crate::html::Reader;

    fn read(page: &[u8], piece: usize) -> (String, Vec<String>, u64) {
        let mut reader = Reader::new();
        let mut out: Vec<u8> = Vec::new();
        for part in page.chunks(piece.max(1)) {
            reader.feed(part, &mut |byte| out.push(byte));
        }
        let tags = reader.page().tags;
        let links = reader.page().links.clone();
        (String::from_utf8_lossy(&out).trim().to_string(), links, tags)
    }

    /// The words of a page are the words, and where the network split the reply does
    /// not change one of them.
    #[test]
    fn the_text_is_the_text_however_the_page_was_split() {
        let page = br#"<html><head><title>a title</title><style>p{color:red}</style></head>
            <body><h1>First</h1><p>One <b>bold</b> word, then&nbsp;another.</p>
            <script>var x = "<p>not text</p>";</script><p>Last &amp; final</p></body></html>"#;
        let (whole, _, tags) = read(page, page.len());
        assert!(tags > 8, "the page has tags: {tags}");
        assert!(whole.contains("First"), "{whole}");
        assert!(whole.contains("One bold word, then another."), "{whole}");
        assert!(whole.contains("Last & final"), "{whole}");
        assert!(!whole.contains("color:red"), "the style is not text: {whole}");
        assert!(!whole.contains("not text"), "the script is not text: {whole}");
        assert!(!whole.contains('<'), "no tag survives: {whole}");
        for piece in [1usize, 2, 3, 5, 7, 11, 64] {
            let (split, _, _) = read(page, piece);
            assert_eq!(split, whole, "the same text in pieces of {piece}");
        }
    }

    /// A link is an address the page named, and only an `a href` is a link.
    #[test]
    fn the_links_are_the_hrefs_and_nothing_else() {
        let page = br#"<a href="/one">1</a><a class="x" href='two.html'>2</a><link rel="x" href="no.html"><img src="no.png">"#;
        let (_, links, _) = read(page, 4);
        assert_eq!(links, vec!["/one".to_string(), "two.html".to_string()]);
    }

    /// An address carries escapes of its own: `&amp;` in a query is a `&`, and a
    /// crawler that keeps it asks for a page that does not exist.
    #[test]
    fn an_address_is_decoded_before_it_is_followed() {
        let page = br#"<a href="/w/index.php?title=X&amp;action=raw">x</a>"#;
        let (_, links, _) = read(page, 6);
        assert_eq!(links, vec!["/w/index.php?title=X&action=raw".to_string()]);
    }

    /// An entity that is not an entity is the bytes it came as, and a numeric one is
    /// the character it names.
    #[test]
    fn entities_decode_and_their_absence_does_not() {
        let (text, _, _) = read(b"a &amp; b &#65; c &#x62; d &notanentity; e & f", 3);
        assert_eq!(text, "a & b A c b d &notanentity; e & f");
    }

    /// The charset a page declares is read, because the head does not always say it.
    #[test]
    fn a_meta_charset_is_found() {
        let (_, _, _) = read(br#"<meta charset="windows-1256"><p>x</p>"#, 5);
        let mut reader = Reader::new();
        let mut sink = 0usize;
        reader.feed(br#"<meta charset="windows-1256"><p>x</p>"#, &mut |_| sink += 1);
        assert_eq!(reader.page().charset.as_deref(), Some("windows-1256"));
        assert!(sink > 0);
    }

    /// A page cut in the middle of a tag says so instead of passing for a whole page.
    #[test]
    fn a_page_cut_inside_a_tag_is_reported() {
        let mut reader = Reader::new();
        reader.feed(b"<p>words</p><a href=\"/nev", &mut |_| {});
        assert!(reader.mid_tag(), "the walk ended inside a tag");
        let mut whole = Reader::new();
        whole.feed(b"<p>words</p><a href=\"/never\">x</a>", &mut |_| {});
        assert!(!whole.mid_tag());
    }
}
