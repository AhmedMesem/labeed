//! What a document costs the two vocabularies in characters: bytes, characters, bytes a character
//! and distinct characters. Every bits-a-character figure in the working note is divided by the
//! bytes a character of its document, and this is the command that prints them.
//!
//! ```text
//! cargo run --release --bin chars -- /downloads/arabic_test_clean-1e7336f0.txt
//! ```

use rutrix::hex::characters;

/// Bytes, characters, bytes a character and distinct characters, for one document.
pub fn counts(bytes: &[u8]) -> (usize, usize, f64, usize) {
    let chars = characters(bytes);
    let distinct = {
        let mut seen = chars.clone();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    };
    let per = bytes.len() as f64 / chars.len().max(1) as f64;
    (bytes.len(), chars.len(), per, distinct)
}

fn main() -> Result<(), String> {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        return Err("usage: chars <document> [document...]".to_string());
    }
    for path in paths {
        let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        let (raw, chars, per, distinct) = counts(&bytes);
        println!("CHARS|{path}|{raw} bytes|{chars} characters|{per:.4} bytes a character|{distinct} distinct|measured");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::counts;

    /// Arabic is two bytes a character, Latin one, and the counts say so on a text that has both.
    #[test]
    fn bytes_a_character_is_what_the_vocabulary_pays() {
        let text = "abc \u{0627}\u{0644}\u{0639}\u{0631}\u{0628}\u{064a}\u{0629} abc\n";
        let (raw, chars, per, distinct) = counts(text.as_bytes());
        assert_eq!(raw, 23);
        assert_eq!(chars, 16);
        assert!((per - 1.4375).abs() < 1e-12);
        assert_eq!(distinct, 12);
    }
}
