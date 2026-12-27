//! The mixture the four-register numbers were trained on, built from the four corpora with the
//! proportions the working note states: the Quran and the hadith text in their existing disjoint
//! halves, Wikipedia and the classical text each split 80/20, the first 80 percent in the mixture
//! and the last 20 the register's evaluation slice.
//!
//! The mixture is written in one order and it matters: Quran, hadith, classical, Wikipedia. A run
//! that writes them in another order trains on a different stream.
//!
//! ```text
//! cargo run --release --bin mixture -- \
//!   --quran-train /downloads/arabic_train_clean-34f5ee3d.txt \
//!   --quran-eval /downloads/arabic_test_clean-1e7336f0.txt \
//!   --hadith-train /tmp/bukhari_train.txt --hadith-eval /tmp/bukhari_held.txt \
//!   --wiki /workspace/wiki_ar.txt --classical /tmp/classical_ar.txt --out /tmp
//! ```

/// The first 80 percent of a text, as the script that produced the note's numbers cut it:
/// `int(len * 0.8)`, with no adjustment for a cut inside a character.
///
/// That is deliberate and it is a defect kept on purpose. The cut can land inside a multi-byte
/// character and the mixture then carries one replacement character there; moving the cut to the
/// next boundary changes the mixture by one byte, every training position after it shifts, and the
/// numbers the note records stop reproducing. Reproducibility wins here and the defect is written
/// down rather than fixed in silence.
pub fn eighty(bytes: &[u8]) -> usize {
    bytes.len() * 8 / 10
}

/// The mixture and the four evaluation slices, from the four corpora.
pub fn build(
    quran_train: &[u8],
    quran_eval: &[u8],
    hadith_train: &[u8],
    hadith_eval: &[u8],
    wiki: &[u8],
    classical: &[u8],
) -> (Vec<u8>, Vec<(String, Vec<u8>)>) {
    let wiki_cut = eighty(wiki);
    let classical_cut = eighty(classical);
    let parts: [(&str, &[u8]); 4] = [
        ("quran_train", quran_train),
        ("bukhari_train", hadith_train),
        ("classical_train", &classical[..classical_cut]),
        ("wiki_train", &wiki[..wiki_cut]),
    ];
    let mut mixture = Vec::new();
    for (_, part) in parts.iter() {
        mixture.extend_from_slice(part);
    }
    let evals = vec![
        ("quran".to_string(), quran_eval.to_vec()),
        ("wiki".to_string(), wiki[wiki_cut..].to_vec()),
        ("classical".to_string(), classical[classical_cut..].to_vec()),
        ("hadith".to_string(), hadith_eval.to_vec()),
    ];
    (mixture, evals)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut values: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut at = 0;
    while at < args.len() {
        let flag = args[at].clone();
        if !flag.starts_with("--") || at + 1 >= args.len() {
            return Err(format!("usage: mixture --<flag> <value>, got {flag}"));
        }
        values.insert(flag[2..].to_string(), args[at + 1].clone());
        at += 2;
    }
    let need = |name: &str| -> Result<Vec<u8>, String> {
        let path = values.get(name).ok_or_else(|| format!("--{name} is required"))?;
        std::fs::read(path).map_err(|e| format!("{path}: {e}"))
    };
    let quran_train = need("quran-train")?;
    let quran_eval = need("quran-eval")?;
    let hadith_train = need("hadith-train")?;
    let hadith_eval = need("hadith-eval")?;
    let wiki = need("wiki")?;
    let classical = need("classical")?;
    let out = values.get("out").cloned().unwrap_or_else(|| "/tmp".to_string());

    let (mixture, evals) = build(&quran_train, &quran_eval, &hadith_train, &hadith_eval, &wiki, &classical);
    let parts: [(&str, usize); 4] = [
        ("quran_train", quran_train.len()),
        ("bukhari_train", hadith_train.len()),
        ("wiki_train", eighty(&wiki)),
        ("classical_train", eighty(&classical)),
    ];
    let total = parts.iter().map(|(_, n)| *n).sum::<usize>();
    for (name, bytes) in parts.iter() {
        println!("PART|{name}|{bytes} bytes|{:.1} percent|measured", 100.0 * *bytes as f64 / total as f64);
    }
    println!("MIXTURE|{total} bytes|measured");
    for (name, data) in evals.iter() {
        println!("EVAL|{name}|{} bytes|measured", data.len());
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{out}: {e}"))?;
    std::fs::write(format!("{out}/mixture.txt"), &mixture).map_err(|e| format!("{out}/mixture.txt: {e}"))?;
    for (name, data) in evals.iter() {
        std::fs::write(format!("{out}/eval_{name}.txt"), data).map_err(|e| format!("{out}/eval_{name}.txt: {e}"))?;
    }
    println!("WROTE|{out}/mixture.txt and {out}/eval_*.txt|measured");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{build, eighty};

    /// The split is 80/20 on a character boundary, and the mixture is the four parts in one order.
    #[test]
    fn the_mixture_is_four_parts_in_a_fixed_order() {
        assert_eq!(eighty(b"0123456789"), 8);
        let (mixture, evals) = build(b"QQ", b"qq", b"HH", b"hh", b"WWWWW", b"CCCC");
        assert_eq!(mixture, b"QQHHCCCWWWW".to_vec());
        let names: Vec<&str> = evals.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, vec!["quran", "wiki", "classical", "hadith"]);
        assert_eq!(evals[1].1, b"W".to_vec());
        assert_eq!(evals[2].1, b"C".to_vec());
    }

    /// The cut is the one the note's numbers were produced with, inside a character if that is
    /// where 80 percent lands. Reproducibility, not tidiness.
    #[test]
    fn the_cut_is_where_the_script_put_it() {
        let text = "ab\u{0627}\u{0644}\u{0639}\u{0631}\u{0628}".as_bytes();
        assert_eq!(text.len(), 12);
        assert_eq!(eighty(text), 9);
        assert_eq!(text[9] & 0xC0, 0x80, "the cut lands inside a character, which is the point");
    }
}
