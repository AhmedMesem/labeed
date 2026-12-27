//! How much of a register has to be read before its cost is known: a table built on the first k
//! bytes, the whole register priced by it, and the whole register priced by the training table.

use rutrix::hex::{Counter, Pack, Packed};

fn build(text: &[u8], order: usize) -> Counter {
    let mut counter = Counter::new(order, 8 << 20);
    for byte in text.iter() {
        counter.observe(*byte);
    }
    counter
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut train_path = String::new();
    let mut order = 6usize;
    let mut sizes: Vec<usize> = Vec::new();
    let mut docs: Vec<(String, String)> = Vec::new();
    let mut at = 0;
    while at < args.len() {
        match args[at].as_str() {
            "--train" => { train_path = args[at + 1].clone(); at += 2; }
            "--order" => { order = args[at + 1].parse().map_err(|_| "order")?; at += 2; }
            "--size" => { sizes.push(args[at + 1].parse().map_err(|_| "size")?); at += 2; }
            "--doc" => {
                let pair = args[at + 1].clone();
                let (name, path) = pair.split_once('=').ok_or("--doc wants name=path")?;
                docs.push((name.to_string(), path.to_string()));
                at += 2;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let train = std::fs::read(&train_path).map_err(|e| format!("{e}"))?;
    let mut corpus = build(&train, order);
    corpus.prune_to_pay(&train);
    let corpus_v = Packed::build(&corpus, Pack::safe()).size();
    for (name, path) in docs.iter() {
        let text = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let mut reading = Packed::build(&corpus, Pack::safe());
        let (train_bits, _, _) = reading.held_out(&text);
        let mut whole = build(&text, order);
        whole.prune_to_pay(&text);
        let own_v = Packed::build(&whole, Pack::safe()).size();
        let mut priced = Packed::build(&whole, Pack::safe());
        let (whole_bits, _, _) = priced.held_out(&text);
        println!(
            "END|{name}|{} bytes|H by the training table {train_bits:.4}|H by its own table {whole_bits:.4}|its own table V {own_v}|training V {corpus_v}|measured",
            text.len()
        );
        for size in sizes.iter() {
            let k = (*size).min(text.len());
            let prefix = &text[..k];
            let mut sample = build(prefix, order);
            let contexts = sample.contexts();
            sample.prune_to_pay(prefix);
            let mut from_sample = Packed::build(&sample, Pack::safe());
            let (sample_bits, _, _) = from_sample.held_out(&text);
            let mut from_training = Packed::build(&corpus, Pack::safe());
            let (direct_bits, _, _) = from_training.held_out(prefix);
            println!(
                "PREFIX|{name}|{k}|{contexts} contexts in the prefix, {:.4} of its windows unique|H whole register by the sample table {sample_bits:.4}|H the prefix by the training table {direct_bits:.4}|measured",
                contexts as f64 / k as f64
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::build;
    use rutrix::hex::{Pack, Packed};

    /// A table built on a prefix of a document prices the whole document, and the number is the
    /// one the sample-size curve is drawn from.
    #[test]
    fn a_prefix_table_prices_the_whole_document() {
        let train = b"the quick brown fox jumps over the lazy dog. ".repeat(3);
        let text = b"the quick brown fox. ".repeat(2);
        let mut counter = build(&train, 4);
        counter.prune_to_pay(&train);
        let mut packed = Packed::build(&counter, Pack::safe());
        let (bits, _, _) = packed.held_out(&text);
        println!("TESTPREFIX|{bits:.6}");
        assert!((bits - 0.939261).abs() < 1e-6);
    }
}
