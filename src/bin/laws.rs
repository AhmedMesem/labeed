//! **The four checks a number in the law file survives before it is merged.**
//!
//! The law file is prose and tables about numbers, and every number in it was written by hand. Four defects keep
//! coming back, and each of them is mechanical:
//!
//! 1. **Arithmetic** — `a*b = c` and `a/b = c`, skipping fragments of longer expressions and percentage forms.
//! 2. **Sums** — a table row whose header carries `J`, `total` or `sum` has to add up across its numeric cells. This is
//!    the one that would have caught `2.5291` printed under a total of `2.5315`.
//! 3. **Names** — a label carrying two different values in one file. A review list and not a failure: two rows for two
//!    models is legitimate, and a label that reads as one number is not.
//! 4. **Counts** — the thirty-two entries, the sections past them, and the three tables of §22.
//!
//! It reads the file named on the command line and exits non-zero when checks 1 or 2 find something. **It never
//! writes**, and it has no dependency.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process::ExitCode;

/// What one number looks like: digits, thousands commas, an optional decimal part and an optional exponent.
fn scan_number(c: &[char], mut i: usize) -> Option<(f64, usize)> {
    let n = c.len();
    let start = i;
    if i < n && (c[i] == '-' || c[i] == '+') {
        i += 1;
    }
    let mut digits = 0;
    while i < n && (c[i].is_ascii_digit() || c[i] == ',') {
        if c[i].is_ascii_digit() {
            digits += 1;
        }
        i += 1;
    }
    if digits == 0 {
        return None;
    }
    if i < n && c[i] == '.' {
        i += 1;
        while i < n && c[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < n && (c[i] == 'e' || c[i] == 'E') {
        let save = i;
        i += 1;
        if i < n && (c[i] == '+' || c[i] == '-') {
            i += 1;
        }
        let mut exp = 0;
        while i < n && c[i].is_ascii_digit() {
            i += 1;
            exp += 1;
        }
        if exp == 0 {
            i = save;
        }
    }
    let token: String = c[start..i].iter().filter(|ch| **ch != ',').collect();
    token.parse::<f64>().ok().map(|v| (v, i))
}

/// A cell without its markup, with its first number read out: `0.1084 (0.1060 + 0.0024)` is `0.1084`.
fn first_number(cell: &str) -> Option<f64> {
    let flat: Vec<char> = cell
        .replace("**", "")
        .replace('`', "")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let start = usize::from(!flat.is_empty() && (flat[0] == '+' || flat[0] == '%'));
    scan_number(&flat, start.min(flat.len())).map(|(v, _)| v)
}

/// A cell with its markup removed, for a label.
fn clean(cell: &str) -> String {
    cell.replace("**", "").replace('`', "").trim().to_string()
}

/// The character just before a match, which says whether the match is a whole expression or a fragment of one.
fn before_is_operator(c: &[char], mut i: usize) -> bool {
    while i > 0 && c[i - 1].is_whitespace() {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let p = c[i - 1];
    p.is_ascii_digit() || p.is_alphabetic() || matches!(p, '.' | ',' | '+' | '*' | '/' | '-' | 'x' | '×')
}

fn check_arithmetic(c: &[char]) -> (usize, Vec<(usize, String, f64, f64)>) {
    let mut checked = 0;
    let mut fails = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if before_is_operator(c, i) {
            i += 1;
            continue;
        }
        let Some((a, mut j)) = scan_number(c, i) else {
            i += 1;
            continue;
        };
        while j < c.len() && c[j].is_whitespace() {
            j += 1;
        }
        if j >= c.len() || !matches!(c[j], '*' | 'x' | '×' | '/') {
            i += 1;
            continue;
        }
        let op = c[j];
        j += 1;
        while j < c.len() && c[j].is_whitespace() {
            j += 1;
        }
        let Some((b, mut k)) = scan_number(c, j) else {
            i += 1;
            continue;
        };
        while k < c.len() && c[k].is_whitespace() {
            k += 1;
        }
        if k >= c.len() || c[k] != '=' {
            i += 1;
            continue;
        }
        k += 1;
        while k < c.len() && c[k].is_whitespace() {
            k += 1;
        }
        let Some((stated, mut e)) = scan_number(c, k) else {
            i += 1;
            continue;
        };
        let mut percent = false;
        if e < c.len() && c[e] == '%' {
            percent = true;
            e += 1;
        }
        // A number followed by a prefixed unit (`6.888 pW`) is a scaled number and not a wrong one.
        let mut t = e;
        let mut ws = 0;
        while t < c.len() && c[t].is_whitespace() && ws < 4 {
            t += 1;
            ws += 1;
        }
        let mut run = 0;
        let mut first = ' ';
        while t + run < c.len() && (c[t + run].is_ascii_alphabetic() || c[t + run] == 'µ') {
            if run == 0 {
                first = c[t + run];
            }
            run += 1;
        }
        if run >= 2 && matches!(first, 'p' | 'n' | 'u' | 'm' | 'k' | 'M' | 'G' | 'T') {
            i = e;
            continue;
        }
        checked += 1;
        let mut value = if matches!(op, '*' | 'x' | '×') {
            a * b
        } else if b == 0.0 {
            f64::INFINITY
        } else {
            a / b
        };
        if percent || (stated - 100.0 * value).abs() <= (100.0 * value).abs().mul_add(0.005, 0.51) {
            value *= 100.0;
        }
        let tolerance = (value.abs() * 0.005).max(0.051);
        if (value - stated).abs() > tolerance {
            let line = c[..i].iter().filter(|ch| **ch == '\n').count() + 1;
            let snippet: String = c[i..e].iter().collect();
            fails.push((line, snippet, value, stated));
        }
        i = e;
    }
    (checked, fails)
}

/// The rows of every table, as (line number, cells).
fn rows(lines: &[&str]) -> Vec<(usize, Vec<String>)> {
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.starts_with('|') {
            continue;
        }
        let body = line.trim_matches('|');
        if body.trim_start().starts_with("---") {
            continue;
        }
        out.push((i, body.split('|').map(|c| c.to_string()).collect()));
    }
    out
}

/// The header line of the table a row belongs to: the topmost line of the contiguous block of bars.
fn header_of<'a>(lines: &'a [&'a str], i: usize) -> Option<&'a str> {
    let mut top = i;
    while top > 0 && lines[top - 1].starts_with('|') {
        top -= 1;
    }
    if top < i { Some(lines[top]) } else { None }
}

/// One row whose terms do not add to its total: line, snippet, the sum, the stated total.
type RowFail = (usize, String, f64, f64);

/// What one table cell contributes to a sum: a unit or a word after the figure means no term,
/// a parenthesised breakdown means the leading figure, and a cell of `+` terms means all of them.
fn cell_terms(cell: &str) -> Vec<f64> {
    let t: String = cell.replace(['*', '`', ' '], "");
    if t.is_empty() {
        return Vec::new();
    }
    let c: Vec<char> = t.chars().collect();
    if let Some((v, end)) = scan_number(&c, 0)
        && end < c.len()
        && c[end] == '('
    {
        return vec![v];
    }
    if t.contains('+') {
        let mut vals = Vec::new();
        for part in t.split('+') {
            if part.is_empty() {
                continue;
            }
            let pc: Vec<char> = part.chars().collect();
            match scan_number(&pc, 0) {
                Some((v, _)) => vals.push(v),
                None => return Vec::new(),
            }
        }
        return vals;
    }
    if let Some((v, end)) = scan_number(&c, 0) {
        let rest: String = c[end..].iter().collect();
        if rest.is_empty() || rest.starts_with('(') {
            return vec![v];
        }
    }
    Vec::new()
}

fn check_sums(lines: &[&str]) -> (usize, Vec<RowFail>, Vec<RowFail>) {
    let mut checked = 0;
    let mut fails = Vec::new();
    let mut review = Vec::new();
    for (i, cells) in rows(lines) {
        if cells.len() < 4 {
            continue;
        }
        let Some(last) = cells.last() else { continue };
        if !last.contains("**") {
            continue;
        }
        let Some(header) = header_of(lines, i) else {
            continue;
        };
        let lower = header.to_ascii_lowercase();
        let named = lower.contains("total") || lower.contains("sum") || header.contains('J');
        let last_terms = cell_terms(last);
        if last_terms.len() != 1 {
            continue;
        }
        let total = last_terms[0];
        let mut terms: Vec<f64> = Vec::new();
        for cell in &cells[1..cells.len() - 1] {
            terms.extend(cell_terms(cell));
        }
        if terms.len() < 2 {
            continue;
        }
        checked += 1;
        let sum: f64 = terms.iter().sum();
        let tolerance = (total.abs() * 0.0005).max(0.0012);
        if (sum - total).abs() > tolerance {
            let snippet: String = lines[i].trim().chars().take(110).collect();
            if named {
                fails.push((i + 1, snippet, sum, total));
            } else {
                review.push((i + 1, snippet, sum, total));
            }
        }
    }
    (checked, fails, review)
}

fn check_names(lines: &[&str]) -> BTreeMap<String, Vec<(usize, f64)>> {
    let mut seen: BTreeMap<(usize, String), Vec<(usize, f64)>> = BTreeMap::new();
    let mut table = 0usize;
    for (i, line) in lines.iter().enumerate() {
        if !line.starts_with('|') {
            table += 1;
            continue;
        }
        let body = line.trim_matches('|');
        if body.trim_start().starts_with("---") {
            continue;
        }
        let cells: Vec<&str> = body.split('|').collect();
        if cells.len() < 2 {
            continue;
        }
        let name = clean(cells[0]);
        if name.chars().count() < 3 || !name.chars().any(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let flat: String = name.chars().filter(|c| *c != ',').collect();
        if flat.parse::<f64>().is_ok() {
            continue;
        }
        if let Some(value) = cells[1..].iter().find_map(|c| first_number(c)) {
            seen.entry((table, name.to_lowercase())).or_default().push((i + 1, value));
        }
    }
    let mut out: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for ((_, name), items) in seen {
        if items.len() < 2 {
            continue;
        }
        let hi = items.iter().map(|(_, v)| *v).fold(f64::NEG_INFINITY, f64::max);
        let lo = items.iter().map(|(_, v)| *v).fold(f64::INFINITY, f64::min);
        if hi - lo > hi.abs() * 0.005 + 0.0005 {
            out.entry(name).or_default().extend(items);
        }
    }
    out
}

/// A line that states `J = x` beside three or more other numbers: some subset of them has to add to `x`. This is the
/// shape that carried `2.5291` beside `2.5315` in §17.4, and no table check sees it.
fn check_prose_sums(lines: &[&str]) -> (usize, Vec<(usize, f64, String)>) {
    let mut checked = 0;
    let mut flags = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(at) = find_j_assignment(line) else {
            continue;
        };
        let chars: Vec<char> = line.chars().collect();
        let Some((total, _)) = scan_number(&chars, at) else {
            continue;
        };
        let numbers = all_numbers(&chars);
        let others: Vec<f64> = numbers.into_iter().filter(|v| (*v - total).abs() > f64::EPSILON).collect();
        if others.len() < 3 {
            continue;
        }
        checked += 1;
        let tolerance = (total.abs() * 0.0005).max(0.0012);
        if !subset_sums_to(&others, total, tolerance) {
            flags.push((i + 1, total, line.trim().chars().take(120).collect()));
        }
    }
    (checked, flags)
}

/// Where the number of a `J = ...` starts, backticks and spaces allowed around the letter.
fn find_j_assignment(line: &str) -> Option<usize> {
    let chars: Vec<char> = line.chars().collect();
    for i in 0..chars.len() {
        if chars[i] != 'J' {
            continue;
        }
        let mut j = i + 1;
        while j < chars.len() && (chars[j] == '`' || chars[j].is_whitespace()) {
            j += 1;
        }
        if j < chars.len() && chars[j] == '=' {
            j += 1;
            while j < chars.len() && (chars[j].is_whitespace() || chars[j] == '`') {
                j += 1;
            }
            return Some(j);
        }
    }
    None
}

fn all_numbers(c: &[char]) -> Vec<f64> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if before_is_operator(c, i) {
            i += 1;
            continue;
        }
        match scan_number(c, i) {
            Some((v, j)) => {
                out.push(v);
                i = j;
            }
            None => i += 1,
        }
    }
    out
}

fn subset_sums_to(nums: &[f64], total: f64, tol: f64) -> bool {
    fn walk(nums: &[f64], start: usize, depth: usize, max: usize, sum: f64, total: f64, tol: f64) -> bool {
        if depth >= 2 && (sum - total).abs() <= tol {
            return true;
        }
        if depth == max {
            return false;
        }
        for i in start..nums.len() {
            if walk(nums, i + 1, depth + 1, max, sum + nums[i], total, tol) {
                return true;
            }
        }
        false
    }
    walk(nums, 0, 0, 6.min(nums.len()), 0.0, total, tol)
}

/// The rows of one `### 22.NN` block, its header excluded.
fn block_rows(lines: &[&str], from: &str, to: Option<&str>) -> Option<usize> {
    let start = lines.iter().position(|l| l.starts_with(from))?;
    let end = match to {
        Some(t) => lines[start + 1..].iter().position(|l| l.starts_with(t)).map(|k| start + 1 + k)?,
        None => lines.len(),
    };
    let bars = lines[start..end]
        .iter()
        .filter(|l| l.starts_with('|'))
        .filter(|l| !l.trim_matches('|').trim_start().starts_with("---"))
        .count();
    Some(bars.saturating_sub(1))
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: laws <file.md>");
        return ExitCode::from(2);
    };
    let Ok(text) = fs::read_to_string(&path) else {
        eprintln!("{path}: cannot read");
        return ExitCode::from(2);
    };
    let chars: Vec<char> = text.chars().collect();
    let lines: Vec<&str> = text.lines().collect();
    let mut bad = 0usize;

    let (checked, fails) = check_arithmetic(&chars);
    println!("arithmetic: {checked} identities checked, {} failed", fails.len());
    for (line, snippet, value, stated) in &fails {
        println!("  line {line}: {snippet:?} -> {value}, file says {stated}");
        bad += 1;
    }

    let (checked, fails, review) = check_sums(&lines);
    println!(
        "sums: {checked} row(s) with a total checked, {} failed, {} to review",
        fails.len(),
        review.len()
    );
    for (line, snippet, sum, total) in &fails {
        println!("  line {line}: terms sum to {sum}, total says {total}  [{snippet}]");
        bad += 1;
    }
    for (line, snippet, sum, total) in &review {
        println!("  review line {line}: terms sum to {sum}, bold cell says {total}  [{snippet}]");
    }

    let (checked, fails) = check_prose_sums(&lines);
    println!("prose sums: {checked} line(s) with J= and 3+ numbers, {} failed", fails.len());
    for (line, total, snippet) in &fails {
        println!("  line {line}: no subset of the line adds to J={total}  [{snippet}]");
        bad += 1;
    }

    let names = check_names(&lines);
    println!("names: {} label(s) carrying two values (review)", names.len());
    for (name, items) in &names {
        let listed: Vec<String> = items.iter().map(|(l, v)| format!("line {l}={v}")).collect();
        println!("  {name:?}: {}", listed.join(", "));
    }

    let entries = lines
        .iter()
        .filter(|l| l.starts_with("### 22."))
        .filter(|l| {
            l.trim_start_matches("### 22.")
                .split(' ')
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n <= 32)
        })
        .count();
    let tail = lines.iter().filter(|l| l.starts_with("### 22.")).count() - entries;
    println!(
        "counts: entries={entries}, tail sections={tail}, objects={:?}, constants={:?}, branches={:?}",
        block_rows(&lines, "### 22.34", Some("### 22.35")),
        block_rows(&lines, "### 22.35", Some("### 22.36")),
        block_rows(&lines, "### 22.36", None),
    );

    if bad == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixture is the defect that cost a round: a mixture row whose four terms add to `2.5315` under a total of
    /// `2.5300`. A check that has never seen a failure is not a check.
    const BROKEN: &str = "| term | H | V | T | train | J |\n\
| --- | --- | --- | --- | --- | --- |\n\
| the mixture | 1.9542 | 0.1382 | 0.1084 | 0.3307 | **2.5300** |\n";

    #[test]
    fn a_total_that_does_not_add_up_is_a_failure() {
        let lines: Vec<&str> = BROKEN.lines().collect();
        let (checked, fails, _) = check_sums(&lines);
        assert_eq!(checked, 1);
        assert_eq!(fails.len(), 1);
        assert_eq!(fails[0].0, 3);
        assert!((fails[0].2 - 2.5315).abs() < 1e-9, "{:?}", fails[0]);
    }

    #[test]
    fn a_total_that_does_add_up_passes() {
        let good = BROKEN.replace("2.5300", "2.5315");
        let lines: Vec<&str> = good.lines().collect();
        let (checked, fails, _) = check_sums(&lines);
        assert_eq!(checked, 1);
        assert!(fails.is_empty(), "{fails:?}");
    }

    #[test]
    fn arithmetic_reads_a_ratio_and_a_percentage() {
        let text = "`20,596 / 14,508 = 1.42` and `14,508/20,596 = 70.4`";
        let chars: Vec<char> = text.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 2);
        assert!(fails.is_empty(), "{fails:?}");
    }

    #[test]
    fn arithmetic_skips_a_fragment_of_a_longer_expression() {
        let text = "8 * 20,596/1,192,559 is not an identity of its own";
        let chars: Vec<char> = text.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 0);
        assert!(fails.is_empty(), "{fails:?}");
    }


    #[test]
    fn a_prose_line_whose_subset_adds_to_j_passes() {
        let lines = vec!["`H = 1.9542`, `V = 0.1382`, `T = 0.1084`, `train = 0.3307` and `J = 2.5315`."];
        let (checked, flags) = check_prose_sums(&lines);
        assert_eq!(checked, 1);
        assert!(flags.is_empty(), "{flags:?}");
    }

    #[test]
    fn a_prose_line_with_a_term_from_another_system_fails() {
        // §17.4's shape: the network's T of 0.1060 printed beside the mixture's J.
        let lines = vec!["`H = 1.9542`, `V = 0.1382`, `T = 0.1060`, `train = 0.3307` and `J = 2.5315`."];
        let (checked, flags) = check_prose_sums(&lines);
        assert_eq!(checked, 1);
        assert_eq!(flags.len(), 1);
        assert_eq!(flags[0].0, 1);
    }

    #[test]
    fn a_number_with_a_prefixed_unit_is_not_checked() {
        let line = "**And one convention gives more than a time.** `2.4e9 * 2.87e-21 = 6.888 pW` a core at `2.4` GHz.";
        let chars: Vec<char> = line.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 0);
        assert!(fails.is_empty());
    }

    #[test]
    fn a_cell_that_carries_a_unit_is_not_a_term() {
        assert!(cell_terms("0.99 s").is_empty());
        assert_eq!(cell_terms("`0.1084` (0.1060 + 0.0024)"), vec![0.1084]);
        assert_eq!(cell_terms("0.1084 + 0.3307"), vec![0.1084, 0.3307]);
        assert_eq!(cell_terms("**`1.9010`**"), vec![1.9010]);
    }

    #[test]
    fn one_label_with_two_values_is_listed_for_review() {
        let table = "| label | value |\n| --- | --- |\n| kepler against a free fit | 107 |\n| kepler against a free fit | 215.9 |\n";
        let lines: Vec<&str> = table.lines().collect();
        let names = check_names(&lines);
        assert_eq!(names.len(), 1);
        assert_eq!(names["kepler against a free fit"].len(), 2);
    }
}
