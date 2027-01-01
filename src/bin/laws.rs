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
//! 4. **Counts** — the entry sections of §22, the sections past them, and the three tables. The printed `entries` is the
//!    table's length and not the count: the count is the rows whose class is not `C`, and rule 14 of the law file says so.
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
        // **The tolerance is half a unit in the last place the number was written to**, and not a ratio: `2,921,000`
        // is written to the thousands and says it is right to `500`, `0.21` to the hundredths and says `0.005`. A
        // ratio would fail `2,627/12,600 = 0.21` for being a correct rounding and would pass a small number wrong by
        // a tenth of its own size.
        let place = last_place(c, k, e);
        // A hair, so a value sitting exactly on the half lands inside it rather than outside by a float step. It is
        // relative: an absolute floor would be wider than the whole tolerance on a number like `4.3026e-12` and
        // would pass a truncation of it.
        let tolerance =
            0.5 * 10f64.powi(place) * (1.0 + 1e-9) + 8.0 * f64::EPSILON * stated.abs();
        // **A percentage is read as one only when the direct reading does not hold.** The rescue used to be tried on
        // a slack of `+0.51`, and any result below about `0.005` satisfies that slack on its own: a ratio of two
        // small counts was multiplied by a hundred and then reported as wrong.
        let read_as_percent = percent
            || ((value - stated).abs() > tolerance
                && (100.0 * value - stated).abs() <= tolerance);
        if read_as_percent {
            value *= 100.0;
        }
        if (value - stated).abs() > tolerance {
            let line = c[..i].iter().filter(|ch| **ch == '\n').count() + 1;
            let snippet: String = c[i..e].iter().collect();
            fails.push((line, snippet, value, stated));
        }
        i = e;
    }
    (checked, fails)
}

/// The place of the last significant digit a number was written with, as a power of ten: `2,921,000` is written to
/// the thousands and reads `3`, `0.21` to the hundredths and reads `-2`, `58.5` to the tenths and reads `-1`. The
/// trailing zeros of an integer are not significant, so a round figure says what it is rounded to; a number in
/// exponent form carries its mantissa's places and its exponent's unit.
fn last_place(c: &[char], start: usize, end: usize) -> i32 {
    let mut digits: Vec<char> = Vec::new();
    let mut integer_digits = 0usize;
    let mut after_point = false;
    let mut exponent = 0i32;
    let mut at = start;
    while at < end {
        match c[at] {
            '.' => after_point = true,
            'e' | 'E' => {
                let mut sign = 1i32;
                at += 1;
                if at < end && (c[at] == '+' || c[at] == '-') {
                    if c[at] == '-' {
                        sign = -1;
                    }
                    at += 1;
                }
                let mut value = 0i32;
                while at < end && c[at].is_ascii_digit() {
                    value = value * 10 + (c[at] as i32 - '0' as i32);
                    at += 1;
                }
                exponent = sign * value;
                break;
            }
            ch if ch.is_ascii_digit() => {
                digits.push(ch);
                if !after_point {
                    integer_digits += 1;
                }
            }
            _ => {}
        }
        at += 1;
    }
    let Some(last) = digits.iter().rposition(|ch| *ch != '0') else {
        return 0;
    };
    exponent + integer_digits as i32 - 1 - last as i32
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
        let tolerance = tolerance_of(total);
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

/// A cell that is a number and nothing else: no unit, no word, no breakdown.
fn pure_number(cell: &str) -> Option<f64> {
    let t: String = cell.replace(['*', '`', ' '], "");
    if t.is_empty() {
        return None;
    }
    let c: Vec<char> = t.chars().collect();
    match scan_number(&c, 0) {
        Some((v, end)) if end == c.len() => Some(v),
        _ => None,
    }
}

/// Every number a cell could be read as. A cell that carries a breakdown offers all of them, so a
/// column is not called broken because one of its cells is written two ways.
fn cell_candidates(cell: &str) -> Vec<f64> {
    let terms = cell_terms(cell);
    if !terms.is_empty() {
        return terms;
    }
    let t: String = cell.replace(['*', '`', ' '], "");
    numbers_in(&t)
}

/// Every number in a string, read greedily and with no operator guard: a cell that says
/// "15,748 MACs, 0.3307 bits" offers both, and the column check picks the one that adds.
fn numbers_in(s: &str) -> Vec<f64> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let starts = c[i].is_ascii_digit()
            || (c[i] == '-' && i + 1 < c.len() && c[i + 1].is_ascii_digit());
        if starts && let Some((v, j)) = scan_number(&c, i) {
            out.push(v);
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

/// Does some reading of the cells add to the total? A column is a failure only when none does.
fn some_choice_sums(cells: &[Vec<f64>], total: f64) -> bool {
    fn walk(cells: &[Vec<f64>], i: usize, sum: f64, total: f64, tol: f64) -> bool {
        if i == cells.len() {
            return (sum - total).abs() <= tol;
        }
        for v in &cells[i] {
            if walk(cells, i + 1, sum + v, total, tol) {
                return true;
            }
        }
        false
    }
    let tol = tolerance_of(total);
    walk(cells, 0, 0.0, total, tol)
}

/// Rows offered as a sum with no header to say so: every cell a pure number and the total bold.
/// This is the case a header-driven check cannot see, and it is the one that cost a round.
fn check_pure_sums(lines: &[&str]) -> (usize, Vec<RowFail>, Vec<RowFail>) {
    let mut checked = 0usize;
    let mut fails = Vec::new();
    let mut review = Vec::new();
    for (i, cells) in rows(lines) {
        if cells.len() < 3 {
            continue;
        }
        let Some(last) = cells.last() else { continue };
        if !last.contains("**") {
            continue;
        }
        let mut vals = Vec::new();
        let mut one_each = true;
        for cell in &cells[1..] {
            let t = cell_terms(cell);
            if t.len() != 1 {
                one_each = false;
                break;
            }
            vals.push(t[0]);
        }
        if !one_each || vals.len() < 3 {
            continue;
        }
        let total = *vals.last().unwrap();
        let sum: f64 = vals[..vals.len() - 1].iter().sum();
        checked += 1;
        let tolerance = tolerance_of(total);
        if (sum - total).abs() > tolerance {
            let snippet: String = lines[i].trim().chars().take(110).collect();
            let named = header_of(lines, i).is_some_and(|h| {
                let lower = h.to_ascii_lowercase();
                lower.contains("total") || lower.contains("sum") || h.contains('J')
            });
            if named {
                fails.push((i + 1, snippet, sum, total));
            } else {
                review.push((i + 1, snippet, sum, total));
            }
        }
    }
    (checked, fails, review)
}

fn flush_table(
    table: &mut Vec<(usize, Vec<String>)>,
    checked: &mut usize,
    fails: &mut Vec<RowFail>,
    lines: &[&str],
) {
    if table.len() >= 3 {
        let (li, total_row) = table.last().unwrap().clone();
        let name = clean(&total_row[0]).to_ascii_lowercase();
        let names_total = name.contains("sum") || name.contains("total") || name == "j";
        if names_total {
            for col in 1..total_row.len() {
                let Some(total) = pure_number(&total_row[col]) else { continue };
                let mut cells: Vec<Vec<f64>> = Vec::new();
                for (_, r) in &table[1..table.len() - 1] {
                    if col >= r.len() {
                        cells.clear();
                        break;
                    }
                    let cand = cell_candidates(&r[col]);
                    if cand.is_empty() {
                        cells.clear();
                        break;
                    }
                    cells.push(cand);
                }
                if cells.len() < 2 {
                    continue;
                }
                *checked += 1;
                if !some_choice_sums(&cells, total) {
                    let lead: f64 = cells.iter().map(|c| c[0]).sum();
                    let snippet: String = lines[li].trim().chars().take(110).collect();
                    fails.push((li + 1, snippet, lead, total));
                }
            }
        }
    }
    table.clear();
}

/// A column of a table whose last row names a total: the cells above it add to it, under some
/// reading of each cell. §14.2 is the case: its totals run down the column, not across the row.
fn check_column_sums(lines: &[&str]) -> (usize, Vec<RowFail>) {
    let mut checked = 0usize;
    let mut fails = Vec::new();
    let mut table: Vec<(usize, Vec<String>)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.starts_with('|') {
            let body = line.trim_matches('|');
            if body.trim_start().starts_with("---") {
                continue;
            }
            table.push((i, body.split('|').map(|c| c.to_string()).collect()));
        } else {
            flush_table(&mut table, &mut checked, &mut fails, lines);
        }
    }
    flush_table(&mut table, &mut checked, &mut fails, lines);
    (checked, fails)
}

/// The counts the rule text cites, printed rather than written down: a number in prose is a
/// number without a ground, and the ground here is this command.
fn count_origin_tables(lines: &[&str]) -> (usize, usize, usize) {
    let mut measured = 0usize;
    let mut tables = 0usize;
    let mut rows_in = 0usize;
    let mut in_table = false;
    // The origin column is tracked from the right, because a cell may carry a
    // literal pipe (`I(Y;B|A)`) and a split on `|` then shifts every cell after it.
    let mut origin_from_right: Option<usize> = None;
    let mut header_len = 0usize;
    for line in lines {
        if line.starts_with('|') {
            let body = line.trim_matches('|');
            if body.trim_start().starts_with("---") {
                continue;
            }
            let cells: Vec<&str> = body.split('|').collect();
            if !in_table {
                in_table = true;
                header_len = cells.len();
                origin_from_right = cells
                    .iter()
                    .position(|c| c.to_ascii_lowercase().contains("origin"))
                    .map(|col| cells.len() - 1 - col);
                continue;
            }
            if let Some(back) = origin_from_right {
                rows_in += 1;
                let idx = cells.len().checked_sub(1 + back);
                // A pipe inside the origin cell itself (`PACK|`) splits that cell
                // and pushes its tail past the column; when the origin is the last
                // column, every cell from the index on belongs to it.
                let hit = match idx {
                    Some(i) if i < cells.len() => {
                        if back == 0 {
                            // The origin cell starts at the header's last column and
                            // any pipe inside it pushes its tail further right.
                            let start = i.min(header_len.saturating_sub(1));
                            cells[start..]
                                .iter()
                                .any(|c| c.trim_start().starts_with("**measured"))
                        } else {
                            cells[i].trim_start().starts_with("**measured")
                        }
                    }
                    _ => false,
                };
                if hit {
                    measured += 1;
                }
            }
        } else if in_table {
            if origin_from_right.is_some() {
                tables += 1;
            }
            in_table = false;
            origin_from_right = None;
        }
    }
    if in_table && origin_from_right.is_some() {
        tables += 1;
    }
    (measured, tables, rows_in)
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

/// **How far a stated total may sit from the numbers beside it: about a bit, not five per cent of the total.**
/// `total * 0.0005` is `1,859.7` bits at `J = 3,719,375`, and that is not a tolerance, it is room for the error the
/// checks exist to catch - a `H` wrong in its sixth digit is `8.7` bits out, a `V` wrong by `232` bytes is `1,856`, and
/// both passed. What a printed sum can be wrong by is the rounding of its terms: a term written to `d` decimals is off
/// by at most half a unit in the last place, so the total is off by at most half a unit times the number of terms. This
/// is one bit at the scale of `J` and the `0.0012` floor below it, which is half a unit at four decimals.
fn tolerance_of(total: f64) -> f64 {
    // **The number, not the adjective.** `3e-7` of `J = 3,719,375` is `1.12` bits, and the correct total sits `0.4` bits
    // from the product, so the budget is a bit and a bit is what this is. The line above said "one bit" over `1e-6`,
    // which is `3.72` bits - a sentence three times the number it described, which is the defect this file exists to
    // catch.
    (total.abs() * 3e-7).max(0.0012)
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
        let Some((total, end)) = scan_number(&chars, at) else {
            continue;
        };
        // **A list of values is not a sum of them.** `J` = `256.000000`, `253.000000`, `192.000000` states four
        // alternatives and the check read the first as a total the rest should add to. A number followed by a comma -
        // past the closing backtick and the spaces - is one of a list, so there is no sum to check.
        let mut after = end;
        while after < chars.len() && (chars[after].is_whitespace() || chars[after] == '`') {
            after += 1;
        }
        if after < chars.len() && chars[after] == ',' {
            continue;
        }
        let numbers = all_numbers(&chars);
        let others: Vec<f64> = numbers.into_iter().filter(|v| (*v - total).abs() > f64::EPSILON).collect();
        if others.len() < 3 {
            continue;
        }
        checked += 1;
        let tolerance = tolerance_of(total);
        // **The product relation gets one bit, not five per cent.** `total * 0.0005` is `1,859.7` bits at
        // `J = 3,719,375`, which would have accepted the error this relation exists to catch: the four-digit `H` puts
        // `N·H` `51` bits out, a wrong sixth digit puts it `8.7` out, and a `V` wrong by `232` bytes is `1,856`. The
        // printed relation is exact to the digits written, so a bit of slack is the whole budget.
        if !subset_sums_to(&others, total, tolerance) && !product_relation_holds(&others, total, 1.0) {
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

/// **A product plus a scaled term, which is the shape the model's own price has.** `J = N·H + 8·V` is not a sum of the
/// numbers a line states: `H` is bits a position and `V` is bytes, so the line carries a product and a scale of eight.
/// A subset sum cannot see either, and the reference run's line was flagged for it - `N = 1,175,999`, `k = 6,780`,
/// `V = 54,240` bytes, `H = 2.7938`, `J = 3,719,375.0` bits - while the arithmetic was exact: `N·H = 3,285,455` and
/// `8·V = 433,920`. `H` is `2.793756627`; the four printed digits put the product `51` bits out, which is why the line
/// prints nine of them. This accepts `J = a·b` and `J = a·b + 8·c` over the numbers the line states, and it does it at
/// one bit of tolerance rather than the subset rule's five per cent: a loose tolerance here accepts the very errors the
/// relation is meant to catch.
fn product_relation_holds(nums: &[f64], total: f64, tol: f64) -> bool {
    // **A term of this relation is a total in bits, and a total here is thousands of them.** Without that, one bit of
    // slack on a `J` of `2.53` accepts `0.106·0.1382 + 8·0.3307 = 2.66`, which is three quantities that are not totals
    // at all adding up to a `J` they have nothing to do with. The reference run's two terms are `3,285,455` and
    // `433,920`, and a product under a thousand is not the shape this is written for.
    const A_TOTAL: f64 = 1000.0;
    for (i, a) in nums.iter().enumerate() {
        for (j, b) in nums.iter().enumerate() {
            if i == j {
                continue;
            }
            let product = *a * *b;
            if product < A_TOTAL {
                continue;
            }
            if (product - total).abs() <= tol {
                return true;
            }
            for (k, c) in nums.iter().enumerate() {
                if k == i || k == j {
                    continue;
                }
                let store = 8.0 * *c;
                if store < A_TOTAL {
                    continue;
                }
                if (product + store - total).abs() <= tol {
                    return true;
                }
            }
        }
    }
    false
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

/// A number the file says it struck, and every other line that still carries it.
fn check_struck(lines: &[&str]) -> Vec<(String, usize, Vec<usize>)> {
    let mut struck: Vec<(String, usize)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let lower = line.to_ascii_lowercase();
        if !(lower.contains("struck") || lower.contains("withdrawn")) {
            continue;
        }
        let Some(at_word) = lower.find("struck").or_else(|| lower.find("withdrawn")) else {
            continue;
        };
        let mut cursor = 0usize;
        for token in line.split('`').skip(1).step_by(2) {
            let here = line[cursor..].find(token).map(|k| cursor + k).unwrap_or(cursor);
            cursor = here + token.len();
            // Only the number the sentence is striking, and only a number long enough to be a figure.
            let near = here.saturating_sub(60) <= at_word && at_word <= here + token.len() + 60;
            if near && pure_number(token).is_some() && token.len() >= 6 {
                struck.push((token.to_string(), i + 1));
            }
        }
    }
    let mut out = Vec::new();
    for (num, at) in struck {
        let mut elsewhere: Vec<usize> = Vec::new();
        for (j, line) in lines.iter().enumerate() {
            if j + 1 == at {
                continue;
            }
            if line.contains(&format!("`{num}`")) {
                elsewhere.push(j + 1);
            }
        }
        if !elsewhere.is_empty() && elsewhere.len() <= 4 {
            out.push((num, at, elsewhere));
        }
    }
    out.sort();
    out.dedup();
    out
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

    let (checked, fails, review) = check_pure_sums(&lines);
    println!(
        "sums of pure numbers: {checked} row(s) checked, {} failed, {} to review",
        fails.len(),
        review.len()
    );
    for (line, snippet, sum, total) in &fails {
        println!("  line {line}: terms sum to {sum}, bold total says {total}  [{snippet}]");
        bad += 1;
    }
    for (line, snippet, sum, total) in &review {
        println!("  review line {line}: terms sum to {sum}, bold cell says {total}  [{snippet}]");
    }

    let (checked, fails) = check_column_sums(&lines);
    println!("column sums: {checked} column(s) checked, {} failed", fails.len());
    for (line, snippet, sum, total) in &fails {
        println!("  line {line}: column sums to {sum}, total says {total}  [{snippet}]");
        bad += 1;
    }

    let (measured, origin_tables, origin_rows) = count_origin_tables(&lines);
    println!(
        "origin: {measured} row(s) carry **measured, {origin_rows} row(s) in {origin_tables} table(s) with an origin column"
    );

    let (checked, fails) = check_prose_sums(&lines);
    println!("prose sums: {checked} line(s) with J= and 3+ numbers, {} failed", fails.len());
    for (line, total, snippet) in &fails {
        println!("  line {line}: no subset of the line adds to J={total}  [{snippet}]");
        bad += 1;
    }

    let struck = check_struck(&lines);
    println!("struck: {} number(s) still carried elsewhere (review)", struck.len());
    for (num, at, elsewhere) in &struck {
        let list: Vec<String> = elsewhere.iter().map(|l| format!("line {l}")).collect();
        println!("  {num} struck at line {at}, still at {}", list.join(", "));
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
                .is_some_and(|n| n <= 33)
        })
        .count();
    let tail = lines.iter().filter(|l| l.starts_with("### 22.")).count() - entries;
    println!(
        "counts: entries={entries}, tail sections={tail}, objects={:?}, constants={:?}, branches={:?}",
        block_rows(&lines, "### 22.35", Some("### 22.36")),
        block_rows(&lines, "### 22.36", Some("### 22.37")),
        block_rows(&lines, "### 22.37", None),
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
    fn a_small_ratio_is_not_multiplied_by_a_hundred() {
        // 1,620 / 1,192,559 = 0.0013584, and the rescue on the `+0.51` slack used to read it as 0.1358.
        let text = "`1,620 / 1,192,559 = 0.00136` a position";
        let chars: Vec<char> = text.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 1);
        assert!(fails.is_empty(), "{fails:?}");
    }

    #[test]
    fn a_small_identity_wrong_by_five_hundredths_fails() {
        // The tolerance floor of 0.051 used to pass this one.
        let text = "`1,620 / 1,192,559 = 0.05` a position";
        let chars: Vec<char> = text.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 1);
        assert_eq!(fails.len(), 1, "{fails:?}");
    }

    #[test]
    fn a_ratio_stated_to_two_places_passes() {
        // 2,627/12,600 = 0.208492, and `0.21` is that number rounded to the two places it is written with.
        let text = "`2627/12600 = 0.21`";
        let chars: Vec<char> = text.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 1);
        assert!(fails.is_empty(), "{fails:?}");
    }

    #[test]
    fn a_ratio_is_held_to_the_places_it_is_written_with() {
        let four = "`2627/12600 = 0.2085`";
        let chars: Vec<char> = four.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 1);
        assert!(fails.is_empty(), "{fails:?}");

        // The same value, wrong in the fourth place, is wrong.
        let wrong = "`2627/12600 = 0.2089`";
        let chars: Vec<char> = wrong.chars().collect();
        let (checked, fails) = check_arithmetic(&chars);
        assert_eq!(checked, 1);
        assert_eq!(fails.len(), 1, "{fails:?}");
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

    /// **The tolerance is the first thing tried, and it is tried on the three errors it exists for.** Five per cent of
    /// `J` is `1,859.7` bits, and under it a total `8.7` bits out passed, one `51` bits out passed, and a `V` too large
    /// by `232` bytes - `1,856` bits - passed. All three are refused at a bit, and the exact total is still accepted.
    #[test]
    fn the_three_errors_the_tolerance_exists_for_are_all_refused() {
        // `51` bits: the four printed digits of `H`. `8.7` bits: a sixth digit wrong. `1,856`: `V` by `232` bytes.
        for (stated, why) in [
            ("3,719,426.0", "51 bits out"),
            ("3,719,383.7", "8.7 bits out"),
            ("3,721,231.0", "1,856 bits out"),
        ] {
            let line = format!("`a = 1,000,000`, `b = 2,000,000`, `c = 719,375` and `J = {stated}`.");
            let lines = vec![line.as_str()];
            let (checked, flags) = check_prose_sums(&lines);
            assert_eq!(checked, 1);
            assert_eq!(flags.len(), 1, "{why} was accepted: {flags:?}");
        }
        let exact = vec!["`a = 1,000,000`, `b = 2,000,000`, `c = 719,375` and `J = 3,719,375.0`."];
        let (checked, flags) = check_prose_sums(&exact);
        assert_eq!(checked, 1);
        assert!(flags.is_empty(), "{flags:?}");
    }

    #[test]
    fn the_tolerance_at_the_scale_of_j_is_about_a_bit_and_not_five_per_cent() {
        let at_j = tolerance_of(3_719_375.0);
        assert!((at_j - 1.12).abs() < 0.02, "{at_j} is not the 1.12 bits the comment says");
        assert!(tolerance_of(16_214.8) < 0.01, "{}", tolerance_of(16_214.8));
        assert!(tolerance_of(0.5) >= 0.0012, "{}", tolerance_of(0.5));
    }

    /// **The list form is not a sum.** `specs/laws.md` states one `J` for each of four grounds on one line, and the
    /// rule read the first as a total: `256` should have been `253 + 192 + 448`. A number followed by a comma is one of
    /// a list, and there is nothing there to add up.
    #[test]
    fn a_line_that_lists_j_values_is_not_a_sum_claim() {
        let lines = vec!["- the linear arm: `H` = `3.000000`, `3.000000`; `J` = `256.000000`, `253.000000`, `192.000000`, `448.000000` bits."];
        let (checked, flags) = check_prose_sums(&lines);
        assert_eq!(checked, 0);
        assert!(flags.is_empty(), "{flags:?}");
    }

    #[test]
    fn a_prose_line_that_is_a_product_plus_the_store_passes() {
        // `specs/state-law.md`'s reference run, which the subset rule refused: J = N·H + 8·V.
        let lines = vec!["The reference run: `N = 1,175,999`, `k = 6,780`, `V = 54,240` bytes, `H = 2.793756627`, `J = 3,719,375.0` bits."];
        let (checked, flags) = check_prose_sums(&lines);
        assert_eq!(checked, 1);
        assert!(flags.is_empty(), "{flags:?}");
    }

    /// **The errors the relation exists for are the first thing tried on it.** The four printed digits of `H` put
    /// `N·H` `51` bits out, a sixth digit wrong in the last place puts it `8.7` out, and both have to fail: a check that
    /// accepts the number it was written for is a check that reads as one.
    #[test]
    fn a_prose_line_whose_product_is_out_by_a_rounding_or_a_digit_fails() {
        for h in ["2.7938", "2.793764"] {
            let line = format!("The reference run: `N = 1,175,999`, `k = 6,780`, `V = 54,240` bytes, `H = {h}`, `J = 3,719,375.0` bits.");
            let lines = vec![line.as_str()];
            let (checked, flags) = check_prose_sums(&lines);
            assert_eq!(checked, 1);
            assert_eq!(flags.len(), 1, "H = {h} was accepted");
            assert_eq!(flags[0].0, 1);
        }
    }

    #[test]
    fn a_prose_line_that_is_a_product_plus_the_store_with_the_wrong_j_fails() {
        let lines = vec!["The reference run: `N = 1,175,999`, `k = 6,780`, `V = 54,240` bytes, `H = 2.793756627`, `J = 3,800,000.0` bits."];
        let (checked, flags) = check_prose_sums(&lines);
        assert_eq!(checked, 1);
        assert_eq!(flags.len(), 1);
        assert_eq!(flags[0].0, 1);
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

    /// A row of numbers with no header saying it is a sum: a check driven by the header cannot see
    /// it, and a table whose header does not name a total must not fail the build over one.
    const BARE: &str = "| a | b | c | d |\n\
| --- | --- | --- | --- |\n\
| x | 1.0 | 2.0 | **4.0** |\n";

    #[test]
    fn a_bare_row_that_does_not_add_is_reviewed_and_not_failed() {
        let lines: Vec<&str> = BARE.lines().collect();
        let (checked, fails, review) = check_pure_sums(&lines);
        assert_eq!(checked, 1);
        assert!(fails.is_empty(), "a header that does not name a total must not fail");
        assert_eq!(review.len(), 1);
        assert_eq!(review[0].2, 3.0);
        assert_eq!(review[0].3, 4.0);
    }

    #[test]
    fn a_bare_row_that_adds_passes() {
        let text = "| a | b | c | d |\n| --- | --- | --- | --- |\n| x | 1.0 | 3.0 | **4.0** |\n";
        let lines: Vec<&str> = text.lines().collect();
        let (checked, fails, review) = check_pure_sums(&lines);
        assert_eq!(checked, 1);
        assert!(fails.is_empty() && review.is_empty());
    }

    /// §14.2: the totals run down the column, and one of the cells writes its figure twice.
    const COLUMNS: &str = "| term | what it is | the network alone | the mixture |\n\
| --- | --- | --- | --- |\n\
| `H` | bits | 2.3756 | **1.9542** |\n\
| `V` | bytes | 0.1382 | **0.1382** |\n\
| `T` | a rate | 0.1075 | **0.1099** — the network's `0.1075` plus `0.0024` |\n\
| `B` | passes | `15,748` MACs, `0.3307` bits | **`0.3307`** |\n\
| **`J`** | **the sum** | **2.9520** | **2.5330** |\n";

    #[test]
    fn a_column_total_that_adds_under_a_unit_reading_passes() {
        let lines: Vec<&str> = COLUMNS.lines().collect();
        let (checked, fails) = check_column_sums(&lines);
        assert_eq!(checked, 2, "both totals are checked");
        assert!(fails.is_empty(), "a column that adds under some reading is not broken: {fails:?}");
    }

    #[test]
    fn a_column_total_that_adds_under_no_reading_is_a_failure() {
        let text = COLUMNS.replace("**2.5330**", "**2.5100**");
        let lines: Vec<&str> = text.lines().collect();
        let (checked, fails) = check_column_sums(&lines);
        assert_eq!(checked, 2);
        assert_eq!(fails.len(), 1);
        assert_eq!(fails[0].3, 2.51);
    }

    #[test]
    fn the_counts_a_rule_cites_are_printed_and_not_written() {
        let text = "| constant | value | origin |\n| --- | --- | --- |\n| `N` | `1` | **measured** — a run |\n\
| `d` | `20` | **choice** |\n\nprose\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n";
        let lines: Vec<&str> = text.lines().collect();
        let (measured, tables, rows) = count_origin_tables(&lines);
        assert_eq!(measured, 1);
        assert_eq!(tables, 1, "only the table with an origin column counts");
        assert_eq!(rows, 2, "its header is not a row");
    }

    /// The word `measured` in a cell that is not the origin column is prose, not an origin.
    #[test]
    fn a_measured_word_outside_the_origin_column_is_not_counted() {
        let text = "| constant | how it is measured | origin |\n| --- | --- | --- |\n| `N` | `measured` on the slice | **read** — sha `d622e07a` |\n| `d` | a shape | **measured** — a run |\n";
        let lines: Vec<&str> = text.lines().collect();
        let (measured, tables, rows) = count_origin_tables(&lines);
        assert_eq!(measured, 1, "only the origin cell counts");
        assert_eq!(tables, 1);
        assert_eq!(rows, 2);
    }

    /// A cell carrying a literal pipe shifts every cell after it, and the origin
    /// column is the one that must not shift.
    #[test]
    fn a_pipe_inside_a_cell_does_not_move_the_origin_column() {
        let text = "| constant | value | measured? | origin |\n| --- | --- | --- | --- |\n\
| `I(Y;B|A)` | `0.2047` | measured | **measured** — §16.3 |\n\
| `d` | `20` | measured | **choice** |\n";
        let lines: Vec<&str> = text.lines().collect();
        let (measured, tables, rows) = count_origin_tables(&lines);
        assert_eq!(measured, 1, "the shifted row still has its origin in the last cell");
        assert_eq!(tables, 1);
        assert_eq!(rows, 2);
    }

    /// A pipe inside the origin cell itself splits that cell, and its tail lands
    /// past the column. The origin is still the origin.
    #[test]
    fn a_pipe_inside_the_origin_cell_does_not_lose_the_row() {
        let text = "| constant | value | origin |\n| --- | --- | --- |\n\
| `V` | `20,596` | **measured** — the shipped file, `PACK|` on `65e7da24` |\n\
| `d` | `20` | **choice** |\n";
        let lines: Vec<&str> = text.lines().collect();
        let (measured, tables, rows) = count_origin_tables(&lines);
        assert_eq!(measured, 1);
        assert_eq!(tables, 1);
        assert_eq!(rows, 2);
    }

    /// A number struck in one section and still working in another: the defect that cost two rounds.
    #[test]
    fn a_struck_number_still_carried_elsewhere_is_listed() {
        let text = "**`0.0827` is struck.**\n\nprose\n\n**and the ratio was `0.0827` here.**\n";
        let lines: Vec<&str> = text.lines().collect();
        let struck = check_struck(&lines);
        assert_eq!(struck.len(), 1);
        assert_eq!(struck[0].0, "0.0827");
        assert_eq!(struck[0].1, 1);
        assert_eq!(struck[0].2, vec![5]);
    }

    #[test]
    fn a_number_that_is_not_struck_is_not_listed() {
        let text = "**`0.0827` is the figure.**\n\n**and `0.0827` again.**\n";
        let lines: Vec<&str> = text.lines().collect();
        assert!(check_struck(&lines).is_empty());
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
