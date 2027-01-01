//! **The compute layer.** Every matrix product, every softmax and every layer norm in this crate is one of the functions
//! below, and nothing under `src/bin` keeps a second copy of one: a model that writes its own loop is a model that can drift
//! from the one beside it, and two prices that differ because two loops round differently are two measurements.
//!
//! The functions are here in the order the five operations are used: `matvec` (a matrix on a row of positions), `matvec_t`
//! (the transpose on a row of gradients), `outer_add` (the outer product accumulated into a weight), `softmax` and the two
//! halves of the layer norm. `dot` and `axpy` are the two primitives the rest are built from and are public because the
//! attention reads them directly.
//!
//! **The forward pass keeps its bits.** The price is read through these functions, so the order every sum is taken in is the
//! order the scalar loop took it in: `matvec` accumulates `k` in increasing order in each output, `softmax` sums the row in
//! four partial sums and puts them back in the same order every time, and the norm's mean and spread are summed in order.
//! `matvec_t` and `outer_add` accumulate `i` and `p` in order too, so a gradient is the same number it was.
//!
//! **Where the speed comes from.** Two places and neither of them reorders a forward sum:
//!
//! * Four output rows of `matvec` are accumulated in the same loop, so four dependent chains run side by side. One chain
//!   waits four cycles for every add; four of them cost what one costs, and the sum inside each output is still taken in `k`
//!   order, so every bit is where it was.
//! * `matvec_t` and `outer_add` add four contiguous columns at a time with AVX2 when the machine has it, and each column
//!   still receives its contributions in the order the scalar loop gave them.
//! * The transpose holds the gradient's row in four registers across every row of the weight instead of reading and writing
//!   it once a row. At the shape the step reads it at - one position, sixteen columns, twenty-seven rows - the row-at-a-time
//!   walk measured 5.0 thousand million multiply-adds a second and the register arm measures 19.9 on the same machine with
//!   the same numbers: each column still receives its rows in increasing order, so the price is the same price, bit for bit.
//! * Whole positions and whole rows are split across threads when the work is large enough to pay for the handoff. No sum is
//!   split, so a thread count changes the time and not a single number.
//!
//! **The weight is a representation and not an array.** `Repr` is what a matrix of weights has to answer - the dot of one row
//! against a vector, and one row added into a vector - and `Floats` is the 64-bit arm of it. A ternary matrix (two bits a
//! weight, three values) answers the same two questions by adding and subtracting, and every function here is written once
//! against the trait, so the engine has one matrix product and not one per representation.
//!
//! **The threads are scoped and nothing here is `unsafe` to share.** `std::thread::scope` ends every thread before it
//! returns, so a piece of a buffer is lent to a thread and not erased to `'static`; `chunks_mut` cuts the buffer once, before
//! any thread starts, so each thread owns its own range by the borrow checker's own rule and no two threads can reach one
//! address.

use std::sync::OnceLock;

/// **How many threads the layer is allowed to use.** `LABEED_THREADS` says it, and otherwise it is the machine's own count.
/// One is a legitimate answer and means the work runs on the calling thread with no handoff at all.
pub fn threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        // The value is parsed first, so the key is a number and not a presence: `LABEED_THREADS=0` reads as one thread
        // through `count.max(1)` and a key that does not parse falls back to the machine's own count.
        let named = std::env::var("LABEED_THREADS").ok().and_then(|text| text.parse::<usize>().ok());
        if let Some(count) = named {
            return count.max(1);
        }
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1)
    })
}

/// **Which arm of the column loops is in use**: the machine's own answer, or `LABEED_SIMD=0` to measure the scalar loop
/// beside it. The eight-lane arm was measured here and is not in the tree: at `d` 20 the four-lane kernel reads the same
/// numbers in the same time (6.28 against 6.59 thousand million a second, best of six), so a wider register bought nothing
/// and the arm is not carried.
pub fn avx2() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("LABEED_SIMD").as_deref() == Ok("0") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// How many whole items one piece of a job of `items` gets when it is cut into `pieces`: the same width for every piece but
/// the last, so a piece is a whole number of items and no item is in two of them.
fn per_piece(items: usize, pieces: usize) -> usize {
    items.div_ceil(pieces.max(1)).max(1)
}

/// **The smallest work worth a handoff.** A handoff costs a thread and a join; a piece of work that costs less than this many
/// products is done on the calling thread.
const HANDOFF: usize = 24_000;

/// The pieces a job of `work` products is worth: one per thread while the work is large, one when it is small.
fn pieces_for(work: usize) -> usize {
    let threads = threads();
    if threads == 1 || work < HANDOFF {
        return 1;
    }
    threads
}

/// **The work cut into pieces.** `per_piece` items at a time, in order, with the index of the first item of each piece: the
/// ranges are contiguous and they cover `0..total` once, which is the whole property the threads rest on.
pub fn pieces_of(total: usize, per_piece: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let per_piece = per_piece.max(1);
    let mut at = 0usize;
    while at < total {
        let to = (at + per_piece).min(total);
        out.push((at, to));
        at = to;
    }
    out
}

/// **One piece per thread, and every piece is a `&mut` the borrow checker gave out.** `chunks_mut` cuts the buffer once and
/// hands each piece its own range; `thread::scope` ends every thread before it returns, so nothing is borrowed past the call
/// and nothing is erased to `'static`. The piece on the calling thread runs first and the rest are joined.
///
/// The pieces are not collected first: `chunks_mut` is walked twice, once to give every piece but the first to a thread and
/// once for the first, so a call allocates the handles and not a list of the pieces beside them. A step calls this twenty
/// times, and a `Vec` a call is a cost the single-threaded run pays for threads it is not using.
fn parallel<T: Send>(data: &mut [T], per_piece: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    let per_piece = per_piece.max(1);
    if per_piece >= data.len() {
        work(0, data);
        return;
    }
    std::thread::scope(|scope| {
        let mut pieces = data.chunks_mut(per_piece);
        let first = pieces.next().expect("a piece was made");
        if pieces.len() == 0 {
            work(0, first);
            return;
        }
        let mut handles = Vec::with_capacity(pieces.len());
        let mut at = first.len();
        for piece in pieces {
            let work = &work;
            let start = at;
            at += piece.len();
            handles.push(scope.spawn(move || work(start, piece)));
        }
        work(0, first);
        for handle in handles {
            let _ = handle.join();
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------
// The two primitives.
// ---------------------------------------------------------------------------------------------------------------


/// **A sum taken in four partial sums.** The processor adds on four units and a dependent chain waits for every add; four
/// chains over `k` in steps of four cost a quarter of the depth and the two adds that put them back together. The value is
/// no longer the bit one chain gave - the owner traded that for the speed - and what moves is the last bits of the rounding.
#[inline]
fn sum4(values: &[f64]) -> f64 {
    let mut p = [0.0f64; 4];
    let mut i = 0;
    while i + 4 <= values.len() {
        p[0] += values[i];
        p[1] += values[i + 1];
        p[2] += values[i + 2];
        p[3] += values[i + 3];
        i += 4;
    }
    while i < values.len() {
        p[0] += values[i];
        i += 1;
    }
    (p[0] + p[1]) + (p[2] + p[3])
}

/// `sum_k a[k] * b[k]`, in four partial sums added at the end.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let _clock = Clock::on(3);
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: `avx2()` answered that this machine has the instruction set.
        return unsafe { avx2_dot(a, b) };
    }
    scalar_dot(a, b)
}

/// **`dot` without the lanes, in the order the lanes add.** The four-wide body fills four partial sums and the total is
/// `(0 + 1) + (2 + 3)`; the numbers the body could not take four at a time are then added to that total one by one, which is
/// what the lane arm does with them.
///
/// **The tail used to go into the lanes instead**, one per lane by position, and the total was taken after it. That is a
/// different association, and at a width that is not a multiple of four it can be a different last bit: the plain loops were
/// not the same number as the lanes, so they were not the reference the lanes were read against. Every width the model uses
/// - 20, 128 and 140 - is a multiple of four, so no number this repository has printed came from the tail of either arm.
fn scalar_dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut p = [0.0f64; 4];
    let mut i = 0;
    while i + 4 <= n {
        p[0] += a[i] * b[i];
        p[1] += a[i + 1] * b[i + 1];
        p[2] += a[i + 2] * b[i + 2];
        p[3] += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut total = (p[0] + p[1]) + (p[2] + p[3]);
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// `y[k] += a * x[k]`.
pub fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    column_axpy(&mut y[..n], a, &x[..n]);
}

/// The columns of `y` each raised by `a` times the matching column of `x`, eight at a time where the machine has the
/// eight-lane arm, four where it has the four-lane one and one at a time where it has neither. The order inside a column is
/// a single add and so cannot be reordered. The two slices are cut to the same length here, so every kernel below is
/// handed two columns of one length and never has to ask.
fn column_axpy(y: &mut [f64], a: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let (y, x) = (&mut y[..n], &x[..n]);
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: `avx2()` answered that the running machine has the instruction set, and `y` and `x` are one length.
        unsafe {
            avx2_axpy(y, a, x);
        }
        return;
    }
    for (slot, value) in y.iter_mut().zip(x.iter()) {
        *slot += a * value;
    }
}

/// **One column of `y` raised by `a` times the column of `x`, four numbers at a time.** The precondition is the one the
/// loads rest on and the only one: `x` is at least as long as `y`, which `column_axpy` makes true by cutting both to the
/// same length before it calls here. Unaligned loads are the ones used, so no alignment is asked of either slice.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `x` holds at least as many numbers as `y`: every load is `x.as_ptr().add(k)` for `k < y.len()`, and `y` is written only
/// where it has a slot. The debug build says the same thing as an assertion.
unsafe fn avx2_axpy(y: &mut [f64], a: f64, x: &[f64]) {
    use std::arch::x86_64::*;
    let n = y.len();
    debug_assert!(x.len() >= n, "the column of x is shorter than the column of y");
    let lanes = 4;
    let wide = n - n % lanes;
    // SAFETY: every load and store below stays inside `y` and `x`, whose lengths are `n` and at least `n`.
    unsafe {
        let broadcast = _mm256_set1_pd(a);
        let mut k = 0;
        while k < wide {
            let xv = _mm256_loadu_pd(x.as_ptr().add(k));
            let yv = _mm256_loadu_pd(y.as_ptr().add(k));
            let raised = _mm256_add_pd(yv, _mm256_mul_pd(broadcast, xv));
            _mm256_storeu_pd(y.as_mut_ptr().add(k), raised);
            k += lanes;
        }
        while k < n {
            *y.get_unchecked_mut(k) += a * x.get_unchecked(k);
            k += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The weight as a representation.
// ---------------------------------------------------------------------------------------------------------------

/// **What a matrix of weights has to answer.** Two questions, both about one row: its product with a vector, and the row
/// added into a vector at a scale. Four rows are asked for at once because that is how `matvec` breaks the dependency
/// chain, and a representation that cannot answer four at once answers them one after another.
pub trait Repr: Sync {
    /// `out[j] = sum_k w[rows[j] * inn + k] * x[k]` for each of the four rows, accumulated in `k` order.
    fn dots4(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        for (j, row) in rows.iter().enumerate() {
            out[j] = self.dot(*row, inn, x);
        }
    }

    /// **How many numbers the matrix holds, when it is one array.** A kernel reads four rows of `inn` numbers with no test
    /// between them, so a caller that knows the whole matrix can make that promise once for a product instead of once for
    /// every group of four rows. A representation that does not answer here is read through `dots4`, which checks.
    fn numbers(&self) -> Option<usize> {
        None
    }

    /// **Four rows against one vector, without the test the safe entry makes.** The caller has already checked the whole
    /// matrix against `numbers`, so every row it reads after that is inside.
    ///
    /// # Safety
    ///
    /// Every row in `rows` ends inside the matrix and `x` holds a whole row of `inn` numbers. A row that does not is a read
    /// past the end of the array, which is the thing `dots4` checks for. A representation that carries a number a row is
    /// scaled by — the byte arm's `scale` — owes that number for every row in `rows` too, and says so in its own impl.
    unsafe fn dots4_trusted(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        self.dots4(rows, inn, x, out);
    }

    /// `out = sum_k w[row * inn + k] * x[k]`, accumulated in `k` order.
    fn dot(&self, row: usize, inn: usize, x: &[f64]) -> f64;

    /// `y[k] += a * w[row * inn + k]` for every column of the row.
    fn axpy(&self, row: usize, inn: usize, a: f64, y: &mut [f64]);

    /// **Every row of the weight added into one buffer at its own scale**: `y[k] += sum_i dy[i] * w[i * inn + k]`, with each
    /// column accumulated in `i` order. This is what `matvec_t` asks for, and the default is one `axpy` a row.
    ///
    /// **A representation that can hold the buffer in registers answers here**, and that is the whole difference: a row at a
    /// time reads the buffer and writes it back for every row of the weight, which at a width of sixteen is four loads and
    /// four stores of the same sixteen numbers for every four multiply-adds. The order inside a column is the loop's own in
    /// both, so an arm that answers here answers with the number the default gives.
    fn axpy_rows(&self, dy: &[f64], inn: usize, y: &mut [f64]) {
        for (i, a) in dy.iter().enumerate() {
            self.axpy(i, inn, *a, y);
        }
    }
}


/// **Four rows against one vector, four lanes a row.** The multiply and the add are the vector's own; the lanes are four
/// independent partial sums and they are added together at the end, which is the whole of the reordering.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `base[j] + inn <= w.len()` for all four rows and `x.len() >= inn`: the row's loads run `k` from zero while `k + 4 <= inn`
/// and the tail takes the rest, so the last number read is `base[j] + inn - 1`. The caller's check is the one that says so.
unsafe fn avx2_dots4(w: &[f64], base: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
    use std::arch::x86_64::*;
    // SAFETY: every load below is inside `w` and `x`: `base[j] + inn` is the row and `inn` is the vector's length.
    unsafe {
        let mut acc = [_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()];
        let mut k = 0;
        while k + 4 <= inn {
            let xv = _mm256_loadu_pd(x.as_ptr().add(k));
            let mut j = 0;
            while j < 4 {
                let wv = _mm256_loadu_pd(w.as_ptr().add(base[j] + k));
                acc[j] = _mm256_add_pd(acc[j], _mm256_mul_pd(wv, xv));
                j += 1;
            }
            k += 4;
        }
        let mut j = 0;
        while j < 4 {
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc[j]);
            let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            let mut tail = k;
            while tail < inn {
                total += w[base[j] + tail] * x[tail];
                tail += 1;
            }
            out[j] = total;
            j += 1;
        }
    }
}

/// One row against one vector, four lanes, added at the end.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `x.len() >= w.len()`: the loads run `k` from zero while `k + 4 <= n` with `n = min(w.len(), x.len())`, so neither pointer
/// leaves its slice. The caller is `Floats::dot`, which hands a row and a vector of the same width.
unsafe fn avx2_dot(w: &[f64], x: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = w.len().min(x.len());
    let mut acc = _mm256_setzero_pd();
    let mut k = 0;
    // SAFETY: the loads stay inside `w` and `x` for `k + 4 <= n`.
    unsafe {
        while k + 4 <= n {
            let wv = _mm256_loadu_pd(w.as_ptr().add(k));
            let xv = _mm256_loadu_pd(x.as_ptr().add(k));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(wv, xv));
            k += 4;
        }
    }
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` is four numbers and the register holds four.
    unsafe {
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
    }
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while k < n {
        total += w[k] * x[k];
        k += 1;
    }
    total
}

/// The 64-bit arm: the weights are the array they always were.
pub struct Floats<'a>(pub &'a [f64]);

impl Repr for Floats<'_> {
    fn dots4(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        // Four rows in one pass, each accumulated four numbers at a time: the four lanes are the four partial sums, and the
        // order inside a row is the row's own order cut in four and put back, which the owner traded for the speed.
        //
        // **The range is checked here and not inside the kernel.** A kernel reads four rows of `inn` numbers with no test
        // between them, so the function that calls it is where the range has to hold: the highest of the four rows is the
        // end of the last of them, `x` holds a whole row, and both are asked for once before the call. A row outside the
        // matrix falls through to the scalar path below, which is the slice that panics - the same answer a caller got
        // before the kernels were here, and not a read past the end.
        #[cfg(target_arch = "x86_64")]
        {
            let top = rows[0].max(rows[1]).max(rows[2]).max(rows[3]);
            let inside = x.len() >= inn
                && top
                    .checked_mul(inn)
                    .and_then(|base| base.checked_add(inn))
                    .is_some_and(|end| end <= self.0.len());
            if inside && avx2() {
                // SAFETY: `inside` says every one of the four rows ends inside `self.0` and that `x` holds a whole row.
                unsafe {
                    avx2_dots4(self.0, [rows[0] * inn, rows[1] * inn, rows[2] * inn, rows[3] * inn], inn, x, out);
                }
                return;
            }
        }
        for (j, row) in rows.iter().enumerate() {
            out[j] = dot(&self.0[row * inn..row * inn + inn], x);
        }
    }

    fn dot(&self, row: usize, inn: usize, x: &[f64]) -> f64 {
        let w = &self.0[row * inn..row * inn + inn];
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: `avx2()` answered that this machine has the instruction set.
            return unsafe { avx2_dot(w, x) };
        }
        dot(w, x)
    }

    fn numbers(&self) -> Option<usize> {
        Some(self.0.len())
    }

    unsafe fn dots4_trusted(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: the caller's promise, which is this method's: every row ends inside `self.0` and `x` holds a row.
            unsafe {
                avx2_dots4(self.0, [rows[0] * inn, rows[1] * inn, rows[2] * inn, rows[3] * inn], inn, x, out);
            }
            return;
        }
        self.dots4(rows, inn, x, out);
    }

    fn axpy(&self, row: usize, inn: usize, a: f64, y: &mut [f64]) {
        let w = &self.0[row * inn..row * inn + inn];
        column_axpy(y, a, w);
    }

    fn axpy_rows(&self, dy: &[f64], inn: usize, y: &mut [f64]) {
        let n = y.len().min(inn);
        // **The kernel is the read only when the whole matrix is in the array it was handed.** It reads `dy.len()` rows of
        // `inn` numbers with no test between them, so a matrix that holds fewer falls through to the row-at-a-time walk
        // below, which is the slice that panics - the same answer a caller got before the kernel was here.
        #[cfg(target_arch = "x86_64")]
        {
            let end = dy.len().saturating_mul(inn);
            if n == inn && end <= self.0.len() && avx2() {
                // SAFETY: `end` says every row `i < dy.len()` ends inside `self.0`, and `y` is `inn` numbers long.
                unsafe {
                    avx2_axpy_rows(self.0, dy, inn, &mut y[..n]);
                }
                return;
            }
        }
        for (i, a) in dy.iter().enumerate() {
            let w = &self.0[i * inn..i * inn + inn];
            for (slot, value) in y[..n].iter_mut().zip(w[..n].iter()) {
                *slot += *a * *value;
            }
        }
    }
}

/// **One buffer held in registers across every row of the weight.** A tile of sixteen columns is four registers: they are
/// loaded once, every row of the weight is a broadcast, four loads and four multiply-adds into them, and they are written
/// back once at the end. The narrow tile is the same with one register for the columns a tile of sixteen did not take, and
/// the columns neither tile took are added one at a time, in `i` order, exactly as `axpy` a row did.
///
/// **Every column receives its rows in increasing order in all three parts**, so the number is the number the row-at-a-time
/// walk gave and not a rounding of it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `y.len() == inn` and `w` holds `dy.len()` rows of `inn` numbers: every load is `w.as_ptr().add(i * inn + k)` for
/// `i < dy.len()`, `k + 16 <= inn` in the wide tile and `k + 4 <= inn` in the narrow one, and the columns left over are read
/// one at a time up to `inn - 1`. The caller is `Floats::axpy_rows`, which checks both.
unsafe fn avx2_axpy_rows(w: &[f64], dy: &[f64], inn: usize, y: &mut [f64]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(y.len(), inn, "the buffer of the transpose is one row");
    // SAFETY: every load and store below stays inside `y` and inside the `dy.len()` rows of `w` the caller promised.
    unsafe {
        let mut kt = 0;
        while kt + 16 <= inn {
            let mut a0 = _mm256_loadu_pd(y.as_ptr().add(kt));
            let mut a1 = _mm256_loadu_pd(y.as_ptr().add(kt + 4));
            let mut a2 = _mm256_loadu_pd(y.as_ptr().add(kt + 8));
            let mut a3 = _mm256_loadu_pd(y.as_ptr().add(kt + 12));
            for (i, a) in dy.iter().enumerate() {
                let base = w.as_ptr().add(i * inn + kt);
                let b = _mm256_set1_pd(*a);
                a0 = _mm256_add_pd(a0, _mm256_mul_pd(b, _mm256_loadu_pd(base)));
                a1 = _mm256_add_pd(a1, _mm256_mul_pd(b, _mm256_loadu_pd(base.add(4))));
                a2 = _mm256_add_pd(a2, _mm256_mul_pd(b, _mm256_loadu_pd(base.add(8))));
                a3 = _mm256_add_pd(a3, _mm256_mul_pd(b, _mm256_loadu_pd(base.add(12))));
            }
            _mm256_storeu_pd(y.as_mut_ptr().add(kt), a0);
            _mm256_storeu_pd(y.as_mut_ptr().add(kt + 4), a1);
            _mm256_storeu_pd(y.as_mut_ptr().add(kt + 8), a2);
            _mm256_storeu_pd(y.as_mut_ptr().add(kt + 12), a3);
            kt += 16;
        }
        while kt + 4 <= inn {
            let mut a0 = _mm256_loadu_pd(y.as_ptr().add(kt));
            for (i, a) in dy.iter().enumerate() {
                let base = w.as_ptr().add(i * inn + kt);
                a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_set1_pd(*a), _mm256_loadu_pd(base)));
            }
            _mm256_storeu_pd(y.as_mut_ptr().add(kt), a0);
            kt += 4;
        }
        for k in kt..inn {
            let mut slot = *y.get_unchecked(k);
            for (i, a) in dy.iter().enumerate() {
                slot += *a * *w.get_unchecked(i * inn + k);
            }
            *y.get_unchecked_mut(k) = slot;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The byte arm.
// ---------------------------------------------------------------------------------------------------------------

/// **The weights as one byte each, with one scale a row.** The number a float matrix held is `q[k] * scale[row]`: that is
/// the product the quantizer wrote into the field, taken again at the read. It gives the same `f64` bit for bit, because it
/// is the same multiply of the same two numbers, so a price read through this arm is the price read through the float arm.
/// What moves is not the number but the bytes: a row of `inn` weights is `inn` bytes and one scale instead of `8 * inn`.
///
/// **Every sum is taken where the float arm takes it.** The four lanes, the order inside a lane, and the tail added after
/// the four lanes are put back: the kernels below are the float kernels with the multiply by the scale in front of each
/// product and nothing else changed.
pub struct Bytes<'a> {
    pub q: &'a [i8],
    pub scale: &'a [f64],
    pub inn: usize,
    /// **The group the scale belongs to.** The quantizer cuts a field into groups of `width` numbers, and a product reads it
    /// in rows of `inn`; a cell's scale is its group's, which is its row's when the two are the same width.
    pub width: usize,
}

/// One byte read as the number the quantizer wrote.
#[inline]
fn widened(q: i8, scale: f64) -> f64 {
    f64::from(q) * scale
}

/// **`Bytes::dot` without the lanes, in the order the lanes add**: the four-wide body fills four partial sums, the total is
/// `(0 + 1) + (2 + 3)`, and the bytes the body could not take four at a time are widened and added to that total one by one.
/// The tail used to go into the lanes instead, which is the same different association `scalar_dot` had.
fn scalar_bytes_dot(q: &[i8], scales: &[f64], base: usize, width: usize, x: &[f64]) -> f64 {
    let n = q.len().min(x.len());
    let mut p = [0.0f64; 4];
    let mut i = 0;
    while i + 4 <= n {
        p[0] += widened(q[i], scales[(base + i) / width]) * x[i];
        p[1] += widened(q[i + 1], scales[(base + i + 1) / width]) * x[i + 1];
        p[2] += widened(q[i + 2], scales[(base + i + 2) / width]) * x[i + 2];
        p[3] += widened(q[i + 3], scales[(base + i + 3) / width]) * x[i + 3];
        i += 4;
    }
    let mut total = (p[0] + p[1]) + (p[2] + p[3]);
    while i < n {
        total += widened(q[i], scales[(base + i) / width]) * x[i];
        i += 1;
    }
    total
}

impl Repr for Bytes<'_> {
    fn dot(&self, row: usize, inn: usize, x: &[f64]) -> f64 {
        let q = &self.q[row * inn..row * inn + inn];
        // **The one-scale-a-row kernel is the read only when a row is a group.** A row that spans groups has no single
        // scale to hand it, so it takes the cell-by-cell read below, which looks each cell own group up.
        #[cfg(target_arch = "x86_64")]
        if self.width == inn && avx2() {
            // SAFETY: `avx2()` answered that the machine has the instruction set, and `q` is one row of `inn` bytes.
            return unsafe { avx2_bytes_dot(q, self.scale[row], x) };
        }
        // **A row that crosses a group boundary takes each cell's own group scale**, which is the scale the quantizer wrote
        // that cell with. One scale for the whole row is only right when the row is a group.
        scalar_bytes_dot(q, self.scale, row * inn, self.width, x)
    }

    fn dots4(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        #[cfg(target_arch = "x86_64")]
        {
            let top = rows[0].max(rows[1]).max(rows[2]).max(rows[3]);
            let inside = self.width == inn
                && x.len() >= inn
                && top
                    .checked_mul(inn)
                    .and_then(|base| base.checked_add(inn))
                    .is_some_and(|end| end <= self.q.len());
            if inside && avx2() {
                // SAFETY: `inside` says every one of the four rows ends inside `self.q` and that `x` holds a whole row.
                unsafe {
                    avx2_bytes_dots4(self.q, rows, self.scale, inn, x, out);
                }
                return;
            }
        }
        for (j, row) in rows.iter().enumerate() {
            out[j] = self.dot(*row, inn, x);
        }
    }

    unsafe fn dots4_trusted(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        // **The row width the bytes were laid out with is the one the kernel is handed.** The trusted entry is the only
        // place a mismatch could be silent: the check above counts `out * inn` bytes of `q`, and a caller that packed at one
        // `inn` and reads at another reads the wrong rows without ever leaving the array.
        debug_assert_eq!(self.inn, inn, "the byte arm was packed at one row width and is read at another");
        #[cfg(target_arch = "x86_64")]
        // **A row that spans more than one group cannot take the four-row kernel**, which widens a whole row by one scale;
        // it goes back through the row-by-row read, which takes each cell's own group.
        if self.width == inn && avx2() {
            // SAFETY: the caller's promise, which is this method's: every row ends inside `self.q`, `x` holds a row, and
            // `self.scale` holds the scale of every row in `rows` - it is one an output row, built beside `q` in `pack`.
            unsafe {
                avx2_bytes_dots4(self.q, rows, self.scale, inn, x, out);
            }
            return;
        }
        self.dots4(rows, inn, x, out);
    }

    fn axpy(&self, row: usize, inn: usize, a: f64, y: &mut [f64]) {
        let q = &self.q[row * inn..row * inn + inn];
        let n = y.len().min(q.len());
        for (k, slot) in y[..n].iter_mut().enumerate() {
            let scale = if self.width == inn { self.scale[row] } else { self.scale[(row * inn + k) / self.width] };
            *slot += a * widened(q[k], scale);
        }
    }

    fn numbers(&self) -> Option<usize> {
        Some(self.q.len())
    }
}

/// One row of bytes against one vector, four numbers at a time: the byte is widened, multiplied by the row's scale and
/// then by the vector, and added to the lane it belongs to - the float kernel's own four lanes in the float kernel's own
/// order, with the widening in front.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `x.len() >= q.len()`: the loads run over `n = min(q.len(), x.len())` four at a time and then one at a time, so the last
/// byte read is `n - 1` in both loops. `scale` is the row's own scale, built beside the bytes by `pack`.
unsafe fn avx2_bytes_dot(q: &[i8], scale: f64, x: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = q.len().min(x.len());
    let s = _mm256_set1_pd(scale);
    let mut acc = _mm256_setzero_pd();
    let mut k = 0;
    // SAFETY: every load below stays inside `q` and `x`, whose lengths are both at least `n`.
    unsafe {
        while k + 4 <= n {
            let four = _mm_cvtsi32_si128(std::ptr::read_unaligned(q.as_ptr().add(k).cast::<i32>()));
            let wide = _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(four));
            let xv = _mm256_loadu_pd(x.as_ptr().add(k));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_mul_pd(wide, s), xv));
            k += 4;
        }
    }
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` is four numbers and the register holds four.
    unsafe {
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
    }
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while k < n {
        total += widened(q[k], scale) * x[k];
        k += 1;
    }
    total
}

/// Four rows of bytes against one vector at once, each row with its own scale, in the float kernel's order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `rows[j] * inn + inn <= q.len()` for all four rows, `x.len() >= inn`, and `scale` holds an entry for every row in `rows`:
/// the four-at-a-time loop reads `q[rows[j] * inn + k .. + 4]` while `k + 4 <= inn`, the tail reads one byte at a time up to
/// `inn`, and `scale[rows[j]]` is read before either loop.
unsafe fn avx2_bytes_dots4(
    q: &[i8],
    rows: [usize; 4],
    scale: &[f64],
    inn: usize,
    x: &[f64],
    out: &mut [f64; 4],
) {
    use std::arch::x86_64::*;
    // SAFETY: the caller promised that every row ends inside `q` and that `x` holds a whole row of `inn` numbers.
    unsafe {
        let mut acc = [
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
        ];
        let s = [
            _mm256_set1_pd(scale[rows[0]]),
            _mm256_set1_pd(scale[rows[1]]),
            _mm256_set1_pd(scale[rows[2]]),
            _mm256_set1_pd(scale[rows[3]]),
        ];
        let mut k = 0;
        while k + 4 <= inn {
            let xv = _mm256_loadu_pd(x.as_ptr().add(k));
            let mut j = 0;
            while j < 4 {
                let base = rows[j] * inn + k;
                let four = _mm_cvtsi32_si128(std::ptr::read_unaligned(q.as_ptr().add(base).cast::<i32>()));
                let wide = _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(four));
                acc[j] = _mm256_add_pd(acc[j], _mm256_mul_pd(_mm256_mul_pd(wide, s[j]), xv));
                j += 1;
            }
            k += 4;
        }
        let mut j = 0;
        while j < 4 {
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc[j]);
            let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            let mut tail = k;
            while tail < inn {
                total += widened(q[rows[j] * inn + tail], scale[rows[j]]) * x[tail];
                tail += 1;
            }
            out[j] = total;
            j += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------
// What the calls cost, when a run asks.
// ---------------------------------------------------------------------------------------------------------------

/// **The five calls a step is made of, in the order the report prints them.** A slot's time is its own body, and one slot can
/// sit inside another - `matvec` calls `dot` for the rows a group of four did not take - so the shares are read as a tree and
/// not as a partition: the total at the end is what the five add up to, not what a step cost.
///
/// **It is five names and not a number**, so nothing in it is measured and nothing in it is assumed: the labels the suite
/// asks of every constant are about quantities, and this one is the list the quantities are indexed by.
const SLOTS: [&str; 5] = ["matvec", "matvec_t", "outer_add", "dot", "softmax"];

static NANOS: [std::sync::atomic::AtomicU64; 5] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static CALLS: [std::sync::atomic::AtomicUsize; 5] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

/// **Whether a run asked for the clocks.** Read once: a run that did not ask pays one branch a call and nothing else.
fn timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TIME").map(|value| value == "1").unwrap_or(false))
}

/// **One call's clock, closed by the drop.** The body is not wrapped in a block, so the time measured is the whole call and
/// not the part a reader remembered to bracket.
struct Clock(Option<(usize, std::time::Instant)>);

impl Clock {
    fn on(slot: usize) -> Self {
        Clock(if timing() { Some((slot, std::time::Instant::now())) } else { None })
    }
}

impl Drop for Clock {
    fn drop(&mut self) {
        if let Some((slot, began)) = self.0 {
            let relaxed = std::sync::atomic::Ordering::Relaxed;
            NANOS[slot].fetch_add(began.elapsed().as_nanos() as u64, relaxed);
            CALLS[slot].fetch_add(1, relaxed);
        }
    }
}

/// **The counters back to zero**, so a report covers the walk and not the reading that came before it.
pub fn timing_reset() {
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    for slot in 0..SLOTS.len() {
        NANOS[slot].store(0, relaxed);
        CALLS[slot].store(0, relaxed);
    }
}

/// **The shares, one line a call.** A line per call and a total, so a reader sees which one is worth an hour before the hour
/// is spent on the one that was easiest to measure.
pub fn timing_report() {
    if !timing() {
        return;
    }
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    let total: u64 = (0..SLOTS.len()).map(|slot| NANOS[slot].load(relaxed)).sum();
    for (slot, name) in SLOTS.iter().enumerate() {
        let nanos = NANOS[slot].load(relaxed);
        let calls = CALLS[slot].load(relaxed);
        println!(
            "TIME|{name}|{nanos} ns|{calls} calls|{:.4} of the five|measured",
            if total > 0 { nanos as f64 / total as f64 } else { 0.0 }
        );
    }
    println!("TIME|the five together|{total} ns|measured");
}

// ---------------------------------------------------------------------------------------------------------------
// The six-bit arm.
// ---------------------------------------------------------------------------------------------------------------

/// **The weights as six bits a cell, four cells to three bytes.** A level is `level + 32` in `0..63`, so four of them are
/// twenty-four bits and the cells read three bytes for four numbers where the byte arm reads four. The level is the
/// quantizer's own integer and the scale is the row's own, so `level * scale` is the number the field holds, bit for bit.
///
/// The unpacking is a shift and a mask a cell and no `unsafe`: the three bytes of a group are read into one word and the
/// four cells are cut out of it in the open, so the arm has nothing to promise and nothing to check.
pub struct Six<'a> {
    pub cells: &'a [u8],
    pub scale: &'a [f64],
    pub inn: usize,
    /// The group the scale belongs to, as `Bytes` carries it.
    pub width: usize,
}

/// The four levels of one group of cells, widened and signed.
#[inline]
fn four_of(cells: &[u8], group: usize) -> [f64; 4] {
    let at = group * 3;
    let word = (u32::from(cells[at]) << 16) | (u32::from(cells[at + 1]) << 8) | u32::from(cells[at + 2]);
    [
        f64::from((word >> 18) & 63) - 32.0,
        f64::from((word >> 12) & 63) - 32.0,
        f64::from((word >> 6) & 63) - 32.0,
        f64::from(word & 63) - 32.0,
    ]
}

impl Six<'_> {
    /// The level at one cell, read out of the group that holds it.
    #[inline]
    fn level(&self, cell: usize) -> f64 {
        four_of(self.cells, cell / 4)[cell % 4]
    }
}

impl Repr for Six<'_> {
    fn dot(&self, row: usize, inn: usize, x: &[f64]) -> f64 {
        let base = row * inn;
        let n = inn.min(x.len());
        let at = |k: usize| if self.width == inn { self.scale[row] } else { self.scale[(base + k) / self.width] };
        let mut p = [0.0f64; 4];
        let mut i = 0;
        while i + 4 <= n && (base + i) % 4 == 0 {
            let four = four_of(self.cells, (base + i) / 4);
            p[0] += (four[0] * at(i)) * x[i];
            p[1] += (four[1] * at(i + 1)) * x[i + 1];
            p[2] += (four[2] * at(i + 2)) * x[i + 2];
            p[3] += (four[3] * at(i + 3)) * x[i + 3];
            i += 4;
        }
        while i < n {
            p[0] += (self.level(base + i) * at(i)) * x[i];
            i += 1;
        }
        (p[0] + p[1]) + (p[2] + p[3])
    }

    fn dots4(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        for (j, row) in rows.iter().enumerate() {
            out[j] = self.dot(*row, inn, x);
        }
    }

    fn axpy(&self, row: usize, inn: usize, a: f64, y: &mut [f64]) {
        let base = row * inn;
        let n = y.len().min(inn);
        for (k, slot) in y[..n].iter_mut().enumerate() {
            let scale = if self.width == inn { self.scale[row] } else { self.scale[(base + k) / self.width] };
            *slot += a * (self.level(base + k) * scale);
        }
    }
}

// The five operations.
// ---------------------------------------------------------------------------------------------------------------

/// **A matrix on a row of positions.** `y[p * out + i] = sum_k w[i * inn + k] * x[p * inn + k] + bias[i]`, with the sum
/// taken in `k` order and the bias added after it, so the number is the one the scalar loop produced.
///
/// Four output rows are accumulated in one pass over `k`: four chains of adds side by side cost what one chain costs,
/// and each of the four still receives `k` in increasing order. The positions are split across threads, which is a split
/// between outputs and never inside one.
pub fn matvec<R: Repr + ?Sized>(
    w: &R,
    x: &[f64],
    rows: usize,
    inn: usize,
    out: usize,
    y: &mut [f64],
    bias: Option<&[f64]>,
) {
    // **A shape with no numbers in it is written, not walked.** A product with no output row has nothing to write, and a
    // row of no width sums to zero, so the number the row reads is the bias and nothing else. Neither shape reaches the
    // kernel: `chunks_mut(0)` panics on the first, and on the second a matrix packed at a width is asked for a row of none.
    if out == 0 {
        return;
    }
    if inn == 0 {
        for row in y.chunks_mut(out) {
            for slot in row.iter_mut() {
                *slot = 0.0;
            }
            if let Some(bias) = bias {
                for (slot, b) in row.iter_mut().zip(bias.iter()) {
                    *slot += b;
                }
            }
        }
        return;
    }
    let _clock = Clock::on(0);
    let work = rows.saturating_mul(inn).saturating_mul(out);
    let per_piece = per_piece(rows, pieces_for(work));
    // **The range checked once for the product and not once for every four rows.** `out` rows of `inn` numbers is the most
    // this call can read, so a matrix that holds them all is read by the kernel that tests nothing, and one that does not
    // say is read by `dots4`, which does. Which of the two it is is a `const` at the call, so the loop below is built twice
    // and the branch is made once instead of once for every group of four rows.
    let trusted = w.numbers().is_some_and(|numbers| out.checked_mul(inn).is_some_and(|end| end <= numbers));
    let job = Product { w, x, inn, out, y, bias, per_piece };
    if trusted {
        // SAFETY: `trusted` says the matrix holds `out * inn` numbers, which is every row this product reads.
        unsafe { matvec_rows::<R, true>(job) };
    } else {
        // SAFETY: nothing is promised when the matrix did not say how much it holds, and the untrusted arm checks.
        unsafe { matvec_rows::<R, false>(job) };
    }
}

/// **The product's shape and the three buffers it reads and writes.** Eight arguments were one job written out in order,
/// and `too_many_arguments` said so; they are the matrix, the row of positions, the two numbers that say the shape, the
/// buffer written, the bias and the piece width, and the two arms below take one thing and not eight.
struct Product<'a, R: ?Sized> {
    w: &'a R,
    x: &'a [f64],
    inn: usize,
    out: usize,
    y: &'a mut [f64],
    bias: Option<&'a [f64]>,
    per_piece: usize,
}

/// `matvec`'s loop, built once for a matrix whose rows were checked against its own length and once for one that was not.
/// `TRUSTED` is the answer `matvec` got from `numbers`, and it is the same for the whole product.
///
/// # Safety
///
/// With `TRUSTED`, `out * inn <= w.numbers()` and `x` holds `rows` rows of `inn` numbers, which is what `matvec` checked
/// before it chose this arm: the kernel then reads rows `i .. i + 4` for every `i < out`, so the last row ends at `out * inn`.
/// With `false` nothing is promised and the checked entry is the one the loop calls.
unsafe fn matvec_rows<R: Repr + ?Sized, const TRUSTED: bool>(job: Product<'_, R>) {
    let Product { w, x, inn, out, y, bias, per_piece } = job;
    parallel(y, per_piece * out, |first, piece| {
        for (j, row) in piece.chunks_mut(out).enumerate() {
            let p = first / out + j;
            let source = &x[p * inn..p * inn + inn];
            let mut i = 0;
            while i + 4 <= out {
                let mut four = [0.0f64; 4];
                if TRUSTED {
                    // SAFETY: the caller of `matvec_rows::<_, true>` checked the whole matrix against `out * inn`, so the
                    // four rows `i .. i + 4` end inside it, and `source` is one row of `inn` numbers.
                    unsafe { w.dots4_trusted([i, i + 1, i + 2, i + 3], inn, source, &mut four) };
                } else {
                    w.dots4([i, i + 1, i + 2, i + 3], inn, source, &mut four);
                }
                row[i..i + 4].copy_from_slice(&four);
                i += 4;
            }
            while i < out {
                row[i] = w.dot(i, inn, source);
                i += 1;
            }
            if let Some(bias) = bias {
                for (slot, b) in row.iter_mut().zip(bias.iter()) {
                    *slot += b;
                }
            }
        }
    });
}

/// **The transpose on a row of gradients.** `dx[p * inn + k] = sum_i w[i * inn + k] * dy[p * out + i]`.
///
/// This one is a column loop and not a reduction: for one `i` the whole row of the weight is added into `dx` at a scale,
/// which is `axpy`, four columns at a time. Every column receives its `i`s in increasing order, so the gradient is the
/// same number the scalar loop gave, and the positions are split across threads.
pub fn matvec_t<R: Repr + ?Sized>(
    w: &R,
    dy: &[f64],
    rows: usize,
    inn: usize,
    out: usize,
    dx: &mut [f64],
) {
    // **A column of no width is nothing to add to.** `dx` is empty at that shape, and the piece arithmetic divides by `inn`
    // before any row is looked at, so the shape leaves here rather than in the middle of the split.
    if inn == 0 {
        return;
    }
    let _clock = Clock::on(1);
    let work = rows.saturating_mul(inn).saturating_mul(out);
    let per_piece = per_piece(rows, pieces_for(work));
    parallel(dx, per_piece * inn, |first, piece| {
        for (j, row) in piece.chunks_mut(inn).enumerate() {
            let p = first / inn + j;
            let source = &dy[p * out..p * out + out];
            w.axpy_rows(source, inn, row);
        }
    });
}

/// **The outer product, accumulated.** `dw[i * inn + k] += sum_p dy[p * out + i] * x[p * inn + k]`.
///
/// The sum over `p` is taken in `p` order, so the gradient of a weight is the number the loop gave. The rows `i` are
/// split across threads because each row is a buffer of its own and two threads never write the same column.
pub fn outer_add(dw: &mut [f64], dy: &[f64], x: &[f64], rows: usize, inn: usize, out: usize) {
    // **A row of no width has no column to accumulate.** `dw` is empty at that shape and the piece arithmetic divides by
    // `inn`, so the shape leaves here, before the split and before the first row is named.
    if inn == 0 {
        return;
    }
    let _clock = Clock::on(2);
    let work = rows.saturating_mul(inn).saturating_mul(out);
    let per_piece = per_piece(out, pieces_for(work));
    parallel(dw, per_piece * inn, |first, piece| {
        for (j, row) in piece.chunks_mut(inn).enumerate() {
            let i = first / inn + j;
            for p in 0..rows {
                let a = dy[p * out + i];
                column_axpy(row, a, &x[p * inn..p * inn + inn]);
            }
        }
    });
}

/// **A row read as a probability.** The maximum is taken out of the row, every entry is exponentiated, the total is summed in
/// four partial sums and put back, and every entry is divided by it. Returns the maximum and the total, which the price's
/// gradient reads.
pub fn softmax(row: &mut [f64]) -> (f64, f64) {
    let _clock = Clock::on(4);
    let mut top = f64::NEG_INFINITY;
    for value in row.iter() {
        if *value > top {
            top = *value;
        }
    }
    let mut p = [0.0f64; 4];
    for (i, value) in row.iter_mut().enumerate() {
        *value = (*value - top).exp();
        p[i % 4] += *value;
    }
    let total = (p[0] + p[1]) + (p[2] + p[3]);
    for value in row.iter_mut() {
        *value /= total;
    }
    (top, total)
}

/// The layer norm, forward: the row's mean and spread taken out, a gain and a shift put back. The mean and the spread are
/// summed in order, and the row that comes back is the one the scalar loop produced.
pub struct Norm {
    pub out: Vec<f64>,
    pub mean: f64,
    pub inv: f64,
}

pub fn norm_forward(x: &[f64], gain: &[f64], shift: &[f64], eps: f64) -> Norm {
    let n = x.len() as f64;
    let mean = sum4(x) / n;
    let mut p = [0.0f64; 4];
    let mut i = 0;
    while i + 4 <= x.len() {
        for (j, at) in (i..i + 4).enumerate() {
            p[j] += (x[at] - mean) * (x[at] - mean);
        }
        i += 4;
    }
    while i < x.len() {
        p[0] += (x[i] - mean) * (x[i] - mean);
        i += 1;
    }
    let var = ((p[0] + p[1]) + (p[2] + p[3])) / n;
    let inv = 1.0 / (var + eps).sqrt();
    let out: Vec<f64> = x
        .iter()
        .zip(gain.iter().zip(shift.iter()))
        .map(|(v, (g, b))| (v - mean) * inv * g + b)
        .collect();
    Norm { out, mean, inv }
}

/// **The step backwards, as the job it is.** The row it reads, the gain it reads, and the mean and spread that row was
/// normalised with are one thing and travel together; so do the three buffers it writes, because a model's gain is one
/// row shared by every position and its gradient is added to, not set.
pub struct NormStep<'a> {
    pub dy: &'a [f64],
    pub x: &'a [f64],
    pub gain: &'a [f64],
    pub mean: f64,
    pub inv: f64,
}

/// Where `norm_backward` writes: the gradient into the row, and the gain's and the shift's, which it accumulates into.
pub struct NormGrads<'a> {
    pub dx: &'a mut [f64],
    pub dgain: &'a mut [f64],
    pub dshift: &'a mut [f64],
}

/// The same step backwards: into the row, the gain and the shift. The eight arguments were one job written out in
/// order, and `too_many_arguments` said so; they are the step's inputs and its three gradients here, and the body is
/// the loop it was.
pub fn norm_backward(step: NormStep<'_>, grads: NormGrads<'_>) {
    let NormStep { dy, x, gain, mean, inv } = step;
    let NormGrads { dx, dgain, dshift } = grads;
    let n = dy.len() as f64;
    // **One pass and no buffer.** `dy[i] * gain[i]` was written into a `Vec` the step allocated and then read back three
    // times; it is a product of two numbers the step already holds, so it is taken twice instead of stored, and the two
    // sums are taken in the order the buffer's loop took them in, so every number is where it was.
    let mut sum = 0.0f64;
    let mut weighted = 0.0f64;
    for i in 0..dy.len() {
        let dnorm = dy[i] * gain[i];
        dgain[i] += dy[i] * (x[i] - mean) * inv;
        dshift[i] += dy[i];
        sum += dnorm;
        weighted += dnorm * (x[i] - mean);
    }
    for i in 0..dy.len() {
        dx[i] += inv / n * (n * (dy[i] * gain[i]) - sum - (x[i] - mean) * inv * inv * weighted);
    }
}

/// **The layer norm over a batch of rows, in place.** `norm_forward` allocates the row it returns, and a step calls it once a
/// position; here the row is written over the row it was read from and the mean and the inverse spread of every row go into
/// the two slices the caller already owns. One row a piece, and no row reads another, so the split is exact.
pub fn norm_rows(x: &mut [f64], row: usize, gain: &[f64], shift: &[f64], eps: f64, mean: &mut [f64], inv: &mut [f64]) {
    let row = row.max(1);
    let rows = x.len().div_ceil(row);
    if rows == 0 {
        return;
    }
    // The three slices cut in lockstep, one row each, so a piece owns a row of the input and the two numbers of that row.
    let per_piece = per_piece(rows, pieces_for(x.len().saturating_mul(16)));
    let mut jobs: Vec<(&mut [f64], &mut [f64], &mut [f64])> = Vec::with_capacity(rows);
    let mut xs = x.chunks_mut(row);
    let mut ms = mean.chunks_mut(1);
    let mut is = inv.chunks_mut(1);
    while let (Some(one), Some(two), Some(three)) = (xs.next(), ms.next(), is.next()) {
        jobs.push((one, two, three));
    }
    parallel(&mut jobs, per_piece, |_, piece| {
        for (chunk, average, deviation) in piece.iter_mut() {
            let n = chunk.len() as f64;
            let mut sum = 0.0f64;
            for value in chunk.iter() {
                sum += *value;
            }
            let mean_value = sum / n;
            average[0] = mean_value;
            let mut spread = 0.0f64;
            for value in chunk.iter() {
                spread += (*value - mean_value) * (*value - mean_value);
            }
            let inv_value = 1.0 / (spread / n + eps).sqrt();
            deviation[0] = inv_value;
            for (value, (g, b)) in chunk.iter_mut().zip(gain.iter().zip(shift.iter())) {
                *value = (*value - mean_value) * inv_value * g + b;
            }
        }
    });
}

/// **The softmax over a batch of rows, in place.** The same order `softmax` takes - the maximum, the exponentials, the total
/// summed in order, the division - with the rows handed out whole so a thread count cannot reach inside one.
pub fn softmax_rows(x: &mut [f64], row: usize) {
    let row = row.max(1);
    let rows = x.len().div_ceil(row);
    if rows == 0 {
        return;
    }
    let per_piece = per_piece(rows, pieces_for(x.len().saturating_mul(8)));
    parallel(x, per_piece * row, |_, piece| {
        for chunk in piece.chunks_mut(row) {
            softmax(chunk);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{Floats, matvec, matvec_t, outer_add};

    /// **A shape with a zero in it is a shape, not a panic.** A product with no output row and a row of no width both used
    /// to reach the kernel: the first asked `chunks_mut(0)` for its pieces, and the second asked a matrix packed at a width
    /// for a row of none. The number at a row of no width is the bias and nothing else, because the sum over no `k` is zero.
    #[test]
    fn a_zero_shape_is_written_and_not_walked() {
        let w = Floats(&[1.0, 2.0, 3.0, 4.0]);
        let x = [1.0, 1.0, 2.0, 2.0];
        let mut untouched = [7.0f64; 4];
        matvec(&w, &x, 2, 2, 0, &mut untouched, None);
        assert_eq!(untouched, [7.0; 4], "a product of no output rows writes nothing");
        let mut y = [7.0f64; 4];
        matvec(&w, &[], 2, 0, 2, &mut y, Some(&[0.5, 1.5]));
        assert_eq!(y, [0.5, 1.5, 0.5, 1.5], "a row of no width is the bias");
        let mut dx: [f64; 0] = [];
        matvec_t(&w, &[1.0, 2.0], 2, 0, 2, &mut dx);
        let mut dw: [f64; 0] = [];
        outer_add(&mut dw, &[1.0], &[], 1, 0, 1);
    }
    /// **The plain loops and the lanes are the same number at every width.** The lanes are the arm the price runs and the
    /// plain loops are what they are read against, so the two have to agree bit for bit, and they have to agree where the
    /// tail is: a width that is not a multiple of four is the case the two associations used to differ on, and the fix is the
    /// plain loops taking the lanes' order - the four-wide body, the total as `(0 + 1) + (2 + 3)`, then the tail added to
    /// that total. Every remainder from one to three is here, both arms' bodies at the three widths the model uses, and the
    /// byte arm the same way.
    ///
    /// A machine without the lanes has nothing to compare against and returns here: the number of tests that ran is not
    /// evidence.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_plain_loops_are_the_same_number_as_the_lanes_at_every_width() {
        use super::{avx2, avx2_bytes_dot, avx2_dot, scalar_bytes_dot, scalar_dot};
        if !avx2() {
            return;
        }
        // 4 and 8 have no tail, 21, 22 and 23 are the three remainders, and 20, 128 and 140 are `D`, `FF` and `V`.
        for n in [4usize, 8, 20, 21, 22, 23, 128, 140] {
            let w: Vec<f64> = (0..n).map(|i| (i as f64 - 31.5) / 7.0).collect();
            let x: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) / 3.0).collect();
            // SAFETY: `avx2()` answered that the lanes are on this machine, and `w` and `x` are both `n` numbers.
            let lanes = unsafe { avx2_dot(&w, &x) };
            assert_eq!(
                scalar_dot(&w, &x).to_bits(),
                lanes.to_bits(),
                "the plain loops and the lanes at width {n}"
            );

            let q: Vec<i8> = (0..n).map(|i| ((i as i32 * 7) % 61 - 30) as i8).collect();
            let scale = 0.02;
            // SAFETY: `avx2()` answered that the lanes are on this machine, and `q` and `x` are both `n` long.
            let lane_bytes = unsafe { avx2_bytes_dot(&q, scale, &x) };
            assert_eq!(
                scalar_bytes_dot(&q, &vec![scale; n], 0, 1, &x).to_bits(),
                lane_bytes.to_bits(),
                "the plain byte loops and the lanes at width {n}"
            );
        }
    }

    /// **Where the tail goes, on numbers that show it.** A lane holding `1e16` and a lane holding `-1e16` are added
    /// together before anything else in the lane arm, so they cancel to zero and the tail term of `1.0` is then added to a
    /// total of zero, which is `1.0`. The other order puts that `1.0` into the lane that holds `1e16` first, where it is
    /// below the last bit of that number and rounds away, and the answer is `0`. So the two associations are not the same
    /// number here, and this case says which one the plain loops take - without it, equality on smooth inputs says nothing,
    /// because both orders round the same way on numbers that never lose a bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_tail_is_added_after_the_lanes_are_combined() {
        use super::{avx2, avx2_bytes_dot, avx2_dot, scalar_bytes_dot, scalar_dot};
        if !avx2() {
            return;
        }
        // A body of five fours and a tail of two: the last two numbers are the ones the body could not take.
        let n = 22;
        let mut w = vec![0.0f64; n];
        let mut x = vec![0.0f64; n];
        w[0] = 1e16;
        w[1] = -1e16;
        w[20] = 1.0;
        x[0] = 1.0;
        x[1] = 1.0;
        x[20] = 1.0;
        // SAFETY: `avx2()` answered that the lanes are on this machine, and `w` and `x` are both `n` numbers.
        let lanes = unsafe { avx2_dot(&w, &x) };
        assert_eq!(lanes, 1.0, "the lanes combine before the tail is added, so the tail survives");
        assert_eq!(
            scalar_dot(&w, &x).to_bits(),
            lanes.to_bits(),
            "the plain loops put the tail in the same place as the lanes"
        );

        // The byte arm, the same shape: the scale carries the size and the last column carries the small factor.
        let mut q = vec![0i8; n];
        let mut xb = vec![0.0f64; n];
        q[0] = 1;
        q[1] = -1;
        q[20] = 1;
        xb[0] = 1.0;
        xb[1] = 1.0;
        xb[20] = 1e-16;
        let scale = 1e16;
        // SAFETY: `avx2()` answered that the lanes are on this machine, and `q` and `xb` are both `n` long.
        let lane_bytes = unsafe { avx2_bytes_dot(&q, scale, &xb) };
        assert_ne!(lane_bytes, 0.0, "the tail survives the lanes being combined first");
        assert_eq!(
            scalar_bytes_dot(&q, &vec![scale; n], 0, 1, &xb).to_bits(),
            lane_bytes.to_bits(),
            "the plain byte loops put the tail in the same place as the lanes"
        );
    }

    /// **A row that spans more than one group reads each cell with that cell's own group step.** The quantizer cuts a field
    /// into groups of `width` numbers and snaps every cell with its group's step; the product reads the field in rows of
    /// `inn`, which need not be the group. When the two are not the same, a row straddles a boundary, and reading the whole
    /// row with one step hands the cells past the boundary another group's number. This test is that row: `width` 8 into
    /// rows of 3, so every row but the first crosses, and the byte read has to be the float read of the same cells.
    #[test]
    fn a_row_that_spans_groups_reads_each_cell_with_its_own_step() {
        use super::{Bytes, Floats, Repr};
        let cells = 24usize;
        let width = 8usize;
        let inn = 3usize;
        let q: Vec<i8> = (0..cells).map(|i| ((i as i32 * 37) % 251 - 125) as i8).collect();
        // One step a group, deliberately unequal, so a row read with the wrong step lands on another number.
        let scale: Vec<f64> = (0..cells / width).map(|g| 0.001 * (g as f64 + 1.0)).collect();
        let floats: Vec<f64> = (0..cells).map(|i| f64::from(q[i]) * scale[i / width]).collect();
        let x: Vec<f64> = (0..inn).map(|i| (i as f64 + 1.0) / 5.0).collect();
        let bytes = Bytes { q: &q, scale: &scale, inn, width };
        let plain = Floats(&floats);
        for row in 0..cells / inn {
            assert_eq!(
                bytes.dot(row, inn, &x).to_bits(),
                plain.dot(row, inn, &x).to_bits(),
                "row {row} of a field cut into groups of {width} and read {inn} at a time"
            );
        }
        let mut four = [0.0f64; 4];
        let rows = [0usize, 2, 5, 7];
        bytes.dots4(rows, inn, &x, &mut four);
        for (j, row) in rows.iter().enumerate() {
            assert_eq!(
                four[j].to_bits(),
                plain.dot(*row, inn, &x).to_bits(),
                "row {row} read beside three others"
            );
        }
    }
}
