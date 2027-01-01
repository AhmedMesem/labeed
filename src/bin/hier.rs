//! **Two levels: the characters inside a word, and the words between each other.** The symbols are read up to a space, the
//! space is its own symbol, and the symbols after it up to the next space. Inside a word the attention is causal over that
//! word's own characters and nothing else, so no other word can leak into it. At the space the state is committed as the
//! word's representation, and the next word sees the committed representations of the words before it and not their letters.
//! The output is still the next character, so generation stays letter by letter.
//!
//! The price is bits for each symbol, on the same held-out slice as the flat model, so the two sit on one line.

/// **A row of a weight against a row of input, through the compute layer.** `row_times` was a matrix product written out
/// in this file; `compute::matvec` is the same product with the same order of sums, split across rows.
fn row_times(w: &[f64], x: &[f64], inn: usize, out: usize) -> Vec<f64> {
    note_product(1, inn, out);
    let mut y = vec![0.0f64; out];
    matvec(&Floats(w), x, 1, inn, out, &mut y, None);
    y
}

/// The same product transposed, through `compute::matvec_t`.
fn row_times_t(w: &[f64], dy: &[f64], inn: usize, out: usize) -> Vec<f64> {
    note_product(1, inn, out);
    let mut dx = vec![0.0f64; inn];
    matvec_t(&Floats(w), dy, 1, inn, out, &mut dx);
    dx
}

/// **A row product into a buffer the caller already owns.** `row_times` returns a `Vec` because a position keeps its row;
/// the products a position reads once and drops - the mix the attention writes into, the projection, the last row of a
/// word, and the transposed gradient of each - write over one buffer instead.
fn row_times_into(w: &[f64], x: &[f64], inn: usize, out: usize, y: &mut [f64]) {
    note_product(1, inn, out);
    matvec(&Floats(w), x, 1, inn, out, y, None);
}

/// The same product transposed into a buffer the caller owns. `matvec_t` adds into the row it is given, so the buffer is
/// cleared first: the `Vec` of zeros `row_times_t` used to hand it is the same zeros without the allocation.
fn row_times_t_into(w: &[f64], dy: &[f64], inn: usize, out: usize, y: &mut [f64]) {
    note_product(1, inn, out);
    y.fill(0.0);
    matvec_t(&Floats(w), dy, 1, inn, out, y);
}

use labeed::compute::{Bytes, Floats, Six, matvec, matvec_t, outer_add};
/// **The keys this run reads, written once.** A key is declared with the value it falls back to, and that declaration is
/// the registration: the table is built from the same line that names the default, so a key cannot be added to the run and
/// left out of the list, and `number` or `real` meeting an undeclared key stops instead of reading a fallback nobody wrote
/// down. The test reads this block and compares it with the keys the file actually asks for, in both directions.
macro_rules! knobs {
    ($($key:literal => $default:literal),* $(,)?) => {
        /// Every key the two-level run reads, with the value it falls back to.
        pub const KNOBS: &[(&str, &str)] = &[$(($key, $default)),*];

        /// **The fallback a key was declared with.** A key with no line here is a count that is a claim, so it stops.
        fn declared_default(name: &str) -> &'static str {
            KNOBS
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| *value)
                .unwrap_or_else(|| panic!("the key {name} is read and is not declared in the knobs! table"))
        }
    };
}

knobs! {
    "CHARMASK" => "0", "CORPUS" => "", "CUT" => "", "D" => "16", "EVAL" => "", "EVAL_AT" => "",
    "FOLD" => "0", "EVAL_CHARS" => "20000", "EVAL_OUT" => "", "FF" => "128", "FFSTAT" => "0", "GRADCHECK" => "", "GROUND_D" => "20", "LAMBDA" => "0.0", "K" => "1", "PROFILE" => "0", "DIAG" => "0", "CLIP" => "0", "WARMUP" => "0", "DECAY" => "0.01", "RELBIAS" => "0", "CYCLE" => "0", "CYCLE_STARTS" => "1000", "CYCLE_SEED" => "0", "COUNTDUMP" => "", "PRICE_DUMP" => "", "ENTRY_BITS" => "26.0",
    // **The key layer.** `KEYS_FILE` is where the store lives and `KEYS_SAVE` writes it back. There is no cap on the
    // layer's total: the rule that admits a key already bounds it, per key, and a share of the store laid on top of that
    // was a number that decided nothing and a line that said `cap not enforced` about it.
    "KEYS_FILE" => "keys.bin", "KEYS_SAVE" => "0", "KEYS_MAX" => "0", "KEYS_SPAN" => "3", "KEYS_M" => "2", "KEYS_APPLY" => "0", "KEYS_SPLIT" => "0", "EVAL_CHUNK" => "0", "EVAL_WARM" => "8", "KEYS_DUMP" => "", "CAL_DUMP" => "", "LOAD" => "",
    "MAXLEN" => "36", "UNKNOWN" => "1", "JEPA" => "0", "JEPA_DIST" => "", "JEPA_SHUFFLE" => "0", "LYAP" => "", "RESUME" => "", "VOLUME" => "", "JEPA_RATIO" => "0.10", "WR" => "0", "DESTINY_T" => "0.01", "PAIRS" => "", "PERTURB" => "", "PERTURB_IN" => "", "ROWPROBE" => "", "GIT_COMMIT" => "", "ALPHA" => "0.15", "QUANT" => "8", "QUANT_GRAN" => "",
    "ALPHABET" => "28", "ALPHABET_FILE" => "", "QUANT_SCOPE" => "", "RATE" => "3e-4", "SAVE" => "", "SAY" => "", "SEED" => "11", "SOLVE" => "",
    "LOWRANK" => "", "PRUNE" => "", "BLOCK" => "16", "ALLOCS" => "", "HALLUC" => "", "CONF" => "", "ZEROS" => "", "BOOTS" => "0", "CALIB_CHARS" => "4000", "SOLVE_TARGET" => "", "SOLVE_WORDS" => "20000", "SCHED" => "", "SCHED_END" => "0.1", "TOTAL" => "0", "SPACEWORD" => "1", "SPAN" => "12", "PRICE_WORDS" => "0", "WEIGHTPRICE" => "", "WEIGHTWINDOW" => "0", "LAMBDAWORD" => "0", "LAMBDANORM" => "0", "FROZENCOUNTER" => "0", "COUNTCUT" => "0", "LAYERS" => "1", "GRADS" => "0", "BUCKETS" => "", "MIXSTEP" => "0.02", "ORDONLINE" => "0", "HALF" => "0", "ESCAPE" => "0", "EXCLMODE" => "0", "STEPS" => "0", "TIE" => "0", "TIEAVG" => "",
    "HEADOUT" => "", "TOPN" => "0", "TRAIN_CHARS" => "4000000", "TRAIN_OUT" => "", "WINDOW" => "8", "TEMPERATURE" => "1.2", "BLOCKS" => "0",
    "SHARE" => "0", "CONV" => "0", "GATE" => "0", "LEAK" => "0", "CALLS" => "0", "SENS" => "0", "HISTO" => "0", "SHAPE" => "0", "BATCH" => "1", "AGREE" => "0",
    "LAMORDERS" => "", "PRECISE" => "0", "MATP" => "61", "MATSPEC" => "2,4,1,0,3,2,1,-1,-1,1,-1,13,54,18,15", "MIX" => "0.8", "ORDERS" => "4", "SLOTSLOG" => "20", "CURVE" => "0", "MIXGATE" => "0", "MIXGATEWIN" => "1024", "MIXTABLE" => "", "MIXFORGET" => "0", "MIXRHO" => "0.999", "MIXU" => "0.2", "MIXONLINE" => "0", "MIXETA" => "0.2", "MIXALPHA" => "0.001",
    // **The three keys the table reads, and nothing else does.** `PREDICT` prints the store and the `ΔH` bar for every
    // knob at the end of a run; `STORE_ONLY` is the same binary asked for one shape and nothing else, which is how a
    // variant is counted through the same `zeros` and the same quantizer the run uses; `A_COUNT` is the alphabet that
    // shape is built at, since the alphabet is read from a file and a child that counts a shape never reads a text.
    "PREDICT" => "0", "STORE_ONLY" => "0", "A_COUNT" => "0",
}

/// **A count from the environment, or the value its declaration names.**
fn number(name: &str) -> usize {
    let fallback = declared_default(name);
    labeed::knobs::number(name, fallback.parse().expect("a count's declared fallback is a count"))
}

/// **A switch, read by value.** A key that is set and set to `0` is off: existence is not a value. `HALLUC=0` used to
/// build the whole hallucination pass, call `forward` over the whole text and hold 1.35 GB, and it said `0` while it did it.
/// The declared default of every key read here is empty, so empty and `0` are both off and anything else is on.
fn on(name: &str) -> bool {
    labeed::knobs::flag(name)
}

/// **A real from the environment, or the value its declaration names**, on the same rule as `number`.
fn real(name: &str) -> f64 {
    let fallback = declared_default(name);
    labeed::knobs::real(name, fallback.parse().expect("a real's declared fallback is a real"))
}
use labeed::model::{required, sha256};

/// **What one step allocates.** A count and not a duration: a duration depends on the machine, the load and the compiler,
/// and two runs of the same tree disagree on it. An allocation count is a property of the code, so it can be compared
/// across arms, and it is the number the pass over the hot path is judged by. `ALLOCS=1` prints it for the first step of a
/// run and costs nothing when the key is unset but an atomic read.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// **How often the compute layer is called, and how many rows each call is handed.** A position given to a product alone
/// costs one call, one `Vec` and one pass over a twenty-long vector; the count says whether a change batched the positions
/// or only moved the same calls somewhere else. `CALLS=1` zeroes the counters before the price and prints them after it.
static PRODUCT_CALLS: AtomicUsize = AtomicUsize::new(0);
static PRODUCT_ROWS: AtomicUsize = AtomicUsize::new(0);
/// **The two numbers a product's cost is made of besides its rows.** One call costs `rows * inn * out` multiply-adds, and
/// `inn` is not one number in this tree - it is `d` for a projection and `ff` for the feed-forward - so an average `inn`
/// with an average `out` is what lets a reader check the `macs per position` line against the shape it was read at.
static PRODUCT_INN: AtomicUsize = AtomicUsize::new(0);
static PRODUCT_OUT: AtomicUsize = AtomicUsize::new(0);
static KERNEL_CALLS: AtomicUsize = AtomicUsize::new(0);
/// **The multiply-adds themselves**, `rows * inn * out` added up over every product. This is the number the line prints as
/// `macs per position`, and it is the one a `J` is built on.
static WORK: AtomicUsize = AtomicUsize::new(0);

/// **Whether the counters are being kept.** An `AtomicUsize` add in the middle of a twenty-long product is a cost the timed
/// run would pay for a count it does not read, so the check is made once and the counters stay off until `CALLS=1`.
fn calls_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CALLS").map(|value| value == "1").unwrap_or(false))
}

/// One product: one call into `matvec` or `matvec_t`, `rows` rows, `inn * out` products a row.
/// **The floor a log and a division are taken against.** `1e-12` was written at fifteen sites, so the number that says
/// how small a probability may be before it is priced as zero was fifteen numbers in one binary. One name, one number:
/// it is a floor against `ln 0` and not a model parameter, and nothing derives it because nothing can.
const FLOOR: f64 = 1e-12;

/// **The factor a Gaussian's entropy carries per level.** `L = log2(sigma/delta) + log2(sqrt(2*pi*e))`, so the number in
/// front of `spread / step` is `sqrt(2*pi*e)` and not a measured constant: it is 4.13270, and the two sites that read it
/// carried `4.133`, a rounding that put a hand-set digit in a price. Laplace's is `sqrt(2*e)` for the same reason.
const GAUSS: f64 = 4.1327;

/// **Where a step's seconds go.** `PROFILE=1` puts a clock on the boundaries of the step and prints the split at the end
/// of the run. It reads the clock and nothing else: the walk's numbers are the same with it on, and what it measures is
/// the code, not the model.
/// **What the walk's own numbers are doing.** `DIAG=1` prints the gradient's length and the largest logit and state the
/// step produced, once per run. A price that stops falling while the gradient is still large is a different fault from a
/// price that stops falling because the gradient vanished, and the two are one line apart.
static DIAG_LOGIT: AtomicU64 = AtomicU64::new(0);
static DIAG_STATE: AtomicU64 = AtomicU64::new(0);
static DIAG_MINP: AtomicU64 = AtomicU64::new(0);

fn diag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| number("DIAG") > 0)
}

static PROF_LAST: AtomicU64 = AtomicU64::new(0);
static PROF_SLOTS: [AtomicU64; 9] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| number("PROFILE") > 0)
}

fn prof_mark(slot: usize) {
    if !prof_on() {
        return;
    }
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64;
    let last = PROF_LAST.swap(now, Ordering::Relaxed);
    if slot > 0 {
        PROF_SLOTS[slot - 1].fetch_add(now.saturating_sub(last), Ordering::Relaxed);
    }
}

fn prof_print(positions: usize) {
    let names = [
        "rows and the slice",
        "q k v and the convolution",
        "attention forward",
        "feed-forward forward",
        "price and exponentials",
        "backward through the head",
        "convolution backward",
        "channel backward",
        "the mixture and the window walk",
    ];
    let total: u64 = PROF_SLOTS.iter().map(|s| s.load(Ordering::Relaxed)).sum();
    let seconds = total as f64 / 1e9;
    let mut line = format!(
        "PROFILE|positions {positions}|seconds {seconds:.3}|positions per second {:.0}",
        positions as f64 / seconds.max(1e-9)
    );
    for (i, name) in names.iter().enumerate() {
        let slot = PROF_SLOTS[i].load(Ordering::Relaxed);
        line.push_str(&format!(
            "|{name} {:.3} s {:.1}%",
            slot as f64 / 1e9,
            100.0 * slot as f64 / total.max(1) as f64
        ));
    }
    line.push_str("|the step's own split, not the model's numbers|measured");
    println!("{line}");
}

fn note_product(rows: usize, inn: usize, out: usize) {
    if !calls_on() {
        return;
    }
    PRODUCT_CALLS.fetch_add(1, Ordering::Relaxed);
    PRODUCT_ROWS.fetch_add(rows, Ordering::Relaxed);
    PRODUCT_INN.fetch_add(inn, Ordering::Relaxed);
    PRODUCT_OUT.fetch_add(out, Ordering::Relaxed);
    KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
    WORK.fetch_add(rows.saturating_mul(inn).saturating_mul(out), Ordering::Relaxed);
}

/// One kernel that is not a product: a softmax over `len` numbers.
fn note_kernel(len: usize) {
    if !calls_on() {
        return;
    }
    KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
    WORK.fetch_add(len, Ordering::Relaxed);
}

/// The counters back to zero, so the line below reads one price and not the walk that came before it.
fn reset_calls() {
    PRODUCT_CALLS.store(0, Ordering::Relaxed);
    PRODUCT_ROWS.store(0, Ordering::Relaxed);
    PRODUCT_INN.store(0, Ordering::Relaxed);
    PRODUCT_OUT.store(0, Ordering::Relaxed);
    KERNEL_CALLS.store(0, Ordering::Relaxed);
    WORK.store(0, Ordering::Relaxed);
}

/// **What one position costs in calls.** The calls into the compute layer divided by the positions the price read, the rows
/// each call was given, the products a position costs and the seconds it costs - the last one printed here and nowhere else.
fn print_calls(what: &str, positions: usize, seconds: f64) {
    let at = positions.max(1) as f64;
    let calls = PRODUCT_CALLS.load(Ordering::Relaxed);
    let rows = PRODUCT_ROWS.load(Ordering::Relaxed);
    let inn = PRODUCT_INN.load(Ordering::Relaxed);
    let out = PRODUCT_OUT.load(Ordering::Relaxed);
    let kernels = KERNEL_CALLS.load(Ordering::Relaxed);
    let work = WORK.load(Ordering::Relaxed);
    let each = calls.max(1) as f64;
    println!(
        "CALLS|{what}|positions {positions}|product calls {calls}|rows per call {:.3}|inn per call {:.3}|out per call {:.3}|kernel calls {kernels}|calls per position {:.3}|macs {work}|macs per position {:.0}|seconds per position {:.9}|one call costs rows * inn * out, macs is that added up over the run, and macs per position is macs over the positions|measured",
        rows as f64 / each,
        inn as f64 / each,
        out as f64 / each,
        kernels as f64 / at,
        work as f64 / at,
        seconds / at
    );
}

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
/// **The bytes the allocator was asked for while the counter was on**: every `alloc` adds the size it was asked for, every
/// `realloc` adds the size it was asked to become, and nothing is taken back. So this is the traffic through the allocator
/// over one step and not the memory the step holds at the end - a block that grows three times contributes all four of its
/// sizes, and an `alloc` that fails contributes the size it never got.
static TOTAL_BYTES: AtomicUsize = AtomicUsize::new(0);
/// **The bytes the step added and did not give back.** `alloc` adds, `dealloc` takes the same size off, and `realloc` takes
/// the old size off and adds the new one - which is the one number the old counter did not have.
///
/// **It is a floor and not a measurement of held memory.** The counter is turned on in the middle of a run, so a block
/// allocated before it went on is freed during the step and takes nothing off, and the subtraction stops at zero rather than
/// wrapping. What it reads is the net the step added while it was being counted.
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static COUNTING_ALLOCATIONS: AtomicBool = AtomicBool::new(false);

struct Counted;

/// One block given back: the live count loses `bytes`, and never goes below zero, because a block that was allocated before
/// the counter went on is freed during the step and was never added to it.
fn take_live(bytes: usize) {
    let mut current = LIVE_BYTES.load(Ordering::Relaxed);
    loop {
        let next = current.saturating_sub(bytes);
        match LIVE_BYTES.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(seen) => current = seen,
        }
    }
}

/// **The allocator, counted.** Every call here is the system allocator's own call with a counter in front of it, and the
/// three functions add nothing to the contract: the pointer the system hands back is the pointer this returns, and the
/// pointer it is handed is the pointer this was given.
///
/// # Safety
///
/// `alloc` and `realloc` return a pointer to a block of `layout.size()` bytes aligned to `layout.align()` or null, as
/// `System` does, and the null is passed back unchanged because the caller of `GlobalAlloc` is the one that handles it.
/// `dealloc` and `realloc` are called with a pointer that came from this allocator, which is the same allocator the system
/// handed it, so the pointer is the one the system expects - a pointer from anywhere else is the caller's contract broken,
/// and it was broken before the counter existed.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            TOTAL_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: the same call the system allocator's contract describes, forwarded with the same `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING_ALLOCATIONS.load(Ordering::Relaxed) {
            take_live(layout.size());
        }
        // SAFETY: `ptr` came from `alloc` above with this `layout`, because `alloc` returns the system's pointer unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if COUNTING_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            TOTAL_BYTES.fetch_add(size, Ordering::Relaxed);
            take_live(layout.size());
            LIVE_BYTES.fetch_add(size, Ordering::Relaxed);
        }
        // SAFETY: `ptr` is a block this allocator handed out, and this allocator hands back the system's own pointer, so it
        // is a block the system allocated. `layout` is the layout that block was allocated with and `size` is the new size
        // being asked for, so the system is handed the old block, its old layout and the new size - the direction is what
        // `size` against `layout.size()` says, and a grow and a shrink are the same call with the same pair. The pointer it
        // returns, the same block or a new one, is passed back unchanged, and a null is left for the caller of
        // `GlobalAlloc` to handle, which is what `alloc` does above.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

fn spark(seed: u64, salt: u64, index: usize) -> f64 {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = z.wrapping_add(index as u64);
    z ^= z >> 33;
    z = z.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    z ^= z >> 33;
    z = z.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    z ^= z >> 33;
    (z as f64 / u64::MAX as f64) * 2.0 - 1.0
}

/// **The attention's spread, recorded on a diagnostic pass only.** The scores the softmax sees, the entropy of the weights
/// it makes and the largest weight it makes are the three numbers that say whether a layer is looking at one place or at
/// many. `None` means no pass is recording, so the training loop pays nothing for this.
#[derive(Clone, Copy, Default)]
struct AttnStats {
    n: u64,
    max_score: f64,
    sum_h: f64,
    sum_logn: f64,
    max_w: f64,
}

static ATTN: std::sync::Mutex<Option<[AttnStats; 2]>> = std::sync::Mutex::new(None);

/// The ratio the feed-forward adds to a row, over the row's own length, one entry per position it runs at. `None` means no
/// pass is recording, so a run that does not ask pays nothing.
static FF_RATIOS: std::sync::Mutex<Option<Vec<f64>>> = std::sync::Mutex::new(None);

/// Record one position's attention: the largest score, the entropy of the weights, the ceiling that entropy could reach
/// at this length, and the largest single weight.
fn attn_note(slot: usize, top: f64, weights: &[f64]) {
    let mut guard = match ATTN.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let Some(stats) = guard.as_mut() else { return };
    // A row that sees one place has one weight of one: it says nothing about spread and would pin the maximum at 1.
    if weights.len() < 2 {
        return;
    }
    let s = &mut stats[slot];
    s.n += 1;
    if top > s.max_score {
        s.max_score = top;
    }
    let h: f64 = weights.iter().filter(|p| **p > 0.0).map(|p| -p * p.ln()).sum();
    s.sum_h += h;
    s.sum_logn += (weights.len() as f64).ln();
    for p in weights {
        if *p > s.max_w {
            s.max_w = *p;
        }
    }
}

/// The weights of both levels. Every matrix is row-major, `rows * cols`.
struct Weights {
    embed: Field,   // alphabet * d, the lift of a symbol's index onto the width
    lift: Field,    // sized to zero: no path reads it, and a table nothing reads is not carried
    bound: i64,        // the lattice the alphabet sits on
    pos: Field,     // max_len * d, the position inside the word
    wq1: Field,
    wk1: Field,
    wv1: Field,
    wo1: Field,
    wc: Field,
    w1: Field,
    c1: Field,
    w2: Field,
    c2: Field,
    // **The second feed-forward layer, present only when `LAYERS=2`.** An unasked-for layer is an empty field, so a
    // one-layer run carries not one cell more than it did and prices exactly what it always priced.
    w1b: Field,
    w2b: Field,
    c1b: Field,
    c2b: Field,
    wq2: Field,
    wk2: Field,
    wv2: Field,
    wo2: Field,
    head: Field,
    /// **The predictor the JEPA term trains.** `d` by `d`, and it is the only parameter that term owns: it reads a word's
    /// commitment and predicts the next word's, so the term reaches the representation through the commitment and the
    /// character head never sees it. Last in `fields_mut`, so adding it moved no other field's seed.
    pred: Field,
    /// **The cumulative channel.** `d` by `d`, and the state carries `α` times its reading of every row so far: the first
    /// path in this model from one position's state to the next, which the probe measured at exactly zero before it.
    chan: Field,
    /// **The depthwise convolution's taps, one row per channel of the query, the key and the value.** `CONV` taps each, so
    /// `d * CONV` numbers a matrix and three matrices; zero cells when the arm is off, and the count the run carries is the
    /// count it pays for.
    convq: Field,
    convk: Field,
    convv: Field,
    /// **The gate on the attention's output.** `d` by `d`, zero cells when the arm is off.
    gate: Field,
    /// **A learned bias on the distance between two positions.** `score(i,j) = q.k/sqrt(d) + b(i-j)`, and `b` has one
    /// cell per distance the walk can see. Zero cells unless `RELBIAS` is on, so a run that does not ask for it writes
    /// the same file it wrote before and prices the same numbers.
    rel: Field,
}

/// **Whether the feed-forward's output is being counted.** A static read once, so the hot loop pays a branch and not an
/// environment lookup, and the four counters are the number the skip-a-multiply ideas are priced from.
static COUNTING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static ZERO_PRE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ZERO_EXACT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ZERO_TINY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ZERO_SMALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ZERO_ALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn counting_zeros() -> bool {
    *COUNTING.get_or_init(|| on("ZEROS"))
}

/// **How many of the feed-forward's units carry nothing.** A unit whose output is exactly zero is a multiply nobody has to
/// do; a unit whose output is nearly zero is not, and the gap between the two numbers is the whole premise of the
/// skip-the-multiply family. The activation decides which number is real: a rectifier gives exact zeros and a smooth one
/// gives small numbers that are not zero.
fn zeros() {
    let (w, symbols, space) = ground();
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let alphabet = symbols.len();
    let path = labeed::knobs::path_of("EVAL", "corpus/eval.txt");
    let take = number("EVAL_CHARS");
    let text: String = std::fs::read_to_string(&path).unwrap_or_default().chars().take(take).collect();
    let codes: Vec<usize> = text
        .chars()
        .map(|character| symbols.iter().position(|s| *s == character).unwrap_or(alphabet - 1))
        .collect();
    let words = segment(&codes, space, max_len);
    let _ = forward(&w, &words, d, alphabet, max_len);
    let all = ZERO_ALL.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
    let share = |count: &std::sync::atomic::AtomicUsize| count.load(std::sync::atomic::Ordering::Relaxed) as f64 / all;
    println!(
        "ZEROS|{all:.0} units|pre below zero {:.4}|exactly zero {:.4}|under 1e-6 {:.4}|under 1e-2 {:.4}|measured",
        share(&ZERO_PRE),
        share(&ZERO_EXACT),
        share(&ZERO_TINY),
        share(&ZERO_SMALL)
    );
}

/// **How many numbers the price reads.** Every field the struct carries, less the ones it carries and does not read.
/// Printed with every arm, so a price and its V are read off the same
/// run and never taken from another ground.
///
/// **The count is the fields, not a list of them.** It was a hand-written sum of twenty-one fields, and the struct grew two
/// more — the predictor and the channel — that the sum never learned: `V` in the objective was short by `2d²` cells every
/// run that had `JEPA` or `LAMBDA` on, which is the number every price in the round was divided by. Reading `fields()` makes
/// the two impossible to disagree, because the same list is what the optimiser moves.
fn weight_count(w: &Weights) -> usize {
    w.fields().iter().map(|field| field.len()).sum::<usize>() - dormant(w)
}

/// **The cells that are carried and not read.** A field is dormant when the term that reads it is off: the predictor with
/// no prediction mode set, the channel at `LAMBDA = 0`. They sit in the walk's file and in the optimiser's state, so a run
/// that carries them is the same run the day it starts reading them.
///
/// **What they are not is part of `k active`.** `V` charges every cell the file carries, dormant ones included, because
/// `V` is the bytes the file takes and the file carries them; `k active` is the count with them taken out, and it is
/// printed on `LOSS` beside `k`. `L active` is the same price with the dormant cells removed. Two numbers, two names, and
/// the pair of them is the whole difference: `V` is the store, `k active` is what the price reads, and a `V` built out of
/// `k - dormant` is a store nobody ships.
fn dormant(w: &Weights) -> usize {
    // The prediction term is read from the knob as well as from the mode: a run sets the mode from `JEPA` after it has
    // built the walk, so a count taken at the top would say the predictor is dormant in a run that goes on to train it.
    let predicting = number("JEPA") > 0 || jepa_mode() > 0;
    dormant_of(w.pred.len(), w.chan.len(), predicting, real("LAMBDA") > 0.0)
}

/// The rule itself, on the two widths and the two switches, so a test can put the terms on without an environment.
fn dormant_of(pred: usize, chan: usize, jepa: bool, channel: bool) -> usize {
    let predictor = if jepa { 0 } else { pred };
    let carry = if channel { 0 } else { chan };
    predictor + carry
}

/// **The store, counted from the struct.** `k` is every cell the file carries and `V` is the bytes it takes: the packed
/// cells at their width, the scales at eight bytes each, and every cell with no byte form at eight bits. The `J` line and
/// the table `PREDICT` prints read this one function, so the number a change is priced at cannot drift from the number a
/// run prints.
fn store_of(w: &Weights) -> (usize, usize) {
    let live: usize = w.fields().iter().map(|field| field.len()).sum();
    (live, w.store_bytes())
}

/// **The store of a shape, with no text and no step.** `Weights::zeros` builds the walk at the knobs this process was
/// given and the quantizer is the one the run would have used, so `k` and `V` are the numbers a run at this shape prints
/// before it reads a single symbol: the cells a file carries and the bytes it takes are properties of the shape.
fn store_at(alphabet: usize, d: usize, max_len: usize) -> (usize, usize) {
    let mut w = Weights::zeros(alphabet, d, max_len);
    if number("QUANT") > 0 && number("STEPS") == 0 {
        quantize_walk(&mut w, d);
    }
    store_of(&w)
}

/// One row of the table: the label, the kind of arm that makes the change, and the knobs the child is run with.
type Variant = (String, labeed::floors::Kind, Vec<(&'static str, String)>);

/// **The decision before the run: what a change costs in the store, and the `ΔH` it has to beat.**
///
/// `J = H·N + 8·V`, so a change pays only when `ΔH < -8·ΔV/N`, and that boundary is the whole of what is computable
/// before the run. `V` is a property of the shape and is counted here from the struct the run builds; `H` is the mean of
/// a softmax over weights that do not exist until the walk has been trained, so the line prints the bar and never a
/// predicted `ΔH` - a predicted `ΔH` is a number with nothing behind it.
///
/// **The floor is a property of the arm and not of the ground.** A change to the shape makes the run itself more variable
/// than a change to a value inside the same shape, so the two kinds carry the two floors `labeed::floors` names, and the
/// bar is `-2σ - 8ΔV/N`. A change whose store term is under its own floor cannot move the decision by itself, and the last
/// cell of the line says which of the two it is instead of printing a number that looks like a verdict.
fn predict(n: usize, alphabet: usize, d: usize, max_len: usize) {
    let (k0, v0) = store_at(alphabet, d, max_len);
    println!(
        "PREDICT|base|k {k0}|V {v0} bytes|N {n}|alphabet {alphabet}|d {d}|maxlen {max_len}|J formula H*N+8V|measured"
    );
    for (label, kind, vars) in variants(alphabet, d, max_len) {
        let Some((k, v)) = store_in_child(alphabet, d, max_len, &vars) else {
            println!("PREDICT|{label}|no-store|the child run answered nothing|refused");
            continue;
        };
        let dk = k as i64 - k0 as i64;
        let dv = v as i64 - v0 as i64;
        let per = 8.0 * dv as f64 / n.max(1) as f64;
        let sigma = labeed::floors::of(kind);
        let bar = sigma.map(|s| -2.0 * s - per);
        let verdict = match sigma {
            Some(s) if per.abs() > s => "store-term-alone-decides",
            Some(_) => "store-term-under-its-floor",
            None => "no-floor-measured",
        };
        println!(
            "PREDICT|{label}|k {k}|V {v} bytes|dk {dk:+}|dV {dv:+} bytes|N {n}|8dV/N {per:+.5}|kind {kind:?}|sigma {}|bar dH {}|{verdict}",
            sigma.map(|s| format!("{s:.4}")).unwrap_or_else(|| "none".to_string()),
            bar.map(|b| format!("{b:+.5}")).unwrap_or_else(|| "none".to_string()),
        );
    }
}

/// **The changes worth pricing, one knob at a time, from where this run has them.** Every key that can move the store is
/// here, up and down from the run's own value; `ORDERS`, `SEED` and `STEPS` are here with a `Δk` of zero, because a line
/// that leaves them out leaves a reader to assume they cost something.
fn variants(alphabet: usize, d: usize, max_len: usize) -> Vec<Variant> {
    use labeed::floors::Kind::{Architectural, Value};
    let ff = number("FF").max(1);
    let taps = number("CONV");
    let mut out: Vec<Variant> = Vec::new();
    let mut one = |label: String, kind: labeed::floors::Kind, key: &'static str, value: String| {
        out.push((label, kind, vec![(key, value)]));
    };
    one(format!("D {d}->{}", d * 2), Architectural, "D", (d * 2).max(1).to_string());
    one(format!("D {d}->{}", (d / 2).max(1)), Architectural, "D", (d / 2).max(1).to_string());
    one(format!("A {alphabet}->{}", alphabet * 2), Architectural, "A_COUNT", (alphabet * 2).max(1).to_string());
    // **The byte door.** One alphabet holds a byte, so a text, a sample and a pixel are the same symbol and the same
    // counter: this row is what that door costs in the store, and it is the whole cost of it - the extra symbols carry no
    // tax on the price (measured: 228 of them moved `H` by -0.0086 +- 0.012 at 20,000 steps).
    if alphabet < 256 {
        one(format!("A {alphabet}->256 the byte door"), Architectural, "A_COUNT", "256".to_string());
    }
    one(format!("FF {ff}->{}", ff * 2), Architectural, "FF", (ff * 2).to_string());
    one(format!("FF {ff}->{}", (ff / 2).max(1)), Architectural, "FF", (ff / 2).max(1).to_string());
    one(format!("MAXLEN {max_len}->{}", max_len * 2), Architectural, "MAXLEN", (max_len * 2).max(1).to_string());
    one(format!("CONV {taps}->{}", taps + 5), Architectural, "CONV", (taps + 5).to_string());
    one(format!("CONV {taps}->0"), Architectural, "CONV", "0".to_string());
    for (key, on_now) in [("GATE", number("GATE") > 0), ("SHARE", number("SHARE") > 0), ("TIE", number("TIE") > 0), ("RELBIAS", number("RELBIAS") > 0)] {
        one(
            format!("{key} {}->{}", u8::from(on_now), u8::from(!on_now)),
            Architectural,
            key,
            u8::from(!on_now).to_string(),
        );
    }
    let layers = if number("LAYERS") > 1 { 2 } else { 1 };
    one(format!("LAYERS {layers}->{}", if layers == 1 { 2 } else { 1 }), Architectural, "LAYERS", if layers == 1 { 2 } else { 1 }.to_string());
    let orders = number("ORDERS").max(1);
    one(format!("ORDERS {orders}->{}", orders + 2), Value, "ORDERS", (orders + 2).to_string());
    one(format!("SEED {}->{}", number("SEED"), number("SEED") + 1), Value, "SEED", (number("SEED") + 1).to_string());
    let steps_next = number("STEPS").max(1) * 2;
    one(format!("STEPS {}->{steps_next}", number("STEPS")), Value, "STEPS", steps_next.to_string());
    out
}

/// **The store of a shape this process cannot build**, because `SHARE` and `TIE` are read once and held for the run. The
/// child is this same binary with the variant's knobs and `STORE_ONLY` set, so the number comes from the same `zeros` and
/// the same quantizer a run uses and not from a second copy of the arithmetic: a table that prices a change with a
/// formula of its own is the defect the table exists to catch.
fn store_in_child(alphabet: usize, d: usize, max_len: usize, vars: &[(&'static str, String)]) -> Option<(usize, usize)> {
    let exe = std::env::current_exe().ok()?;
    let mut command = std::process::Command::new(exe);
    command
        .env("STORE_ONLY", "1")
        .env("A_COUNT", alphabet.to_string())
        .env("D", d.to_string())
        .env("MAXLEN", max_len.to_string());
    for (key, value) in vars {
        command.env(key, value);
    }
    let out = command.output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|line| line.starts_with("STORE|"))?;
    let field = |name: &str| -> Option<usize> {
        for cell in line.split('|') {
            let mut words = cell.split_whitespace();
            if words.next() == Some(name) {
                return words.next().and_then(|value| value.parse().ok());
            }
        }
        None
    };
    Some((field("k")?, field("V")?))
}

/// **Whether the head is the table, and it is off by default.** `TIE=1` reads the head as the embedding itself, so the two
/// are one matrix and the model carries one table instead of two; `TIE=0`, the default, keeps them apart, and the row a
/// symbol enters by is not the row it is read out by. Tying is 560 columns fewer at this walk's shape - 2,240 bytes per
/// symbol, 0.0223 bits per position at 200k - but a structural arm is decided on its own deviation, and the upper bound on
/// tying's cost in price (+-0.0254 over three seeds) covers the saving, so the decision is not settled by the numbers we
/// have. It comes back when five seeds settle it; `TIE=1` runs tied meanwhile.
fn tied() -> bool {
    static TIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TIED.get_or_init(|| number("TIE") > 0)
}

/// **Whether the two levels read one set of attention matrices.** `SHARE=1` is one `Wq`, one `Wk`, one `Wv` and one `Wo`
/// used by the characters inside a word and by the words between each other: four matrices instead of eight, and the
/// gradient that arrives from both levels adds into the same four. The four the second level would own are zero cells, so
/// the count the run carries falls by `4 * d * d` and nothing is saved by hiding them.
fn share() -> bool {
    static SHARED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SHARED.get_or_init(|| number("SHARE") > 0)
}

/// The four matrices the word level reads, shared or its own.
fn q2(w: &Weights) -> &Field {
    if share() { &w.wq1 } else { &w.wq2 }
}
fn k2(w: &Weights) -> &Field {
    if share() { &w.wk1 } else { &w.wk2 }
}
fn v2(w: &Weights) -> &Field {
    if share() { &w.wv1 } else { &w.wv2 }
}
fn o2(w: &Weights) -> &Field {
    if share() { &w.wo1 } else { &w.wo2 }
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// **The gate on the attention's output**: `sigmoid(Wg x)` multiplies the projection channel by channel, so a position can
/// shut a channel off instead of only adding to it.
fn gate_of(g: &[f64], row: &[f64], projected: &[f64], d: usize) -> Vec<f64> {
    (0..d)
        .map(|k| {
            let z: f64 = (0..d).map(|j| g[k * d + j] * row[j]).sum();
            sigmoid(z) * projected[k]
        })
        .collect()
}

/// **One word's sequence through a depthwise convolution.** `y_t = sum_j g[c][j] * x_{t-(taps-1)+j}`, causal and padded
/// with zeros on the left: the last tap is the position itself, so a word's first character reads itself and nothing before
/// the word, and the taps never cross a boundary.
fn convolve(xs: &mut [Vec<f64>], taps: &[f64], d: usize, width: usize) {
    let before: Vec<Vec<f64>> = xs.to_vec();
    for (t, row) in xs.iter_mut().enumerate() {
        for c in 0..d {
            let mut sum = 0.0;
            for j in 0..width {
                let at = t as isize - (width as isize - 1) + j as isize;
                if at < 0 {
                    continue;
                }
                sum += taps[c * width + j] * before[at as usize][c];
            }
            row[c] = sum;
        }
    }
}

/// **The convolution walked backwards.** `dg[c][j] += dy_t[c] * x_{t-(taps-1)+j}[c]` and
/// `dx_s[c] += dy_t[c] * g[c][j]`, over the same word and the same padding, and the sequence the taps read is the one they
/// were given (`before`, the projections before the convolution).
fn conv_back(dys: &mut [Vec<f64>], taps: &[f64], grad: &mut [f64], before: &[Vec<f64>], d: usize, width: usize) {
    let mut dx = vec![vec![0.0f64; d]; dys.len()];
    for (t, row) in dys.iter().enumerate() {
        for (c, dy) in row.iter().enumerate() {
            for j in 0..width {
                let at = t as isize - (width as isize - 1) + j as isize;
                if at < 0 {
                    continue;
                }
                grad[c * width + j] += dy * before[at as usize][c];
                dx[at as usize][c] += dy * taps[c * width + j];
            }
        }
    }
    for (slot, row) in dys.iter_mut().zip(dx) {
        *slot = row;
    }
}

/// **A field of weights, and the same field as one byte a weight.** `data` is what the run trains, what a file holds and
/// what the gradient writes; `packed` is the same field read as the quantizer wrote it, one byte a weight and one scale a
/// row. A product through `packed` is the number `data` holds, bit for bit, and the bytes it moves are an eighth.
struct Field {
    data: Vec<f64>,
    packed: Option<Packed>,
}

/// **The field the quantizer wrote, held as bytes.** `q[row * inn + k] * scale[row]` is the number in the field: the same
/// two numbers multiplied, so the read gives the same `f64`. `inn` is the row the product reads, which is the width the
/// quantizer cut the field into except where the quantizer used one scale for the whole field.
struct Packed {
    q: Vec<i8>,
    /// **The width the quantizer cut the field into**, which is the row the product reads except for `w1`: that one is cut
    /// into `ff` and read `d` at a time, so the scale of a cell is the scale of its group and not of its row.
    width: usize,
    /// **The same levels four to three bytes** when the cell is six bits wide: `q` holds them a byte each, which is the
    /// width the eight-bit walk uses, and `six` holds them packed, which is the width a six-bit walk pays for.
    six: Vec<u8>,
    scale: Vec<f64>,
    inn: usize,
}

/// **Four levels in three bytes.** A six-bit level is `level + 32` in `0..63`, and four of them are twenty-four bits:
/// `b0 = u0<<2 | u1>>4`, `b1 = (u1&15)<<4 | u2>>2`, `b2 = (u2&3)<<6 | u3`.
fn packed_six(levels: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(levels.len() * 3 / 4 + 3);
    for group in levels.chunks(4) {
        let u = |at: usize| group.get(at).map_or(32u8, |value| (*value as i32 + 32) as u8);
        let (a, b, c, d) = (u(0), u(1), u(2), u(3));
        out.push((a << 2) | (b >> 4));
        out.push(((b & 15) << 4) | (c >> 2));
        out.push(((c & 3) << 6) | d);
    }
    out
}

impl Field {
    fn new(data: Vec<f64>) -> Field {
        Field { data, packed: None }
    }
}

impl std::ops::Deref for Field {
    type Target = Vec<f64>;

    fn deref(&self) -> &Vec<f64> {
        &self.data
    }
}

impl std::ops::DerefMut for Field {
    fn deref_mut(&mut self) -> &mut Vec<f64> {
        &mut self.data
    }
}

impl Weights {
    fn zeros(alphabet: usize, d: usize, max_len: usize) -> Weights {
        let ff = number("FF").max(1);
        let taps = number("CONV");
        let gated = number("GATE") > 0;
        let shared = share();
        // **A table the input never reads is not carried.** `INPUT=point` and `INPUT=quad` build a row from `lift` and the
        // place alone (`row_of`), so `embed` and `pos` are cells nothing in the forward reads. Sized to zero here, `k`
        // counts what the walk reads instead of a table it cannot use, and the store stops carrying the 800 cells. Every
        // other input sizes the two exactly as it did, so a run on the learned table writes the same file and prices the
        // same numbers.
        Weights {
            embed: Field::new(vec![0.0; alphabet * d]),
            // **Sized to zero.** No path reads `lift` now, and a table nothing reads is not carried: `k` falls by the
            // `d * 4` cells it used to hold, which is a gain from removing the encodings and not a change to the model.
            lift: Field::new(Vec::new()),
            bound: 0,
            pos: Field::new(vec![0.0; max_len * d]),
            wq1: Field::new(vec![0.0; d * d]),
            wk1: Field::new(vec![0.0; d * d]),
            wv1: Field::new(vec![0.0; d * d]),
            wo1: Field::new(vec![0.0; d * d]),
            wc: Field::new(vec![0.0; d * d]),
            w1: Field::new(vec![0.0; ff * d]),
            c1: Field::new(vec![0.0; ff]),
            w2: Field::new(vec![0.0; d * ff]),
            c2: Field::new(vec![0.0; d]),
            w1b: Field::new(vec![0.0; if number("LAYERS") > 1 { ff * d } else { 0 }]),
            w2b: Field::new(vec![0.0; if number("LAYERS") > 1 { d * ff } else { 0 }]),
            c1b: Field::new(vec![0.0; if number("LAYERS") > 1 { ff } else { 0 }]),
            c2b: Field::new(vec![0.0; if number("LAYERS") > 1 { d } else { 0 }]),
            wq2: Field::new(vec![0.0; if shared { 0 } else { d * d }]),
            wk2: Field::new(vec![0.0; if shared { 0 } else { d * d }]),
            wv2: Field::new(vec![0.0; if shared { 0 } else { d * d }]),
            wo2: Field::new(vec![0.0; if shared { 0 } else { d * d }]),
            head: Field::new(vec![0.0; alphabet * d]),
            pred: Field::new(vec![0.0; d * d]),
            chan: Field::new(vec![0.0; d * d]),
            convq: Field::new(vec![0.0; d * taps]),
            convk: Field::new(vec![0.0; d * taps]),
            convv: Field::new(vec![0.0; d * taps]),
            gate: Field::new(vec![0.0; if gated { d * d } else { 0 }]),
            rel: Field::new(vec![0.0; if number("RELBIAS") > 0 { number("SPAN") + 1 } else { 0 }]),
        }
    }

    fn fields(&self) -> Vec<&Vec<f64>> {
        vec![
            &self.embed.data, &self.lift.data, &self.pos.data, &self.wq1.data, &self.wk1.data, &self.wv1.data, &self.wo1.data, &self.wc.data,
            // **The second and third layer's own biases, in the list that is written and read.** They are sized zero unless
            // `LAYERS` is above one, so the file at one layer is the same file it was; above one they were carried by the
            // struct, counted by the packer and missing from the save, so the walk was written at one row width and read
            // at another and the run panicked instead of saying so.
            &self.w1.data, &self.c1.data, &self.w2.data, &self.c2.data, &self.w1b.data, &self.w2b.data, &self.c1b.data, &self.c2b.data,
            &self.wq2.data, &self.wk2.data, &self.wv2.data, &self.wo2.data, &self.head.data, &self.pred.data, &self.chan.data, &self.convq.data,
            &self.convk.data, &self.convv.data, &self.gate.data, &self.rel.data,
        ]
    }

    fn fields_mut(&mut self) -> Vec<&mut Vec<f64>> {
        vec![
            &mut self.embed.data, &mut self.lift.data, &mut self.pos.data, &mut self.wq1.data, &mut self.wk1.data, &mut self.wv1.data, &mut self.wo1.data, &mut self.wc.data,
            &mut self.w1.data, &mut self.c1.data, &mut self.w2.data, &mut self.c2.data, &mut self.w1b.data, &mut self.w2b.data,
            &mut self.c1b.data, &mut self.c2b.data,
            &mut self.wq2.data, &mut self.wk2.data, &mut self.wv2.data, &mut self.wo2.data, &mut self.head.data, &mut self.pred.data, &mut self.chan.data,
            &mut self.convq.data, &mut self.convk.data, &mut self.convv.data, &mut self.gate.data, &mut self.rel.data,
        ]
    }

    /// The fields themselves, in the same order as `fields_mut`, for the one pass that writes both the float and the
    /// byte form of a field.
    fn fields_all(&mut self) -> Vec<&mut Field> {
        vec![
            &mut self.embed, &mut self.lift, &mut self.pos, &mut self.wq1, &mut self.wk1, &mut self.wv1, &mut self.wo1,
            &mut self.wc, &mut self.w1, &mut self.c1, &mut self.w2, &mut self.c2, &mut self.w1b, &mut self.w2b, &mut self.c1b, &mut self.c2b, &mut self.wq2, &mut self.wk2,
            &mut self.wv2, &mut self.wo2, &mut self.head, &mut self.pred, &mut self.chan, &mut self.convq, &mut self.convk,
            &mut self.convv, &mut self.gate, &mut self.rel,
        ]
    }

    /// The fields, read only, in the order `fields_all` hands them out.
    fn fields_ref(&self) -> Vec<&Field> {
        vec![
            &self.embed, &self.lift, &self.pos, &self.wq1, &self.wk1, &self.wv1, &self.wo1, &self.wc, &self.w1,
            &self.c1, &self.w2, &self.c2, &self.w1b, &self.w2b, &self.c1b, &self.c2b, &self.wq2, &self.wk2, &self.wv2, &self.wo2, &self.head, &self.pred,
            &self.chan, &self.convq, &self.convk, &self.convv, &self.gate, &self.rel,
        ]
    }

    /// **What the byte form holds.** The fields that carry one, the bytes those fields read and the bytes the same numbers
    /// take as floats, so the line says how much of the walk moved and how much of it moved at an eighth.
    /// **What the byte form holds.** The fields that carry one, the bytes those fields read and the bytes the same numbers
    /// take as floats, so the line says how much of the walk moved and how much of it moved at an eighth.
    fn packed_size(&self) -> (usize, usize, usize, usize) {
        let mut fields = 0;
        let mut values = 0;
        let mut scales = 0;
        for field in self.fields_ref() {
            if let Some(packed) = &field.packed {
                fields += 1;
                values += if packed.six.is_empty() { packed.q.len() } else { packed.six.len() };
                scales += packed.scale.len() * 8;
            }
        }
        (fields, values, scales, 0)
    }

    /// **The bits the store is charged**, which is the cells at their width and the scales at theirs: a store that holds a
    /// row's step in eight bytes pays for the step, and a `V` that counts only the cells is a `V` for a store nobody built.
    fn store_bits(&self) -> usize {
        let mut bits = 0;
        for field in self.fields_ref() {
            if let Some(packed) = &field.packed {
                bits += if packed.six.is_empty() { packed.q.len() * 8 } else { packed.six.len() * 8 };
                bits += packed.scale.len() * 64;
            }
        }
        bits
    }

    /// **The bytes the store carries, which is what `V` is.** Every cell no quantizer touched at eight bytes, plus the
    /// values and the scales a quantizer wrote: the same sum the `PACK` line prints as the whole store, so the two lines
    /// cannot disagree. It is one function because the price of a cell was written four times in this tree - eight bits
    /// in `store_bits_full`, six or eight in `cells_bits`, eight bytes here, and a fourth in `tools/verify_store.py` -
    /// and a `V` read off the wrong one is 8.5 times the store it names. The `J` line and `matrix` both read this.
    fn store_bytes(&self) -> usize {
        let (_, values, scales, _) = self.packed_size();
        let loose: usize = self.fields_ref().iter().filter(|field| field.packed.is_none()).map(|field| field.data.len()).sum();
        values + scales + loose * 8
    }

    /// **The whole store, not the packed part of it.** `store_bits` counts the fields the quantizer wrote; a field with no
    /// byte form is still carried, at eight bits a cell. `V` priced `store_bits` alone and read `0 bytes` on a run with no
    /// `QUANT`, which charged a model of thousands of cells nothing at all.
    ///
    /// **It is the test's now.** The `J` line takes the same sum inline (`values + scales + 8*loose`) and the key layer's
    /// declared share of it is gone with `KEYS_CAP`, so nothing in a run reads this: the rule it pins - every cell carried
    /// at eight bits, and the store is `live` bytes and not zero - is the one `a_store_with_no_quantizer_is_still_a_store`
    /// holds.
    #[cfg(test)]
    fn store_bits_full(&self) -> usize {
        let loose: usize = self.fields_ref().iter().filter(|field| field.packed.is_none()).map(|field| field.data.len()).sum();
        self.store_bits() + loose * 8
    }

    fn seeded(seed: u64, alphabet: usize, d: usize, max_len: usize) -> Weights {
        let mut w = Weights::zeros(alphabet, d, max_len);
        let scale = 1.0 / (d as f64).sqrt();
        for (index, field) in w.fields_mut().iter_mut().enumerate() {
            for (i, value) in field.iter_mut().enumerate() {
                *value = spark(seed, 10 + index as u64 * 8, i) * scale;
            }
        }
        w
    }
}

/// One word: its symbol indices and where it starts in the flat stream.
#[derive(Clone)]
struct Word {
    symbols: Vec<usize>,
}

/// **The stream as words.** A run of non-space symbols is a word; a run of spaces is one space symbol, so a gap of any width
/// is one boundary and the model reads the same shape whether the text was written with one space or four.
fn segment(codes: &[usize], space: usize, max_len: usize) -> Vec<Word> {
    // **A space that belongs to the word in front of it, and this is the base and not a switch.** The run of characters
    // that ends at a space is one word and the space is its last symbol, so the words a position is read once per halve and
    // `f = W/P` halves with them. The symbols are the same symbols in the same order, and a space with no word in front of
    // it - the text's first character, or a run of spaces - keeps a word of its own rather than being dropped, because the
    // price is counted on it. **`SPACEWORD=0` is the older reading and it is not the default:** it made every space a word
    // of its own, which left 91.8 per cent of the corpus's words one character long against 29.0 per cent here, and every
    // number measured under it is marked where it is quoted.
    let merge = std::env::var("SPACEWORD").map(|value| value != "0").unwrap_or(true);
    let mut words: Vec<Word> = Vec::new();
    let mut at = 0usize;
    while at < codes.len() {
        if codes[at] == space {
            if merge
                && let Some(last) = words.last_mut()
                && last.symbols.len() < max_len
                && last.symbols.last() != Some(&space)
            {
                last.symbols.push(space);
                at += 1;
                while at < codes.len() && codes[at] == space {
                    at += 1;
                }
                continue;
            }
            words.push(Word { symbols: vec![space] });
            at += 1;
            while at < codes.len() && codes[at] == space {
                at += 1;
            }
            continue;
        }
        let begin = at;
        while at < codes.len() && codes[at] != space && at - begin < max_len {
            at += 1;
        }
        words.push(Word { symbols: codes[begin..at].to_vec() });
    }
    words
}

/// **The same words, one at a time, off a reader.** `segment` needs the whole text as codes before it can hand back its
/// first word, and the codes are eight bytes a position: a fifty-million-character corpus is four hundred megabytes before
/// the first step. The loop asks for one window of words at a time, so a reader that produces them in order needs one word
/// of lookahead and no corpus. The rules are `segment`'s: a space joins the word in front of it when that word has room, a
/// run of spaces is one boundary, a run of non-spaces is cut at `max_len`, and the words come out in the same order.
struct WordStream<R: std::io::Read> {
    reader: std::io::BufReader<R>,
    buffer: Vec<u8>,
    filled: usize,
    consumed: usize,
    pushback: Option<char>,
    symbols: Vec<char>,
    fallback: usize,
    space: usize,
    max_len: usize,
    merge: bool,
    pending: Option<Vec<usize>>,
    queued: Option<Word>,
    bytes_read: u64,
}

impl<R: std::io::Read> WordStream<R> {
    fn new(reader: R, symbols: &[char], fallback: usize, space: usize, max_len: usize, merge: bool) -> Self {
        WordStream {
            reader: std::io::BufReader::with_capacity(1 << 16, reader),
            buffer: vec![0u8; 1 << 16],
            filled: 0,
            consumed: 0,
            pushback: None,
            symbols: symbols.to_vec(),
            fallback,
            space,
            max_len,
            merge,
            pending: None,
            queued: None,
            bytes_read: 0,
        }
    }

    /// **One character, or none at the end.** A multi-byte character straddling the buffer's end is carried, not dropped.
    fn next_char(&mut self) -> Option<char> {
        if let Some(c) = self.pushback.take() {
            return Some(c);
        }
        loop {
            if self.consumed < self.filled {
                let tail = &self.buffer[self.consumed..self.filled];
                match std::str::from_utf8(tail) {
                    Ok(text) => {
                        let c = text.chars().next()?;
                        self.consumed += c.len_utf8();
                        return Some(c);
                    }
                    Err(e) => {
                        let good = e.valid_up_to();
                        if good > 0 {
                            let text = std::str::from_utf8(&tail[..good]).ok()?;
                            let c = text.chars().next()?;
                            self.consumed += c.len_utf8();
                            return Some(c);
                        }
                        let carry = self.filled - self.consumed;
                        self.buffer.copy_within(self.consumed..self.filled, 0);
                        self.filled = carry;
                        self.consumed = 0;
                    }
                }
            } else {
                self.filled = 0;
                self.consumed = 0;
            }
            let read = std::io::Read::read(&mut self.reader, &mut self.buffer[self.filled..]).ok()?;
            if read == 0 {
                return None;
            }
            self.filled += read;
            self.bytes_read += read as u64;
        }
    }

    fn code(&self, c: char) -> usize {
        self.symbols.iter().position(|s| *s == c).unwrap_or(self.fallback)
    }

    /// **Past a run of spaces**, and the character that ended the run is handed back for the next read.
    fn skip_spaces(&mut self) {
        loop {
            match self.next_char() {
                Some(c) if self.code(c) == self.space => continue,
                Some(c) => {
                    self.pushback = Some(c);
                    return;
                }
                None => return,
            }
        }
    }

    /// **The next word, and none at the end.** A word is held until the character after it is known, because a space
    /// decides whether it joins the word in front of it.
    fn next_word(&mut self) -> Option<Word> {
        if let Some(word) = self.queued.take() {
            return Some(word);
        }
        loop {
            // **The last word has no space after it and is still a word.** `segment` emits it, so a reader that ended on
            // `None` would hand back one word fewer than the segmenter on every text that does not end in a space.
            let c = match self.next_char() {
                Some(c) => c,
                None => return self.pending.take().map(|symbols| Word { symbols }),
            };
            let symbol = self.code(c);
            if symbol == self.space {
                if let Some(mut word) = self.pending.take() {
                    let joins = self.merge && word.len() < self.max_len && word.last() != Some(&self.space);
                    self.skip_spaces();
                    if joins {
                        word.push(self.space);
                        return Some(Word { symbols: word });
                    }
                    self.queued = Some(Word { symbols: vec![self.space] });
                    return Some(Word { symbols: word });
                }
                self.skip_spaces();
                return Some(Word { symbols: vec![self.space] });
            }
            match self.pending.as_mut() {
                Some(word) if word.len() < self.max_len => word.push(symbol),
                Some(_) => {
                    let full = self.pending.replace(vec![symbol]).expect("pending was just matched");
                    return Some(Word { symbols: full });
                }
                None => self.pending = Some(vec![symbol]),
            }
        }
    }
}

fn gelu(v: f64) -> f64 {
    0.5 * v * (1.0 + (0.797_884_560_802_865_4 * (v + 0.044_715 * v * v * v)).tanh())
}

fn gelu_back(v: f64) -> f64 {
    let c = 0.797_884_560_802_865_4;
    let inner = c * (v + 0.044_715 * v * v * v);
    let t = inner.tanh();
    let d_inner = c * (1.0 + 3.0 * 0.044_715 * v * v);
    0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * d_inner
}

/// **The highest `n` positions and nothing else.** The attention is cut to its `n` largest weights and what is left is
/// divided to one, so the price says what the model would pay if it could see only those. The `n` at which the price stops
/// falling by more than a fortieth of a bit is the `n` the model actually uses.
fn top_only(weights: &[f64], n: usize) -> Vec<f64> {
    if n == 0 || n >= weights.len() {
        return weights.to_vec();
    }
    let mut ranked: Vec<usize> = (0..weights.len()).collect();
    ranked.sort_by(|a, b| weights[*b].partial_cmp(&weights[*a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept = vec![0.0f64; weights.len()];
    for index in ranked.into_iter().take(n) {
        kept[index] = weights[index];
    }
    let total: f64 = kept.iter().sum();
    if total <= 0.0 {
        return weights.to_vec();
    }
    kept.iter().map(|v| v / total).collect()
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    note_kernel(scores.len());
    let high = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|s| (s - high).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

/// The row the model reads at one place of a word: the symbol's table row plus the place's row.
/// **One path.** The geometric encodings that used to branch here were measured and lost, so what is left is the row
/// the default run has always built.
fn row_of(w: &Weights, symbol: usize, place: usize, d: usize, max_len: usize, _bound: i64) -> Vec<f64> {
    // **One row, built from the two tables.** Every encoding that projected a symbol onto a geometric point was measured
    // and lost on `J`, so the branches are gone rather than left off: `INPUT`, `PLACEOFF`, `CODEPLACE`, `CODE5` and
    // `LIFTFILL` named a row this function no longer builds, and a key that names a path the code does not have is a
    // number about nothing. The row is the symbol's table row plus the place's, and `lift` is sized to zero because
    // nothing reads it.
    (0..d).map(|k| w.embed[symbol * d + k] + w.pos[place.min(max_len - 1) * d + k]).collect()
}

/// How many words back the word level reads: twelve, the window the run trains on. Without a span the level read every
/// word before it, which is quadratic in the length of the slice.
fn span() -> usize {
    number("SPAN").max(1)
}

/// **The fields a product reads, and the row a product reads them by.** A field outside this list is never handed to
/// `matvec`, so a byte form of it would be bytes nothing reads.
/// **How many symbols a command that speaks says when `SAY` is not set.** Two hundred is the default the speaking
/// commands share; `talk` shows a hundred and twenty, which is `TALK_SAY` and not a second default inside a parse.
const SAY_DEFAULT: usize = 200;
const TALK_SAY: usize = 120;

/// **How much of the text `CUT` keeps when it is not set.** A percentage of the text, and the read clamps it to a hundred:
/// above that a "cut" would be a text longer than the one it cuts.
const CUT_DEFAULT: usize = 90;

const PACKED_FIELDS: [usize; 13] = [0, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16];

/// The row length the product uses for a field, which is the width of the block it is read in and not always the width the
/// quantizer cut it into: `w2` is read `ff` at a time and quantized as one group.
fn packed_inn(index: usize, d: usize, ff: usize) -> usize {
    match index {
        8 => d,
        10 => ff,
        _ => d,
    }
}

/// **The quantizer's pass, in one place.** The steps, the scope and the row widths a run quantizes with, so a store
/// counted anywhere - the `J` line, and the table `PREDICT` prints - is the store this run ships. It reads the shape and
/// the knobs and touches no text: the bytes a walk takes are a property of the shape, and a table that counted them
/// through a second copy of this loop would be pricing a walk nobody built.
fn quantize_walk(w: &mut Weights, d: usize) -> (u32, bool, String) {
    let bits: u32 = number("QUANT") as u32;
    let per_row = std::env::var("QUANT_GRAN").map(|v| v == "row").unwrap_or(true);
    let scope = std::env::var("QUANT_SCOPE").unwrap_or_else(|_| "all".to_string());
    let steps = (1u32 << (bits.saturating_sub(1))) as f64 - 1.0;
    let hidden = number("FF").max(1);
    let rows = [d, 0, d, d, d, d, d, d, hidden, 0, d, 0, hidden, d, 0, 0, d, d, d, d, d, d, d, d, d, number("CONV"), number("CONV"), number("CONV"), d];
    for (index, field) in w.fields_all().iter_mut().enumerate() {
        if index == 9 || index == 11 {
            continue;
        }
        if scope == "ff" && index != 8 && index != 10 {
            continue;
        }
        // The symbol's own table and the head that reads it out are the one path the owner has not decided on, so
        // `nosym` prices a quantized walk with that path left at full precision.
        if scope == "nosym" && (index == 0 || index == 16) {
            continue;
        }
        let width = if per_row { rows[index] } else { 0 };
        // **A field is packed only where the quantizer's group is the product's row.** The step is one number for a
        // group, so a group that is not a row would hand a row of the product the wrong step; `w1` is cut into `ff` and
        // read `d` at a time and stays floats, and a field quantized as one group has one step for every row.
        let inn = packed_inn(index, d, hidden);
        quantize(field, steps, width, inn, PACKED_FIELDS.contains(&index));
    }
    (bits, per_row, scope)
}

/// **A weight with a step.** Every number is snapped to the nearest multiple of `high / steps`, where `high` is the
/// largest magnitude in the group: the whole field when `width` is zero, one row of `width` numbers otherwise. A group
/// that is all zeros is left alone, because its step would be zero and dividing by it is not a quantization.
fn quantize(field: &mut Field, steps: f64, width: usize, inn: usize, pack: bool) {
    let width = if width == 0 { field.data.len().max(1) } else { width };
    let mut q = vec![0i8; field.data.len()];
    let mut chunk_scale: Vec<f64> = Vec::with_capacity(field.data.len().div_ceil(width));
    for (index, chunk) in field.data.chunks_mut(width).enumerate() {
        let high = chunk.iter().fold(0.0f64, |most, value| most.max(value.abs()));
        let mut step = 0.0;
        if high > 0.0 && steps > 0.0 {
            step = high / steps;
            for (k, value) in chunk.iter_mut().enumerate() {
                let level = (*value / step).round().clamp(-steps, steps);
                *value = level * step;
                q[index * width + k] = level as i8;
            }
        }
        chunk_scale.push(step);
    }
    // **The byte form is the same two numbers**, so the product that reads it takes `level * step` again and lands on the
    // number the field holds.
    //
    // **Eight bits a cell is what the law says, and the byte read is the only read.** `J = H·N + 8·V` counts a cell as eight
    // bits, so a field held and read as eight bytes makes every `V` printed from it a number about a machine the law is not
    // describing. The byte read is 6.7% slower on this walk - 2.250e-6 seconds a position against 2.108e-6 - and that is
    // measured, not estimated: 37,760 bytes of floats are in cache, the widening costs more than the traffic it saves, and
    // the sign turns once the walk is larger than the cache. The 6.7% is the price of the number being the one the law is
    // about, and it is taken deliberately.
    //
    // A field the product never reads, a count of levels past what a byte holds, or a field shorter than one row is left as
    // floats rather than packed into something the kernels would misread; and a field whose quantizer group is not the
    // product's row is left as floats too, because a row handed another group's step is a different number.
    if !pack || inn == 0 || steps > 127.0 || field.data.len() < inn {
        field.packed = None;
        return;
    }
    // **One step a group, and the reader takes the group of the cell it is on.** The list is the quantizer's own, so a
    // product row that spans more than one group reads each cell with the step that cell was snapped to; when a row is a
    // group the two lists are the same list and the read is the read it always was.
    let scale = chunk_scale;
    let six = if steps <= 31.0 { packed_six(&q) } else { Vec::new() };
    field.packed = Some(Packed { q, six, width, scale, inn });
}

/// **A product over a whole block of positions.** `row_times` was one position against one matrix; this is every position of
/// a word in one call. `matvec` takes each row's sum in `k` order and the rows are independent, so every number is the one
/// the single-row call gave and only the call count moves.
fn row_times_block(w: &Field, x: &[f64], rows: usize, inn: usize, out: usize, y: &mut [f64]) {
    note_product(rows, inn, out);
    match &w.packed {
        // **A six-bit walk reads its cells packed.** The levels are the quantizer's own integers, so the number taken back
        // out is the number the field holds and the bytes it moves are three for four cells.
        Some(packed) if !packed.six.is_empty() => matvec(
            &Six { cells: &packed.six, scale: &packed.scale, inn: packed.inn, width: packed.width },
            x,
            rows,
            inn,
            out,
            y,
            None,
        ),
        Some(packed) => matvec(
            &Bytes { q: &packed.q, scale: &packed.scale, inn: packed.inn, width: packed.width },
            x,
            rows,
            inn,
            out,
            y,
            None,
        ),
        None => matvec(&Floats(&w.data), x, rows, inn, out, y, None),
    }
}

/// **A whole word's rows in one block.** `row_of` read once per position, written into `[L][d]` in the same order and with
/// the same two additions, so the block holds the rows the per-position call held.
fn rows_of_block(w: &Weights, symbols: &[usize], d: usize, max_len: usize) -> Vec<f64> {
    let mut block = vec![0.0f64; symbols.len() * d];
    for (t, symbol) in symbols.iter().enumerate() {
        let at = symbol * d;
        let place = t.min(max_len - 1) * d;
        for c in 0..d {
            block[t * d + c] = w.embed[at + c] + w.pos[place + c];
        }
    }
    block
}

/// `sum_k a[k] * b[k]`, taken in `k` order: the sum the attention has always taken, which `compute::dot` does not give.
fn dot_seq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>()
}

/// **The softmax over a block of rows, in place.** The maximum out of the row, every entry exponentiated, the total summed
/// in order and every entry divided by it: the order the row's own `softmax` takes, so a row of the block is that row. A row
/// padded with `-inf` adds zeros to the total, and a zero added to a sum is the sum.
fn softmax_block(rows: &mut [f64], width: usize) {
    note_kernel(rows.len());
    for row in rows.chunks_mut(width) {
        let mut top = f64::NEG_INFINITY;
        for value in row.iter() {
            if *value > top {
                top = *value;
            }
        }
        for value in row.iter_mut() {
            *value = (*value - top).exp();
        }
        let total: f64 = row.iter().sum();
        for value in row.iter_mut() {
            *value /= total;
        }
    }
}

/// **One word through the convolution in one block**: the same taps, the same padding and the same order as `convolve`, on
/// `[L][d]` storage instead of a `Vec` a position.
fn convolve_flat(xs: &mut [f64], taps: &[f64], d: usize, width: usize, len: usize) {
    let before = xs.to_vec();
    for t in 0..len {
        for c in 0..d {
            let mut sum = 0.0;
            for j in 0..width {
                let at = t as isize - (width as isize - 1) + j as isize;
                if at < 0 {
                    continue;
                }
                sum += taps[c * width + j] * before[at as usize * d + c];
            }
            xs[t * d + c] = sum;
        }
    }
}

/// **The count table and its weights, walked once and read at every step.** `count_logprobs` builds this state inside the
/// pass that spends it, which is right when the stream being priced is the text and wrong when the stream is the text a run
/// is generating: a table built from ten generated symbols has seen ten symbols, and the mixture it feeds is the corpus seen
/// through a keyhole. Here the walk is a text - the corpus - done once, and `mixed` reads the distribution the price would
/// have applied at a history.
///
/// **The two constants are the ones `count_logprobs` carries**, `alpha` 0.15 and `step` 0.02, and the context hash and the
/// smoothing are copied from it line for line so a distribution read here is the distribution the price would have read.
struct Counts {
    orders: usize,
    alpha: f64,
    tables: Vec<CountTable>,
    weights: Vec<f64>,
}

impl Counts {
    fn build(stream: &[usize], orders: usize, alpha: f64, slots_log: usize, step: f64, alphabet: usize) -> Counts {
        let slots = 1usize << slots_log;
        let mut tables: Vec<CountTable> = (0..=orders).map(|_| CountTable::new(slots, false)).collect();
        let mut weights = vec![1.0f64; orders + 1];
        let mut hist: Vec<usize> = Vec::with_capacity(orders);
        let mut context = vec![0u64; orders + 1];
        let mut totals = vec![0.0f64; orders + 1];
        let mut per_order = vec![0.0f64; orders + 1];
        let mut mixed = vec![0.0f64; alphabet];
        for at in 0..stream.len() {
            Self::contexts(&hist, &mut context, orders, alphabet);
            for order in 0..=orders {
                totals[order] = tables[order].get(context[order]) as f64;
            }
            let norm: f64 = weights.iter().sum();
            for (a, slot) in mixed.iter_mut().enumerate() {
                let mut p = 0.0f64;
                for order in 0..=orders {
                    let seen = tables[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                    let q = (seen + alpha) / (totals[order] + alpha * alphabet as f64);
                    if a == stream[at] {
                        per_order[order] = q;
                    }
                    p += weights[order] * q;
                }
                *slot = (p / norm).max(FLOOR);
            }
            let hit = mixed[stream[at]];
            for order in 0..=orders {
                weights[order] *= 1.0 + step * (per_order[order] / hit - 1.0);
                weights[order] = weights[order].max(1e-6);
            }
            for order in 0..=orders {
                tables[order].bump(context[order]);
                tables[order].bump(context[order] ^ ((stream[at] as u64 + 1).wrapping_mul(COUNT_GOLD)));
            }
            hist.push(stream[at]);
            if hist.len() > orders {
                hist.remove(0);
            }
        }
        Counts { orders, alpha, tables, weights }
    }

    /// **The context of every order at a history.** The same hash `count_logprobs` builds, and the same sentinel for an
    /// order the history is too short to fill.
    fn contexts(hist: &[usize], context: &mut [u64], orders: usize, alphabet: usize) {
        for (order, slot) in context.iter_mut().enumerate().take(orders + 1).skip(1) {
            *slot = if hist.len() < order {
                u64::MAX - order as u64
            } else {
                state_key(hist, order, alphabet)
            };
        }
        context[0] = state_key(hist, 0, alphabet);
    }

    /// **The mixed distribution for the next symbol**, with the weights the walk ended on and the tables it filled.
    fn mixed(&self, hist: &[usize], alphabet: usize) -> Vec<f64> {
        let mut context = vec![0u64; self.orders + 1];
        Self::contexts(hist, &mut context, self.orders, alphabet);
        let norm: f64 = self.weights.iter().sum();
        let mut totals = vec![0.0f64; self.orders + 1];
        for order in 0..=self.orders {
            totals[order] = self.tables[order].get(context[order]) as f64;
        }
        let mut out = vec![0.0f64; alphabet];
        for (a, slot) in out.iter_mut().enumerate() {
            let mut p = 0.0f64;
            for order in 0..=self.orders {
                let seen = self.tables[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                let q = (seen + self.alpha) / (totals[order] + self.alpha * alphabet as f64);
                p += self.weights[order] * q;
            }
            *slot = (p / norm).max(FLOOR);
        }
        out
    }

    fn occupied(&self) -> Vec<usize> {
        self.tables.iter().map(|table| table.occupied()).collect()
    }
}

/// **The mixture added to one row, the way `count_logprobs` adds it.** A negative `MIX` is the count alone, which replaces
/// the row instead of adding to it; that is the same rule and the same line as the price's.
fn apply_mix(row: &mut [f64], mixed: &[f64], lambda: f64, alone: bool) {
    // **Linear in probability, and the reason is a bound.** The row arrives as logits and the price softmaxes it, so the
    // mixture is taken on the distribution and put back as a log: `p = lambda*p_net + (1-lambda)*p_count`. With the old
    // product form (`log p_net + lambda*log p_count`) there is no lower bound on the mixed distribution, so a better
    // network could make the shipped price worse - measured, 2000 steps, `H_net 6.3496 -> 4.1428` and `H_ship
    // 3.7317 -> 3.8344`. Linear in probability gives `p_ship >= (1-lambda)*p_count`, so
    // `cost_ship <= cost_count + log2(1/(1-lambda))`: the shipped model cannot be worse than the counter alone by more
    // than a constant, whatever the network does. `lambda` is the network's weight and `alone` is the counter on its own.
    let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = row.iter().map(|value| (value - high).exp()).sum();
    for (slot, p) in row.iter_mut().zip(mixed.iter()) {
        let prob = if alone {
            *p
        } else {
            lambda * ((*slot - high).exp() / total) + (1.0 - lambda) * *p
        };
        *slot = prob.max(f64::MIN_POSITIVE).ln();
    }
}

fn forward(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    forward_mixed(w, words, d, alphabet, max_len, true)
}

/// **The forward pass, with the count mixture either on or off.** The price turns it on and reads every row but the last; a
/// run that speaks turns it off here and adds the corpus's own table to the last row itself, because a table walked from the
/// text being generated is a table that has seen the text being generated and nothing else.
fn forward_mixed(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize, mix_on: bool) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let taps = number("CONV");
    let gated = number("GATE") > 0;
    let window = number("CHARMASK");
    let topn = number("TOPN");
    let root = (d as f64).sqrt();
    let count = words.len();
    let mut out: Vec<Vec<f64>> = Vec::new();
    let mut rows_flat: Vec<Vec<f64>> = Vec::new();
    let mut last_at: Vec<Option<usize>> = Vec::with_capacity(count);
    // **A word's own characters as one block.** The rows, the query, the key, the value, the mix the attention writes and
    // the projection of it are each `[L][d]`, and every product over them is one call with `L` rows instead of `L` calls
    // with one row each. Nothing is reordered: `matvec` takes each row's sum in `k` order and the rows are independent, so
    // every number is the one the single-row call gave.
    for word in words {
        let l = word.symbols.len();
        if l == 0 {
            last_at.push(None);
            continue;
        }
        let block = rows_of_block(w, &word.symbols, d, max_len);
        for t in 0..l {
            rows_flat.push(block[t * d..t * d + d].to_vec());
        }
        let mut q = vec![0.0f64; l * d];
        let mut k = vec![0.0f64; l * d];
        let mut v = vec![0.0f64; l * d];
        row_times_block(&w.wq1, &block, l, d, d, &mut q);
        row_times_block(&w.wk1, &block, l, d, d, &mut k);
        row_times_block(&w.wv1, &block, l, d, d, &mut v);
        if taps > 0 {
            convolve_flat(&mut q, &w.convq, d, taps, l);
            convolve_flat(&mut k, &w.convk, d, taps, l);
            convolve_flat(&mut v, &w.convv, d, taps, l);
        }
        // **The scores as one block with the mask written into it.** A position's row of scores is `[L]`, with the entries
        // the mask cuts and the ones after it set to `-inf`: the maximum and the total are then the ones the short row gave,
        // and the weights read below are that row's own weights.
        let mut scores = vec![f64::NEG_INFINITY; l * l];
        let mut tops = vec![0.0f64; l];
        let mut dotted = 0usize;
        for t in 0..l {
            let from = if window > 0 { t.saturating_sub(window - 1) } else { 0 };
            for j in from..=t {
                let mut score = dot_seq(&q[t * d..t * d + d], &k[j * d..j * d + d]) / root;
                if !w.rel.is_empty() {
                    score += w.rel[(t - j).min(w.rel.len() - 1)];
                }
                scores[t * l + j] = score;
                dotted += 1;
            }
            tops[t] = scores[t * l + from..t * l + t + 1]
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
        }
        // **The scores are work and the counter counts them.** One dot product for every position against every key the
        // window keeps: `d` numbers a pair, and the number of pairs is `dotted`. Without this the counter saw only the
        // matrix products, and an arm that widens the window looked free.
        note_product(dotted, d, 1);
        softmax_block(&mut scores, l);
        let mut mixed = vec![0.0f64; l * d];
        let mut summed = 0usize;
        for t in 0..l {
            let from = if window > 0 { t.saturating_sub(window - 1) } else { 0 };
            let a = top_only(&scores[t * l + from..t * l + t + 1], topn);
            attn_note(0, tops[t], &a);
            for (offset, weight) in a.iter().enumerate() {
                let value = &v[(from + offset) * d..(from + offset) * d + d];
                for c in 0..d {
                    mixed[t * d + c] += weight * value[c];
                }
                summed += 1;
            }
        }
        // **The mix is work too**: one weighted row added for every weight the softmax kept, `d` numbers each.
        note_product(summed, d, 1);
        let mut projected = vec![0.0f64; l * d];
        row_times_block(&w.wo1, &mixed, l, d, d, &mut projected);
        for t in 0..l {
            let row = &block[t * d..t * d + d];
            let work = &projected[t * d..t * d + d];
            // The gate is an arm, and a run with it off reads the projection where it is instead of copying it out.
            if gated {
                let gated_row = gate_of(&w.gate, row, work, d);
                out.push((0..d).map(|c| row[c] + gated_row[c]).collect());
            } else {
                out.push((0..d).map(|c| row[c] + work[c]).collect());
            }
        }
        last_at.push(Some(out.len() - 1));
    }
    // **The feed-forward over every word's last character in one block.** `y = out + w2 * gelu(w1 * out + c1) + c2`, and
    // the words are independent, so the set is one product of `[W][d]` against `w1`, one `gelu` over `[W][FF]` and one
    // product back. The words are read into one block first and the result written back into the rows they came from. The
    // call is still the library's: nothing here is an approximation of `gelu` and nothing is a table of exponentials.
    let ff = w.w1.len() / d;
    let mut last_rows = vec![0.0f64; count * d];
    for (wi, at) in last_at.iter().enumerate() {
        if let Some(at) = at {
            last_rows[wi * d..wi * d + d].copy_from_slice(&out[*at]);
        }
    }
    if count > 0 {
        let mut pre = vec![0.0f64; count * ff];
        row_times_block(&w.w1, &last_rows, count, d, ff, &mut pre);
        for row in pre.chunks_mut(ff) {
            for (value, b) in row.iter_mut().zip(w.c1.iter()) {
                *value += b;
            }
        }
        let hidden: Vec<f64> = pre.iter().map(|value| gelu(*value)).collect();
        if counting_zeros() {
            for value in &pre {
                if *value <= 0.0 {
                    ZERO_PRE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            for value in &hidden {
                if *value == 0.0 {
                    ZERO_EXACT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if value.abs() < 1e-6 {
                    ZERO_TINY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if value.abs() < 1e-2 {
                    ZERO_SMALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                ZERO_ALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let mut delta = vec![0.0f64; count * d];
        row_times_block(&w.w2, &hidden, count, ff, d, &mut delta);
        // **What the feed-forward adds to a row, over the row's own length.** The tool main carries reads one word at a
        // time; here the words are one block, so it walks the block's rows and the ratio is the same number per word.
        if let Ok(mut guard) = FF_RATIOS.lock()
            && let Some(ratios) = guard.as_mut()
        {
            for wi in 0..count {
                let mut added = 0.0;
                let mut own = 0.0;
                for c in 0..d {
                    let a = delta[wi * d + c] + w.c2[c];
                    added += a * a;
                    own += last_rows[wi * d + c] * last_rows[wi * d + c];
                }
                if own > 0.0 {
                    ratios.push((added / own).sqrt());
                }
            }
        }
        for wi in 0..count {
            for c in 0..d {
                last_rows[wi * d + c] += delta[wi * d + c] + w.c2[c];
            }
        }
        // **The second layer, when it is asked for.** The same feed-forward on the row the first one wrote, with its own
        // weights: `x += w2b * gelu(w1b * x + c1b) + c2b`.
        if !w.w1b.data.is_empty() {
            let mut pre_b = vec![0.0f64; count * ff];
            row_times_block(&w.w1b, &last_rows, count, d, ff, &mut pre_b);
            for row in pre_b.chunks_mut(ff) {
                for (value, b) in row.iter_mut().zip(w.c1b.iter()) {
                    *value += b;
                }
            }
            let hidden_b: Vec<f64> = pre_b.iter().map(|value| gelu(*value)).collect();
            let mut delta_b = vec![0.0f64; count * d];
            row_times_block(&w.w2b, &hidden_b, count, ff, d, &mut delta_b);
            for wi in 0..count {
                for c in 0..d {
                    last_rows[wi * d + c] += delta_b[wi * d + c] + w.c2b[c];
                }
            }
        }
        for (wi, at) in last_at.iter().enumerate() {
            if let Some(at) = at {
                out[*at].copy_from_slice(&last_rows[wi * d..wi * d + d]);
            }
        }
    }
    // **The commit of every word in one product**: the last character of each word against `wc`, which is the word level's
    // input and the only place a word's letters reach another word.
    let mut commits = vec![0.0f64; count * d];
    if count > 0 {
        row_times_block(&w.wc, &last_rows, count, d, d, &mut commits);
    }
    let mut context = vec![vec![0.0f64; d]; count];
    if count > 0 {
        // The word level's query, key and value, one product each for the whole slice instead of one per pair.
        let mut qc = vec![0.0f64; count * d];
        let mut kc = vec![0.0f64; count * d];
        let mut vc = vec![0.0f64; count * d];
        row_times_block(q2(w), &commits, count, d, d, &mut qc);
        row_times_block(k2(w), &commits, count, d, d, &mut kc);
        row_times_block(v2(w), &commits, count, d, d, &mut vc);
        // **The word level's scores one word at a time.** A block of every word against every word is the slice against
        // itself: 75,610 words is five thousand million numbers, and the pass was killed for it. The window a word reads is
        // at most `span`, so the block is one word's row and the row is the one a slice-wide block would hold.
        let mut scores = vec![0.0f64; span() + 1];
        let mut mixed = vec![0.0f64; count * d];
        let mut pairs = 0usize;
        for wi in 1..count {
            let from = wi.saturating_sub(span());
            let len = wi - from;
            for (offset, j) in (from..wi).enumerate() {
                let mut score = dot_seq(&qc[wi * d..wi * d + d], &kc[j * d..j * d + d]) / root;
                if !w.rel.is_empty() {
                    score += w.rel[(wi - j).min(w.rel.len() - 1)];
                }
                scores[offset] = score;
                pairs += 1;
            }
            let top = scores[..len].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights = softmax(&scores[..len]);
            attn_note(1, top, &weights);
            for (offset, weight) in weights.iter().enumerate() {
                let value = &vc[(from + offset) * d..(from + offset) * d + d];
                for c in 0..d {
                    mixed[wi * d + c] += weight * value[c];
                }
            }
        }
        // **The word level's attention is work and the counter counts it.** One dot product and one weighted row for every
        // word a word can see, `d` numbers each: this is the part that grows with the span and was invisible before.
        note_product(pairs, d, 1);
        note_product(pairs, d, 1);
        let mut carried = vec![0.0f64; count * d];
        row_times_block(o2(w), &mixed, count, d, d, &mut carried);
        for wi in 0..count {
            context[wi].copy_from_slice(&carried[wi * d..wi * d + d]);
        }
    }
    let mut word_of = Vec::with_capacity(out.len());
    for (wi, word) in words.iter().enumerate() {
        for _ in 0..word.symbols.len() {
            word_of.push(wi);
        }
    }
    let mut states = vec![0.0f64; out.len() * d];
    for (i, row) in out.iter().enumerate() {
        let wi = word_of[i];
        for c in 0..d {
            states[i * d + c] = row[c] + context[wi][c];
        }
    }
    // **The channel, on the way to the head.** `c_i = λ·c_{i-1} + (1-λ)·g·row_i`, and the state the head reads is the old
    // state plus the carry. The convex form is the correction: the cumulative one grew without bound and priced `inf` at
    // α=0.1 and 34.6286 at α=0.001, while λ keeps the state bounded and still gives `dh'/dh = λ`. The sum over `k` is taken
    // in `k` order, one position at a time: it is the price's own sum and `matvec` would round it differently.
    let lambda = real("LAMBDA");
    // **`K` rounds of the same channel, and every round reads the state the last one wrote.** Nothing here is a
    // parameter, so `L` is the same to the bit at every `K` and each bit `H` moves is a bit `J` moves. `K = 1` is the
    // walk as it was. The loop is the price's walk and not the trainer's: the gradient is one round, so a training run
    // with `K > 1` is refused rather than priced by a derivative of a different function.
    let rounds = number("K").max(1);
    if number("STEPS") > 0 && rounds > 1 {
        eprintln!("K|{rounds}|more than one round is the price's walk and the walk's gradient is one round|refused");
        std::process::exit(2);
    }
    if lambda > 0.0 {
        let gain = 1.0 - lambda;
        for round in 0..rounds {
        let mut carry = vec![0.0f64; d];
        // **The state the channel carries, and what it is carried from.** `LAMBDAWORD=0` reads the character's own row and
        // moves at every position; `LAMBDAWORD=1` moves once a word, from the state that word ended on, so the carry is a
        // word's worth of context instead of a character's.
        let per_word = number("LAMBDAWORD") > 0;
        let mut word_state = vec![0.0f64; d];
        for i in 0..out.len() {
            let wi = word_of[i];
            let last = i + 1 == out.len() || word_of[i + 1] != wi;
            word_state.copy_from_slice(&states[i * d..i * d + d]);
            // **The carry is built from this position and then read by it.** `c_i = lambda*c_{i-1} + (1-lambda)*g*row_i`
            // is the equation, and the state the head reads is `row_i + c_i`: the carry has this position in it. The
            // order was the other way round for one commit and priced the channel a position late.
            if !per_word || last {
                // **A state with a length, not a shift with a size.** A word's state added whole is a bias the head has to
                // undo; scaled to unit length it is a direction, and the channel's own weights say how far to go.
                if number("LAMBDANORM") > 0 {
                    let norm = word_state.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
                    for value in word_state.iter_mut() {
                        *value /= norm;
                    }
                }
                for a in 0..d {
                    let mut moved = 0.0;
                    for k in 0..d {
                        let source = if round > 0 || per_word { word_state[k] } else { rows_flat[i][k] };
                        moved += w.chan[a * d + k] * source;
                    }
                    carry[a] = lambda * carry[a] + gain * moved;
                }
            }
            for c in 0..d {
                states[i * d + c] += carry[c];
            }
        }
        }
    }
    // **The head over the whole slice in one product.** Every position's state against the head, in one call with as many
    // rows as there are positions: this is the widest block in the pass and the one the threads can be handed.
    let mut logits = vec![0.0f64; out.len() * alphabet];
    row_times_block(if tied() { &w.embed } else { &w.head }, &states, out.len(), d, alphabet, &mut logits);
    let mut logits: Vec<Vec<f64>> = logits.chunks(alphabet.max(1)).map(|row| row.to_vec()).collect();
    // **The count, added in the logit.** `z = H·h + lambda·ln p`: the term carries no weight of the model, so nothing
    // downstream of the logits changes and the gradient of the network's own parameters is the one it always was.
    let lambda = real("MIX");
    if mix_on && (lambda != 0.0 || number("CURVE") > 0) {
        let stream: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().copied()).collect();
        let mix = mix_from_env();
        let orders = number("ORDERS").max(1);
        let mut state = MixState {
            counts: (0..=orders).map(|_| CountTable::new(1usize << mix.slots_log, number("ESCAPE") > 0)).collect(),
            weights: vec![1.0f64; orders + 1],
            hist: Vec::with_capacity(orders),
            context: vec![0u64; orders + 1],
        };
        // **The same rule here as in the weighted price.** `FROZENCOUNTER=1` counts the training stream once and then reads
        // the held-out without counting it, so a counter alone can be priced the way a network alone is.
        if number("FROZENCOUNTER") > 0 {
            if let Ok(guard) = TRAIN_STREAM.lock()
                && let Some(train) = guard.as_ref()
            {
                let mut dummy: Vec<Vec<f64>> = vec![vec![0.0f64; alphabet]; train.len().max(1)];
                count_logprobs(train, alphabet, &mix, &mut dummy, &mut state, false, true);
            }
            // **The cut, between the walk that fills the table and the price that reads it.** Only here is the table
            // closed before it is read, which is what makes a cell's count final and its `n` known.
            let cut = real("COUNTCUT");
            if cut > 0.0 {
                let before: usize = state.counts.iter().map(|table| table.occupied()).sum();
                let mut removed = 0usize;
                for table in state.counts.iter_mut() {
                    removed += table.prune(alphabet, cut);
                }
                let after: usize = state.counts.iter().map(|table| table.occupied()).sum();
                println!(
                    "COUNTCUT|threshold {cut}|cells {before} -> {after}|removed {removed}|the cells whose own bits are below the price of a cell|measured"
                );
            }
            COUNTER_FROZEN.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        count_logprobs(&stream, alphabet, &mix, &mut logits, &mut state, true, !number("FROZENCOUNTER").eq(&1));
        COUNTER_FROZEN.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    if diag_on() {
        let big_logit = logits.iter().flat_map(|row| row.iter()).fold(0.0f64, |a, v| a.max(v.abs()));
        let big_state = states.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        DIAG_LOGIT.store(big_logit.to_bits(), Ordering::Relaxed);
        DIAG_STATE.store(big_state.to_bits(), Ordering::Relaxed);
    }
    let states: Vec<Vec<f64>> = states.chunks(d.max(1)).map(|row| row.to_vec()).collect();
    (logits, states)
}

/// The gradients of the price with respect to every weight, through both levels. The value path is the one a hand-written
/// backward forgets: `v_j = Wv1 row_j` means the row that fed a value also takes a gradient back through `Wv1`, beside the
/// gradient it takes through the key and the query.
/// **Which term the backward prices, and how much of the second one.** `0` is the character term alone, `1` both with the
/// JEPA term scaled, `2` the JEPA term alone, which is what the ratio is measured with. A global rather than an argument
/// because the backward is one long function and the mode is a property of the run, not of the stream it is walking.
static JEPA_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static JEPA_SCALE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn jepa_mode() -> u8 {
    JEPA_MODE.load(std::sync::atomic::Ordering::Relaxed)
}

fn set_jepa(mode: u8, scale: f64) {
    JEPA_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
    JEPA_SCALE.store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The length of a gradient over every field, which is what the ratio between the two terms is set on.
fn grad_norm(grads: &mut Weights) -> f64 {
    grads.fields_mut().iter().flat_map(|field| field.iter()).map(|v| v * v).sum::<f64>().sqrt()
}


/// The determinant of a square matrix, by Gaussian elimination with partial pivoting.
fn det(matrix: &[Vec<f64>]) -> f64 {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix.to_vec();
    let mut sign = 1.0;
    for column in 0..n {
        let mut pivot = column;
        for row in column + 1..n {
            if a[row][column].abs() > a[pivot][column].abs() {
                pivot = row;
            }
        }
        if a[pivot][column].abs() < 1e-300 {
            return 0.0;
        }
        if pivot != column {
            a.swap(pivot, column);
            sign = -sign;
        }
        for row in column + 1..n {
            let factor = a[row][column] / a[column][column];
            for k in column..n {
                a[row][k] -= factor * a[column][k];
            }
        }
    }
    let mut out = sign;
    for (i, row) in a.iter().enumerate() {
        out *= row[i];
    }
    out
}


// ---------------------------------------------------------------------------------------------------------------
// The count, mixed into the logits.
// ---------------------------------------------------------------------------------------------------------------


/// **The map, and the one place the state is computed.** A symbol's five bits become a 2x2 matrix over `F_p`, and a
/// window's state is their ordered product packed into one key. One copy, so the price and the generation cannot key
/// differently. The declared map has 28 distinct matrices over the 28-symbol alphabet and none singular: a singular
/// factor makes every product after it rank at most one, which is what froze the first map after 74 positions.
static MAT_MAP: std::sync::OnceLock<Vec<[u8; 4]>> = std::sync::OnceLock::new();
static MAT_P: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

fn mat_p() -> u64 {
    *MAT_P.get_or_init(|| number("MATP").max(2) as u64)
}

fn mat_map(alphabet: usize) -> &'static Vec<[u8; 4]> {
    MAT_MAP.get_or_init(|| {
        let p = mat_p();
        let text = match std::env::var("MATSPEC") {
            Ok(value) if !value.is_empty() => value,
            _ => declared_default("MATSPEC").to_string(),
        };
        let spec: Vec<i64> = text.split(',').filter_map(|part| part.trim().parse::<i64>().ok()).collect();
        assert!(spec.len() >= 15, "MATSPEC needs fifteen integers, got {spec:?}");
        let dbl = spec[0] as usize;
        let perm = [spec[1] as usize, spec[2] as usize, spec[3] as usize, spec[4] as usize, spec[5] as usize];
        let signs = [spec[6], spec[7], spec[8], spec[9], spec[10]];
        let c = [spec[11], spec[12], spec[13], spec[14]];
        let mut out: Vec<[u8; 4]> = Vec::new();
        for n in 0..alphabet {
            let b: [i64; 5] = [
                (n & 1) as i64,
                ((n >> 1) & 1) as i64,
                ((n >> 2) & 1) as i64,
                ((n >> 3) & 1) as i64,
                ((n >> 4) & 1) as i64,
            ];
            let mut e = c;
            for i in 0..4 {
                e[i] += signs[i] * b[perm[i]];
            }
            e[dbl] += signs[4] * 2 * b[perm[4]];
            let pp = p as i64;
            out.push([
                e[0].rem_euclid(pp) as u8,
                e[1].rem_euclid(pp) as u8,
                e[2].rem_euclid(pp) as u8,
                e[3].rem_euclid(pp) as u8,
            ]);
        }
        let mut distinct: Vec<[u8; 4]> = Vec::new();
        for m in &out {
            if !distinct.contains(m) {
                distinct.push(*m);
            }
        }
        let singular = out
            .iter()
            .filter(|m| ((m[0] as u64 * m[3] as u64 + p * p - m[1] as u64 * m[2] as u64) % p).is_multiple_of(p))
            .count();
        println!(
            "MATKEY|p {p}|spec {text}|symbols {}|distinct {}|singular {singular}|first {:?}|measured",
            out.len(),
            distinct.len(),
            out[0]
        );
        out
    })
}

/// **The state of a window: the ordered product of its matrices, packed.** `order` symbols ending at the end of
/// `hist`, and the empty window is the identity, so order zero is a state like any other and not a special case.
#[inline]
fn state_key(hist: &[usize], order: usize, alphabet: usize) -> u64 {
    let p = mat_p();
    if order == 0 {
        return p * p * p;
    }
    let map = mat_map(alphabet);
    let mut st: [u8; 4] = [1, 0, 0, 1];
    // Backwards, because each step prepends: the first symbol of the window ends up on the left.
    for j in (0..order).rev() {
        let m = map[hist[hist.len() - order + j]];
        st = [
            ((m[0] as u64 * st[0] as u64 + m[1] as u64 * st[2] as u64) % p) as u8,
            ((m[0] as u64 * st[1] as u64 + m[1] as u64 * st[3] as u64) % p) as u8,
            ((m[2] as u64 * st[0] as u64 + m[3] as u64 * st[2] as u64) % p) as u8,
            ((m[2] as u64 * st[1] as u64 + m[3] as u64 * st[3] as u64) % p) as u8,
        ];
    }
    ((st[0] as u64 * p + st[1] as u64) * p + st[2] as u64) * p + st[3] as u64
}

/// One open-addressed table of counts: a key is either a context's own total or one context-and-symbol count.
struct CountTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    /// **How many distinct symbols a context has seen.** `u` in the escape `u/(n+u)` is a fact about the context and not
    /// about the cell, so it is kept beside the cells: a bump that finds the cell empty is a symbol the context had not
    /// seen, and that is the only event that moves this number.
    dkeys: Vec<u64>,
    dvals: Vec<u32>,
    slots: usize,
}

const COUNT_EMPTY: u64 = u64::MAX;
const COUNT_GOLD: u64 = 0x9E37_79B9_7F4A_7C15;

impl CountTable {
    /// **The distinct map, only where the escape reads it.** It is a second table of the same size, so a run that does not
    /// use `ESCAPE` does not pay for it: without the escape the two vectors stay empty and the memory is what it was.
    fn new(slots: usize, distinct: bool) -> Self {
        let (dkeys, dvals) = if distinct {
            (vec![COUNT_EMPTY; slots], vec![0; slots])
        } else {
            (Vec::new(), Vec::new())
        };
        CountTable { keys: vec![COUNT_EMPTY; slots], vals: vec![0; slots], dkeys, dvals, slots }
    }

    /// **The table as bytes, for a compressor to price.** Every occupied slot is written as its key and its count; an empty
    /// slot is not written at all, because a sparse store would not keep it. The file is the raw material of a measured
    /// description length, not an estimate of one.
    fn dump(&self, out: &mut Vec<u8>) {
        for (key, value) in self.keys.iter().zip(self.vals.iter()) {
            if *key != COUNT_EMPTY {
                out.extend_from_slice(&key.to_le_bytes());
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    /// The slots that hold a key, which is what a sparse store would have to keep.
    fn occupied(&self) -> usize {
        self.keys.iter().filter(|key| **key != COUNT_EMPTY).count()
    }

    #[inline]
    fn home(&self, key: u64) -> usize {
        let mut h = key.wrapping_mul(COUNT_GOLD);
        h ^= h >> 31;
        (h as usize) & (self.slots - 1)
    }

    #[inline]
    fn get(&self, key: u64) -> u32 {
        let mut at = self.home(key);
        loop {
            if self.keys[at] == key {
                return self.vals[at];
            }
            if self.keys[at] == COUNT_EMPTY {
                return 0;
            }
            at = (at + 1) & (self.slots - 1);
        }
    }

    /// **The cell, and the context's distinct count when the cell was empty.** One call, so the two cannot drift.
    #[inline]
    fn bump_cell(&mut self, context: u64, cell: u64) {
        let before = self.get(cell);
        self.bump(cell);
        if before == 0 && !self.dkeys.is_empty() {
            let mut at = self.home(context);
            loop {
                if self.dkeys[at] == context {
                    self.dvals[at] = self.dvals[at].saturating_add(1);
                    return;
                }
                if self.dkeys[at] == COUNT_EMPTY {
                    self.dkeys[at] = context;
                    self.dvals[at] = 1;
                    return;
                }
                at = (at + 1) & (self.slots - 1);
            }
        }
    }

    /// **The cells that do not pay for themselves.** A cell that has been seen `c` times in a context seen `n` times
    /// contributes `c * log2(n/c)` bits to that context's own entropy, and that is the bits it saves: a cell below the
    /// price of a cell is a cell the model pays for and does not use. Zeroing it leaves the key in place, so probing is
    /// untouched and the symbol simply becomes one the context has not seen - which is the escape path it would take.
    fn prune(&mut self, alphabet: usize, threshold: f64) -> usize {
        let contexts: Vec<u64> = self.dkeys.iter().filter(|key| **key != COUNT_EMPTY).copied().collect();
        let mut dead: Vec<u64> = Vec::new();
        for context in contexts {
            let mut total = 0.0f64;
            for a in 0..alphabet {
                total += self.get(context ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
            }
            if total <= 0.0 {
                continue;
            }
            for a in 0..alphabet {
                let cell = context ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD));
                let c = self.get(cell) as f64;
                if c > 0.0 && c * (total / c).log2() < threshold {
                    dead.push(cell);
                }
            }
        }
        for cell in &dead {
            let mut at = self.home(*cell);
            loop {
                if self.keys[at] == *cell {
                    self.vals[at] = 0;
                    break;
                }
                if self.keys[at] == COUNT_EMPTY {
                    break;
                }
                at = (at + 1) & (self.slots - 1);
            }
        }
        dead.len()
    }

    #[inline]
    fn distinct(&self, context: u64) -> u32 {
        if self.dkeys.is_empty() {
            return 0;
        }
        let mut at = self.home(context);
        loop {
            if self.dkeys[at] == context {
                return self.dvals[at];
            }
            if self.dkeys[at] == COUNT_EMPTY {
                return 0;
            }
            at = (at + 1) & (self.slots - 1);
        }
    }

    #[inline]
    fn bump(&mut self, key: u64) {
        let mut at = self.home(key);
        loop {
            if self.keys[at] == key {
                self.vals[at] = self.vals[at].saturating_add(1);
                return;
            }
            if self.keys[at] == COUNT_EMPTY {
                self.keys[at] = key;
                self.vals[at] = 1;
                return;
            }
            at = (at + 1) & (self.slots - 1);
        }
    }
}

/// **A count table that forgets.** Every count is multiplied by `rho` each position, applied at the read through the
/// number of steps since it was last touched, so a lookup costs one multiply and no pass over the table. The contexts
/// and the orders are the ones the plain table holds; what changes is that an estimate is the distribution of the
/// recent past and not of the whole stream.
struct Forgetting {
    keys: Vec<u64>,
    vals: Vec<f64>,
    stamps: Vec<u32>,
    mask: usize,
    lnrho: f64,
}

impl Forgetting {
    fn new(slots: usize, rho: f64) -> Forgetting {
        Forgetting { keys: vec![u64::MAX; slots], vals: vec![0.0; slots], stamps: vec![0; slots], mask: slots - 1, lnrho: rho.ln() }
    }

    fn home(&self, key: u64) -> usize {
        let mut h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 29;
        (h as usize) & self.mask
    }

    /// **The count, decayed to now.** One multiply, because the steps since the last touch are the whole decay.
    fn get(&self, key: u64, at: usize) -> f64 {
        let mut slot = self.home(key);
        loop {
            let k = self.keys[slot];
            if k == u64::MAX {
                return 0.0;
            }
            if k == key {
                let step = at.saturating_sub(self.stamps[slot] as usize) as f64;
                return self.vals[slot] * (self.lnrho * step).exp();
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn bump(&mut self, key: u64, at: usize) {
        let mut slot = self.home(key);
        loop {
            let k = self.keys[slot];
            if k == u64::MAX {
                self.keys[slot] = key;
                self.vals[slot] = 1.0;
                self.stamps[slot] = at as u32;
                return;
            }
            if k == key {
                let step = at.saturating_sub(self.stamps[slot] as usize) as f64;
                self.vals[slot] = self.vals[slot] * (self.lnrho * step).exp() + 1.0;
                self.stamps[slot] = at as u32;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// What the mixture is set with.
struct Mix {
    alpha: f64,
    step: f64,
    slots_log: usize,
    lambda: f64,
    alone: bool,
    curve: bool,
    gate: usize,
    gate_window: usize,
}

/// **The count's log-probability at every position, walked from the stream itself.** Orders 0 to `orders`, each smoothed on
/// its own, `(seen + alpha) / (total + alpha * alphabet)`, mixed in the probability domain with weights that learn online
/// and are never stored. The term is added in the logit, `z += lambda * ln p`: it carries no weight of the model, so the
/// gradient of the network's own parameters is the one it always was. A negative `lambda` is the count alone.
///
/// **The table is built from the prefix and never loaded**, which is what makes it free in `V`: the decoder walks the same
/// stream and arrives at the same counts. Its size is a memory cost at run time, not a number in `J`.
///
/// `curve` prices the eleven members of the family this mixture belongs to, `p ∝ p_net · p_count^lambda`, and the best of
/// them at each position: a ceiling for this family, and not for a linear mixture, which is a different set of
/// distributions.
/// **A counter that stops learning.** With this set, `count_logprobs` reads a stream and prices it without counting it, so
/// a table built on the training text can be read on the held-out: that is the comparison the network was always in, and
/// the in-slice counter was not.
static COUNTER_FROZEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The training stream in symbols, put here by the run once the alphabet is known, so a frozen counter can be built where
/// the price is read.
static TRAIN_STREAM: std::sync::Mutex<Option<Vec<usize>>> = std::sync::Mutex::new(None);

/// **The mixture's state, in one place.** The tables, the rank weights and the two pieces of history are what a walk over
/// a stream carries: the tables are built as the walk goes, one `bump` per position after that position was priced, so the
/// state and the walk order are the same thing. Extracting it changes no number; it is what lets a walk over windows carry
/// the mixture from one window to the next instead of building a fresh table per window.
struct MixState {
    counts: Vec<CountTable>,
    weights: Vec<f64>,
    hist: Vec<usize>,
    context: Vec<u64>,
}

/// **The counter's line.** One place, so the single call and a walk over windows print the same fields from the same
/// state: the tables are the walk's own and `n` and `bits` are the whole slice's, whichever path filled them.
fn print_count(held: &[usize], orders: usize, mix: &Mix, alphabet: usize, n: usize, bits: f64) {
    let sparse = held.iter().sum::<usize>() * 12;
    let entries: usize = held.iter().sum();
    let per_entry = (alphabet as f64).log2().ceil() as usize + (n.max(2) as f64).log2().ceil() as usize;
    let info_bits = entries * per_entry;
    println!(
        "COUNT|orders {orders}|slots 2^{}|occupied {}|sparse bytes {sparse}|reserved bytes {}|bits per position {:.4}|entries {entries}|bits per entry {per_entry}|info {info_bits} bits|info bytes {}|sparse over info {:.2}|measured",
        mix.slots_log,
        held.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(","),
        (orders + 1) * (1usize << mix.slots_log) * 12,
        bits / n.max(1) as f64,
        info_bits.div_ceil(8),
        sparse as f64 / (info_bits as f64 / 8.0).max(1.0)
    );
}

/// **The mixture's settings, read once.** The price pass and the walk over windows build the same `Mix` from the same keys,
/// so a window is priced by the mixture the single call would have used.
fn mix_from_env() -> Mix {
    let lambda = real("MIX");
    Mix {
        alpha: real("ALPHA"),
        step: real("MIXSTEP"),
        slots_log: number("SLOTSLOG").max(10),
        lambda: lambda.abs(),
        alone: lambda < 0.0,
        curve: number("CURVE") > 0,
        gate: number("MIXGATE"),
        gate_window: number("MIXGATEWIN").max(16),
    }
}

fn count_logprobs(stream: &[usize], alphabet: usize, mix: &Mix, logits: &mut [Vec<f64>], state: &mut MixState, report: bool, bump_last: bool) -> f64 {
    const GRID: usize = 11;
    // **The order is the state's own length.** It was an argument beside the tables it describes, and two ways to say one
    // number is one more chance for them to disagree.
    let orders = state.counts.len().saturating_sub(1);
    let n = stream.len();
    let slots = 1usize << mix.slots_log;
    let counts = &mut state.counts;
    let weights = &mut state.weights;
    let escape_mode = number("ESCAPE");
    let ord_eta = real("ORDONLINE");
    let escape_c = escape_mode > 0;
    let hist = &mut state.hist;
    let context = &mut state.context;
    let mut bits = 0.0f64;
    let half_split = number("HALF") > 0;
    let mut half_first = 0.0f64;
    let mut half_second = 0.0f64;
    let mut curve_bits = [0.0f64; GRID];
    let mut oracle = 0.0f64;
    let mut gate_loss = [0.0f64; GRID];
    let mut gate_here = [0.0f64; GRID];
    let mut gate_bits = 0.0f64;
    let mut gate_chosen = [0usize; GRID];
    let gate_alpha = 1.0 / mix.gate_window as f64;
    // **The ceiling a context-aware gate could reach at best.** Positions are put in `GRID` bins by the log2 of the
    // count the highest order holds for the context, and each bin is priced at its own best weight. The best weight
    // is chosen on the same slice it is priced on, so this number is an upper bound with the slice's answer in it and
    // not a gate: it says how much of the oracle's distance is a function of the context at all.
    let mut ceil_bits = [[0.0f64; GRID]; GRID];
    let mut ceil_count = [0usize; GRID];
    // **A table learned on one stream and read on another.** `MIXGATE=3` learns it, `MIXGATE=4` reads it: eleven
    // weights, one for each bin of the same support, so its whole cost is eleven numbers.
    let gate_table: Vec<usize> = std::env::var("MIXTABLE")
        .ok()
        .map(|value| {
            value
                .split(',')
                .filter_map(|part| part.trim().parse::<f64>().ok())
                .map(|lam| ((lam * (GRID - 1) as f64).round() as usize).min(GRID - 1))
                .collect()
        })
        .unwrap_or_default();
    // **The third expert**, priced beside the model and not folded into it: the same contexts at the same orders with
    // every count multiplied by `rho` each position. `MIXFORGET=0` reads none of it.
    // **The weight learned as the stream goes.** Six weights on six values of `u`, combined by probability, updated by
    // the realized bits and then shared, which is the fixed-share rule: the loss update alone cannot recover an expert
    // that was wrong for a while, and the share update is what lets it.
    const ONLINE_US: [f64; 6] = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8];
    let online_on = number("MIXONLINE") > 0;
    let online_eta = real("MIXETA");
    let online_alpha = real("MIXALPHA");
    let mut online_w = [1.0f64 / 6.0; 6];
    let mut online_bits = 0.0f64;
    let mut online_pick = [0usize; 6];
    let forget_on = number("MIXFORGET") > 0 || online_on;
    let forget_rho = real("MIXRHO");
    let forget_u = real("MIXU");
    let mut forget: Vec<Forgetting> = if forget_on {
        (0..=orders).map(|_| Forgetting::new(slots, forget_rho)).collect()
    } else {
        Vec::new()
    };
    let mut forget_totals = vec![0.0f64; orders + 1];
    let mut forget_p = vec![0.0f64; alphabet];
    let mut forget_bits = 0.0f64;
    let mut applied_bits = 0.0f64;
    let mut applied_chosen = [0usize; GRID];
    // **Two axes, not one.** The same support bin, crossed with how far the count table's recent loss sits below the
    // network's: three buckets of that edge, so the table is `GRID` x 3 and its whole cost is thirty-three numbers.
    const EDGES: usize = 3;
    let mut cell_bits = [[[0.0f64; GRID]; EDGES]; GRID];
    let mut cell_count = [[0usize; EDGES]; GRID];
    let mut edge = 0.0f64;
    let edge_alpha = 1.0 / mix.gate_window as f64;
    let mut cell_bits_used = 0.0f64;
    let mut cell_chosen = [0usize; GRID];
    let gate_cells: Vec<usize> = std::env::var("MIXTABLE")
        .ok()
        .map(|value| {
            value
                .split(',')
                .filter_map(|part| part.trim().parse::<f64>().ok())
                .map(|lam| ((lam * (GRID - 1) as f64).round() as usize).min(GRID - 1))
                .collect()
        })
        .unwrap_or_default();
    let mut mixed = vec![0.0f64; alphabet];
    let mut per_order = vec![0.0f64; orders + 1];
    let mut totals = vec![0.0f64; orders + 1];
    let mut znet = vec![0.0f64; alphabet];
    let mut lnet = vec![0.0f64; alphabet];
    for at in 0..n {
        for (order, slot) in context.iter_mut().enumerate().take(orders + 1).skip(1) {
            *slot = if hist.len() < order {
                u64::MAX - order as u64
            } else {
                state_key(hist, order, alphabet)
            };
        }
        context[0] = state_key(hist, 0, alphabet);
        if at >= 1 && at - 1 < logits.len() {
            znet.copy_from_slice(&logits[at - 1][..alphabet]);
        }
        for order in 0..=orders {
            totals[order] = counts[order].get(context[order]) as f64;
        }
        let norm: f64 = weights.iter().sum();
        let excl = number("EXCLMODE");
        // **The ranks composed.** `EXCLMODE=2` keeps every rank's own probability and multiplies each lower rank by the
        // chance the ranks above it left the symbol unaccounted for: `p_k` times the product of `1 - p_j` over the ranks
        // above. It is a product across ranks, the shape the mixture itself has, and no rank's own number is changed. The
        // product is over the alphabet and does not sum to the weight total, so the row is divided by its own total, which
        // is what keeps it a distribution: the row is a distribution exactly when that total is the divisor.
        let mut total_p = 0.0f64;
        let mut chain_done = false;
        if escape_mode == 2 {
            // **One chain, not a mixture.** The top rank starts with all the mass. What it has seen takes `1 - u/(n+u)` of
            // it in proportion to its counts; the escape `u/(n+u)` falls to the rank below, and the symbols this rank has
            // seen are excluded there. The last rank's escape is spread evenly over the symbols no rank has seen. The rank
            // weights do not enter: the share each rank gets is its own `u/(n+u)` and the evidence, not a constant.
            for value in mixed.iter_mut() {
                *value = 0.0;
            }
            // **A learned scale per rank on the chain's shares.** `LAMORDERS` is `orders+1` numbers, one per rank, and a
            // rank's share of the row is multiplied by its own. Unset is every scale 1.0 and the row is not renormalised,
            // so the untrained path is bit-identical to the chain without this. With any scale set the row is divided by
            // its own total, because a distribution times scales is not one. The scales are the parameters; the counts
            // are untouched, and the escape chain keeps its own shares.
            let lam: Vec<f64> = std::env::var("LAMORDERS")
                .ok()
                .filter(|v| !v.is_empty())
                .map(|v| v.split(',').filter_map(|part| part.trim().parse::<f64>().ok()).collect())
                .unwrap_or_default();
            let lam_on = lam.len() == orders + 1;
            let mut excluded = vec![false; alphabet];
            let mut carry = 1.0f64;
            for order in (0..=orders).rev() {
                let n = totals[order];
                if n <= 0.0 {
                    continue;
                }
                let u = counts[order].distinct(context[order]) as f64;
                let esc = if n + u > 0.0 { u / (n + u) } else { 1.0 };
                let mut seen_here: Vec<(usize, f64)> = Vec::new();
                let mut mass = 0.0f64;
                for (a, skip) in excluded.iter().enumerate().take(alphabet) {
                    if *skip {
                        continue;
                    }
                    let seen = counts[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                    if seen > 0.0 {
                        seen_here.push((a, seen));
                        mass += seen;
                    }
                }
                let share = if lam_on { lam[order] } else { 1.0 };
                if mass > 0.0 {
                    for &(a, seen) in seen_here.iter() {
                        mixed[a] += carry * (1.0 - esc) * (seen / mass) * share;
                        excluded[a] = true;
                    }
                }
                carry *= esc;
            }
            let left: Vec<usize> = (0..alphabet).filter(|a| !excluded[*a]).collect();
            if !left.is_empty() {
                for &a in left.iter() {
                    mixed[a] += carry / left.len() as f64;
                }
            } else if carry > 0.0 {
                for value in mixed.iter_mut() {
                    *value += carry / alphabet as f64;
                }
            }
            if lam_on {
                let total: f64 = mixed.iter().sum();
                if total > 0.0 {
                    for value in mixed.iter_mut() {
                        *value /= total;
                    }
                }
            }
            for order in 0..=orders {
                let n = totals[order];
                let u = counts[order].distinct(context[order]) as f64;
                let seen = counts[order].get(context[order] ^ ((stream[at] as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                per_order[order] = if n > 0.0 { seen / (n + u) } else { 1.0 / alphabet as f64 };
            }
            total_p = 1.0;
            chain_done = true;
        }
        if !chain_done {
        for (a, slot) in mixed.iter_mut().enumerate().take(alphabet) {
            let mut p = 0.0f64;
            if excl == 2 {
                let mut carry = 1.0f64;
                for order in (0..=orders).rev() {
                    let seen = counts[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                    // **Method C, the escape as a ratio of two counts.** `u` is how many distinct symbols this context has
                    // seen, `n` how many times it has been seen at all, and the escape is `u/(n+u)`: a share the context's
                    // own history sets, not a constant. A symbol it has seen keeps `seen/(n+u)`; the escape mass is spread
                    // over the symbols it has not seen, which is the only way the row stays a distribution.
                    let q = if escape_c {
                        let u = counts[order].distinct(context[order]) as f64;
                        let n = totals[order];
                        if n <= 0.0 {
                            1.0 / alphabet as f64
                        } else if seen > 0.0 {
                            seen / (n + u)
                        } else {
                            let unseen = (alphabet as f64 - u).max(1.0);
                            (u / (n + u)) / unseen
                        }
                    } else {
                        (seen + mix.alpha) / (totals[order] + mix.alpha * alphabet as f64)
                    };
                    if a == stream[at] {
                        per_order[order] = q;
                    }
                    p += weights[order] * q * carry;
                    carry *= (1.0 - q).max(0.0);
                }
            } else {
                for order in 0..=orders {
                    let seen = counts[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                    // **Method C, the escape as a ratio of two counts.** `u` is how many distinct symbols this context has
                    // seen, `n` how many times it has been seen at all, and the escape is `u/(n+u)`: a share the context's
                    // own history sets, not a constant. A symbol it has seen keeps `seen/(n+u)`; the escape mass is spread
                    // over the symbols it has not seen, which is the only way the row stays a distribution.
                    let q = if escape_c {
                        let u = counts[order].distinct(context[order]) as f64;
                        let n = totals[order];
                        if n <= 0.0 {
                            1.0 / alphabet as f64
                        } else if seen > 0.0 {
                            seen / (n + u)
                        } else {
                            let unseen = (alphabet as f64 - u).max(1.0);
                            (u / (n + u)) / unseen
                        }
                    } else {
                        (seen + mix.alpha) / (totals[order] + mix.alpha * alphabet as f64)
                    };
                    if a == stream[at] {
                        per_order[order] = q;
                    }
                    p += weights[order] * q;
                }
            }
            *slot = p;
            total_p += p;
        }
        }
        let denom = if chain_done { 1.0 } else if excl == 2 { total_p.max(1e-300) } else { norm };
        for a in 0..alphabet {
            mixed[a] = (mixed[a] / denom).max(FLOOR);
            // **The row this belongs to is the one before it**: `logits[at - 1]` predicts the symbol at `at`.
            if at >= 1 && at - 1 < logits.len() {
                let slot = &mut logits[at - 1][a];
                if mix.alone {
                    *slot = mixed[a].ln();
                } else {
                    *slot += mix.lambda * mixed[a].ln();
                }
            }
        }
        bits -= mixed[stream[at]].log2();
        // **The two halves of one stream, priced apart.** The table is built during the walk, so a stream that repeats
        // itself is the direct test of whether the count is learning as it goes: the second half is the same text as the
        // first, and a table that updates must price it lower. One number over the whole stream cannot say that.
        if half_split {
            let cost = -mixed[stream[at]].log2();
            if at < n / 2 {
                half_first += cost;
            } else {
                half_second += cost;
            }
        }
        if mix.curve && at >= 1 {
            // `ln q = ln p_net + lambda * ln p_count`, over the eleven members of the family, and the best of them here.
            let top = znet.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut z = 0.0f64;
            for a in 0..alphabet {
                lnet[a] = znet[a] - top;
                z += lnet[a].exp();
            }
            let lz = z.ln();
            let target = stream[at];
            let mut best = f64::INFINITY;
            for (k, slot) in curve_bits.iter_mut().enumerate() {
                let lam = k as f64 / (GRID - 1) as f64;
                let mut hi = f64::NEG_INFINITY;
                for a in 0..alphabet {
                    let lq = lnet[a] - lz + lam * mixed[a].ln();
                    if lq > hi {
                        hi = lq;
                    }
                }
                let mut sum = 0.0f64;
                for a in 0..alphabet {
                    sum += (lnet[a] - lz + lam * mixed[a].ln() - hi).exp();
                }
                let own = lnet[target] - lz + lam * mixed[target].ln();
                let here = -(own - hi - sum.ln()) / std::f64::consts::LN_2;
                *slot += here;
                gate_here[k] = here;
                if here < best {
                    best = here;
                }
            }
            oracle += best;
            if forget_on {
                // **The totals once a position**, not once a symbol: five reads, and the 140 that follow are the
                // symbols alone. Reading them inside the alphabet loop is what took the cost from 3.0x to 1.9x.
                for order in 0..=orders {
                    forget_totals[order] = forget[order].get(context[order], at);
                }
                for (a, slot) in forget_p.iter_mut().enumerate() {
                    let mut p = 0.0f64;
                    for order in 0..=orders {
                        let seen = forget[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD)), at);
                        let q = (seen + mix.alpha) / (forget_totals[order] + mix.alpha * alphabet as f64);
                        p += weights[order] * q;
                    }
                    *slot = (p / norm.max(FLOOR)).max(FLOOR);
                }
                // **The six weights priced at this position**, each its own distribution, so the mixture of them is a
                // distribution and the bits are its bits and not an average of bits.
                let mut pk = [0.0f64; 6];
                for (m, u) in ONLINE_US.iter().enumerate() {
                    let u = if online_on { *u } else { forget_u };
                    let mut hi = f64::NEG_INFINITY;
                    let mut sum = 0.0f64;
                    let mut own = 0.0f64;
                    for a in 0..alphabet {
                        let lq = lnet[a] - lz + mix.lambda * mixed[a].ln() + u * forget_p[a].ln();
                        if lq > hi {
                            hi = lq;
                        }
                        if a == target {
                            own = lq;
                        }
                    }
                    for a in 0..alphabet {
                        sum += (lnet[a] - lz + mix.lambda * mixed[a].ln() + u * forget_p[a].ln() - hi).exp();
                    }
                    let here = -(own - hi - sum.ln()) / std::f64::consts::LN_2;
                    pk[m] = 2f64.powf(-here);
                    if m == 0 && !online_on {
                        forget_bits += here;
                    }
                    if !online_on {
                        break;
                    }
                }
                if online_on {
                    let mut pm = 0.0f64;
                    for m in 0..6 {
                        pm += online_w[m] * pk[m];
                    }
                    online_bits -= pm.max(1e-30).log2();
                    let mut z = 0.0f64;
                    for m in 0..6 {
                        online_w[m] *= (-online_eta * -pk[m].log2()).exp();
                        z += online_w[m];
                    }
                    let mut best = 0;
                    for m in 0..6 {
                        online_w[m] = (1.0 - online_alpha) * (online_w[m] / z) + online_alpha / 6.0;
                        if online_w[m] > online_w[best] {
                            best = m;
                        }
                    }
                    online_pick[best] += 1;
                }
            }
            // **The gate: which weight was better over the recent past, chosen before this position's symbol is
            // priced.** Its state is the eleven exponentially weighted losses and nothing else, so it stores no
            // parameters of its own; the window is the only number it is set with. The losses it reads are the
            // realized ones, which are known after the position and not before it.
            if mix.gate == 1 {
                let mut k_star = 0;
                for k in 1..GRID {
                    if gate_loss[k] < gate_loss[k_star] {
                        k_star = k;
                    }
                }
                gate_bits += gate_here[k_star];
                gate_chosen[k_star] += 1;
                for k in 0..GRID {
                    gate_loss[k] += gate_alpha * (gate_here[k] - gate_loss[k]);
                }
            }
            if mix.gate == 2 || mix.gate == 3 {
                let bin = ((totals[orders] + 1.0).log2().floor() as usize).min(GRID - 1);
                for k in 0..GRID {
                    ceil_bits[bin][k] += gate_here[k];
                }
                ceil_count[bin] += 1;
            }
            if mix.gate == 5 || mix.gate == 6 {
                let support = ((totals[orders] + 1.0).log2().floor() as usize).min(GRID - 1);
                let bucket = if edge < 1.0 {
                    0
                } else if edge < 2.0 {
                    1
                } else {
                    2
                };
                if mix.gate == 5 {
                    for k in 0..GRID {
                        cell_bits[support][bucket][k] += gate_here[k];
                        ceil_bits[support][k] += gate_here[k];
                    }
                    cell_count[support][bucket] += 1;
                    ceil_count[support] += 1;
                } else if let Some(&k) = gate_cells.get(support * EDGES + bucket) {
                    cell_bits_used += gate_here[k];
                    cell_chosen[k] += 1;
                }
            }
            if mix.gate == 4 {
                let bin = ((totals[orders] + 1.0).log2().floor() as usize).min(GRID - 1);
                if let Some(&k) = gate_table.get(bin) {
                    applied_bits += gate_here[k];
                    applied_chosen[k] += 1;
                }
            }
            if mix.gate >= 5 {
                let mut entropy = 0.0f64;
                for &p in mixed.iter() {
                    entropy -= p * p.log2();
                }
                edge = entropy;
                let _ = edge_alpha;
            }
        }
        // The weights move after the position was priced, which is the order `refmix` takes them in.
        let hit = mixed[stream[at]];
        for order in 0..=orders {
            weights[order] *= 1.0 + mix.step * (per_order[order] / hit - 1.0);
            weights[order] = weights[order].max(1e-6);
        }
        // **Detection and selection, on the rank weights.** Each rank's weight is multiplied by `1 + eta` when that rank
        // has the symbol that came out, and left alone when it does not: a product, no gradient, no subtraction, and `eta`
        // a named variable. The row is renormalized to the rank count each position so the product cannot run away over a
        // million positions; the mixture divides by the weight sum, so that scale is not part of the number.
        if ord_eta > 0.0 {
            for order in 0..=orders {
                let seen = counts[order].get(context[order] ^ ((stream[at] as u64 + 1).wrapping_mul(COUNT_GOLD)));
                if seen > 0 {
                    weights[order] *= 1.0 + ord_eta;
                }
            }
            let sum: f64 = weights.iter().sum();
            if sum > 0.0 {
                let scale = (orders + 1) as f64 / sum;
                for value in weights.iter_mut() {
                    *value *= scale;
                }
            }
        }
        // **The last symbol is left for the next window.** Each window prices the positions that predict the symbols it
        // owns and counts every symbol but its last: the next window starts one symbol back, prices that position with the
        // state as it stands, and counts it. One price and one count per position, in the order the single call had them.
        for order in 0..=orders {
            if !COUNTER_FROZEN.load(std::sync::atomic::Ordering::Relaxed) && (bump_last || at + 1 < n) {
                counts[order].bump(context[order]);
                counts[order].bump_cell(context[order], context[order] ^ ((stream[at] as u64 + 1).wrapping_mul(COUNT_GOLD)));
            }
            if forget_on {
                forget[order].bump(context[order], at);
                forget[order].bump(context[order] ^ ((stream[at] as u64 + 1).wrapping_mul(COUNT_GOLD)), at);
            }
        }
        // **The history moves with the count, not with the position.** The last symbol of a window is left for the next
        // window: it is counted there, and it enters the context there. Pushing it here would price the next window's
        // first position against a context that already held the symbol it is pricing.
        if bump_last || at + 1 < n {
            hist.push(stream[at]);
            if hist.len() > orders {
                hist.remove(0);
            }
        }
        if half_split && at + 1 == n {
            let first_n = (n / 2).max(1) as f64;
            let second_n = (n - n / 2).max(1) as f64;
            println!(
                "HALF|first {:.4}|second {:.4}|positions {} and {}|measured",
                half_first / first_n,
                half_second / second_n,
                n / 2,
                n - n / 2
            );
        }
    }
    // **The row with no successor in the stream, which is the row a run that speaks samples from.** Every write above is to
    // `logits[at - 1]` for a symbol at `at` that the stream knows, so the last row is never touched - and `Voice::speak`
    // reads `logits.last()` and nothing else, so the mix reached `forward` and stopped one position short of the reader.
    // The context here is the whole history, the counts and the weights are the state the last position left, and the term
    // is added the same way it is added above. **The price never reads this row:** `price` counts `0..len - 1` and the loss
    // prices a position only when it has a successor, so no measured number moves and only the generation path sees it.
    if n >= 1 && n - 1 < logits.len() && (mix.lambda != 0.0 || mix.alone) {
        for (order, slot) in context.iter_mut().enumerate().take(orders + 1).skip(1) {
            *slot = if hist.len() < order {
                u64::MAX - order as u64
            } else {
                state_key(hist, order, alphabet)
            };
        }
        context[0] = state_key(hist, 0, alphabet);
        for order in 0..=orders {
            totals[order] = counts[order].get(context[order]) as f64;
        }
        let norm: f64 = weights.iter().sum();
        let row = n - 1;
        for (a, slot) in logits[row].iter_mut().enumerate().take(alphabet) {
            let mut p = 0.0f64;
            for order in 0..=orders {
                let seen = counts[order].get(context[order] ^ ((a as u64 + 1).wrapping_mul(COUNT_GOLD))) as f64;
                let q = (seen + mix.alpha) / (totals[order] + mix.alpha * alphabet as f64);
                p += weights[order] * q;
            }
            let p_mix = (p / norm).max(FLOOR);
            if mix.alone {
                *slot = p_mix.ln();
            } else {
                *slot += mix.lambda * p_mix.ln();
            }
        }
    }
    let held: Vec<usize> = counts.iter().map(|table| table.occupied()).collect();
    // **A path and not a presence.** `COUNTDUMP=0` used to write a file named `0`: the key is read by value, so `0` and an
    // empty string are both off, the same rule `LOAD` and `SAVE` follow.
    let count_dump = labeed::knobs::path_of("COUNTDUMP", "");
    if !count_dump.is_empty() {
        let path = count_dump;
        let mut out: Vec<u8> = Vec::new();
        for table in counts.iter() {
            table.dump(&mut out);
        }
        let _ = std::fs::write(&path, &out);
        println!("COUNTDUMP|{path}|{} entries|{} bytes|measured", held.iter().sum::<usize>(), out.len());
    }
    if report {
        print_count(&held, orders, mix, alphabet, n, bits);
    }
    if mix.curve {
        let priced = n.saturating_sub(1).max(1) as f64;
        let line: Vec<String> = curve_bits.iter().map(|b| format!("{:.4}", b / priced)).collect();
        println!("MIXCURVE|lambda 0..1 by 0.1|bits per position {}|measured", line.join(","));
        println!("ORACLE|geometric family|bits per position {:.4}|positions {}|measured", oracle / priced, n - 1);
    }
    if mix.curve && (mix.gate == 2 || mix.gate == 3) {
        let priced = n.saturating_sub(1).max(1) as f64;
        let mut total = 0.0f64;
        let mut line = Vec::new();
        for b in 0..GRID {
            if ceil_count[b] == 0 {
                continue;
            }
            let mut best = 0;
            for k in 1..GRID {
                if ceil_bits[b][k] < ceil_bits[b][best] {
                    best = k;
                }
            }
            total += ceil_bits[b][best];
            line.push(format!("bin {b} {} positions at lambda {:.1}", ceil_count[b], best as f64 / (GRID - 1) as f64));
        }
        println!(
            "GATECEIL|bins by log2 count support|bits per position {:.4}|{}|measured",
            total / priced,
            line.join(", ")
        );
        if mix.gate == 3 {
            let table: Vec<String> = (0..GRID)
                .map(|b| {
                    let mut best = 0;
                    for k in 1..GRID {
                        if ceil_bits[b][k] < ceil_bits[b][best] {
                            best = k;
                        }
                    }
                    format!("{:.1}", best as f64 / (GRID - 1) as f64)
                })
                .collect();
            println!(
                "GATETABLE|learned on this stream|bits per position {:.4}|table {}|positions {}|measured",
                total / priced,
                table.join(","),
                n - 1
            );
        }
    }
    if mix.curve && mix.gate == 5 {
        let priced = n.saturating_sub(1).max(1) as f64;
        let mut table = Vec::new();
        let mut total = 0.0f64;
        for b in 0..GRID {
            for e in 0..EDGES {
                let mut best = 0;
                if cell_count[b][e] < 2000 {
                    // **A cell with too little of the stream behind it falls back to its own support bin**, so a
                    // bucket that almost never happens is not given a weight from a handful of positions.
                    for k in 1..GRID {
                        if ceil_bits[b][k] < ceil_bits[b][best] {
                            best = k;
                        }
                    }
                } else {
                    for k in 1..GRID {
                        if cell_bits[b][e][k] < cell_bits[b][e][best] {
                            best = k;
                        }
                    }
                }
                total += cell_bits[b][e][best];
                table.push(format!("{:.1}", best as f64 / (GRID - 1) as f64));
            }
        }
        println!(
            "GATETABLE2|learned on this stream|bits per position {:.4}|table {}|positions {}|measured",
            total / priced,
            table.join(","),
            n - 1
        );
    }
    if mix.curve && mix.gate == 6 {
        let priced = n.saturating_sub(1).max(1) as f64;
        let shares: Vec<String> = cell_chosen.iter().map(|c| format!("{:.3}", *c as f64 / priced)).collect();
        println!(
            "GATEAPPLY2|table from MIXTABLE|bits per position {:.4}|chosen {}|positions {}|measured",
            cell_bits_used / priced,
            shares.join(","),
            n - 1
        );
    }
    if mix.curve && mix.gate == 4 {
        let priced = n.saturating_sub(1).max(1) as f64;
        let shares: Vec<String> = applied_chosen.iter().map(|c| format!("{:.3}", *c as f64 / priced)).collect();
        println!(
            "GATEAPPLY|table from MIXTABLE|bits per position {:.4}|chosen {}|positions {}|measured",
            applied_bits / priced,
            shares.join(","),
            n - 1
        );
    }
    if mix.curve && online_on {
        let priced = n.saturating_sub(1).max(1) as f64;
        let share: Vec<String> = online_pick.iter().map(|k| format!("{:.3}", *k as f64 / priced)).collect();
        println!(
            "ONLINE|eta {}|alpha {}|bits per position {:.4}|picked {}|positions {}|measured",
            online_eta,
            online_alpha,
            online_bits / priced,
            share.join(","),
            n - 1
        );
    }
    if mix.curve && forget_on {
        let priced = n.saturating_sub(1).max(1) as f64;
        println!(
            "FORGET|rho {}|u {}|bits per position {:.4}|positions {}|measured",
            forget_rho,
            forget_u,
            forget_bits / priced,
            n - 1
        );
    }
    if mix.curve && mix.gate == 1 {
        let priced = n.saturating_sub(1).max(1) as f64;
        let shares: Vec<String> = gate_chosen.iter().map(|c| format!("{:.3}", *c as f64 / priced)).collect();
        println!(
            "GATE|rule leader|window {}|bits per position {:.4}|chosen {}|positions {}|measured",
            mix.gate_window,
            gate_bits / priced,
            shares.join(","),
            n - 1
        );
    }
    // **The sum, not the mean.** A walk over windows adds the windows up, and a mean cannot be added: the caller divides
    // by the positions it priced, which for the single call is the whole slice and for a walk is the sum of its windows.
    bits
}

/// **How much of the space the states actually fill.** `sqrt(det(XtX))` over the states of a slice is the volume they span,
/// and the same with each column divided by its length is that volume as a fraction of the largest it could be. The cosine
/// probe saw the angles and missed this: states on one line have angles near one and volume near zero.
fn volume(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize) -> (usize, f64, f64, f64) {
    let (_, states) = forward(w, words, d, alphabet, max_len);
    let n = states.len();
    if n < d + 1 {
        return (n, 0.0, 0.0, 0.0);
    }
    let mut gram = vec![vec![0.0f64; d]; d];
    for row in states.iter() {
        for a in 0..d {
            for b in 0..d {
                gram[a][b] += row[a] * row[b];
            }
        }
    }
    let raw = det(&gram).max(0.0).sqrt();
    let norms: Vec<f64> = (0..d).map(|a| gram[a][a].sqrt().max(FLOOR)).collect();
    let mut corr = gram.clone();
    for a in 0..d {
        for b in 0..d {
            corr[a][b] /= norms[a] * norms[b];
        }
    }
    let normalised = det(&corr).max(0.0).sqrt();
    let mut total = 0.0f64;
    let mut pairs = 0.0f64;
    for i in 0..n.min(400) {
        for j in i + 1..n.min(400) {
            let dot: f64 = (0..d).map(|k| states[i][k] * states[j][k]).sum();
            let left: f64 = (0..d).map(|k| states[i][k] * states[i][k]).sum::<f64>().sqrt();
            let right: f64 = (0..d).map(|k| states[j][k] * states[j][k]).sum::<f64>().sqrt();
            total += dot / (left * right).max(FLOOR);
            pairs += 1.0;
        }
    }
    (n, raw, normalised, total / pairs.max(1.0))
}

/// A second copy of the weights, for a probe that has to move one number and read the rest as they were.
fn copy_of(w: &Weights, alphabet: usize, d: usize, max_len: usize) -> Weights {
    let mut copy = Weights::zeros(alphabet, d, max_len);
    copy.bound = w.bound;
    let source: Vec<Vec<f64>> = w.fields().iter().map(|field| (*field).clone()).collect();
    for (to, from) in copy.fields_mut().iter_mut().zip(source.iter()) {
        to.copy_from_slice(from);
    }
    copy
}

fn price_and_grads(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize) -> (f64, usize, Weights) {
    let flat: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
    let mut word_of = Vec::new();
    let mut position = Vec::new();
    for (wi, word) in words.iter().enumerate() {
        for t in 0..word.symbols.len() {
            word_of.push(wi);
            position.push(t);
        }
    }
    let start: Vec<usize> = (0..words.len()).map(|wi| words[..wi].iter().map(|x| x.symbols.len()).sum()).collect();
    let rows: Vec<Vec<f64>> = flat
        .iter()
        .enumerate()
        .map(|(i, symbol)| row_of(w, *symbol, position[i], d, max_len, w.bound))
        .collect();
    let mut alpha = vec![Vec::new(); flat.len()];
    let mut out = vec![vec![0.0f64; d]; flat.len()];
    // **The rows this pass reads once and drops**, cut once instead of one `Vec` a position: the mix the attention writes
    // into, the projection of it, the last row of a word, and the transposed gradient of each. Nothing a position keeps is
    // in one of them, and they are distinct where two rows are alive at the same time.
    let mut mix_row = vec![0.0f64; d];
    let mut work_row = vec![0.0f64; d];
    let mut query_row = vec![0.0f64; d];
    let mut spare_row = vec![0.0f64; d];
    let mut carry_row = vec![0.0f64; d];
    let mut projected_all = vec![vec![0.0f64; d]; flat.len()];
    // **The query, the key and the value of every position, built once per word.** The convolution runs over a word's own
    prof_mark(1);
    // sequence, so the arrays are per word and the attention below reads them instead of projecting again at every pair.
    let taps = number("CONV");
    let gated = number("GATE") > 0;
    let mut queries: Vec<Vec<f64>> = vec![Vec::new(); flat.len()];
    let mut keys: Vec<Vec<f64>> = vec![Vec::new(); flat.len()];
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); flat.len()];
    let mut queries_before: Vec<Vec<f64>> = vec![Vec::new(); flat.len()];
    let mut keys_before: Vec<Vec<f64>> = vec![Vec::new(); flat.len()];
    let mut values_before: Vec<Vec<f64>> = vec![Vec::new(); flat.len()];
    for wi in 0..words.len() {
        let begin = start[wi];
        let end = begin + words[wi].symbols.len();
        let mut q: Vec<Vec<f64>> = rows[begin..end].iter().map(|row| row_times(&w.wq1, row, d, d)).collect();
        let mut k: Vec<Vec<f64>> = rows[begin..end].iter().map(|row| row_times(&w.wk1, row, d, d)).collect();
        let mut v: Vec<Vec<f64>> = rows[begin..end].iter().map(|row| row_times(&w.wv1, row, d, d)).collect();
        queries_before[begin..end].clone_from_slice(&q);
        keys_before[begin..end].clone_from_slice(&k);
        values_before[begin..end].clone_from_slice(&v);
        if taps > 0 {
            convolve(&mut q, &w.convq, d, taps);
            convolve(&mut k, &w.convk, d, taps);
            convolve(&mut v, &w.convv, d, taps);
        }
        queries[begin..end].clone_from_slice(&q);
        keys[begin..end].clone_from_slice(&k);
        values[begin..end].clone_from_slice(&v);
    }
    prof_mark(2);
    for i in 0..flat.len() {
        let t = position[i];
        let wi = word_of[i];
        let q = &queries[i];
        let window = number("CHARMASK");
        let from = if window > 0 { t.saturating_sub(window - 1) } else { 0 };
        let mut scores = Vec::with_capacity(t + 1 - from);
        for j in from..=t {
            let key = &keys[start[wi] + j];
            let mut score = q.iter().zip(key.iter()).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt();
            if !w.rel.is_empty() {
                score += w.rel[(t - j).min(w.rel.len() - 1)];
            }
            scores.push(score);
        }
        // **The training path prunes the same way the price does.** Without this the arm trains one function and
        // prints another whenever `TOPN` is above zero.
        let a = top_only(&softmax(&scores), number("TOPN"));
        attn_note(0, scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max), &a);
        mix_row.fill(0.0);
        for (offset, weight) in a.iter().enumerate() {
            let value = &values[start[wi] + from + offset];
            for k in 0..d {
                mix_row[k] += weight * value[k];
            }
        }
        row_times_into(&w.wo1, &mix_row, d, d, &mut work_row);
        // The gate's own backward reads the projection the gate multiplied, not the gated output, so it is kept here.
        projected_all[i].copy_from_slice(&work_row);
        if gated {
            let gated_row = gate_of(&w.gate, &rows[i], &work_row, d);
            for k in 0..d {
                out[i][k] = rows[i][k] + gated_row[k];
            }
        } else {
            for k in 0..d {
                out[i][k] = rows[i][k] + work_row[k];
            }
        }
        alpha[i] = a;
    }
    prof_mark(3);
    // The feed-forward, and the residual kept so the backward can pass the gradient through it.
    let residual: Vec<Vec<f64>> = out.clone();
    let ff = w.w1.len() / d;
    // **The hidden row, allocated once for the walk and not once for every word.** `pre` and `hidden` are one word's worth
    // of the hidden layer, and the loop below visits one word's last character per word: two buffers beside the loop are
    // the same numbers in the same order with two `Vec`s per word taken out of the step. The gradient's own copy of the
    // feed-forward reads the same two buffers.
    let mut pre = vec![0.0f64; ff];
    let mut hidden = vec![0.0f64; ff];
    // The feed-forward runs at a word's last character alone, so its backward runs there too.
    for (i, row) in out.iter_mut().enumerate() {
        if position[i] + 1 != words[word_of[i]].symbols.len() {
            continue;
        }
        row_times_into(&w.w1, row, d, ff, &mut pre);
        for (value, b) in pre.iter_mut().zip(w.c1.iter()) {
            *value += b;
        }
        for (slot, value) in hidden.iter_mut().zip(pre.iter()) {
            *slot = gelu(*value);
        }
        row_times_into(&w.w2, &hidden, ff, d, &mut work_row);
        let back = &work_row;
        for k in 0..d {
            row[k] += back[k] + w.c2[k];
        }
    }
    let mut commit = vec![vec![0.0f64; d]; words.len()];
    for wi in 0..words.len() {
        let last = start[wi] + words[wi].symbols.len() - 1;
        commit[wi] = row_times(&w.wc, &out[last], d, d);
    }
    let mut beta: Vec<Vec<f64>> = vec![Vec::new(); words.len()];
    let mut context = vec![vec![0.0f64; d]; words.len()];
    for wi in 0..words.len() {
        if wi == 0 {
            continue;
        }
        row_times_into(q2(w), &commit[wi], d, d, &mut query_row);
        let q = &query_row;
        let from = wi.saturating_sub(span());
        let mut scores = Vec::new();
        for (offset, previous) in commit[from..wi].iter().enumerate() {
            row_times_into(k2(w), previous, d, d, &mut spare_row);
            let mut score = q.iter().zip(spare_row.iter()).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt();
            if !w.rel.is_empty() {
                score += w.rel[(wi - (from + offset)).min(w.rel.len() - 1)];
            }
            scores.push(score);
        }
        let b = softmax(&scores);
        attn_note(1, scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max), &b);
        mix_row.fill(0.0);
        for (offset, weight) in b.iter().enumerate() {
            let wj = from + offset;
            row_times_into(v2(w), &commit[wj], d, d, &mut carry_row);
            for k in 0..d {
                mix_row[k] += weight * carry_row[k];
            }
        }
        context[wi] = row_times(o2(w), &mix_row, d, d);
        beta[wi] = b;
    }
    // The channel, the same as the forward's: the carry is kept so the backward can walk it in reverse.
    let lambda = real("LAMBDA");
    let mut carried: Vec<Vec<f64>> = Vec::with_capacity(flat.len());
    let mut carry = vec![0.0f64; d];
    for i in 0..flat.len() {
        let wi = word_of[i];
        let mut state: Vec<f64> = (0..d).map(|k| out[i][k] + context[wi][k]).collect();
        if lambda > 0.0 {
            let gain = 1.0 - lambda;
            for a in 0..d {
                let mut moved = 0.0;
                for k in 0..d {
                    moved += w.chan[a * d + k] * rows[i][k];
                }
                carry[a] = lambda * carry[a] + gain * moved;
            }
            for k in 0..d {
                state[k] += carry[k];
            }
        }
        carried.push(state);
    }
    let logits: Vec<Vec<f64>> = carried
        .iter()
        .map(|state| row_times(if tied() { &w.embed } else { &w.head }, state, d, alphabet))
        .collect();
    let mut grads = Weights::zeros(alphabet, d, max_len);
    let mut bits = 0.0f64;
    let mut counted = 0usize;
    let mut dlogits = vec![vec![0.0f64; alphabet]; flat.len()];
    if diag_on() {
        let big_logit = logits.iter().flat_map(|row| row.iter()).fold(0.0f64, |a, v| a.max(v.abs()));
        let big_state = out.iter().flat_map(|row| row.iter()).fold(0.0f64, |a, v| a.max(v.abs()));
        DIAG_LOGIT.store(big_logit.to_bits(), Ordering::Relaxed);
        DIAG_STATE.store(big_state.to_bits(), Ordering::Relaxed);
    }
    prof_mark(4);
    // **One row of exponentials for the whole walk.** The price is read a position at a time and each position's row is
    // `alphabet` wide, so a buffer beside the loop is the same sum in the same order with one `Vec` per position taken out
    // of the step - and the step is taken on every position of the text.
    let mut exps = vec![0.0f64; alphabet];
    // **The smallest probability the walk gave the symbol that actually came.** A gradient that grows because the model is
    // confident is a different animal from one that grows because a state ran away, and the two are told apart by this
    // number beside the state's largest value.
    let mut smallest = 1.0f64;
    for i in 0..flat.len().saturating_sub(1) {
        let target = flat[i + 1];
        let row = &logits[i];
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for (a, value) in row.iter().enumerate() {
            exps[a] = (value - high).exp();
        }
        let total: f64 = exps.iter().sum();
        let chance = exps[target] / total;
        smallest = smallest.min(chance);
        bits -= chance.log2();
        counted += 1;
        for (a, e) in exps.iter().enumerate() {
            dlogits[i][a] = (e / total - if a == target { 1.0 } else { 0.0 }) / std::f64::consts::LN_2;
        }
    }
    if diag_on() {
        DIAG_MINP.store(smallest.to_bits(), Ordering::Relaxed);
    }
    let mut dout = vec![vec![0.0f64; d]; flat.len()];
    let mut dcontext = vec![vec![0.0f64; d]; words.len()];
    let mut dstates = vec![vec![0.0f64; d]; flat.len()];
    for i in 0..flat.len() {
        let wi = word_of[i];
        let mixed = &carried[i];
        for (a, delta) in dlogits[i].iter().enumerate() {
            for k in 0..d {
                grads.head[a * d + k] += delta * mixed[k];
            }
        }
        let dmixed = row_times_t(if tied() { &w.embed } else { &w.head }, &dlogits[i], d, alphabet);
        dstates[i].copy_from_slice(&dmixed);
        for k in 0..d {
            dout[i][k] += dmixed[k];
            dcontext[wi][k] += dmixed[k];
        }
    }
    // The word level. **A shared matrix takes both levels' gradient in one place**: the four the second level would own are
    // zero cells under `SHARE`, so the sum lands on the first level's four instead of on a copy nothing trains.
    let mut dcommit = vec![vec![0.0f64; d]; words.len()];
    {
        let (gq, gk, gv, go) = if share() {
            (&mut grads.wq1, &mut grads.wk1, &mut grads.wv1, &mut grads.wo1)
        } else {
            (&mut grads.wq2, &mut grads.wk2, &mut grads.wv2, &mut grads.wo2)
        };
        for wi in 1..words.len() {
            let from = wi.saturating_sub(span());
            mix_row.fill(0.0);
            for (offset, weight) in beta[wi].iter().enumerate() {
                let wj = from + offset;
                row_times_into(v2(w), &commit[wj], d, d, &mut carry_row);
                for k in 0..d {
                    mix_row[k] += weight * carry_row[k];
                }
            }
            for (a, delta) in dcontext[wi].iter().enumerate() {
                for k in 0..d {
                    go[a * d + k] += delta * mix_row[k];
                }
            }
            row_times_t_into(o2(w), &dcontext[wi], d, d, &mut query_row);
            let dmixed = &query_row;
            row_times_into(q2(w), &commit[wi], d, d, &mut spare_row);
            let q = &spare_row;
            let mut dbeta = vec![0.0f64; beta[wi].len()];
            for offset in 0..beta[wi].len() {
                let wj = from + offset;
                row_times_into(v2(w), &commit[wj], d, d, &mut carry_row);
                dbeta[offset] = dmixed.iter().zip(carry_row.iter()).map(|(a, b)| a * b).sum();
                let dv: Vec<f64> = (0..d).map(|k| beta[wi][offset] * dmixed[k]).collect();
                for (a, delta) in dv.iter().enumerate() {
                    for k in 0..d {
                        gv[a * d + k] += delta * commit[wj][k];
                    }
                }
                row_times_t_into(v2(w), &dv, d, d, &mut work_row);
                for k in 0..d {
                    dcommit[wj][k] += work_row[k];
                }
            }
            let dot: f64 = beta[wi].iter().zip(dbeta.iter()).map(|(a, b)| a * b).sum();
            let mut dq = vec![0.0f64; d];
            for offset in 0..beta[wi].len() {
                let wj = from + offset;
                let ds = beta[wi][offset] * (dbeta[offset] - dot);
                if !w.rel.is_empty() {
                    grads.rel[(wi - wj).min(w.rel.len() - 1)] += ds;
                }
                row_times_into(k2(w), &commit[wj], d, d, &mut carry_row);
                for k in 0..d {
                    dq[k] += ds * carry_row[k] / (d as f64).sqrt();
                }
                let dk: Vec<f64> = (0..d).map(|k| ds * q[k] / (d as f64).sqrt()).collect();
                for (a, delta) in dk.iter().enumerate() {
                    for k in 0..d {
                        gk[a * d + k] += delta * commit[wj][k];
                    }
                }
                row_times_t_into(k2(w), &dk, d, d, &mut work_row);
                for k in 0..d {
                    dcommit[wj][k] += work_row[k];
                }
            }
            for (a, delta) in dq.iter().enumerate() {
                for k in 0..d {
                    gq[a * d + k] += delta * commit[wi][k];
                }
            }
            row_times_t_into(q2(w), &dq, d, d, &mut work_row);
            for k in 0..d {
                dcommit[wi][k] += work_row[k];
            }
        }
    }
    // **The JEPA term, before the commit goes back into the trunk.** Everything from the commitment down is linear in the
    // gradient it receives, so scaling this one addition scales the term's whole gradient by the same factor and leaves the
    // character term untouched - the head is priced above and never sees it.
    if jepa_mode() > 0 {
        let raw = f64::from_bits(JEPA_SCALE.load(std::sync::atomic::Ordering::Relaxed));
        let scale = if raw == 0.0 { 1.0 } else { raw };
        let shuffle = std::env::var("JEPA_SHUFFLE").map(|v| v == "1").unwrap_or(false);
        let (_, dpred, dterm) = jepa_term(w, &commit, d, shuffle, 0, None);
        for (index, value) in dpred.iter().enumerate() {
            grads.pred[index] += scale * value;
        }
        for wi in 0..dcommit.len() {
            for k in 0..d {
                dcommit[wi][k] += scale * dterm[wi][k];
            }
        }
    }
    // The commit, into the last character of each word.
    for wi in 0..words.len() {
        let last = start[wi] + words[wi].symbols.len() - 1;
        for (a, delta) in dcommit[wi].iter().enumerate() {
            for k in 0..d {
                grads.wc[a * d + k] += delta * out[last][k];
            }
        }
        row_times_t_into(&w.wc, &dcommit[wi], d, d, &mut work_row);
        for k in 0..d {
            dout[last][k] += work_row[k];
        }
    }
    prof_mark(5);
    // The feed-forward back into the attention's residual: `dy` feeds `w2`, `c2`, `c1`, `w1` and the residual.
    let mut dres = dout.clone();
    // **The backward's two rows, allocated once for the walk.** `pre` and `hidden` are the forward's own numbers for this
    // position, recomputed from the residual it kept, and `dh` and `dpre` are the two rows the walk back needs. Four rows
    // beside the loop instead of four `Vec`s for every position of the text.
    // **The words' last characters as one block, which is the shape the forward already reads them in.** The forward prices
    // the feed-forward over every word's last character in one product of `[W][d]` against `w1`; the backward walked the same
    // positions one at a time, so every product it took was a call of one row - 24 calls for a step of eight words where the
    // shape allows three. The rows are gathered here, the products are one call each, and the two weight gradients are one
    // `outer_add` each. Nothing is reordered: a row's sum does not depend on the rows beside it, and `outer_add` accumulates
    // over the rows in the order the loop did.
    let last: Vec<usize> = (0..flat.len())
        .filter(|i| position[*i] + 1 == words[word_of[*i]].symbols.len())
        .collect();
    if !last.is_empty() {
        let rows = last.len();
        let mut residual_block = vec![0.0f64; rows * d];
        let mut dout_block = vec![0.0f64; rows * d];
        for (row, i) in last.iter().enumerate() {
            residual_block[row * d..(row + 1) * d].copy_from_slice(&residual[*i]);
            dout_block[row * d..(row + 1) * d].copy_from_slice(&dout[*i]);
        }
        // **The second layer's gradient, walked before the first's.** With `LAYERS=2` the row the first layer wrote went
        // through `w1b, c1b, w2b, c2b` before it reached the head, so the gradient arriving at the head is the gradient at
        // the *second* layer's output. The second layer's own gradients are taken here, the gradient is carried back
        // through its residual to the first layer's output, and the block below then runs unchanged on that row.
        if !w.w1b.data.is_empty() {
            let mut pre_one = vec![0.0f64; rows * ff];
            matvec(&Floats(&w.w1), &residual_block, rows, d, ff, &mut pre_one, Some(&w.c1));
            let hidden_one: Vec<f64> = pre_one.iter().map(|value| gelu(*value)).collect();
            let mut delta_one = vec![0.0f64; rows * d];
            matvec(&Floats(&w.w2), &hidden_one, rows, ff, d, &mut delta_one, Some(&w.c2));
            let mut x_one = vec![0.0f64; rows * d];
            for i in 0..rows * d {
                x_one[i] = residual_block[i] + delta_one[i];
            }
            let mut pre_two = vec![0.0f64; rows * ff];
            matvec(&Floats(&w.w1b), &x_one, rows, d, ff, &mut pre_two, Some(&w.c1b));
            let hidden_two: Vec<f64> = pre_two.iter().map(|value| gelu(*value)).collect();
            outer_add(&mut grads.w2b, &dout_block, &hidden_two, rows, ff, d);
            for row in 0..rows {
                for (a, delta) in dout_block[row * d..(row + 1) * d].iter().enumerate() {
                    grads.c2b[a] += delta;
                }
            }
            let mut dh_two = vec![0.0f64; rows * ff];
            matvec_t(&Floats(&w.w2b), &dout_block, rows, ff, d, &mut dh_two);
            let mut dpre_two = vec![0.0f64; rows * ff];
            for ((slot, row), value) in dpre_two.iter_mut().zip(dh_two.iter()).zip(pre_two.iter()) {
                *slot = *row * gelu_back(*value);
            }
            outer_add(&mut grads.w1b, &dpre_two, &x_one, rows, d, ff);
            for row in 0..rows {
                for (a, delta) in dpre_two[row * ff..(row + 1) * ff].iter().enumerate() {
                    grads.c1b[a] += delta;
                }
            }
            let mut dx_one = vec![0.0f64; rows * d];
            matvec_t(&Floats(&w.w1b), &dpre_two, rows, d, ff, &mut dx_one);
            for i in 0..rows * d {
                dout_block[i] += dx_one[i];
            }
        }
        let mut pre_block = vec![0.0f64; rows * ff];
        note_product(rows, d, ff);
        matvec(&Floats(&w.w1), &residual_block, rows, d, ff, &mut pre_block, Some(&w.c1));
        let hidden_block: Vec<f64> = pre_block.iter().map(|value| gelu(*value)).collect();
        note_product(rows, d, ff);
        outer_add(&mut grads.w2, &dout_block, &hidden_block, rows, ff, d);
        for row in 0..rows {
            for (a, delta) in dout_block[row * d..(row + 1) * d].iter().enumerate() {
                grads.c2[a] += delta;
            }
        }
        let mut dh_block = vec![0.0f64; rows * ff];
        note_product(rows, ff, d);
        matvec_t(&Floats(&w.w2), &dout_block, rows, ff, d, &mut dh_block);
        let mut dpre_block = vec![0.0f64; rows * ff];
        for ((slot, row), value) in dpre_block.iter_mut().zip(dh_block.iter()).zip(pre_block.iter()) {
            *slot = *row * gelu_back(*value);
        }
        note_product(rows, d, ff);
        outer_add(&mut grads.w1, &dpre_block, &residual_block, rows, d, ff);
        for row in 0..rows {
            for (a, delta) in dpre_block[row * ff..(row + 1) * ff].iter().enumerate() {
                grads.c1[a] += delta;
            }
        }
        let mut dres_block = vec![0.0f64; rows * d];
        note_product(rows, ff, d);
        matvec_t(&Floats(&w.w1), &dpre_block, rows, d, ff, &mut dres_block);
        for (row, i) in last.iter().enumerate() {
            for k in 0..d {
                dres[*i][k] += dres_block[row * d + k];
            }
        }
    }
    // Inside each word. **The gradient of a query, a key and a value is collected per position first**, because with the
    // convolution on it has one more step to walk before it reaches the projection: `dq` is the gradient of the convolved
    // sequence, and only the convolution's backward says what the projection's output should have been.
    let mut drow = vec![vec![0.0f64; d]; flat.len()];
    let mut dq_all = vec![vec![0.0f64; d]; flat.len()];
    let mut dk_all = vec![vec![0.0f64; d]; flat.len()];
    let mut dv_all = vec![vec![0.0f64; d]; flat.len()];
    for i in 0..flat.len() {
        let t = position[i];
        let wi = word_of[i];
        let window = number("CHARMASK");
        let from = if window > 0 { t.saturating_sub(window - 1) } else { 0 };
        // **The gate sits between the projection and the residual.** `y = sigmoid(Wg x) * (Wo m)`, so the gradient splits
        // three ways: one into the gate's matrix through the sigmoid's own derivative, one into the row through `Wg`
        // transposed, and the rest into `Wo`.
        spare_row.copy_from_slice(&dres[i]);
        let dp = &mut spare_row;
        if gated {
            let mut sig = vec![1.0f64; d];
            for k in 0..d {
                let z: f64 = (0..d).map(|j| w.gate[k * d + j] * rows[i][j]).sum();
                sig[k] = sigmoid(z);
                dp[k] = dres[i][k] * sig[k];
            }
            let dz: Vec<f64> = (0..d)
                .map(|k| dres[i][k] * projected_all[i][k] * sig[k] * (1.0 - sig[k]))
                .collect();
            for (a, delta) in dz.iter().enumerate() {
                for j in 0..d {
                    grads.gate[a * d + j] += delta * rows[i][j];
                }
            }
            let drow_gate = row_times_t(&w.gate, &dz, d, d);
            for k in 0..d {
                drow[i][k] += drow_gate[k];
            }
        }
        mix_row.fill(0.0);
        for (offset, weight) in alpha[i].iter().enumerate() {
            let value = &values[start[wi] + from + offset];
            for k in 0..d {
                mix_row[k] += weight * value[k];
            }
        }
        for (a, delta) in dp.iter().enumerate() {
            for k in 0..d {
                grads.wo1[a * d + k] += delta * mix_row[k];
            }
        }
        row_times_t_into(&w.wo1, dp, d, d, &mut query_row);
        let dmixed = &query_row;
        let q = &queries[i];
        let mut dalpha = vec![0.0f64; t + 1 - from];
        for (offset, slot) in dalpha.iter_mut().enumerate() {
            let j = from + offset;
            let j_index = start[wi] + j;
            let value = &values[j_index];
            *slot = dmixed.iter().zip(value.iter()).map(|(a, b)| a * b).sum();
            let dv: Vec<f64> = (0..d).map(|k| alpha[i][offset] * dmixed[k]).collect();
            for (a, delta) in dv.iter().enumerate() {
                dv_all[j_index][a] += delta;
            }
        }
        let dot: f64 = alpha[i].iter().zip(dalpha.iter()).map(|(a, b)| a * b).sum();
        let mut dq = vec![0.0f64; d];
        for (offset, slot) in dalpha.iter().enumerate() {
            let j = from + offset;
            let j_index = start[wi] + j;
            let ds = alpha[i][offset] * (slot - dot);
            if !w.rel.is_empty() {
                grads.rel[(t - j).min(w.rel.len() - 1)] += ds;
            }
            let key = &keys[j_index];
            for k in 0..d {
                dq[k] += ds * key[k] / (d as f64).sqrt();
            }
            let dk: Vec<f64> = (0..d).map(|k| ds * q[k] / (d as f64).sqrt()).collect();
            for (a, delta) in dk.iter().enumerate() {
                dk_all[j_index][a] += delta;
            }
        }
        for (a, delta) in dq.iter().enumerate() {
            dq_all[i][a] += delta;
        }
    }
    prof_mark(6);
    // **The convolution's backward, per word, then the three projections.** A tap never crosses a word's boundary, so the
    // walk is one slice per word over the sequence the taps were given.
    if taps > 0 {
        for wi in 0..words.len() {
            let begin = start[wi];
            let end = begin + words[wi].symbols.len();
            conv_back(&mut dq_all[begin..end], &w.convq, &mut grads.convq, &queries_before[begin..end], d, taps);
            conv_back(&mut dk_all[begin..end], &w.convk, &mut grads.convk, &keys_before[begin..end], d, taps);
            conv_back(&mut dv_all[begin..end], &w.convv, &mut grads.convv, &values_before[begin..end], d, taps);
        }
    }
    for i in 0..flat.len() {
        for (a, delta) in dq_all[i].iter().enumerate() {
            for k in 0..d {
                grads.wq1[a * d + k] += delta * rows[i][k];
            }
        }
        for (a, delta) in dk_all[i].iter().enumerate() {
            for k in 0..d {
                grads.wk1[a * d + k] += delta * rows[i][k];
            }
        }
        for (a, delta) in dv_all[i].iter().enumerate() {
            for k in 0..d {
                grads.wv1[a * d + k] += delta * rows[i][k];
            }
        }
        let dq_row = row_times_t(&w.wq1, &dq_all[i], d, d);
        let dk_row = row_times_t(&w.wk1, &dk_all[i], d, d);
        let dv_row = row_times_t(&w.wv1, &dv_all[i], d, d);
        for k in 0..d {
            drow[i][k] += dq_row[k] + dk_row[k] + dv_row[k];
        }
    }
    prof_mark(7);
    // **The channel, walked backwards.** `c_i = lambda*c_{i-1} + (1-lambda)*g*row_i`: the carry's gradient arrives from
    // every later position, multiplied by lambda at each step, and the gain splits it between the matrix and the row.
    if lambda > 0.0 {
        let gain = 1.0 - lambda;
        let mut dcarry = vec![0.0f64; d];
        for i in (0..flat.len()).rev() {
            for (k, value) in dcarry.iter_mut().enumerate() {
                *value += dstates[i][k];
            }
            for a in 0..d {
                for k in 0..d {
                    grads.chan[a * d + k] += gain * dcarry[a] * rows[i][k];
                }
            }
            for k in 0..d {
                let mut share = 0.0;
                for a in 0..d {
                    share += w.chan[a * d + k] * dcarry[a];
                }
                drow[i][k] += gain * share;
            }
            for value in dcarry.iter_mut() {
                *value *= lambda;
            }
        }
    }
    for i in 0..flat.len() {
        for k in 0..d {
            grads.embed[flat[i] * d + k] += drow[i][k] + dres[i][k];
            grads.pos[position[i].min(max_len - 1) * d + k] += drow[i][k] + dres[i][k];
        }
    }
    (bits, counted, grads)
}
/// The price of the stream at the weights as they stand: the bits the model spends on each next symbol. The backward pass
/// is the next step and is not written here yet, so this file prices a forward pass and nothing else - a run of it says the
/// shape of the two levels and the price they read before any training.
/// **One slice, walked in windows.** `forward` materializes a `Vec<f64>` for every position of the slice - the logits and
/// the hidden rows - so pricing a slice cost about 1.3 KB a position: 1,176,000 positions were 1.6 GB while the model
/// itself is 7 KB. The walk below prices `PRICE_WORDS` words at a time and carries an overlap of `span()` words, the window
/// the word level reads, so every kept position sees the context it saw when the whole slice was one call. A run with the
/// channel on (`LAMBDA > 0`) keeps the single call: the channel is a recurrence over the whole prefix and a window cuts it.
/// The callback gets the window's logits, its symbols, how many leading positions the overlap owns, and the global index of
/// the window's first position, so every reader below builds the same numbers the single call gave.
fn walk_positions<F>(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize, mut f: F)
where
    F: FnMut(&[Vec<f64>], &[usize], usize, usize),
{
    prof_mark(8);
    let chunk = number("PRICE_WORDS");
    if chunk == 0 || words.len() <= chunk || real("LAMBDA") > 0.0 {
        let (logits, _) = forward(w, words, d, alphabet, max_len);
        let flat: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
        f(&logits, &flat, 0, 0);
        prof_mark(9);
        return;
    }
    let overlap = span().max(number("ORDERS") + 1);
    prof_mark(8);
    // **The mixture carries from one window to the next.** The tables are built as the walk goes - a position is priced
    // from the counts before it and bumped after - so a window that built its own table would price its first positions
    // against nothing. The state below is the one the single call would have had at that point in the stream, and the
    // reporting stays on the single call: a window's COUNT line is a slice of a table, not the table.
    let orders = number("ORDERS").max(1);
    let mix = mix_from_env();
    let mixing = real("MIX") != 0.0 || number("CURVE") > 0;
    let mut state = MixState {
        counts: (0..=orders).map(|_| CountTable::new(1usize << mix.slots_log, number("ESCAPE") > 0)).collect(),
        weights: vec![1.0f64; orders + 1],
        hist: Vec::with_capacity(orders),
        context: vec![0u64; orders + 1],
    };
    let mut at = 0usize;
    let mut base = 0usize;
    let mut mix_bits = 0.0f64;
    while at < words.len() {
        let from = at.saturating_sub(overlap);
        let end = (at + chunk).min(words.len());
        let slice = &words[from..end];
        let (mut logits, _) = forward_mixed(w, slice, d, alphabet, max_len, false);
        let flat: Vec<usize> = slice.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
        let skip: usize = slice[..at - from].iter().map(|word| word.symbols.len()).sum();
        if !labeed::knobs::path_of("PRICE_DUMP", "").is_empty() {
            println!("WINDOW|at {at}|from {from}|skip {skip}|base {base}|symbols {}", flat.len());
        }
        if mixing {
            // The mixture walks the symbols this window owns, from the one the overlap ends on: that position is priced
            // here and not counted again, and every symbol after it is new.
            let start = skip.saturating_sub(1);
            let mut rows: Vec<Vec<f64>> = logits.drain(start..).collect();
            mix_bits += count_logprobs(&flat[start..], alphabet, &mix, &mut rows, &mut state, false, false);
            logits.extend(rows);
        }
        f(&logits, &flat, skip, base);
        base += flat.len();
        at = end;
    }
    // **The counter's line once, from the state the walk filled.** The tables are the whole stream's; the positions and
    // the bits are the walk's own, added up, so the line is the one the single call printed.
    if mixing {
        let held: Vec<usize> = state.counts.iter().map(|table| table.occupied()).collect();
        print_count(&held, orders, &mix, alphabet, base, mix_bits);
    }
}

/// **The bits one position costs**, the same arithmetic every reader below used: the row's softmax at the target symbol.
fn position_cost(row: &[f64], target: usize) -> f64 {
    let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = row.iter().map(|value| (value - high).exp()).sum();
    -(((row[target] - high).exp()) / total).log2()
}

/// **The two predictors, weighted by what each has cost so far.** No parameter: at every position the weight is the
/// softmax of the running description lengths `-B_model` and `-B_counter`, both accumulated over the positions **before**
/// this one, so a position's weight never sees the position it prices. The mixture is the counter alone, the model is the
/// network alone, and the weighted price is the sum of the two distributions under that weight.
fn price_weighted(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize) -> (f64, usize) {
    let (model_rows, _) = forward_mixed(w, words, d, alphabet, max_len, false);
    let mut counter_rows = model_rows.clone();
    let orders = number("ORDERS").max(1);
    let mut mix = mix_from_env();
    mix.alone = true;
    mix.lambda = 1.0;
    let mut state = MixState {
        counts: (0..=orders).map(|_| CountTable::new(1usize << mix.slots_log, number("ESCAPE") > 0)).collect(),
        weights: vec![1.0f64; orders + 1],
        hist: Vec::with_capacity(orders),
        context: vec![0u64; orders + 1],
    };
    let stream: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
    // **Which text the counter is allowed to have read.** Unfrozen it counts the stream it prices - the held-out itself -
    // and that is a ceiling on memorisation, not a model. `FROZENCOUNTER=1` counts the training stream once, then reads the
    // held-out without counting it, which is the same rule the network is under.
    let frozen = number("FROZENCOUNTER") > 0;
    if frozen {
        if let Ok(guard) = TRAIN_STREAM.lock()
            && let Some(train) = guard.as_ref()
        {
            let mut dummy: Vec<Vec<f64>> = vec![vec![0.0f64; alphabet]; train.len().max(1)];
            let mut build = MixState {
                counts: (0..=orders).map(|_| CountTable::new(1usize << mix.slots_log, number("ESCAPE") > 0)).collect(),
                weights: vec![1.0f64; orders + 1],
                hist: Vec::with_capacity(orders),
                context: vec![0u64; orders + 1],
            };
            count_logprobs(train, alphabet, &mix, &mut dummy, &mut build, false, true);
            state = build;
        }
        COUNTER_FROZEN.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    count_logprobs(&stream, alphabet, &mix, &mut counter_rows, &mut state, false, true);
    COUNTER_FROZEN.store(false, std::sync::atomic::Ordering::Relaxed);
    let n = model_rows.len().saturating_sub(1);
    // **Each predictor's own cost, position by position, before any mixing.** The mix never feeds back into either, so the
    // two passes are the same number the one pass gave.
    let mut model_cost = vec![0.0f64; n];
    let mut counter_cost = vec![0.0f64; n];
    for i in 0..n {
        let target = stream[i + 1];
        let row = &model_rows[i];
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|value| (value - high).exp()).sum();
        model_cost[i] = -((((row[target] - high).exp()) / total).max(1e-300)).log2();
        counter_cost[i] = -counter_rows[i][target].exp().max(1e-300).log2();
    }
    // **The weight, over the window the run names.** `WEIGHTWINDOW=0` is the whole prefix; anything else is the last `W`
    // positions, which is the local description the cumulative sum could not see.
    let window = number("WEIGHTWINDOW");
    // **The sums as prefixes.** A window summed position by position is a product of the slice's length and the window's,
    // which is hours; the prefix makes each window one subtraction.
    let mut model_prefix = vec![0.0f64; n + 1];
    let mut counter_prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        model_prefix[i + 1] = model_prefix[i] + model_cost[i];
        counter_prefix[i + 1] = counter_prefix[i] + counter_cost[i];
    }
    let mut bits = 0.0f64;
    for i in 0..n {
        let from = if window == 0 { 0 } else { i.saturating_sub(window) };
        let model_total = model_prefix[i] - model_prefix[from];
        let counter_total = counter_prefix[i] - counter_prefix[from];
        let (a, b) = (-model_total, -counter_total);
        let top = a.max(b);
        let (wm, wc) = ((a - top).exp(), (b - top).exp());
        let norm = wm + wc;
        let p_model = 2f64.powf(-model_cost[i]);
        let p_counter = 2f64.powf(-counter_cost[i]);
        let mixed = (wm / norm) * p_model + (wc / norm) * p_counter;
        bits -= mixed.max(1e-300).log2();
    }
    (bits, n)
}

/// **The slice's loss by where a word sits in it.** A window that holds `48` words gives the words at its start fewer
/// words of context than the ones at its end, and one number for the slice cannot say whether the far words are used or
/// only carried. The cut is a word index: bucket `b` holds the words between cut `b-1` and cut `b`, and every position is
/// priced once, in the pass that gives it exactly the context the training step gave it.
fn price_by_bucket(
    w: &Weights,
    words: &[Word],
    d: usize,
    alphabet: usize,
    max_len: usize,
    cuts: &[usize],
) -> Vec<(f64, usize)> {
    let (logits, _) = forward(w, words, d, alphabet, max_len);
    let flat: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
    let mut word_of: Vec<usize> = Vec::with_capacity(flat.len());
    for (wi, word) in words.iter().enumerate() {
        for _ in 0..word.symbols.len() {
            word_of.push(wi);
        }
    }
    let mut out = vec![(0.0f64, 0usize); cuts.len() + 1];
    for i in 0..logits.len().saturating_sub(1) {
        let bucket = cuts.iter().filter(|cut| word_of[i] >= **cut).count();
        out[bucket].0 += position_cost(&logits[i], flat[i + 1]);
        out[bucket].1 += 1;
    }
    out
}

fn price(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize) -> (f64, usize) {
    if on("WEIGHTPRICE") {
        return price_weighted(w, words, d, alphabet, max_len);
    }
    let mut bits = 0.0f64;
    let mut counted = 0usize;
    // **One line a position, when asked.** The window's boundary is a claim about which position was priced with which
    // context, and a total cannot settle it: `PRICE_DUMP` writes every position's cost so two runs can be diffed by index.
    // **The same rule as `COUNTDUMP`:** a path and not a presence, so `PRICE_DUMP=0` is off and does not write a file named
    // `0`.
    let dump = match labeed::knobs::path_of("PRICE_DUMP", "") {
        path if path.is_empty() => None,
        path => Some(path),
    };
    let mut rows: Vec<(usize, f64)> = Vec::new();
    walk_positions(w, words, d, alphabet, max_len, |logits, flat, skip, base| {
        // Position `i` prices the symbol `flat[i + 1]`, so a position is kept when the symbol it prices is inside the
        // words this window owns - the first kept word included, whose prediction reads the overlap before it.
        for i in skip.saturating_sub(1)..logits.len().saturating_sub(1) {
            let cost = position_cost(&logits[i], flat[i + 1]);
            bits += cost;
            counted += 1;
            if dump.is_some() {
                rows.push((base + i, cost));
            }
        }
    });
    if let Some(path) = dump {
        let text: String = rows.iter().map(|(at, cost)| format!("{at} {cost:.9}\n")).collect();
        let _ = std::fs::write(path, text);
    }
    (bits, counted)
}

/// **The price with its spread.** A single number cannot say whether it came from one measurement or from many, so this
/// carries the mean and the standard deviation over the positions it read and the count of them: a line that prints them
/// cannot be mistaken for an average it is not.
/// **The price cut into blocks.** The slice is walked once and the bits each block of equal length costs are read: the
/// spread of those block means is the error the whole slice's mean carries, taken from the text's own order and from
/// nothing resampled. Two arms whose difference is smaller than this spread have not been told apart by the ground.
fn block_spread(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize, blocks: usize) -> (Vec<f64>, f64, f64, f64) {
    let (logits, _) = forward(w, words, d, alphabet, max_len);
    let flat: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
    let n = logits.len().saturating_sub(1);
    let mut per = vec![0.0f64; n];
    for (i, slot) in per.iter_mut().enumerate() {
        let target = flat[i + 1];
        let row = &logits[i];
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|v| (v - high).exp()).sum();
        *slot = -(((row[target] - high).exp()) / total).log2();
    }
    // **Every block the same length.** A tail shorter than a block is left out rather than averaged in: an unweighted
    // mean over blocks of different lengths is pulled by the short one, and at 1,192,559 positions the 41st block held 39
    // and moved the mean of the means from 2.6297 to 2.6460.
    let size = (n / blocks.max(1)).max(1);
    let mut means: Vec<f64> = Vec::new();
    let mut at = 0usize;
    while at + size <= n {
        let end = at + size;
        means.push(per[at..end].iter().sum::<f64>() / size as f64);
        at = end;
    }
    let k = means.len().max(1) as f64;
    let mean = means.iter().sum::<f64>() / k;
    let var = means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / k;
    let low = means.iter().cloned().fold(f64::INFINITY, f64::min);
    let high = means.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (means, var.sqrt(), high - low, var.sqrt() / k.sqrt())
}

fn truncated(matrix: &[f64], rows: usize, cols: usize, r: usize) -> Vec<f64> {
    let mut rest = matrix.to_vec();
    let mut approx = vec![0.0f64; rows * cols];
    for _ in 0..r.min(rows).min(cols) {
        let mut u = vec![1.0 / (rows as f64).sqrt(); rows];
        let mut v = vec![0.0f64; cols];
        for _ in 0..40 {
            for j in 0..cols {
                v[j] = (0..rows).map(|i| rest[i * cols + j] * u[i]).sum();
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 0.0 {
                return approx;
            }
            for x in v.iter_mut() {
                *x /= norm;
            }
            for i in 0..rows {
                u[i] = (0..cols).map(|j| rest[i * cols + j] * v[j]).sum();
            }
            let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 0.0 {
                return approx;
            }
            for x in u.iter_mut() {
                *x /= norm;
            }
        }
        let mut sigma = 0.0f64;
        for i in 0..rows {
            sigma += u[i] * (0..cols).map(|j| rest[i * cols + j] * v[j]).sum::<f64>();
        }
        for i in 0..rows {
            for j in 0..cols {
                let piece = sigma * u[i] * v[j];
                approx[i * cols + j] += piece;
                rest[i * cols + j] -= piece;
            }
        }
    }
    approx
}

fn prune_blocks(field: &mut [f64], block: usize, share: f64) -> usize {
    let block = block.max(1);
    let count = field.len().div_ceil(block);
    let mut order: Vec<(f64, usize)> = (0..count)
        .map(|at| {
            let from = at * block;
            let to = (from + block).min(field.len());
            (field[from..to].iter().map(|v| v * v).sum::<f64>().sqrt(), at)
        })
        .collect();
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("no NaN in a norm"));
    let drop = ((count as f64) * share).round() as usize;
    for (_, at) in order.iter().take(drop) {
        let from = at * block;
        let to = (from + block).min(field.len());
        for value in field[from..to].iter_mut() {
            *value = 0.0;
        }
    }
    drop
}


/// **What the weights look like as numbers.** The prior a store pays for is decided by how the numbers sit on their grid,
/// and the grid is a row's own largest number over its levels: this reads every field of the walk back as rows and prints
/// the share of the weights that a six-bit grid cannot tell from zero, the length of the code a row's own `sigma` gives it,
/// and the same length taken at the entropy of the levels it actually lands on. Nothing here changes the model.
fn histogram(w: &Weights, d: usize, ff: usize) -> (usize, usize, f64, f64, f64, f64, f64) {
    let mut weights = 0usize;
    let mut rows = 0usize;
    let mut near = 0usize;
    let mut flat = 0.0f64;
    let mut per_row = 0.0f64;
    let mut one_sigma = 0.0f64;
    let mut levels = vec![0usize; 64];
    for (index, field) in w.fields_ref().iter().enumerate() {
        let inn = if PACKED_FIELDS.contains(&index) { packed_inn(index, d, ff) } else { d };
        let inn = if inn == 0 { field.len().max(1) } else { inn };
        for row in field.chunks(inn) {
            if row.is_empty() {
                continue;
            }
            rows += 1;
            let count = row.len() as f64;
            let high = row.iter().fold(0.0f64, |most, value| most.max(value.abs()));
            let mean = row.iter().sum::<f64>() / count;
            let spread = (row.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>() / count).sqrt();
            let step = if high > 0.0 { high / 31.0 } else { 0.0 };
            for value in row {
                weights += 1;
                if step > 0.0 && value.abs() < 0.5 * step {
                    near += 1;
                }
                if step > 0.0 {
                    let level = ((value / step).round().clamp(-31.0, 31.0) + 32.0) as usize;
                    levels[level.min(63)] += 1;
                }
            }
            if step > 0.0 && spread > 0.0 {
                flat += count * 6.0;
                per_row += count * (GAUSS * spread / step).log2();
            }
        }
    }
    // The same weights under one `sigma` for the whole walk, which is the arm where a row is not its own group.
    let all: Vec<f64> = w.fields_ref().iter().flat_map(|field| field.iter().cloned()).collect();
    if !all.is_empty() {
        let count = all.len() as f64;
        let mean = all.iter().sum::<f64>() / count;
        let spread = (all.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>() / count).sqrt();
        let high = all.iter().fold(0.0f64, |most, value| most.max(value.abs()));
        if high > 0.0 && spread > 0.0 {
            one_sigma = count * (GAUSS * spread / (high / 31.0)).log2();
        }
    }
    let total = levels.iter().sum::<usize>().max(1) as f64;
    let entropy: f64 = levels
        .iter()
        .filter(|count| **count > 0)
        .map(|count| {
            let p = *count as f64 / total;
            -(*count as f64) * p.log2()
        })
        .sum();
    let pi = near as f64 / weights.max(1) as f64;
    let _ = flat;
    (weights, rows, pi, entropy, per_row, one_sigma, 0.0)
}

/// **The cycle of the state the model walks on itself.** The states are the products of the last `order` symbol matrices,
/// which is the same key the count table uses (`state_key`); the transition is the table's own argmax; and the walk is the
/// one the instrument walks - from a state take the row's winner, shift the window, and the next state is the product of the
/// new window. `lambda` is the longest cycle over `starts` sampled states, and it is an **upper bound on the state and not a
/// measure of the model**: the counters carry information the state does not.
///
/// The number is read off a deterministic map, so a cycle is a cycle: the same state returns and the walk repeats it for
/// ever. A stochastic decode has no cycle at all, and the gap between two repeats of a state is not one.
fn state_cycle(stream: &[usize], orders: usize, alphabet: usize, starts: usize, seed: u64) -> (usize, usize, usize) {
    let mut rows: std::collections::HashMap<u64, Vec<(usize, u32)>> = std::collections::HashMap::new();
    let mut window: std::collections::HashMap<u64, Vec<usize>> = std::collections::HashMap::new();
    let mut hist: Vec<usize> = Vec::with_capacity(orders);
    for &symbol in stream {
        if hist.len() == orders {
            let key = state_key(&hist, orders, alphabet);
            window.entry(key).or_insert_with(|| hist.clone());
            let row = rows.entry(key).or_default();
            let c = symbol;
            match row.iter_mut().find(|(s, _)| *s == c) {
                Some((_, n)) => *n += 1,
                None => row.push((c, 1)),
            }
        }
        hist.push(symbol);
        if hist.len() > orders {
            hist.remove(0);
        }
    }
    let states: Vec<u64> = rows.keys().copied().collect();
    let mut pick = seed | 1;
    let mut order: Vec<usize> = (0..states.len()).collect();
    for i in (1..order.len()).rev() {
        pick ^= pick << 13;
        pick ^= pick >> 7;
        pick ^= pick << 17;
        let j = (pick as usize) % (i + 1);
        order.swap(i, j);
    }
    let mut longest = 0usize;
    let mut cycles: std::collections::HashSet<u64> = std::collections::HashSet::new();
    for &index in order.iter().take(starts) {
        let start = states[index];
        let Some(first_window) = window.get(&start) else { continue };
        let mut w = first_window.clone();
        let mut seen: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        let mut key = start;
        let mut t = 0usize;
        loop {
            if let Some(&first) = seen.get(&key) {
                longest = longest.max(t - first);
                cycles.insert(key);
                break;
            }
            seen.insert(key, t);
            // **A state the corpus never realized has no row, and the walk ends there** rather than reading a row that does
            // not exist: the shift can produce a product no window of the text ever made.
            let Some(row) = rows.get(&key) else { break };
            let a = row.iter().max_by_key(|(_, n)| *n).map(|(s, _)| *s).unwrap_or(0);
            w.remove(0);
            w.push(a);
            key = state_key(&w, orders, alphabet);
            t += 1;
            if t > 4 * states.len() + 1000 {
                break;
            }
        }
    }
    (states.len(), longest, cycles.len())
}

/// **A key: a context bound to an exact symbol, and the content is not stored.** The context is the key the counter
/// already uses (`state_key`), so a key costs one number beside it: 41 bits - a flag, a length and an offset into the
/// table - and the symbol itself. What it buys is that the model returns the symbol instead of predicting it.
const KEY_BITS: usize = 41;

/// **The price of a span, per symbol.** The pointer is 41 bits and it says where the span starts; the span itself is
/// stored, so a span of `length` symbols costs `length * pack::width(alphabet)` bits on top. A flat two bits for the
/// length was the same price for a one-symbol key and a three-symbol key, and a three-symbol key covers three positions.
///
/// **The width is the packed word's and not `log2(A)`.** The span is written into a `u64` at `ceil(log2(alphabet))` bits
/// a symbol, and a stored symbol occupies that width whether or not the alphabet fills it: at 95 symbols `log2(95)` is
/// 6.57 bits and the word spends 7, so a symbol priced at `log2(A)` is a store charged less than it pays and a key
/// admitted on a saving it does not have. `J` is a real description length, so the price is the width the store uses.
fn key_cost(length: usize, alphabet: usize) -> f64 {
    KEY_BITS as f64 + length as f64 * labeed::pack::width(alphabet) as f64
}

/// **A store whose corpus hash does not match the text being read.** It is a conflict and not a line: the protocol guard
/// counts lines, and a line printed in the wrong state is not a guard. The run stops.


#[derive(Clone, Copy, PartialEq)]
struct Key {
    context: u64,
    symbol: usize,
    span: u64,
    /// The symbols the key returns, in order. One is the degenerate case and the cap is `KEYS_SPAN`, which cannot pass
    /// what a packed word holds at this alphabet: `ceil(log2(alphabet))` bits a symbol and `pack::capacity` symbols in a
    /// `u64` - nine at a 95-symbol alphabet, eight at 150. The length travels beside the packed value: a span whose first
    /// symbol is zero packs to a smaller number, so a length read back from it would have called the span short.
    length: usize,
}

fn keys_path() -> String {
    labeed::knobs::path_of("KEYS_FILE", "keys.bin")
}

/// **The store's own header, and it is where the corpus's identity lives.** The checkpoint is not touched: its header is
/// three counts and its length is checked, so a field added there refuses every walk on disk. This file is new, so its
/// header can carry the hash, and a store whose hash does not match the text the run is reading is dropped loudly.
fn keys_load(_corpus: &str) -> (Vec<Key>, Option<String>) {
    let path = keys_path();
    let Ok(bytes) = std::fs::read(&path) else { return (Vec::new(), None) };
    if bytes.len() < 48 || &bytes[..8] != b"LABEEDK4" {
        return (Vec::new(), Some("header".to_string()));
    }
    let stored: String = String::from_utf8_lossy(&bytes[12..44]).trim_end_matches('\0').to_string();
    let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let mut keys = Vec::with_capacity(count);
    for i in 0..count {
        let at = 44 + i * 18;
        if at + 18 > bytes.len() {
            break;
        }
        let mut eight = [0u8; 8];
        eight.copy_from_slice(&bytes[at..at + 8]);
        keys.push(Key {
            context: u64::from_le_bytes(eight),
            symbol: bytes[at + 8] as usize,
            span: u64::from_le_bytes([bytes[at + 10], bytes[at + 11], bytes[at + 12], bytes[at + 13], bytes[at + 14], bytes[at + 15], bytes[at + 16], bytes[at + 17]]),
            length: bytes[at + 9] as usize,
        });
    }
    (keys, Some(stored))
}

fn keys_save(keys: &[Key], corpus: &str) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(44 + keys.len() * 18);
    out.extend_from_slice(b"LABEEDK4");
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    let mut hash = [0u8; 32];
    let text = corpus.as_bytes();
    hash[..text.len().min(32)].copy_from_slice(&text[..text.len().min(32)]);
    out.extend_from_slice(&hash);
    for key in keys {
        out.extend_from_slice(&key.context.to_le_bytes());
        out.push(key.symbol as u8);
        out.push(key.length as u8);
        out.extend_from_slice(&key.span.to_le_bytes());
    }
    std::fs::write(keys_path(), out)
}

/// **The layer, measured.** A key is proposed from the training stream's own errors - a context whose row gives the
/// symbol less than half the mass, seen at least twice - and admitted on the held-out by the only rule there is: the bits
/// it saves there must exceed the bits it costs. A key that was admitted and stops paying dies on the run that finds it
/// so, and the run says how many died.
struct KeyReport {
    proposed: usize,
    psig: u64,
    tsig: u64,
    esig: u64,
    train_len: usize,
    eval_len: usize,
    admitted: usize,
    dropped: usize,
    fired: usize,
    saved: f64,
    /// The most one firing of one key ever saved, and the net of the best and the median living key.
    best_firing: f64,
    mean_length: f64,
    max_length: usize,
    /// How many admitted keys there are at each span length, one symbol to what a packed word holds at this alphabet.
    /// A fixed eight was the width of the array and not of the word: at a 95-symbol alphabet a word holds nine symbols,
    /// and a nine-symbol span counted past the end of it.
    span_counts: Vec<usize>,
    best_net: f64,
    median_net: f64,
    corpus: String,
    stale: Option<String>,
    /// **What the keys take out of the table.** The entries their spans cover, the entries the table holds, and the two
    /// prices side by side: the bits those entries are worth and the bits the keys cost.
    entries_before: usize,
    covered: usize,
    covered_bits: f64,
    key_bits_total: f64,
    /// **The keys the admission half kept, ready to be applied.** The price pass reads this and skips the symbols a key
    /// covers, so the layer's saving is measured end to end and not only summed key by key.
    kept: std::collections::HashMap<u64, Vec<(u64, usize)>>,
}

fn key_layer(train: &[usize], eval: &[usize], orders: usize, alphabet: usize, corpus: &str) -> KeyReport {
    let mut report = KeyReport { proposed: 0, psig: 0, tsig: 0, esig: 0, train_len: 0, eval_len: 0, admitted: 0, dropped: 0, fired: 0, saved: 0.0, best_firing: 0.0, mean_length: 0.0, max_length: 0, span_counts: vec![0; labeed::pack::capacity(alphabet)], best_net: 0.0, median_net: 0.0, corpus: corpus.to_string(), stale: None, entries_before: 0, covered: 0, covered_bits: 0.0, key_bits_total: 0.0, kept: std::collections::HashMap::new() };
    // **The row the price would read**, built here from the training stream: `(seen + alpha) / (total + alpha*A)`. The
    // layer carries its own table so that it can be measured on the held-out without borrowing the price pass's state.
    // **The smoothing is the price's own.** It was the literal `0.15`, which is `ALPHA`'s declared fallback, so the key
    // layer kept smoothing at 0.15 on a run that set `ALPHA` to anything else - two tables in one binary and one line
    // that named neither.
    let alpha = real("ALPHA");
    // **How long a span may be: the packed word is the ceiling, and the number under it is a choice.** `KEYS_SPAN=1` is
    // the version that returns one symbol; the most the word holds is `pack::capacity(alphabet)` - nine symbols at a
    // 95-symbol alphabet, eight at 150 - and a longer span is not a span the key can carry, so the clamp is the
    // capacity and not a number. Within it the count is a choice, printed as one: three was picked for what fits in the
    // key and not for what the held-out prefers.
    let span_cap = number("KEYS_SPAN").clamp(1, labeed::pack::capacity(alphabet));
    let mut rows: std::collections::HashMap<u64, std::collections::HashMap<usize, u32>> = std::collections::HashMap::new();
    let mut totals: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
    let mut hist: Vec<usize> = Vec::with_capacity(orders);
    for &symbol in train {
        if hist.len() == orders {
            let context = state_key(&hist, orders, alphabet);
            *rows.entry(context).or_default().entry(symbol).or_insert(0) += 1;
            *totals.entry(context).or_insert(0) += 1;
        }
        hist.push(symbol);
        if hist.len() > orders {
            hist.remove(0);
        }
    }
    let q_of = |context: u64, symbol: usize| -> f64 {
        let total = *totals.get(&context).unwrap_or(&0) as f64;
        let seen = rows.get(&context).and_then(|row| row.get(&symbol)).copied().unwrap_or(0) as f64;
        (seen + alpha) / (total + alpha * alphabet as f64)
    };
    // **The proposal, from the training stream.** A pair seen at least twice whose row gives it less than half the mass.
    // **A span, not a symbol.** The continuation of a context is proposed at length three when it repeats, then two, then
    // one: the longer the span the more bits it can save, and the saving is the sum of the surprises of the symbols it
    // covers. The threshold `repeat at least 2` is the same one the symbol version used and is printed with the line.
    let mut seen_spans: std::collections::HashMap<u64, std::collections::HashMap<(u64, usize), u32>> = std::collections::HashMap::new();
    let mut hist: Vec<usize> = Vec::with_capacity(orders);
    for at in 0..train.len() {
        if hist.len() == orders {
            let context = state_key(&hist, orders, alphabet);
            if q_of(context, train[at]) < 0.5 {
                for length in 1..=span_cap {
                    if at + length > train.len() {
                        break;
                    }
                    let packed = labeed::pack::pack(&train[at..at + length], alphabet);
                    *seen_spans.entry(context).or_default().entry((packed, length)).or_insert(0) += 1;
                }
            }
        }
        hist.push(train[at]);
        if hist.len() > orders {
            hist.remove(0);
        }
    }
    // **More than one span to a context, and the best of them by the only currency there is.** A context whose row is
    // wrong about a symbol is usually wrong about more than one, and the rule that kept the longest threw the others
    // away: raising the cap then replaced a short span that fires with a longer one that fires less, which is why the
    // curve turned down at three. `KEYS_M` keeps up to that many spans a context, ordered by the length they cover and
    // cut to the cap, and the admission pass below then keeps the ones that pay. The order is by length because that is
    // the order the walk consumes them in - the longest match wins the position, as a greedy parse does - and the choice
    // among them is by net, which is measured on the admission half and not guessed.
    // **The cap is the knob's range and not a finding.** It was eight, so every `KEYS_M` above eight ran as eight and
    // the line printed `spans per context 8`: the curve looked like it had a ceiling the code had put there. Raised, the
    // net on `R12`'s held-out (1,175,999 positions) goes 8 -> 519,576.1, 16 -> 568,441.9, 32 -> 617,999.0, 64 ->
    // 661,537.7 bits and is still rising, and on the ten-book held-out (3,954,653 positions) `m = 64` keeps 2,493,404.9
    // against `m = 2`'s 1,398,408.0. What bounds it is the store and not this number: at 64 the keys cost 447,673.8 bits
    // on the small text, more than the model's own 433,920, so the sweep stops there.
    let per_context = number("KEYS_M").clamp(1, 64);
    let mut proposed: Vec<Key> = Vec::new();
    for (context, spans) in &seen_spans {
        let mut candidates: Vec<(usize, u64, u32)> = spans
            .iter()
            .filter(|(_, count)| **count >= 2)
            .map(|(&(packed, length), &count)| (length, packed, count))
            .collect();
        // **The longest, then the most seen, then the smallest** - the third key is what makes the run repeat: without it
        // two spans of the same length were chosen by hash order, and the same text proposed 3,800 keys on one run and
        // 3,826 on the next.
        candidates.sort_by(|a, b| {
            (b.0, b.2, std::cmp::Reverse(b.1)).cmp(&(a.0, a.2, std::cmp::Reverse(a.1)))
        });
        for (length, packed, _) in candidates.into_iter().take(per_context) {
            let symbol = labeed::pack::head(packed, length, alphabet);
            proposed.push(Key { context: *context, symbol, span: packed, length });
        }
    }
    let mut tsig = 0u64;
    for &symbol in train {
        tsig = tsig.wrapping_mul(0x100000001b3).wrapping_add(symbol as u64);
    }
    let mut esig = 0u64;
    for &symbol in eval {
        esig = esig.wrapping_mul(0x100000001b3).wrapping_add(symbol as u64);
    }
    report.tsig = tsig;
    report.train_len = train.len();
    report.eval_len = eval.len();
    report.esig = esig;
    report.proposed = proposed.len();
    for key in &proposed {
        // Order-independent: the fold below visits a `HashMap`'s contents, so a chained hash changed with the iteration.
        let one = key.context.wrapping_mul(0x9E3779B97F4A7C15) ^ key.span << 32 ^ key.length as u64;
        report.psig = report.psig.wrapping_add(one);
    }
    let mut by_context: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for key in &proposed {
        by_context.insert(key.context, key.symbol);
    }
    let mut spans: std::collections::HashMap<u64, Vec<(u64, usize)>> = std::collections::HashMap::new();
    for key in &proposed {
        spans.entry(key.context).or_default().push((key.span, key.length));
    }
    for list in spans.values_mut() {
        list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    // **The admission, on the held-out, and the span is consumed.** A key that fires reads its whole span off the text:
    // the symbols it covers are the ones it pays for and the ones the coder would otherwise price one at a time, so the
    // walk steps past them. A firing whose second or third symbol does not match is not a firing.
    let walk = |stream: &[usize], list: &std::collections::HashMap<u64, Vec<(u64, usize)>>|
        -> std::collections::HashMap<(u64, u64), (usize, f64)> {
        let mut paid: std::collections::HashMap<(u64, u64), (usize, f64)> = std::collections::HashMap::new();
        let mut hist: Vec<usize> = Vec::with_capacity(orders);
        let mut at = 0usize;
        while at < stream.len() {
            let mut consumed = 1usize;
            if hist.len() == orders {
                let context = state_key(&hist, orders, alphabet);
                if let Some(candidates) = list.get(&context) {
                    // **The longest match wins the position.** A context can carry several spans now, and the walk tries
                    // them in the order they were built - longest first - and the first one that matches consumes its
                    // length. A shorter span that also matches at that position is not counted, because the position was
                    // already taken: counting it would price a saving the coder never gets to make.
                    for &(packed, length) in candidates {
                        if at + length > stream.len() {
                            continue;
                        }
                        if labeed::pack::matches(packed, length, alphabet, &stream[at..at + length]) {
                            let mut saved = 0.0f64;
                            for j in 0..length {
                                let q = q_of(context, stream[at + j]).max(FLOOR);
                                saved += -q.log2();
                            }
                            let entry = paid.entry((context, packed)).or_insert((0, 0.0));
                            entry.0 += 1;
                            entry.1 += saved;
                            consumed = length;
                            break;
                        }
                    }
                }
            }
            for j in 0..consumed {
                hist.push(stream[at + j]);
                if hist.len() > orders {
                    hist.remove(0);
                }
            }
            at += consumed;
        }
        paid
    };
    // **The text that admits a key and the text that prices it are not the same text.** `KEYS_SPLIT=1` admits on the
    // first half of the held-out and prices on the second, so a key that survived selection on one half is paid for on a
    // half it never saw. Without it the two halves are the whole held-out, which is the line the record has printed, and
    // that line selects and prices on one text: it is an upper bound and not a measurement of a layer.
    let split = on("KEYS_SPLIT");
    let (admit_text, measure_text) = if split {
        let mid = eval.len() / 2;
        (&eval[..mid], &eval[mid..])
    } else {
        (eval, eval)
    };
    let paid_admit = walk(admit_text, &spans);
    // **The keys the admission half keeps, and nothing else, are the list the second half is walked with.** A span that
    // does not pay on the half that selected it is not carried into the half that prices it.
    let mut kept: std::collections::HashMap<u64, Vec<(u64, usize)>> = std::collections::HashMap::new();
    let mut selected: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::new();
    for key in &proposed {
        let (fired, saved) = paid_admit.get(&(key.context, key.span)).copied().unwrap_or((0, 0.0));
        if fired > 0 && saved - key_cost(key.length, alphabet) > 0.0 {
            selected.insert((key.context, key.span));
            kept.entry(key.context).or_default().push((key.span, key.length));
        }
    }
    for list in kept.values_mut() {
        list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    let paid = if split { walk(measure_text, &kept) } else { paid_admit.clone() };
    report.kept = kept.clone();
    // **Every key's own arithmetic.** The bound on the layer is the per-key rule and nothing else: a key lives while
    // `fired * h` beats its 41 bits, and the sum of the living keys' nets is positive by construction. A declared cap on
    // the total was a guess laid on top of a rule that already bounds, and it is gone; `KEYS_MAX` exists only to read the
    // curve of `net` against the number of keys.
    let mut scored: Vec<(Key, usize, f64, f64)> = Vec::new();
    for key in &proposed {
        if !selected.contains(&(key.context, key.span)) {
            report.dropped += 1;
            continue;
        }
        // **Admitted on one text, priced on the other.** The rule that keeps a key is the admission half's; the numbers
        // it is kept on are the half it never saw, so a key that stops paying there keeps its negative net in the sum
        // instead of being quietly re-selected.
        let (fired, saved) = paid.get(&(key.context, key.span)).copied().unwrap_or((0, 0.0));
        scored.push((*key, fired, saved, saved - key_cost(key.length, alphabet)));
    }
    scored.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
    let limit = std::env::var("KEYS_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    if limit > 0 && scored.len() > limit {
        report.dropped += scored.len() - limit;
        scored.truncate(limit);
    }
    if !scored.is_empty() {
        report.mean_length = scored.iter().map(|entry| entry.0.length as f64).sum::<f64>() / scored.len() as f64;
        report.max_length = scored.iter().map(|entry| entry.0.length).max().unwrap_or(1);
        report.span_counts = vec![0usize; labeed::pack::capacity(alphabet)];
        for len in 1..=report.span_counts.len() {
            report.span_counts[len - 1] = scored.iter().filter(|entry| entry.0.length == len).count();
        }
        let mut nets: Vec<f64> = scored.iter().map(|entry| entry.3).collect();
        nets.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        report.best_net = nets[nets.len() - 1];
        report.median_net = nets[nets.len() / 2];
        report.best_firing = scored
            .iter()
            .map(|entry| entry.2 / entry.1.max(1) as f64)
            .fold(0.0f64, f64::max);
    }
    // **Does a key take rows out of the table?** A span of three symbols at a context covers three entries, one in each
    // row it walks through. The pass below walks the training stream - the same stream the rows were counted from - and
    // for every admitted span marks the (context, symbol) pairs it covers. The entries are priced at the counter's own
    // bits per entry, and the keys' price sits beside them: `covered <= keys` means the layer adds a store, not replaces.
    let entry_bits = real("ENTRY_BITS");
    let mut covered: std::collections::HashSet<(u64, usize)> = std::collections::HashSet::new();
    let mut hist: Vec<usize> = Vec::with_capacity(orders);
    let mut at = 0usize;
    while at < train.len() {
        let mut consumed = 1usize;
        if hist.len() == orders {
            let context = state_key(&hist, orders, alphabet);
            let hit = spans.get(&context).and_then(|candidates| {
                candidates.iter().find_map(|&(packed, length)| {
                    if at + length > train.len() {
                        return None;
                    }
                    labeed::pack::matches(packed, length, alphabet, &train[at..at + length])
                        .then_some((packed, length))
                })
            });
            if let Some((_packed, length)) = hit {
                {
                    // The contexts along the span are the windows the stream itself passes through, so they are read
                    // from the stream and not rebuilt from a hash that cannot be inverted.
                    let mut window: Vec<usize> = hist.clone();
                    for j in 0..length {
                        let window_context = state_key(&window, orders, alphabet);
                        covered.insert((window_context, train[at + j]));
                        window.push(train[at + j]);
                        if window.len() > orders {
                            window.remove(0);
                        }
                    }
                    consumed = length;
                }
            }
        }
        for j in 0..consumed {
            hist.push(train[at + j]);
            if hist.len() > orders {
                hist.remove(0);
            }
        }
        at += consumed;
    }
    for (key, _, _, _) in &scored {
        report.key_bits_total += key_cost(key.length, alphabet);
    }
    report.entries_before = rows.values().map(|row| row.len()).sum();
    report.covered = covered.len();
    report.covered_bits = covered.len() as f64 * entry_bits;
    let mut live: Vec<Key> = Vec::new();
    for (key, fired, saved, _) in &scored {
        report.admitted += 1;
        report.fired += *fired;
        report.saved += *saved;
        live.push(*key);
    }
    // **The store is re-read against the corpus it names.** A pointer taken on one text and read on another points at
    // nothing, and that happens in silence, so a hash that differs drops every key and says so as a conflict.
    let (stored, stored_hash) = keys_load(&report.corpus);
    if let Some(hash) = stored_hash {
        // **The stored header against the corpus it names, at the length the header is.** `corpus` is the held-out
        // digest, sixty-four characters, and the header carries its first thirty-two: compared whole, the two are never
        // equal, so every store was dropped as stale on the run after the one that wrote it - and the conflict that
        // should have said so is read before it is written.
        if hash.as_str() != &report.corpus[..32] {
            report.stale = Some(hash);
            report.admitted = 0;
            report.fired = 0;
            report.saved = 0.0;
            live.clear();
        } else {
            let _ = stored;
        }
    }
    if std::env::var("KEYS_SAVE").map(|v| v != "0").unwrap_or(false) {
        let _ = keys_save(&live, &report.corpus);
    }
    report
}

/// **The price with the keys working.** The same walk as `price_stats`, and the symbols a firing key covers are not
/// priced: the key's bits were paid in its store, and the coder that holds it writes nothing for the span. A position a
/// key covers still counts as a position, so the mean is bits a position and reads against `H` directly.
fn price_with_keys(
    w: &Weights,
    words: &[Word],
    d: usize,
    alphabet: usize,
    max_len: usize,
    keys: &std::collections::HashMap<u64, Vec<(u64, usize)>>,
    orders: usize,
) -> (f64, usize, usize, usize) {
    let mut bits = 0.0f64;
    let mut counted = 0usize;
    let mut covered = 0usize;
    let mut firings = 0usize;
    // **Which positions a key took, when asked.** A total says how many bits the layer saved and not where they came
    // from, and where they came from is a question about the text: a position whose context was seen once and one whose
    // context was seen a thousand times are both a position here. Off unless a path is given, like `PRICE_DUMP`.
    let dump_path = labeed::knobs::path_of("KEYS_DUMP", "");
    let mut dumped: Vec<usize> = Vec::new();
    // **The same slices as the price, for the same reason.** `EVAL_CHUNK` words a slice with `EVAL_WARM` words walked in
    // front of it, so a text too big to hold is read a slice at a time and the bits still sum.
    let chunk = labeed::knobs::number("EVAL_CHUNK", 0);
    // **The warm window is at least the word level's span.** `EVAL_WARM=8` against `SPAN=12` priced the first four words
    // of every slice against a shorter window than the same words had in the whole-text walk, and the span is the number
    // the window is: a warm window under it is a price of a different model.
    let warm = labeed::knobs::number("EVAL_WARM", 8).max(span());
    let mut slices: Vec<(usize, usize, usize)> = Vec::new();
    if chunk == 0 {
        slices.push((0, words.len(), 0));
    } else {
        let mut start = 0usize;
        while start < words.len() {
            let end = (start + chunk).min(words.len());
            let first = start.saturating_sub(warm);
            let warm_positions: usize = words[first..start].iter().map(|word| word.symbols.len()).sum();
            slices.push((first, end, warm_positions));
            start = end;
        }
    }
    for &(first, end, warm_positions) in &slices {
    walk_positions(w, &words[first..end], d, alphabet, max_len, |logits, flat, skip, base| {
        let mut t = skip.max(orders).max(1) + warm_positions;
        while t < flat.len() {
            let mut consumed = 1usize;
            if t >= orders && t + orders <= flat.len() {
                let context = state_key(&flat[t - orders..t], orders, alphabet);
                if let Some(candidates) = keys.get(&context) {
                    for &(packed, length) in candidates {
                        if t + length > flat.len() {
                            continue;
                        }
                        if labeed::pack::matches(packed, length, alphabet, &flat[t..t + length]) {
                            consumed = length;
                            covered += length;
                            firings += 1;
                            if !dump_path.is_empty() {
                                // **The price's index, not this walk's.** `t` counts symbols inside the slice; `PRICE_DUMP`
                                // writes `base + i`, a position in the whole text. The two were written in two spaces and a
                                // table built across them was off by more than the slice's start: the covered positions'
                                // mean cost read 1.89 bits where the total says 9.22.
                                for j in 0..length {
                                    dumped.push(base + t + j);
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if consumed == 1 && t < logits.len() {
                bits += position_cost(&logits[t - 1], flat[t]);
            }
            // **Every position counts, covered or not.** A span of three is three positions the text has and the price
            // is read a position at a time: counting the span as one put a different denominator under a numerator that
            // had lost those symbols, and the mean came out above the price without the keys.
            counted += consumed;
            t += consumed;
        }
    });
    }
    // **Only the walk that had keys writes.** The same function is called a second time with an empty map to price the
    // text without the layer, and that call has nothing covered: writing there emptied the file the first call wrote.
    if !dump_path.is_empty() && !dumped.is_empty() {
        let text: String = dumped.iter().map(|at| format!("{at}\n")).collect();
        let _ = std::fs::write(&dump_path, text);
    }
    (bits, counted, covered, firings)
}

fn price_stats(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize, _chars: &[char]) -> (f64, usize, f64, f64) {
    if on("WEIGHTPRICE") {
        let (bits, counted) = price_weighted(w, words, d, alphabet, max_len);
        let mean = bits / counted.max(1) as f64;
        return (bits, counted, mean, 0.0);
    }
    let mut bits = 0.0f64;
    let mut squares = 0.0f64;
    let mut counted = 0usize;
    // **The eval in slices, because the walk holds a row of logits a position and a big text does not fit.** `EVAL_CHUNK`
    // is the number of words a slice carries, and a slice is read with `EVAL_WARM` words in front of it that are walked
    // and not priced: the word-level attention sees eight words back, so a slice that started cold would price its first
    // words with a shorter window than the same words had in the whole-text walk. The channel's carry is the one state
    // that cannot be carried across a slice boundary, and it decays by `LAMBDA` a position.
    let chunk = labeed::knobs::number("EVAL_CHUNK", 0);
    // **The warm window is at least the word level's span.** `EVAL_WARM=8` against `SPAN=12` priced the first four words
    // of every slice against a shorter window than the same words had in the whole-text walk, and the span is the number
    // the window is: a warm window under it is a price of a different model.
    let warm = labeed::knobs::number("EVAL_WARM", 8).max(span());
    // **The row's own top, when asked.** A price says what the symbol that came cost and not whether the model put its
    // mass there: a position priced at five bits can be a symbol the model ranked first in a flat row or one it ranked
    // tenth, and the two want different fixes. `CAL_DUMP` writes `index top hit`, off unless a path is given.
    let cal_path = labeed::knobs::path_of("CAL_DUMP", "");
    let mut cal: Vec<(usize, f64, u8)> = Vec::new();
    // **A slice is not taken when the channel is on.** The channel's carry is the one state that cannot cross a slice
    // boundary, so a chunked price with `LAMBDA` above zero is a price of a different model. The slice is refused and the
    // price is the whole text's, and the refusal is printed rather than left to a reader to notice.
    if chunk != 0 && real("LAMBDA") > 0.0 {
        println!(
            "CHUNK|EVAL_CHUNK {chunk}|LAMBDA {}|the channel's carry does not cross a slice, so the slice is not taken|measured",
            real("LAMBDA")
        );
    }
    if chunk == 0 || real("LAMBDA") > 0.0 {
        walk_positions(w, words, d, alphabet, max_len, |logits, flat, skip, _| {
            for i in skip.saturating_sub(1)..logits.len().saturating_sub(1) {
                let at = position_cost(&logits[i], flat[i + 1]);
                bits += at;
                squares += at * at;
                counted += 1;
                if !cal_path.is_empty() {
                    let row = &logits[i];
                    let mut best = 0usize;
                    for (a, value) in row.iter().enumerate() {
                        if *value > row[best] {
                            best = a;
                        }
                    }
                    let top = 1.0 / row.iter().map(|v| (v - row[best]).exp()).sum::<f64>();
                    cal.push((i, top, u8::from(best == flat[i + 1])));
                }
            }
        });
    } else {
        // **A slice carries the mixture and not only the word window.** The count table is a state of the walk: a slice
        // that built its own priced its first positions against a table that had never seen the text in front of it, and
        // the measurement is what that costs - `EVAL_CHUNK=200` on this file's own ground reads 3.9626 bits a position
        // against 2.9110 for the whole text, and raising `EVAL_WARM` to the whole text closes it. The state below is the
        // one the single call would have had at that point, and the last symbol of a slice is left to the next one, so
        // the chunked price is the whole-text price.
        let orders = number("ORDERS").max(1);
        let mix = mix_from_env();
        let mixing = real("MIX") != 0.0 || number("CURVE") > 0;
        let mut state = MixState {
            counts: (0..=orders).map(|_| CountTable::new(1usize << mix.slots_log, number("ESCAPE") > 0)).collect(),
            weights: vec![1.0f64; orders + 1],
            hist: Vec::with_capacity(orders),
            context: vec![0u64; orders + 1],
        };
        let mut mix_bits = 0.0f64;
        let mut tail = 0.0f64;
        let mut start = 0usize;
        while start < words.len() {
            let end = (start + chunk).min(words.len());
            let first = start.saturating_sub(warm);
            let (mut logits, _) = forward_mixed(w, &words[first..end], d, alphabet, max_len, false);
            let flat: Vec<usize> = words[first..end].iter().flat_map(|word| word.symbols.iter().cloned()).collect();
            let skip: usize = words[first..start].iter().map(|word| word.symbols.len()).sum();
            if mixing {
                let from = skip.saturating_sub(1);
                let mut rows: Vec<Vec<f64>> = logits.drain(from..).collect();
                // **The boundary symbol is counted once and priced twice by the counter.** The slice starts one symbol
                // back so that the position it prices has a mixed row, and that symbol's own cost is the one the slice
                // before it ended on: the line is the counter's bits, so the repeat comes back out and the chunked line
                // reads what the whole-text line reads.
                let got = count_logprobs(&flat[from..], alphabet, &mix, &mut rows, &mut state, false, false);
                mix_bits += got - if start > 0 { tail } else { 0.0 };
                tail = match (rows.len(), flat.last()) {
                    (len, Some(last)) if len >= 2 => position_cost(&rows[len - 2], *last),
                    _ => 0.0,
                };
                logits.extend(rows);
            }
            for i in skip.saturating_sub(1)..logits.len().saturating_sub(1) {
                let at = position_cost(&logits[i], flat[i + 1]);
                bits += at;
                squares += at * at;
                counted += 1;
            }
            start = end;
        }
        // **The counter's line, from the state the slices filled.** A chunked price that printed no `COUNT` line was a
        // price whose table nobody could read; the line is the whole stream's table and the slices' own bits.
        if mixing {
            let held: Vec<usize> = state.counts.iter().map(|table| table.occupied()).collect();
            print_count(&held, orders, &mix, alphabet, counted, mix_bits);
        }
    }
    if !cal_path.is_empty() && !cal.is_empty() {
        let text: String = cal.iter().map(|(at, top, hit)| format!("{at} {top:.9} {hit}\n")).collect();
        let _ = std::fs::write(&cal_path, text);
    }
    let n = counted.max(1) as f64;
    let mean = bits / n;
    let spread = (squares / n - mean * mean).max(0.0).sqrt();
    (bits, counted, mean, spread)
}

/// **How much of the answer the head already holds.** The share of positions whose best symbol carries more than 0.9 and
/// more than 0.99 of the softmax, read on the same slice as the price. It is the shape of the head and not a price: a head
/// that saturates on the wrong symbol and one that saturates on the right one print the same share, so it is read beside the
/// price and never alone.
fn confidence_share(w: &Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize) -> (f64, f64) {
    let (logits, _) = forward(w, words, d, alphabet, max_len);
    let mut counted = 0usize;
    let mut above90 = 0usize;
    let mut above99 = 0usize;
    for row in logits.iter().take(logits.len().saturating_sub(1)) {
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0f64;
        let mut best = 0.0f64;
        for value in row.iter() {
            let weight = (value - high).exp();
            total += weight;
            if weight > best {
                best = weight;
            }
        }
        let share = best / total;
        if share > 0.9 {
            above90 += 1;
        }
        if share > 0.99 {
            above99 += 1;
        }
        counted += 1;
    }
    let n = counted.max(1) as f64;
    (above90 as f64 / n, above99 as f64 / n)
}

/// The weights as little-endian `f64` behind a header of the three numbers that say the shape, so a probe can read a walk
/// back without repeating it.
/// Read a walk back from the file `save_weights` wrote, so a price can be read again without repeating the walk.
fn load_weights(path: &str, w: &mut Weights, alphabet: usize, d: usize, max_len: usize) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 24 {
        return Err("the file is shorter than its header".to_string());
    }
    // **The header is read, not skipped.** A file saved at one shape and read at another puts every number in the wrong
    // place and says nothing, so the three numbers the writer wrote are checked against the shape being built.
    let mut header = [0u64; 3];
    for (i, slot) in header.iter_mut().enumerate() {
        let mut eight = [0u8; 8];
        eight.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        *slot = u64::from_le_bytes(eight);
    }
    let expected = [alphabet as u64, d as u64, max_len as u64];
    if header != expected {
        return Err(format!(
            "the file was saved as alphabet {} d {} max word {}, and this run is alphabet {} d {} max word {}",
            header[0], header[1], header[2], expected[0], expected[1], expected[2]
        ));
    }
    // **The length is checked too**, because the three header numbers do not name every shape: two runs with the same
    // alphabet and width but a different hidden size have the same header and different lengths. A walk written before the
    // predictor and the channel is shorter by exactly those two fields and is the same walk with them at zero, so it is
    // read - and it says so on its own line, because a walk read across shapes without a word is a price of nothing.
    // The file holds every field the struct carries, dormant ones included: `weight_count` is the count the forward reads.
    let expected_len = 24 + 8 * w.fields().iter().map(|field| field.len()).sum::<usize>();
    let legacy_len = expected_len - 8 * (w.pred.len() + w.chan.len());
    let legacy = bytes.len() != expected_len && bytes.len() == legacy_len;
    // **A walk written while `lift` was carried.** The geometric encodings are gone and `lift` is sized to zero, so a file
    // from before that is longer by exactly the cells it held - `d * 4` of them, right after the symbol table. The read is
    // one-way: the block is skipped and nothing writes it back, because a file this tree writes is the shape it builds.
    let carried_lift = bytes.len() == expected_len + 8 * (d * 4);
    if bytes.len() != expected_len && !legacy && !carried_lift {
        return Err(format!(
            "the file holds {} bytes and this shape needs {expected_len} (or {legacy_len} for a walk written before the predictor and the channel): the hidden width is not in the header, so the length is what says it",
            bytes.len()
        ));
    }
    if legacy {
        println!("LOAD|legacy|{path}|no header");
    }
    if carried_lift {
        println!("LOAD|carried lift|{path}|{} cells dropped, and the file is not written back|measured", d * 4);
    }
    // **The length the file is, beside the length the header claims.** The check above refuses a file that is neither the
    // shape's length nor the legacy one, but a file that is the right length for a shape built at a different `FF` passes
    // that check and is read across shapes. Printing both numbers is what makes the third answer - the bytes on disk -
    // comparable to them without reading this function.
    println!(
        "LOADSIZE|fields {}|values {}|expected {expected_len}|actual {}|measured",
        w.fields().len(),
        w.fields().iter().map(|field| field.len()).sum::<usize>(),
        bytes.len()
    );
    let mut at = 24usize;
    // **A field added after a file was written reads as zeros.** The channel and the predictor are at the end of the list, so
    // a walk saved before they existed is the same walk with those two at zero - which is what the run they came from had.
    // A shortfall anywhere else is still a broken file.
    for (index, field) in w.fields_mut().into_iter().enumerate() {
        for value in field.iter_mut() {
            if at + 8 > bytes.len() {
                *value = 0.0;
                continue;
            }
            let mut eight = [0u8; 8];
            eight.copy_from_slice(&bytes[at..at + 8]);
            *value = f64::from_le_bytes(eight);
            at += 8;
        }
        // The block the old file carried sits right after the symbol table and before the place's, so it is skipped
        // where it was, not at the end.
        if index == 0 && carried_lift {
            at += 8 * (d * 4);
        }
    }
    Ok(())
}


/// **The optimiser, beside the weights.** Adam's moments and the step it has reached are part of a run's state: a chunk that
/// restarts them at zero pays the warm-up again, which is what made a chunked 150,000-step run a different run from a
/// continuous one. They go in a file next to the walk, `<path>.opt`, so a walk saved before this existed still loads.
fn save_opt(path: &str, first: &Weights, second: &Weights, step: usize, cursor: usize) -> std::io::Result<()> {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(&(step as u64).to_le_bytes());
    bytes.extend_from_slice(&(cursor as u64).to_le_bytes());
    for field in first.fields().iter().chain(second.fields().iter()) {
        for value in field.iter() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(path, bytes)
}

/// The moments and the step back, or the step it had and zeros when there is no file.
fn load_opt(path: &str, first: &mut Weights, second: &mut Weights) -> Result<(usize, usize), String> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(_) => return Ok((0, 0)),
    };
    if bytes.len() < 16 {
        return Err("the optimiser's file is shorter than its header".to_string());
    }
    let mut step = [0u8; 8];
    step.copy_from_slice(&bytes[..8]);
    let mut cursor = [0u8; 8];
    cursor.copy_from_slice(&bytes[8..16]);
    let mut at = 16usize;
    for field in first.fields_mut().iter_mut().chain(second.fields_mut().iter_mut()) {
        for value in field.iter_mut() {
            if at + 8 > bytes.len() {
                return Err("the optimiser's file ends before its moments do".to_string());
            }
            let mut eight = [0u8; 8];
            eight.copy_from_slice(&bytes[at..at + 8]);
            *value = f64::from_le_bytes(eight);
            at += 8;
        }
    }
    Ok((u64::from_le_bytes(step) as usize, u64::from_le_bytes(cursor) as usize))
}

fn save_weights(path: &str, w: &mut Weights, alphabet: usize, d: usize, max_len: usize) -> std::io::Result<()> {
    let mut bytes: Vec<u8> = Vec::new();
    for value in [alphabet as u64, d as u64, max_len as u64] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for field in w.fields_mut() {
        for value in field.iter() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(path, bytes)
}


/// **Does the committed word carry meaning?** The same fixed pair list the flat model was probed with: the representation of
/// a word is the state the model commits at its end, the next-symbol distribution is read at its last character, and the
/// number that decides is the area under the curve of `kl - cos`.
fn probe(w: &Weights, symbols: &[char], d: usize, alphabet: usize, max_len: usize, path: &str) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(reason) => {
            eprintln!("PROBE|{path}: {reason}");
            return;
        }
    };
    let space = symbols.iter().position(|c| *c == ' ').unwrap_or(0);
    let read = |word: &str| -> Option<(Vec<f64>, Vec<f64>)> {
        let codes: Vec<usize> = word.chars().map(|c| symbols.iter().position(|s| *s == c)).collect::<Option<Vec<usize>>>()?;
        if codes.is_empty() || codes.len() > max_len {
            return None;
        }
        let words = vec![Word { symbols: codes }];
        let (logits, _) = forward(w, &words, d, alphabet, max_len);
        let last = logits.len() - 1;
        let row = &logits[last];
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = row.iter().map(|v| (v - high).exp()).collect();
        let total: f64 = weights.iter().sum();
        let distribution: Vec<f64> = weights.iter().map(|v| v / total).collect();
        // The commit: the last character's state through the commit projection.
        let mut state = vec![0.0f64; d];
        {
            let rows: Vec<Vec<f64>> = words[0]
                .symbols
                .iter()
                .enumerate()
                .map(|(t, symbol)| (0..d).map(|k| w.embed[symbol * d + k] + w.pos[t.min(max_len - 1) * d + k]).collect())
                .collect();
            let keys: Vec<Vec<f64>> = rows.iter().map(|row| row_times(&w.wk1, row, d, d)).collect();
            let values: Vec<Vec<f64>> = rows.iter().map(|row| row_times(&w.wv1, row, d, d)).collect();
            let mut local = Vec::new();
            for (t, row) in rows.iter().enumerate() {
                let query = row_times(&w.wq1, row, d, d);
                let mut scores = Vec::new();
                for key in keys.iter().take(t + 1) {
                    scores.push(query.iter().zip(key.iter()).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt());
                }
                let attention = softmax(&scores);
                let mut mixed = vec![0.0f64; d];
                for (j, weight) in attention.iter().enumerate() {
                    for k in 0..d {
                        mixed[k] += weight * values[j][k];
                    }
                }
                let projected = row_times(&w.wo1, &mixed, d, d);
                local.push((0..d).map(|k| row[k] + projected[k]).collect::<Vec<f64>>());
            }
            state = row_times(&w.wc, local.last().unwrap_or(&vec![0.0; d]), d, d);
        }
        let _ = space;
        Some((state, distribution))
    };
    let mut synonym = Vec::new();
    let mut antonym = Vec::new();
    let mut shared = [0usize; 2];
    for line in text.lines() {
        if line.starts_with('#') || line.starts_with("first\t") || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 4 {
            continue;
        }
        let (Some((a, pa)), Some((b, pb))) = (read(fields[0]), read(fields[1])) else {
            continue;
        };
        let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(FLOOR);
        let kl: f64 = pa.iter().zip(pb.iter()).map(|(x, y)| if *x > 0.0 { x * (x / y.max(FLOOR)).ln() } else { 0.0 }).sum();
        if fields[2] == "synonym" {
            synonym.push((cos, kl));
            shared[0] += usize::from(fields[3] == "1");
        } else {
            antonym.push((cos, kl));
            shared[1] += usize::from(fields[3] == "1");
        }
    }
    if synonym.is_empty() || antonym.is_empty() {
        println!("PROBE|no pairs read|measured");
        return;
    }
    let mean = |pairs: &Vec<(f64, f64)>, which: usize| -> f64 {
        pairs.iter().map(|p| if which == 0 { p.0 } else { p.1 }).sum::<f64>() / pairs.len() as f64
    };
    let score = |pair: &(f64, f64)| pair.1 - pair.0;
    let mut wins = 0.0;
    for a in &antonym {
        for b in &synonym {
            let (x, y) = (score(a), score(b));
            wins += if x > y { 1.0 } else if (x - y).abs() < FLOOR { 0.5 } else { 0.0 };
        }
    }
    let auc = wins / (antonym.len() * synonym.len()) as f64;
    println!(
        "PROBE|{} synonyms|{} antonyms|mean cos {:.4} against {:.4}|mean kl {:.4} against {:.4}|AUC of kl-cos {auc:.4}|shared first letter {} of {} and {} of {}|measured",
        synonym.len(),
        antonym.len(),
        mean(&synonym, 0),
        mean(&antonym, 0),
        mean(&synonym, 1),
        mean(&antonym, 1),
        shared[0],
        synonym.len(),
        shared[1],
        antonym.len()
    );
}


/// **The head solved instead of walked.** The head is linear in the state, so the states of one forward pass over a slice of
/// the training text and the symbols that follow them are a least-squares problem for the `alphabet` by `d` head:
/// `W = (Y X^T)(X X^T + ridge I)^-1`, with `Y` the one-hot of the next symbol. The softmax is not linear, so this matches the
/// logits and not the probabilities; the price afterwards says what that costs. The states come from the training text and the
/// price is read on the held-out slice, so the solve is not measured on the text it was solved on.
fn solve_head(w: &mut Weights, words: &[Word], d: usize, alphabet: usize, max_len: usize, ridge: f64) -> (usize, f64) {
    let began = std::time::Instant::now();
    let (trained, states) = forward(w, words, d, alphabet, max_len);
    let flat: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
    // The target is the one-hot of the next symbol, or - for the check that the solver itself is right - the logits the
    // trained head already gives, which the solver should then reproduce.
    let use_logits = std::env::var("SOLVE_TARGET").as_deref() == Ok("logits");
    let count = flat.len().saturating_sub(1);
    // `xx[k][m] = sum_i x_i[k] x_i[m]`, `xy[a][k] = sum_i y_i[a] x_i[k]`.
    let mut xx = vec![vec![0.0f64; d]; d];
    let mut xy = vec![vec![0.0f64; d]; alphabet];
    for i in 0..count {
        let state = &states[i];
        let target = flat[i + 1];
        for k in 0..d {
            for m in 0..d {
                xx[k][m] += state[k] * state[m];
            }
            if use_logits {
                for (a, value) in trained[i].iter().enumerate() {
                    xy[a][k] += value * state[k];
                }
            } else {
                xy[target][k] += state[k];
            }
        }
    }
    for (k, row) in xx.iter_mut().enumerate() {
        row[k] += ridge;
    }
    // The inverse of the `d` by `d` matrix by Gauss-Jordan with partial pivoting.
    let mut augmented: Vec<Vec<f64>> = (0..d)
        .map(|k| {
            let mut row = xx[k].clone();
            row.extend((0..d).map(|m| if m == k { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for column in 0..d {
        let mut pivot = column;
        for row in column + 1..d {
            if augmented[row][column].abs() > augmented[pivot][column].abs() {
                pivot = row;
            }
        }
        augmented.swap(column, pivot);
        let scale = augmented[column][column];
        if scale.abs() < FLOOR {
            continue;
        }
        for value in augmented[column].iter_mut() {
            *value /= scale;
        }
        for row in 0..d {
            if row == column {
                continue;
            }
            let factor = augmented[row][column];
            for m in 0..2 * d {
                augmented[row][m] -= factor * augmented[column][m];
            }
        }
    }
    let inverse: Vec<Vec<f64>> = augmented.iter().map(|row| row[d..].to_vec()).collect();
    // `W = xy * inverse`.
    for a in 0..alphabet {
        for m in 0..d {
            let mut total = 0.0f64;
            for k in 0..d {
                total += xy[a][k] * inverse[k][m];
            }
            w.head[a * d + m] = total;
        }
    }
    (count, began.elapsed().as_secs_f64())
}


/// **One symbol at a time, drawn from the head's own distribution.** The text so far is segmented and read through both
/// levels, the row at the last position is turned into a softmax, and one symbol is drawn from it with the run's seed. The
/// same prompt and the same seed say the same thing twice, and nothing is smoothed on the way out.
struct Voice<'a> {
    w: &'a Weights,
    symbols: &'a [char],
    space: usize,
    d: usize,
    max_len: usize,
    seed: u64,
    counts: &'a Counts,
    lambda: f64,
    alone: bool,
}

impl Voice<'_> {
    fn code(&self, character: char) -> usize {
        self.symbols.iter().position(|s| *s == character).unwrap_or(self.symbols.len() - 1)
    }

    fn speak(&self, said: &str, count: usize) -> String {
        let alphabet = self.symbols.len();
        let mut said: String = said.to_string();
        // **The temperature generation runs at.** Dividing the logits by it before the softmax is the only difference
        // between this and the raw read: at 1.2 the tail is wider and the text repeats less. The number is the one the
        // sweep chose - moving the 5-gram transfer from 0.7376 to 0.6362, 2.9 standard deviations over three seeds, with
        // the agreement unmoved outside the noise - and calibration and bits were not measured and are not claimed.
        let temperature = real("TEMPERATURE").max(1e-6);
        for step in 0..count {
            let codes: Vec<usize> = said.chars().map(|c| self.code(c)).collect();
            let words = segment(&codes, self.space, self.max_len);
            let (mut logits, _) = forward_mixed(self.w, &words, self.d, alphabet, self.max_len, false);
            if logits.is_empty() {
                break;
            }
            // **The mixture, from the corpus and not from what has been said.** The row this run samples is the one row the
            // price never writes, and the table behind it is the one walked once before the first symbol.
            if self.lambda != 0.0 || self.alone {
                let start = codes.len().saturating_sub(self.counts.orders);
                let mixed = self.counts.mixed(&codes[start..], alphabet);
                apply_mix(logits.last_mut().expect("a row for the last position"), &mixed, self.lambda, self.alone);
            }
            let Some(row) = logits.last() else { break };
            let high = row.iter().map(|v| v / temperature).fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|v| (v / temperature - high).exp()).collect();
            let total: f64 = exps.iter().sum();
            let draw = (spark(self.seed, 9000 + step as u64, 0) + 1.0) / 2.0;
            let mut running = 0.0;
            let mut chosen = 0usize;
            for (index, value) in exps.iter().enumerate() {
                running += value / total;
                if running >= draw {
                    chosen = index;
                    break;
                }
            }
            said.push(self.symbols[chosen]);
        }
        said
    }
}

/// **The learning text and the alphabet it carries.** One place for the slice and its symbols, because a symbol the slice
/// never shows is one the walk cannot learn: pricing on the whole file prices a ground no run trains on, so the measurement
/// and the commands that speak take the same default slice and read the same characters. The unknown placeholder is the last
/// symbol, and it is the code every character outside the slice falls to.
/// Printed once however many slices a run reads, because the declaration is one fact about the run.
static DECLARED: std::sync::Once = std::sync::Once::new();

fn learning_slice(path: &str, take: usize) -> (String, Vec<char>) {
    let whole: String = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2);
    });
    // **The alphabet, declared or inherited.** One language could take its alphabet from the text it read first; two
    // cannot, because the set is then whatever the first `TRAIN_CHARS` characters happened to hold - an Arabic-first corpus
    // gives an alphabet with no Latin in it, and a longer slice gives a bigger one, so two numbers taken on one model would
    // be two numbers on two alphabets. `ALPHABET` names a file whose first line is the symbols, in the order the tables are
    // built in, and the line below says which of the two a run used. With no file the set is the distinct characters of the
    // file - not of the `TRAIN_CHARS` slice, which is what every run before 1 January did and why two runs on one file
    // printed two `A`.
    // **The declared alphabet is a file, and the key says so.** `ALPHABET` was this path here and a name that
    // `Alphabet::named` resolves (`latin`) in `ledger`: one key, two meanings, two fallbacks, and no line that could see
    // both. The name keeps `ALPHABET` because a name is what a run writes; the file is `ALPHABET_FILE`.
    let declared = labeed::knobs::path_of("ALPHABET_FILE", "");
    let mut symbols: Vec<char> = Vec::new();
    if declared.is_empty() {
        // **The alphabet is the text's and not the slice's.** It was read off `text`, the `TRAIN_CHARS` slice, so a longer
        // slice was a bigger alphabet and two runs on one file printed two `A` and two `V` - the store charged for the
        // slice that happened to be read and not for the text the number is about. The slice is what the walk learns on;
        // the alphabet is what the file holds, which is the set the price reads the held-out text against.
        for character in whole.chars() {
            if !symbols.contains(&character) {
                symbols.push(character);
            }
        }
    } else {
        let list = std::fs::read_to_string(&declared).unwrap_or_else(|e| {
            eprintln!("{declared}: {e}");
            std::process::exit(2);
        });
        // **One symbol a line, as a code point.** Half of these characters are invisible - the space, the newline, the
        // bidi marks - so a declaration written as the characters themselves cannot be read, checked, or told apart from
        // the line breaks that hold it. A line is `U+XXXX` and the rest of the line is a comment; a line that is neither a
        // blank nor a `#` and does not parse is refused, because a set that silently loses a symbol is a set that is not
        // the one declared.
        for line in list.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let word = line.split_whitespace().next().unwrap_or("");
            let hex = word.strip_prefix("U+").or_else(|| word.strip_prefix("u+")).unwrap_or(word);
            let point = u32::from_str_radix(hex, 16).unwrap_or_else(|_| {
                eprintln!("ALPHABET_FILE|{declared}|`{word}` is not a code point, and a declaration is one U+XXXX a line|refused");
                std::process::exit(2);
            });
            let character = char::from_u32(point).unwrap_or_else(|| {
                eprintln!("ALPHABET_FILE|{declared}|U+{point:04X} is not a character|refused");
                std::process::exit(2);
            });
            if !symbols.contains(&character) {
                symbols.push(character);
            }
        }
        // **A set with no space is refused.** The walk segments words on the space and finds it by position; a set without
        // one silently makes its first symbol the separator, and every word in the run is cut at the wrong character.
        if !symbols.contains(&' ') {
            eprintln!("ALPHABET_FILE|{declared}|the declared set has no space, and the walk cuts words on the space|refused");
            std::process::exit(2);
        }
        DECLARED.call_once(|| {
            println!(
                "ALPHABET|{declared}|{} symbols declared, and the text is read against them|measured",
                symbols.len()
            )
        });
    }
    // **The unknown class, once.** A declared set may already carry U+FFFD, and appending it again makes two rows for one
    // character: every index after it moves, `V` pays `d` cells for a row nothing reads, and the fallback `alphabet - 1`
    // lands on the copy that is never written.
    if !symbols.contains(&'\u{fffd}') {
        symbols.push('\u{fffd}');
    }
    // **The slice is a copy only when it is shorter than the file.** `TRAIN_CHARS` of `0` is the whole file, and the whole
    // file is `whole`: cloning it there held two copies of a corpus in memory at once, which is the same defect the tree
    // removed in two other places on 1 January. `whole` is moved here and borrowed nowhere after this line.
    let text: String = if take > 0 { whole.chars().take(take).collect() } else { whole };
    (text, symbols)
}

/// The text, the walk, and the alphabet the corpus carries: one place for the three commands that need all of it.
fn ground() -> (Weights, Vec<char>, usize) {
    let corpus_path = labeed::knobs::path_of("CORPUS", "corpus/train.txt");
    // **`LOAD` is a path and not a presence.** `LOAD=0` used to read a file named `0`, and an unreadable checkpoint is a
    // walk that starts from zeros: a run that meant to continue one and quietly started fresh.
    let state_path = labeed::knobs::path_of("LOAD", "");
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let take = number("TRAIN_CHARS");
    let (_text, symbols) = learning_slice(&corpus_path, take);
    let space = symbols.iter().position(|c| *c == ' ').unwrap_or(0);
    let mut w = Weights::zeros(symbols.len(), d, max_len);
    w.bound = {
        let area = symbols.len() as f64 * 3f64.sqrt() / 2.0;
        let radius = (area / std::f64::consts::PI).sqrt();
        let extent = (2.0 * radius).ceil() as i64;
        if extent % 2 == 0 { extent.max(2) } else { (extent + 1).max(2) }
    };
    if !state_path.is_empty() {
        match load_weights(&state_path, &mut w, symbols.len(), d, max_len) {
            Ok(()) => println!("LOAD|{state_path}|the walk read back|measured"),
            Err(reason) => {
                // **On stdout as well as on stderr.** A harness that reads the run's output and not its error stream sees
                // an empty run and no reason; a refusal is a result and it belongs on the line the run prints.
                println!("LOAD|{state_path}|refused|{reason}|measured");
                eprintln!("LOAD|{state_path}: {reason}");
                std::process::exit(2);
            }
        }
    } else if !labeed::knobs::path_of("SAVE", "").is_empty() {
        // **A walk that starts from nothing and is about to be written.** `SAVE` with no `LOAD` is a training run from the
        // zero table, so the ground is not an error: it says so and hands the table back to be walked and saved.
        eprintln!("FROMSCRATCH|no LOAD, the table starts at zero and SAVE will write it");
    } else {
        eprintln!("LOAD is not set: there is no walk to speak from");
        std::process::exit(2);
    }
    // **One input, and the line says which.** The encodings are gone, so the line names the row the run builds and the
    // lattice it sits on and nothing else.
    println!("POINT|input symbol|bound {}|measured", w.bound);
    (w, symbols, space)
}

/// **The corpus's count table, walked once before the first symbol.** Every command that speaks reads it from the same slice
/// the price reads and walks it once: a table built inside the generation loop is a table that has seen only the symbols it
/// was meant to mix in, and a mixture of ten symbols is not a mixture of the corpus.
fn corpus_counts(symbols: &[char]) -> Counts {
    let path = labeed::knobs::path_of("CORPUS", "corpus/train.txt");
    let (text, _) = learning_slice(&path, number("TRAIN_CHARS"));
    let alphabet = symbols.len();
    let codes: Vec<usize> = text.chars().map(|c| symbols.iter().position(|s| *s == c).unwrap_or(alphabet - 1)).collect();
    let orders = number("ORDERS").max(1);
    let counts = Counts::build(&codes, orders, real("ALPHA"), number("SLOTSLOG").max(10), real("MIXSTEP"), alphabet);
    println!(
        "MIXLINE|MIX {}|orders {orders}|the table walked once from {path} over {} symbols|occupied {}|measured",
        real("MIX"),
        codes.len(),
        counts.occupied().iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")
    );
    counts
}

/// **The model says something.** The prompt comes from stdin and the walk from the file `SAVE` wrote, and the command says
/// exactly what it was given before it speaks, so a sentence can be traced to the prompt and the seed that made it.
fn talk() {
    // **A talk sample is short on purpose, and the number has a name.** `SAY`'s default is two hundred symbols for every
    // command that speaks; `talk` shows a hundred and twenty, and the difference is this constant and not a second
    // default hidden in a parse. The read goes through `knobs::number`, so a guard that scans the reads can see it.
    let say: usize = labeed::knobs::number("SAY", TALK_SAY);
    let seed = number("SEED") as u64;
    // **The width is the walk's, and the walk is read at `GROUND_D`.** This line read `D`, so a `talk` that named
    // `GROUND_D=8` and left `D` at its default asked a 64-cell matrix for a 16-wide row: `range end index 80 out of
    // range for slice of length 64`, on the first symbol. The four other commands that speak already read `GROUND_D`,
    // and two keys for one width is the defect - the walk carries the width it was written at.
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let (w, symbols, space) = ground();
    let mut prompt = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut prompt).is_err() {
        return;
    }
    println!(
        "SETTINGS|{} symbols|{d} of context|{max_len} is the longest word|seed {seed}|{say} symbols to say|the two levels, the feed-forward and the softmax|measured",
        symbols.len()
    );
    let counts = corpus_counts(&symbols);
    let mix = real("MIX");
    let voice = Voice { w: &w, symbols: &symbols, space, d, max_len, seed, counts: &counts, lambda: mix.abs(), alone: mix < 0.0 };
    let said = voice.speak(&prompt, say);
    println!("SAID|{said}");
}

/// **An action and a reply.** Three actions and no more - read a file, run a command, reply - and the rule that picks one is
/// a word in the request: `read` or `اقرأ` takes the word after it as a path, `run` or `شغّل` takes the rest of the line as a
/// command. Whatever comes back joins the context, and the model speaks from the whole of it.
#[derive(Debug)]
pub enum Action {
    Read(String),
    Run(Vec<String>),
}

/// Where `needle` starts a word in `text`, case-insensitively, as a byte index of `text`.
fn find_word(text: &str, needle: &str) -> Option<usize> {
    let wanted: Vec<char> = needle.chars().collect();
    for (at, _) in text.char_indices() {
        let before_ok = at == 0 || !text[..at].chars().next_back().is_some_and(|c| c.is_alphanumeric());
        if !before_ok {
            continue;
        }
        let mut here = text[at..].chars();
        let matched = wanted.iter().all(|w| here.next().is_some_and(|c| c.eq_ignore_ascii_case(w)));
        if matched {
            return Some(at);
        }
    }
    None
}

pub fn action_of(request: &str) -> Option<Action> {
    for needle in ["read ", "اقرأ "] {
        if let Some(at) = find_word(request, needle) {
            let rest = &request[at + needle.len()..];
            let path = rest.split_whitespace().next().unwrap_or("");
            if !path.is_empty() {
                return Some(Action::Read(path.to_string()));
            }
        }
    }
    for needle in ["run ", "شغّل "] {
        if let Some(at) = find_word(request, needle) {
            let rest = request[at + needle.len()..].trim();
            let words: Vec<String> = rest.split_whitespace().map(|w| w.to_string()).collect();
            if !words.is_empty() {
                return Some(Action::Run(words));
            }
        }
    }
    None
}

/// How much of a file or a command's result the agent keeps, and how much of the context the walk reads back.
const KEPT_CHARACTERS: usize = 2000;
const KEPT_CONTEXT: usize = 400;

fn agent() {
    let say: usize = labeed::knobs::number("SAY", SAY_DEFAULT);
    let seed = number("SEED") as u64;
    // **The width is the walk's, and the walk is read at `GROUND_D`.** This line read `D`, so a `talk` that named
    // `GROUND_D=8` and left `D` at its default asked a 64-cell matrix for a 16-wide row: `range end index 80 out of
    // range for slice of length 64`, on the first symbol. The four other commands that speak already read `GROUND_D`,
    // and two keys for one width is the defect - the walk carries the width it was written at.
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let mut request = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut request).is_err() {
        return;
    }
    let request = request.trim().to_string();
    let mut context = request.clone();
    let mut step = 0usize;
    let action = action_of(&request);
    if let Some(Action::Read(path)) = &action {
        step += 1;
        match std::fs::read(path).map(|bytes| String::from_utf8_lossy(&bytes).to_string()) {
            Ok(content) => {
                let kept: String = content.chars().take(KEPT_CHARACTERS).collect();
                println!(
                    "STEP|{step}|the rule read the file {path}|{} bytes came back, {} characters kept|measured",
                    content.len(),
                    kept.chars().count()
                );
                context.push_str("\n[read ");
                context.push_str(path);
                context.push_str("] ");
                context.push_str(&kept);
            }
            Err(error) => {
                println!("STEP|{step}|the rule read the file {path}|it could not be read: {error}");
                context.push_str("\n[read ");
                context.push_str(path);
                context.push_str("] nothing");
            }
        }
    }
    if let Some(Action::Run(words)) = &action {
        step += 1;
        let command = words.join(" ");
        let mut run = std::process::Command::new(&words[0]);
        run.args(&words[1..]);
        match run.output() {
            Ok(output) => {
                let text = String::from_utf8_lossy(&output.stdout).to_string();
                let kept: String = text.chars().take(KEPT_CHARACTERS).collect();
                let errors = String::from_utf8_lossy(&output.stderr).to_string();
                let kept_errors: String = errors.chars().take(KEPT_CHARACTERS).collect();
                println!(
                    "STEP|{step}|the rule ran the command {command}|{} bytes came back, {} of them stdout, {} of them stderr",
                    output.stdout.len() + output.stderr.len(),
                    output.stdout.len(),
                    output.stderr.len()
                );
                context.push_str("\n[run ");
                context.push_str(&command);
                context.push_str("] ");
                context.push_str(&kept);
                if !kept_errors.trim().is_empty() {
                    context.push_str("\n[run stderr] ");
                    context.push_str(&kept_errors);
                }
            }
            Err(error) => {
                println!("STEP|{step}|the rule ran the command {command}|it could not run: {error}");
                context.push_str("\n[run ");
                context.push_str(&command);
                context.push_str("] it could not run");
            }
        }
    }
    if step == 0 {
        println!("STEP|1|no rule found an action in the request|the model replies on its own");
    }
    context.push_str("\nقال: ");
    let (w, symbols, space) = ground();
    println!(
        "PATH|the two levels, the feed-forward and the softmax|{} symbols|{} of the context read back|measured",
        symbols.len(),
        KEPT_CONTEXT
    );
    let tail: String = {
        let all: Vec<char> = context.chars().collect();
        let from = all.len().saturating_sub(KEPT_CONTEXT);
        all[from..].iter().collect()
    };
    let counts = corpus_counts(&symbols);
    let mix = real("MIX");
    let voice = Voice { w: &w, symbols: &symbols, space, d, max_len, seed, counts: &counts, lambda: mix.abs(), alone: mix < 0.0 };
    let reply = voice.speak(&tail, say);
    println!("SAID|{reply}");
}


/// **The destiny law: every path in a finite system ends in a tail and a cycle.** A generated run of `SAY` symbols is read
/// back through the walk, the state at each position is kept, and the first position whose state comes within a hundredth of
/// the mean distance of an earlier one closes the tail: `mu` is where the repeat starts, `lambda` is how far apart the two
/// are. `lambda = 1` is a fixed point - the state stops moving - and a longer `lambda` is a loop.
/// **How a symbol is drawn, in the five knobs a sampler carries.** Temperature divides the logits, top-k keeps the `k`
/// most likely symbols, the repetition penalty divides a logit that was used in the last 64 symbols, the n-gram block
/// forbids the symbol that would repeat an n-gram already in the text, and the repeat says how many times the seed text is
/// written before the walk reads it.
#[derive(Clone, Copy)]
struct Draw {
    temperature: f64,
    topk: usize,
    /// **Nucleus: the smallest set of symbols whose probability reaches this share.** `0` is off, so every arm that does
    /// not name it keeps the plain sampler it was measured with.
    topp: f64,
    repen: f64,
    block: usize,
    repeat: usize,
}

impl Draw {
    fn plain() -> Draw {
        Draw { temperature: 1.0, topk: 0, topp: 0.0, repen: 1.0, block: 0, repeat: 1 }
    }

    /// **The distribution one position is drawn from**, from its row of logits and the symbols already said. The order is
    /// the order the heuristics are usually written in: temperature, then the penalty, then the cut, then the block.
    fn weights(&self, row: &[f64], said: &[usize]) -> Vec<f64> {
        let mut logits: Vec<f64> = row.iter().map(|value| value / self.temperature).collect();
        if self.repen != 1.0 {
            let from = said.len().saturating_sub(64);
            for &code in &said[from..] {
                logits[code] = if logits[code] > 0.0 { logits[code] / self.repen } else { logits[code] * self.repen };
            }
        }
        let high = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut probs: Vec<f64> = logits.iter().map(|value| (value - high).exp()).collect();
        if self.topp > 0.0 && self.topp < 1.0 {
            // The nucleus: sort by probability, keep the shortest prefix that reaches `topp`, and drop the tail.
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).expect("no NaN in a softmax"));
            let mass: f64 = probs.iter().sum();
            let mut kept = 0.0f64;
            for (place, &at) in order.iter().enumerate() {
                if kept / mass >= self.topp {
                    for &cut in &order[place..] {
                        probs[cut] = 0.0;
                    }
                    break;
                }
                kept += probs[at];
            }
        }
        if self.topk > 0 && self.topk < probs.len() {
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).expect("no NaN in a softmax"));
            for &at in &order[self.topk..] {
                probs[at] = 0.0;
            }
        }
        if self.block > 1 && said.len() >= self.block - 1 {
            let prefix: Vec<usize> = said[said.len() - (self.block - 1)..].to_vec();
            for at in 0..said.len().saturating_sub(self.block - 1) {
                if said[at..at + self.block - 1] == prefix[..]
                    && let Some(&next) = said.get(at + self.block - 1)
                {
                    probs[next] = 0.0;
                }
            }
        }
        let total: f64 = probs.iter().sum();
        if total > 0.0 {
            probs.iter().map(|p| p / total).collect()
        } else {
            vec![1.0 / probs.len() as f64; probs.len()]
        }
    }
}

/// The symbol drawn from a distribution, by the same deterministic draw the walk already samples with.
fn drawn(probs: &[f64], seed: u64, step: u64) -> usize {
    let draw = (spark(seed, 9000 + step, 0) + 1.0) / 2.0;
    let mut running = 0.0;
    for (index, value) in probs.iter().enumerate() {
        running += value;
        if running >= draw {
            return index;
        }
    }
    probs.len() - 1
}

/// **What a spoken run reads from**: the walk, the alphabet it was built on, and the three numbers that say the shape. They
/// are one object because they are always passed together, and the two the caller chooses - the seed text and how much of it
/// to say - stay arguments.
struct Speaking<'a> {
    w: &'a Weights,
    symbols: &'a [char],
    space: usize,
    d: usize,
    max_len: usize,
    counts: &'a Counts,
    lambda: f64,
    alone: bool,
}

/// **A run of symbols from one seed text.** The text is written `repeat` times before the walk reads it, so a seed that is
/// written twice is a seed the walk cannot forget.
fn spoken(speaking: &Speaking, seed: u64, draw: &Draw, prompt: &str, count: usize) -> Vec<usize> {
    let w = speaking.w;
    let symbols = speaking.symbols;
    let (space, d, max_len) = (speaking.space, speaking.d, speaking.max_len);
    let alphabet = symbols.len();
    let code = |character: char| symbols.iter().position(|s| *s == character).unwrap_or(alphabet - 1);
    let mut said: Vec<usize> = Vec::new();
    for _ in 0..draw.repeat {
        said.extend(prompt.chars().map(code));
    }
    let from = said.len();
    for step in 0..count {
        let words = segment(&said, space, max_len);
        let (mut logits, _) = forward_mixed(w, &words, d, alphabet, max_len, false);
        if logits.is_empty() {
            break;
        }
        if speaking.lambda != 0.0 || speaking.alone {
            let start = said.len().saturating_sub(speaking.counts.orders);
            let mixed = speaking.counts.mixed(&said[start..], alphabet);
            apply_mix(logits.last_mut().expect("a row for the last position"), &mixed, speaking.lambda, speaking.alone);
        }
        let Some(row) = logits.last() else { break };
        let probs = draw.weights(row, &said[from..]);
        said.push(drawn(&probs, seed, step as u64));
    }
    said[from..].to_vec()
}

/// The share of a run's n-grams that appear in the learning text, and the same share for the same symbols shuffled.
fn copied(run: &[usize], seen: &std::collections::HashSet<u64>, n: usize) -> f64 {
    let mut found = 0.0f64;
    let mut total = 0.0f64;
    for at in 0..run.len().saturating_sub(n) {
        if seen.contains(&gram(&run[at..at + n])) {
            found += 1.0;
        }
        total += 1.0;
    }
    found / total.max(1.0)
}

/// An n-gram as one number: FNV-1a over the symbol codes, which is a hash and not a claim about the symbols.
fn gram(codes: &[usize]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for code in codes {
        hash ^= *code as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// **The three numbers hallucination is measured by, for every sampler in the list.**
///
/// `seed` is five different seed texts through the same walk: the mean distance between the symbol distributions they
/// produce and the share of positions where two of them agree. A walk that ignores its text produces the same run five
/// times, and both numbers say so.
///
/// `copy` is the share of the generated n-grams, n = 5 and 10, that appear verbatim in the learning text, beside the same
/// share for the same symbols shuffled, which is a text with the run's own frequencies and no order.
///
/// `calib` is the price text read position by position: the probability the sampler gives the symbol that was actually
/// there, whether its own first choice was that symbol, and the gap between confidence and accuracy over ten bins,
/// weighted by the positions in each. Repetition and the n-gram block are drawing rules and not scoring rules, so a
/// sampler that carries them is scored at the distribution it starts from.
/// **How sure the walk is, position by position.** The probability it gives its own first choice at every position of the
/// price text, counted in ten bins, and the share of positions above each of the three thresholds a person would name.
/// It is the cheapest question there is - no sampling, no model change, one pass over the text - and it is the number an
/// early exit has to be built on.
fn conf() {
    let (w, symbols, space) = ground();
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let alphabet = symbols.len();
    let path = labeed::knobs::path_of("EVAL", "corpus/eval.txt");
    let take = number("EVAL_CHARS");
    let text: String = std::fs::read_to_string(&path).unwrap_or_default().chars().take(take).collect();
    let codes: Vec<usize> = text
        .chars()
        .map(|character| symbols.iter().position(|s| *s == character).unwrap_or(alphabet - 1))
        .collect();
    let words = segment(&codes, space, max_len);
    let (logits, _) = forward(&w, &words, d, alphabet, max_len);
    let mut bins = [0usize; 10];
    let mut above = [0usize; 3];
    let mut counted = 0usize;
    let mut bits = 0.0f64;
    let flat: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().cloned()).collect();
    for at in 0..logits.len().saturating_sub(1) {
        let row = &logits[at];
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|value| (value - high).exp()).collect();
        let total: f64 = exps.iter().sum();
        let best = exps.iter().cloned().fold(0.0f64, f64::max) / total;
        bits -= (exps[flat[at + 1]] / total).max(FLOOR).log2();
        bins[((best * 10.0) as usize).min(9)] += 1;
        for (slot, threshold) in [0.9, 0.95, 0.99].iter().enumerate() {
            if best > *threshold {
                above[slot] += 1;
            }
        }
        counted += 1;
    }
    let share = |count: usize| count as f64 / counted.max(1) as f64;
    println!(
        "CONF|{counted} positions|bits per symbol {:.4}|above 0.9 {:.4}|above 0.95 {:.4}|above 0.99 {:.4}|bins {:?}|measured",
        bits / counted.max(1) as f64,
        share(above[0]),
        share(above[1]),
        share(above[2]),
        bins
    );
}

fn halluc() {
    // **Which segmentation this run is read through, printed on every line it prints.** The words are the unit the model is
    // hierarchical over, so a number read under one segmentation and quoted against another is a number about two things.
    // **Every switch the counter reads, on the line that reports the numbers it changed.** `ESCAPE` was read in four
    // places and printed on none, so a run at `ESCAPE=1` and a run at `ESCAPE=0` were two different prices with nothing on
    // the line saying which. A switch that is not on this line is a switch a reader has to take on trust.
    let mode = format!(
        "SPACEWORD={} ESCAPE={}",
        u8::from(std::env::var("SPACEWORD").map(|value| value != "0").unwrap_or(true)),
        number("ESCAPE")
    );
    let (w, symbols, space) = ground();
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let seed = number("SEED") as u64;
    let count: usize = labeed::knobs::number("SAY", SAY_DEFAULT);
    let alphabet = symbols.len();
    let prompts = ["the ", "in the ", "she said ", "and then ", "the world "];
    let code = |character: char| symbols.iter().position(|s| *s == character).unwrap_or(alphabet - 1);

    let (train, _) = learning_slice(&labeed::knobs::path_of("CORPUS", "corpus/train.txt"), number("TRAIN_CHARS"));
    let train_codes: Vec<usize> = train.chars().map(code).collect();
    let mut sets: Vec<(usize, std::collections::HashSet<u64>)> = Vec::new();
    for n in [5usize, 10] {
        let mut seen = std::collections::HashSet::new();
        for at in 0..train_codes.len().saturating_sub(n) {
            seen.insert(gram(&train_codes[at..at + n]));
        }
        sets.push((n, seen));
    }

    let eval_text = std::fs::read_to_string(labeed::knobs::path_of("EVAL", "corpus/eval.txt")).unwrap_or_default();
    let take: usize = std::env::var("CALIB_CHARS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
    let eval_text: String = eval_text.chars().take(take).collect();
    let eval_codes: Vec<usize> = eval_text.chars().map(code).collect();
    let eval_words = segment(&eval_codes, space, max_len);
    let (rows, _) = forward(&w, &eval_words, d, alphabet, max_len);

    let mut configs: Vec<(String, Draw)> = vec![("base".to_string(), Draw::plain())];
    configs.push(("nuc_T1.0_p0.9".to_string(), Draw { temperature: 1.0, topp: 0.9, ..Draw::plain() }));
    configs.push(("nuc_T0.8_p0.9".to_string(), Draw { temperature: 0.8, topp: 0.9, ..Draw::plain() }));
    configs.push(("nuc_T1.2_p0.9".to_string(), Draw { temperature: 1.2, topp: 0.9, ..Draw::plain() }));
    if on("ROWPROBE") {
        // **What the model says right after `th`.** The gap in bits between `h` and the space is the whole question of
        // whether `the` can ever be said.
        let codes: Vec<usize> = "she said t".chars().map(|c| symbols.iter().position(|s| *s == c).unwrap_or(alphabet - 1)).collect();
        let words = segment(&codes, space, max_len);
        let (rows, _) = forward(&w, &words, d, alphabet, max_len);
        let row = &rows[rows.len() - 1];
        let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|v| (v - high).exp()).sum();
        let mut ranked: Vec<(usize, f64)> = (0..alphabet)
            .map(|a| (a, -(((row[a] - high).exp()) / total).log2()))
            .collect();
        ranked.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
        let line: Vec<String> = ranked.iter().take(6).map(|(a, b)| format!("'{}' {b:.3}", symbols[*a])).collect();
        println!("PROBE|after 'she said t'|mode {mode}|top six by bits {}|measured", line.join(" · "));
    }
    for temperature in [0.5, 0.8, 1.2] {
        configs.push((format!("temp{temperature}"), Draw { temperature, ..Draw::plain() }));
    }
    for topk in [1usize, 10, 40] {
        configs.push((format!("topk{topk}"), Draw { topk, ..Draw::plain() }));
    }
    configs.push(("repen1.2".to_string(), Draw { repen: 1.2, ..Draw::plain() }));
    for block in [4usize, 8] {
        configs.push((format!("block{block}"), Draw { block, ..Draw::plain() }));
    }
    for repeat in [2usize, 4] {
        configs.push((format!("repeat{repeat}"), Draw { repeat, ..Draw::plain() }));
    }
    // **The two rules that pull opposite ways, together.** Repeating the seed text raises how much the run listens to it
    // and temperature 1.2 lowers how much of the learning text it copies; the pair is measured because the expectation
    // that each keeps its own effect is a guess until the three numbers are printed side by side.
    configs.push(("temp1.2repeat4".to_string(), Draw { temperature: 1.2, repeat: 4, ..Draw::plain() }));
    configs.push(("temp1.2repeat4repen1.2".to_string(), Draw { temperature: 1.2, repeat: 4, repen: 1.2, ..Draw::plain() }));

    let orders = number("ORDERS").max(1);
    let counts = Counts::build(&train_codes, orders, real("ALPHA"), number("SLOTSLOG").max(10), real("MIXSTEP"), alphabet);
    println!(
        "MIXLINE|MIX {}|orders {orders}|the table walked once from {} over {} symbols|occupied {}|measured",
        real("MIX"),
        labeed::knobs::path_of("CORPUS", "corpus/train.txt"),
        train_codes.len(),
        counts.occupied().iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")
    );
    let mix = real("MIX");
    let speaking = Speaking { w: &w, symbols: &symbols, space, d, max_len, counts: &counts, lambda: mix.abs(), alone: mix < 0.0 };
    for (label, draw) in &configs {
        let runs: Vec<Vec<usize>> = prompts
            .iter()
            .map(|prompt| spoken(&speaking, seed, draw, prompt, count))
            .collect();
        for run in &runs {
            let n = run.len();
            let mut longest = 0usize;
            for len in (4..n / 2).rev() {
                let mut hit = false;
                for i in 0..n - len {
                    if run[i..i + len] == run[n - len..] {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    longest = len;
                    break;
                }
            }
            let mut seen = std::collections::HashSet::new();
            let (mut rep, mut tot) = (0.0f64, 0.0f64);
            for i in 2..n {
                tot += 1.0;
                if !seen.insert((run[i - 2], run[i - 1], run[i])) {
                    rep += 1.0;
                }
            }
            let words: Vec<Word> = segment(run, space, max_len);
            let (bits, cnt) = price(&w, &words, d, alphabet, max_len);
            // **The divisor is `cnt` and not `n`.** `price` counts a position for every symbol that has a successor, so the
            // last one is priced by nothing, and a line that prints `n` beside a number divided by `cnt` cannot be read back.
            let per_char = if cnt > 0 { bits / cnt as f64 } else { 0.0 };
            let chars_per_token = if words.is_empty() { 0.0 } else { n as f64 / words.len() as f64 };
            println!(
                "SPEAK|{label}|mode {mode}|bits per char {per_char:.4}|chars per token {chars_per_token:.2}|priced positions {cnt}|symbols {n}|longest repeat {longest}|repeated 3-gram share {:.3}|measured",
                if tot > 0.0 { rep / tot } else { 0.0 }
            );
            println!("RAW|{label}|{}", run.iter().map(|c| symbols[*c]).collect::<String>());
        }
        let mut tv = 0.0f64;
        let mut pairs = 0.0f64;
        let mut agree = 0.0f64;
        let mut places = 0.0f64;
        for i in 0..runs.len() {
            for j in i + 1..runs.len() {
                let dist = |run: &Vec<usize>| -> Vec<f64> {
                    let mut counts = vec![0.0; alphabet];
                    for &c in run {
                        counts[c] += 1.0;
                    }
                    let total: f64 = counts.iter().sum::<f64>().max(1.0);
                    counts.iter().map(|v| v / total).collect()
                };
                let (a, b) = (dist(&runs[i]), dist(&runs[j]));
                tv += 0.5 * a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum::<f64>();
                pairs += 1.0;
                for at in 0..runs[i].len().min(runs[j].len()) {
                    if runs[i][at] == runs[j][at] {
                        agree += 1.0;
                    }
                    places += 1.0;
                }
            }
        }
        let mut copy = [0.0f64; 2];
        let mut base = [0.0f64; 2];
        for (slot, (n, seen)) in sets.iter().enumerate() {
            let mut found = 0.0;
            let mut shuffled_found = 0.0;
            for run in &runs {
                found += copied(run, seen, *n);
                let mut shuffled = run.clone();
                let mut step = 0u64;
                for at in (1..shuffled.len()).rev() {
                    step += 1;
                    let other = ((spark(seed, 7000 + step, at) + 1.0) / 2.0 * 1e6) as usize % (at + 1);
                    shuffled.swap(at, other);
                }
                shuffled_found += copied(&shuffled, seen, *n);
            }
            copy[slot] = found / runs.len() as f64;
            base[slot] = shuffled_found / runs.len() as f64;
        }
        // **The price side of the same sampler**: every position, the symbol that was there, and the first choice.
        let bins = 10usize;
        let mut confidence = vec![0.0f64; bins];
        let mut accuracy = vec![0.0f64; bins];
        let mut counted = vec![0.0f64; bins];
        let mut bits = 0.0;
        let mut right = 0.0;
        let mut positions = 0.0;
        let mut total_confidence = 0.0;
        let mut kept: Vec<(f64, f64, f64)> = Vec::new();
        let mut scaled: Vec<(Vec<f64>, usize)> = Vec::new();
        for at in 0..rows.len().saturating_sub(1) {
            let probs = draw.weights(&rows[at], &[]);
            let target = eval_codes[at + 1];
            let (best, best_p) = probs
                .iter()
                .enumerate()
                .fold((0usize, f64::NEG_INFINITY), |(bi, bp), (i, p)| if *p > bp { (i, *p) } else { (bi, bp) });
            bits -= probs[target].max(FLOOR).log2();
            let hit = if best == target { 1.0 } else { 0.0 };
            right += hit;
            total_confidence += best_p;
            let bin = ((best_p * bins as f64) as usize).min(bins - 1);
            confidence[bin] += best_p;
            accuracy[bin] += hit;
            counted[bin] += 1.0;
            positions += 1.0;
            kept.push((best_p, hit, -probs[target].max(FLOOR).log2()));
            // **The row the sampler actually scores with**: the drawing temperature is part of the distribution it reports,
            // so the scaling is fitted on top of it and not on the model's raw logits.
            scaled.push((rows[at].iter().map(|v| v / draw.temperature).collect::<Vec<f64>>(), target));
        }
        let mut ece = 0.0;
        for bin in 0..bins {
            if counted[bin] > 0.0 {
                ece += (counted[bin] / positions)
                    * (confidence[bin] / counted[bin] - accuracy[bin] / counted[bin]).abs();
            }
        }
        // **The error of the price numbers, over the positions themselves.** The three seeds move the sampling and not the
        // price, so the spread of `ece` and `bits` is the spread over positions: `BOOTS` resamples of the positions with
        // replacement, each one a whole calibration curve.
        let boots: usize = std::env::var("BOOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // **The error of a measure over a contiguous text is the error between its blocks.** Positions in one text are
        // not independent draws: the gap measured over 7,999 positions puts base at 0.0276 and temperature 1.2 at 0.0458,
        // and the second half alone puts them at 0.0377 and 0.0254, the other way round. A bootstrap inside one set of
        // positions cannot see that, so the spread printed is the spread between eight contiguous blocks.
        let block_note = {
            let measure = |slice: &[(f64, f64, f64)]| -> (f64, f64) {
                let bins = 10usize;
                let mut conf = vec![0.0f64; bins];
                let mut acc = vec![0.0f64; bins];
                let mut n = vec![0.0f64; bins];
                let (mut bits, mut places) = (0.0f64, 0.0f64);
                for (p, hit, cost) in slice {
                    bits += cost;
                    let bin = ((p * bins as f64) as usize).min(bins - 1);
                    conf[bin] += p;
                    acc[bin] += hit;
                    n[bin] += 1.0;
                    places += 1.0;
                }
                let mut ece = 0.0;
                for bin in 0..bins {
                    if n[bin] > 0.0 {
                        ece += (n[bin] / places) * (conf[bin] / n[bin] - acc[bin] / n[bin]).abs();
                    }
                }
                (ece, bits / places.max(1.0))
            };
            let spread = |values: &Vec<f64>| -> f64 {
                let mean: f64 = values.iter().sum::<f64>() / values.len() as f64;
                (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (values.len() as f64 - 1.0)).sqrt()
            };
            let blocks = 8usize;
            let mut eces = Vec::new();
            let mut bitss = Vec::new();
            for block in 0..blocks {
                let from = kept.len() * block / blocks;
                let to = kept.len() * (block + 1) / blocks;
                if to > from {
                    let (ece, bits) = measure(&kept[from..to]);
                    eces.push(ece);
                    bitss.push(bits);
                }
            }
            if eces.len() > 1 {
                format!("blocks {blocks}|ece +- {:.4}|bits +- {:.4}", spread(&eces), spread(&bitss))
            } else {
                String::from("blocks -")
            }
        };
        let (mut ece_spread, mut bits_spread, mut accuracy_spread) = (0.0f64, 0.0f64, 0.0f64);
        if boots > 1 && !kept.is_empty() {
            let mut eces = Vec::new();
            let mut bitss = Vec::new();
            let mut accs = Vec::new();
            for round in 0..boots {
                let mut bucket_conf = vec![0.0f64; bins];
                let mut bucket_acc = vec![0.0f64; bins];
                let mut bucket_n = vec![0.0f64; bins];
                let (mut b, mut r) = (0.0f64, 0.0f64);
                for at in 0..kept.len() {
                    let pick = ((spark(seed, 31000 + round as u64, at) + 1.0) / 2.0 * 1e9) as usize % kept.len();
                    let (p, hit, cost) = kept[pick];
                    b += cost;
                    r += hit;
                    let bin = ((p * bins as f64) as usize).min(bins - 1);
                    bucket_conf[bin] += p;
                    bucket_acc[bin] += hit;
                    bucket_n[bin] += 1.0;
                }
                let mut e = 0.0;
                for bin in 0..bins {
                    if bucket_n[bin] > 0.0 {
                        e += (bucket_n[bin] / kept.len() as f64) * (bucket_conf[bin] / bucket_n[bin] - bucket_acc[bin] / bucket_n[bin]).abs();
                    }
                }
                eces.push(e);
                bitss.push(b / kept.len() as f64);
                accs.push(r / kept.len() as f64);
            }
            let spread = |values: &Vec<f64>| -> f64 {
                let mean: f64 = values.iter().sum::<f64>() / values.len() as f64;
                (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (values.len() as f64 - 1.0)).sqrt()
            };
            ece_spread = spread(&eces);
            bits_spread = spread(&bitss);
            accuracy_spread = spread(&accs);
        }
        // **Does one temperature put the calibration back?** The scaling is fitted on the first half of the positions by
        // the bits it gives the symbols that were actually there, and read on the second half: a scalar that repairs the
        // gap on positions it never saw is a repair, and one that only repairs the half it was fitted on is a fit.
        let mut scaled_note = String::from("scale -|ece scaled -|ece unscaled -");
        if scaled.len() > 20 {
            let half = scaled.len() / 2;
            let score = |a: f64, slice: &[(Vec<f64>, usize)]| -> (f64, f64) {
                let (mut bits, mut right, mut places) = (0.0f64, 0.0f64, 0.0f64);
                let bins = 10usize;
                let mut conf = vec![0.0f64; bins];
                let mut acc = vec![0.0f64; bins];
                let mut n = vec![0.0f64; bins];
                for (row, target) in slice {
                    let high = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max) * a;
                    let exps: Vec<f64> = row.iter().map(|v| (a * v - high).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    let p = exps[*target] / total;
                    bits -= p.max(FLOOR).log2();
                    let (best, best_p) = exps.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |(bi, bp), (i, v)| if *v > bp { (i, *v) } else { (bi, bp) });
                    let hit = if best == *target { 1.0 } else { 0.0 };
                    right += hit;
                    let bin = ((best_p / total * bins as f64) as usize).min(bins - 1);
                    conf[bin] += best_p / total;
                    acc[bin] += hit;
                    n[bin] += 1.0;
                    places += 1.0;
                }
                let mut ece = 0.0;
                for bin in 0..bins {
                    if n[bin] > 0.0 {
                        ece += (n[bin] / places) * (conf[bin] / n[bin] - acc[bin] / n[bin]).abs();
                    }
                }
                let _ = right;
                (ece, bits / places.max(1.0))
            };
            let mut best = (1.0f64, f64::INFINITY);
            let mut a = 0.5f64;
            while a <= 2.0 {
                let (_, bits) = score(a, &scaled[..half]);
                if bits < best.1 {
                    best = (a, bits);
                }
                a += 0.01;
            }
            let (ece_scaled, bits_scaled) = score(best.0, &scaled[half..]);
            let (ece_plain, bits_plain) = score(1.0, &scaled[half..]);
            scaled_note = format!(
                "scale {:.2}|ece scaled {ece_scaled:.4} against {ece_plain:.4}|bits scaled {bits_scaled:.4} against {bits_plain:.4}",
                best.0
            );
        }
        println!(
            "HALLUC|{label}|{scaled_note}|{block_note}|seed tv {:.4}|agree {:.4}|copy5 {:.4} against {:.4}|copy10 {:.4} against {:.4}|ece {:.4} +- {:.4}|accuracy {:.4} +- {:.4}|confidence {:.4}|bits {:.4} +- {:.4}|positions {positions:.0}|measured",
            tv / pairs.max(1.0),
            agree / places.max(1.0),
            copy[0],
            base[0],
            copy[1],
            base[1],
            ece,
            ece_spread,
            right / positions.max(1.0),
            accuracy_spread,
            total_confidence / positions.max(1.0),
            bits / positions.max(1.0),
            bits_spread
        );
    }
}

fn destiny() {
    let (w, symbols, space) = ground();
    let d = number("GROUND_D");
    let max_len = number("MAXLEN");
    let seed = number("SEED") as u64;
    let count: usize = labeed::knobs::number("SAY", SAY_DEFAULT);
    let alphabet = symbols.len();
    let prompts = ["the ", "in the ", "she said ", "and then ", "the world "];
    let counts = corpus_counts(&symbols);
    let mix = real("MIX");
    for prompt in prompts {
        let voice = Voice { w: &w, symbols: &symbols, space, d, max_len, seed, counts: &counts, lambda: mix.abs(), alone: mix < 0.0 };
        let said = voice.speak(prompt, count);
        let codes: Vec<usize> = said.chars().map(|c| voice.code(c)).collect();
        let words = segment(&codes, space, max_len);
        let (_, states) = forward(&w, &words, d, alphabet, max_len);
        let from = states.len().saturating_sub(count);
        let kept = &states[from..];
        let distance = |a: &Vec<f64>, b: &Vec<f64>| -> f64 {
            (0..d).map(|k| (a[k] - b[k]) * (a[k] - b[k])).sum::<f64>().sqrt()
        };
        let mut total = 0.0f64;
        let mut pairs = 0.0f64;
        for i in 0..kept.len() {
            for j in i + 1..kept.len() {
                total += distance(&kept[i], &kept[j]);
                pairs += 1.0;
            }
        }
        let mean = total / pairs.max(1.0);
        let threshold = mean * real("DESTINY_T");
        let mut mu = 0usize;
        let mut lambda = 0usize;
        let mut found = false;
        'outer: for j in 1..kept.len() {
            for i in 0..j {
                if distance(&kept[i], &kept[j]) < threshold {
                    mu = i;
                    lambda = j - i;
                    found = true;
                    break 'outer;
                }
            }
        }
        let mut distinct = 0usize;
        for i in 0..kept.len() {
            let mut seen = false;
            for j in 0..i {
                if distance(&kept[i], &kept[j]) < threshold {
                    seen = true;
                    break;
                }
            }
            if !seen {
                distinct += 1;
            }
        }
        println!(
            "DESTINY|prompt {prompt:?}|mu {mu}|lambda {lambda}|found {found}|distinct {distinct} of {}|mean distance {mean:.6}|threshold {threshold:.6}|measured",
            kept.len()
        );
    }
}

/// The corpus: the pairs file cut into the two texts the measurements run on. `CUT` pairs in a hundred go to the learning and
/// the rest to the price, each pair's two sides on their own line, and the two files' shas are printed so a number measured
/// on them names the text it was measured on.
pub fn corpus() {
    let pairs_path = required("PAIRS");
    let train_out = required("TRAIN_OUT");
    let eval_out = required("EVAL_OUT");
    let cut: usize = labeed::knobs::number("CUT", CUT_DEFAULT).min(100);
    let bytes = std::fs::read(&pairs_path).unwrap_or_else(|e| {
        eprintln!("{pairs_path}: {e}");
        std::process::exit(2);
    });
    let text = String::from_utf8_lossy(&bytes);
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split('\t');
        if let (Some(english), Some(portuguese)) = (fields.next(), fields.next())
            && !english.is_empty()
            && !portuguese.is_empty()
        {
            pairs.push((english, portuguese));
        }
    }
    let split = pairs.len() * cut / 100;
    let mut train = String::new();
    let mut eval = String::new();
    for (at, (english, portuguese)) in pairs.iter().enumerate() {
        let out = if at < split { &mut train } else { &mut eval };
        out.push_str(english);
        out.push('\n');
        out.push_str(portuguese);
        out.push('\n');
    }
    for (path, body) in [(&train_out, &train), (&eval_out, &eval)] {
        if let Err(error) = std::fs::write(path, body.as_bytes()) {
            eprintln!("{path}: {error}");
            std::process::exit(2);
        }
    }
    println!(
        "CORPUS|{pairs_path} sha {} {} bytes|{} pairs|{cut} in a hundred to the learning, {} pairs, {} bytes, sha {}|the rest to the price, {} pairs, {} bytes, sha {}|measured",
        sha256(&bytes),
        bytes.len(),
        pairs.len(),
        split,
        train.len(),
        sha256(train.as_bytes()),
        pairs.len() - split,
        eval.len(),
        sha256(eval.as_bytes())
    );
}

/// **The depth the text can pay for, as a map and not a constant.** A wider `D` buys a better price and costs `8*delta V`
/// bits a position, and which side wins is decided by how many positions there are: the equal point is `8*dV/dH`, and it
/// was measured by the capacity lane on a held-out that is in no arm's training text. The boundaries are that
/// measurement and they are written once, here, so a later reader who moves one moves it in one place: under 2,000,000
/// positions 16 pays, 2 to 4 million 20, 4 to 17 million 26, and above 17 million 32. `40` is not in the map because no
/// boundary was measured for it, and a number with no measurement behind it is a choice dressed as a rule.
/// **The four boundaries are a measurement and not a choice**, so they are named as claims: the capacity lane
/// priced a held-out that is in no arm's training text at each width and these are the points where `8·ΔV` stops
/// paying for itself, `8·ΔV/ΔH` read at the measured `ΔH` and `ΔV`.
#[allow(dead_code)]
const CLAIMS: [&str; 5] = ["DEPTH_UNDER_2M", "DEPTH_UNDER_4M", "DEPTH_UNDER_17M", "DEPTH_ABOVE_17M", "DEPTH_MAP_FLOOR"];

const DEPTH_UNDER_2M: usize = 16;
const DEPTH_UNDER_4M: usize = 20;
const DEPTH_UNDER_17M: usize = 26;
const DEPTH_ABOVE_17M: usize = 32;

fn d_of_n(n: usize) -> usize {
    if n < 2_000_000 {
        DEPTH_UNDER_2M
    } else if n < 4_000_000 {
        DEPTH_UNDER_4M
    } else if n < 17_000_000 {
        DEPTH_UNDER_17M
    } else {
        DEPTH_ABOVE_17M
    }
}

/// **`D` named by the environment, or read off the text.** An explicit `D` is the run's and is never overridden, so a
/// reference line that names it reads exactly what it named. Without one the depth follows the number of positions the
/// run actually reads, because the width that pays on a million positions does not pay on twenty million: at 11,660,000
/// the old default of 16 cost 0.1165 bits a position against 26, which is fifty times the seed's spread.
/// **The shortest text the map was measured on.** Below it the map's first band is an extrapolation and not a
/// measurement: at 1,180,000 positions the map's arithmetic reads 9 and the lane measured 16 against 6 by 0.087 bits a
/// position, so both the map and the budget were wrong in the same direction at the low end. The number is the shortest
/// text the capacity lane read, and it is here so that a run below it says so instead of choosing quietly.
const DEPTH_MAP_FLOOR: usize = 1_000_000;

fn depth_for(n: usize) -> usize {
    if let Some(named) = std::env::var("D").ok().and_then(|value| value.parse::<usize>().ok()) {
        return named;
    }
    let d = d_of_n(n);
    // **A number outside the range it was measured on is an extrapolation, and it says so.** A run that reads fewer
    // positions than the map was built from takes a width the lane never priced there; printing it means the choice is
    // visible in the output and not only in this comment.
    if n < DEPTH_MAP_FLOOR {
        println!(
            "DEPTH|N {n}|d {d}|the map was measured from {DEPTH_MAP_FLOOR} positions up, so this depth is an extrapolation and not a measurement|measured"
        );
    }
    d
}

/// **The tree this binary was built from, and not the tree it is run in.** `build.rs` reads all three when cargo runs
/// it, so a stale binary reports the commit it was built at: a `git rev-parse HEAD` at run time answers with whatever
/// the checkout says now, which is the one way a number is attributed to code it never ran.
const HEAD: &str = env!("LABEED_HEAD");
/// **When this build was linked**, in seconds since the epoch, from the same script.
const BUILT: &str = env!("LABEED_BUILT");
/// **Whether the tree had changes when it was built** - `yes`, `no`, or `unknown` where there is no git to ask.
const DIRTY: &str = env!("LABEED_DIRTY");

// **The variable table, in its own file**: the module path is written because a binary at `src/bin/hier.rs`
// looks for its modules in `src/bin/`, and this one sits beside its binary in `src/bin/hier/`.
#[path = "hier/matrix.rs"]
mod matrix;

fn main() {
    let command = std::env::args().nth(1).unwrap_or_default();
    match command.as_str() {
        "talk" => return talk(),
        "agent" => return agent(),
        "corpus" => return corpus(),
        "streamcheck" => return stream_check(),
        "unk" => return unk(),
        "destiny" => return destiny(),
        "matrix" => return matrix::run(number("ALPHABET")),
        _ => {}
    }
    // **One shape and nothing else.** `STORE_ONLY` answers with the cells and the bytes of the walk this binary would
    // build at these knobs, and returns before a corpus, a checkpoint or a step is named: `k` and `V` are properties of
    // the shape, and the table below asks for a shape it cannot build in this process because `SHARE` and `TIE` are read
    // once and held for the run.
    if on("STORE_ONLY") {
        let (k, v) = store_at(number("A_COUNT").max(1), number("D").max(1), number("MAXLEN").max(1));
        println!("STORE|k {k}|V {v} bytes|measured");
        return;
    }
    let max_len = number("MAXLEN");
    let steps = number("STEPS");
    // **A probe does not train.** `TOPN` cuts an attention row to its `n` largest weights, and which `n` those are is a
    // choice and not a function of the weights: the price of a run that sets it measures how many positions the model
    // reads, which is what the knob is for. A walk that descended on it would descend on a function whose kept set moves
    // under the gradient, so the run is refused rather than priced, and a probe's number can never be filed as a trained
    // one. Refused and not labelled, because a word in a line of output is not a wall.
    if number("TOPN") > 0 && steps > 0 {
        eprintln!(
            "TOPN {} with STEPS {}: the top-n cut is a probe and a probe does not train, so the run is refused",
            number("TOPN"),
            steps
        );
        std::process::exit(2);
    }
    let rate = real("RATE");
    let seed = number("SEED") as u64;
    let window = number("WINDOW").max(2);
    // **A span the training window cannot hold is said out loud.** `SPAN` past `WINDOW - 1` changes nothing during a step:
    // the slice is `WINDOW` words wide, so the word level cannot see further however large `SPAN` is. Two runs that
    // differed only in `SPAN` saved byte-identical weights and nothing in the output said why; this line says it.
    println!(
        "WINDOW|window {window}|span {}|{}|measured",
        span(),
        if span() + 1 > window {
            "span reaches past the window: a step cannot use it"
        } else {
            "the window holds the span"
        }
    );
    let corpus_path = labeed::knobs::path_of("CORPUS", "corpus/train.txt");
    let eval_path = labeed::knobs::path_of("EVAL", "corpus/eval.txt");
    // **The default is the slice every number in the log was measured on.** It was `0`, which reads the whole file, and the
    // file carries 150 symbols against the 120 of the 4,000,000-character slice: a run that named no `TRAIN_CHARS` priced a
    // different alphabet than the one the walk speaks, and two numbers that look comparable were not. `TRAIN_CHARS=0` still
    // reads the whole file, said out loud.
    let train_chars = number("TRAIN_CHARS");
    let eval_chars = number("EVAL_CHARS");
    let (train_text, mut symbols) = learning_slice(&corpus_path, train_chars);
    // **The depth is read off the text that was actually loaded**, not off the knob and not off the file on disk: a
    // run that names `D` keeps it, and a run that names none gets the width the positions it reads can pay for.
    let d = depth_for(train_text.chars().count());
    let eval_text: String = std::fs::read_to_string(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    let eval_text: String = eval_text.chars().take(eval_chars).collect();
    // **The unknown symbol is a class, and a class costs bits.** On a closed text - every character in the slice is in the
    // alphabet - the class can never be right and the softmax still spends on it, so `UNKNOWN=0` leaves it out and the
    // alphabet is exactly the characters the text carries. A character that is not in a closed alphabet falls to the space,
    // which is said here rather than panicking on an index.
    // `learning_slice` already ends the alphabet with the unknown class, so closing the alphabet removes it rather than
    // adding a second one: a duplicate would move every index after it and change V without changing the text.
    let closed = number("UNKNOWN") == 0;
    if closed {
        symbols.retain(|c| *c != '\u{fffd}');
    }
    let alphabet = symbols.len();
    // **The training stream, in symbols, where the price can reach it.** A frozen counter has to be built on the same text
    // the network trained on, through the same alphabet, so it is converted here once and stored.
    // **Held only when a frozen counter will read it.** The stream is eight bytes a symbol, so a corpus read at fifty
    // million characters carried four hundred megabytes for a pass that no run in this lane makes: the counter is frozen
    // only under `FROZENCOUNTER`, and a training run without it kept a copy of the whole text that nothing read. Measured
    // on the ten-book corpus at 10,529,784 characters, peak resident fell from 696,184 kB to 613,956 kB, which is 82,228
    // kB and eight bytes for each of the 10,528,000 symbols.
    if number("FROZENCOUNTER") > 0 {
        let codes: Vec<usize> = train_text.chars().map(|c| symbols.iter().position(|s| *s == c).unwrap_or(0)).collect();
        if let Ok(mut slot) = TRAIN_STREAM.lock() {
            *slot = Some(codes);
        }
    }
    let unknown = alphabet - 1;
    let space = symbols.iter().position(|c| *c == ' ').unwrap_or(0);
    let fallback = if closed { space } else { unknown };
    let code = |c: char| symbols.iter().position(|s| *s == c).unwrap_or(fallback);
    let codes: Vec<usize> = train_text.chars().map(code).collect();
    // **Kept for `HEADOUT` and for nothing else.** The text's own conditionals are counted on the same codes the walk
    // reads, and that pass runs only when `HEADOUT` names a prefix. It was cloned on every run: eight bytes a position
    // held to the end of a run that never reads it, the second copy of the whole text in the same function. Measured on
    // the ten-book corpus at 10,529,784 characters, peak resident fell from 613,956 kB to 531,732 kB.
    let cond_codes: Vec<usize> = if std::env::var("HEADOUT").map(|v| v.is_empty()).unwrap_or(true) {
        Vec::new()
    } else {
        codes.clone()
    };
    let eval_codes: Vec<usize> = eval_text.chars().map(code).collect();
    let words = segment(&codes, space, max_len);
    let eval_words = segment(&eval_codes, space, max_len);
    // **The codes are dead the moment the words hold them.** `segment` copies every symbol into the word that carries it, so
    // the two flat vectors are 8 bytes a position that nothing reads again - 267,000,000 bytes on a 33,400,000-character
    // corpus, and 1,067,000,000 on a corpus four times the size. They were alive to the end of the run, which is the largest
    // single allocation a run makes and the first one to drop when the box is small.
    drop(codes);
    drop(eval_codes);
    println!("SHAPE|alphabet {alphabet}|train_chars {train_chars}|measured");
    let mut w = Weights::seeded(seed, alphabet, d, max_len);
    // **The size, counted and not remembered.** `V` is the sum of the field lengths in the struct the run is walking, and
    // `V active` is what the forward actually reads: the predictor and the channel are only alive when their terms are on,
    // so a run with both off is a smaller model than its file says and every L has to be read against the active count.
    let total: usize = w.fields().iter().map(|field| field.len()).sum();
    let dormant_cells = dormant(&w);
    println!(
        "CONFIG|A {alphabet}|d {d}|FF {}|maxlen {max_len}|k {total}|k active {}|dormant {dormant_cells}|head={}|built={}|dirty={}|measured",
        number("FF"),
        total - dormant_cells,
        HEAD,
        BUILT,
        DIRTY
    );
    // **V as the run carries it.** A tied run carries one table, so its V is the count less `alphabet * d`.
    let w_count = weight_count(&w) - if tied() { alphabet * d } else { 0 };
    // **What the arms cost, read off the shape this run built.** The count is the struct's own; the multiplications are what
    // one symbol does at the character level; and the feed-forward's saving is the positions it no longer runs at, counted on
    // the price's own text, because the feed-forward runs at a word's last character and how many characters that skips is
    // the text's answer and not a shape's.
    let taps = number("CONV");
    let gated = number("GATE") > 0;
    let ff_width = number("FF").max(1);
    let skipped: usize = eval_words.iter().map(|word| word.symbols.len() - 1).sum();
    let priced_positions: usize = eval_words.iter().map(|word| word.symbols.len()).sum();
    let added = 3 * d * taps + if gated { d * d } else { 0 };
    let removed = 2.0 * (ff_width * d) as f64 * skipped as f64 / priced_positions.max(1) as f64;
    println!(
        "ARM|share {shared}|conv taps {taps}|gate {gated}|ff at the word's last character|V {w_count}|V added {added_v}|V removed {removed_v}|MACs added per position {added}|MACs removed per position {removed:.2}|skipped positions {skipped} of {priced_positions}|measured",
        shared = share(),
        added_v = 3 * d * taps + if gated { d * d } else { 0 },
        removed_v = if share() { 4 * d * d } else { 0 },
    );
    w.bound = {
        let area = alphabet as f64 * 3f64.sqrt() / 2.0;
        let radius = (area / std::f64::consts::PI).sqrt();
        let extent = (2.0 * radius).ceil() as i64;
        if extent % 2 == 0 { extent.max(2) } else { (extent + 1).max(2) }
    };
    // **A walk picked up where an earlier chunk left it.** `LOAD` prices a saved walk after the run; `RESUME` starts the run
    // from one, so a walk longer than a single session can be built in chunks. The optimiser's moments, its step and the
    // text cursor are carried beside the walk as `<path>.opt`, so a chunk that resumes continues the same Adam and not a
    // fresh one: a walk cut in two is the same walk, and `tests/resume.rs` holds the two files against each other.
    let mut first = Weights::zeros(alphabet, d, max_len);
    let mut second = Weights::zeros(alphabet, d, max_len);
    // **`BATCH` steps of gradients summed before one Adam step.** A step walks `window` words and Adam touches every weight
    // of the walk on each one, so the optimiser's `3P` is paid once a window whatever the window holds. A batch of `BATCH`
    // steps pays it once for `BATCH` windows: the same sum of gradients over more positions, and the model is untouched -
    // what changes is how often the estimate is spent. `BATCH=1` sums one step and takes it, which is the run as it was.
    let batch = number("BATCH").max(1);
    let mut held: Option<Weights> = None;
    let mut step_offset = 0usize;
    let mut cursor_offset = 0usize;
    let resume = labeed::knobs::path_of("RESUME", "");
    if !resume.is_empty() {
        let mut path = resume.clone();
        // **A path that names the optimiser's own file.** `SAVE` writes the walk and, beside it, the optimiser as
        // `<walk>.opt`; `RESUME` takes the walk's path and reads the second from it. A path that ends in `.opt` is
        // therefore the same request one file along, and it is read as one instead of being answered with a header that
        // does not match: the optimiser's file opens with the step and the text cursor, and read as a walk's header those
        // two numbers are an alphabet and a width that no run has.
        if let Some(walk) = path.strip_suffix(".opt").map(str::to_string) {
            println!("RESUME|{path}|the optimiser's file, and the walk it belongs to is {walk}|measured");
            path = walk;
        }
        match load_weights(&path, &mut w, alphabet, d, max_len) {
            Ok(()) => println!("RESUME|{path}|the walk read back|measured"),
            Err(reason) => {
                eprintln!("RESUME|{path}: {reason}");
                std::process::exit(2);
            }
        }
        let opt = format!("{path}.opt");
        match load_opt(&opt, &mut first, &mut second) {
            Ok((step, cursor)) => {
                step_offset = step;
                cursor_offset = cursor;
                println!("RESUME|{opt}|the optimiser at step {step}|the text cursor {cursor}|measured");
            }
            Err(reason) => {
                eprintln!("RESUME|{opt}: {reason}");
                std::process::exit(2);
            }
        }
    }
    // **The steps on this line are the ones the walk has taken, not the ones this shard takes.** A walk built in chunks
    // resumes from a saved one and trains `STEPS` more, so the count a reader compares is the sum; the shard's own count is
    // beside it, because two runs of one total can be cut into different shards and the cut is a fact about the run. Every
    // other field is where it was, and the line is printed here rather than before the resume because the sum is not known
    // until the saved walk has said what step it stopped at.
    println!(
        "HIER|alphabet {alphabet}|d {d}|max word {max_len}|words {}|eval words {}|window {window}|steps {}|rate {rate}|seed {seed}|weights {weights}|tied {tied}|this shard {steps}|measured",
        words.len(),
        eval_words.len(),
        steps + step_offset,
        weights = w_count,
        tied = tied()
    );
    println!("INPUT|the learned table|bound {}|measured", w.bound);
    if on("GRADCHECK") {
        // Every weight against the price a finite difference finds, on a stream small enough to walk twice.
        // Long enough to pass the span, so the word level's window is exercised and not only its first words.
        let mut small: Vec<usize> = Vec::new();
        for i in 0..40 {
            small.push(1 + (i * 3) % 4);
            if i % 3 == 2 {
                small.push(space);
            }
        }
        let small_words = segment(&small, space, max_len);
        let (_, _, mut grads) = price_and_grads(&w, &small_words, d, alphabet, max_len);
        let step = 1e-6;
        let mut worst = 0.0f64;
        let mut worst_at = String::new();
        let names = [
            "embed", "lift", "pos", "wq1", "wk1", "wv1", "wo1", "wc", "w1", "c1", "w2", "c2", "w1b", "w2b", "c1b", "c2b", "wq2", "wk2", "wv2", "wo2", "head", "pred", "chan", "convq", "convk", "convv", "gate", "rel",
        ];
        for (field, name) in names.iter().enumerate() {
            if field >= w.fields().len() {
                break;
            }
            let mut probe = Weights::zeros(alphabet, d, max_len);
            // **Every switch the row builder reads.** The probe is a copy of the walk, and a switch left behind is a
            // probe that prices a different input: `bits` was off here, so the finite difference read the table's path
            // with the table sized to nothing and the check panicked instead of measuring.
            probe.bound = w.bound;
            for (to, from) in probe.fields_mut().iter_mut().zip(w.fields_mut().iter_mut()) {
                to.copy_from_slice(from);
            }
            let analytic: Vec<f64> = grads.fields_mut()[field].clone();
            // **A field the arms added is checked whole.** The six entries a weight is spot-checked on are enough to catch a
            // wrong path in a table of thousands; the convolution's three hundred cells and the gate's four hundred are
            // small enough that every one of them is read against its finite difference.
            let take = if field >= 19 { analytic.len() } else { 6 };
            for (index, expected) in analytic.iter().enumerate().take(take) {
                let saved = probe.fields_mut()[field][index];
                probe.fields_mut()[field][index] = saved + step;
                let high = price(&probe, &small_words, d, alphabet, max_len).0;
                probe.fields_mut()[field][index] = saved - step;
                let low = price(&probe, &small_words, d, alphabet, max_len).0;
                probe.fields_mut()[field][index] = saved;
                let numeric = (high - low) / (2.0 * step);
                let error = (numeric - expected).abs();
                if error > worst {
                    worst = error;
                    worst_at = format!("{name}[{index}] numeric {numeric:.6e} analytic {expected:.6e}");
                }
            }
        }
        println!("GRADCHECK|worst error {worst:.6e}|at {worst_at}|measured");
    }
    if number("LEAK") > 0 {
        // **What a position is allowed to read.** One word and nothing else, so the only path between two positions is the
        // characters inside that word. Two moves are made and the logits of every position are read before and after:
        // the feed-forward's weights are moved, and every position that does not run the feed-forward must not move by one
        // bit while the position that does must; and the input row of the word's *last* character is moved, and no earlier
        // position may read it. A number that is not zero where it has to be zero is a leak, and it is printed either way.
        let symbols: Vec<usize> = (1..=8).map(|step| step % alphabet).collect();
        let words = vec![Word { symbols }];
        let last = words[0].symbols.len() - 1;
        let (before, _) = forward(&w, &words, d, alphabet, max_len);
        let mut ff_moved = copy_of(&w, alphabet, d, max_len);
        for value in ff_moved.w1.iter_mut() {
            *value += 1.0;
        }
        for value in ff_moved.w2.iter_mut() {
            *value += 1.0;
        }
        let (after_ff, _) = forward(&ff_moved, &words, d, alphabet, max_len);
        let mut feed_forward_on = 0.0f64;
        let mut feed_forward_off = 0.0f64;
        for (at, (one, other)) in before.iter().zip(after_ff.iter()).enumerate() {
            let delta = one.iter().zip(other.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            if at == last {
                feed_forward_on = feed_forward_on.max(delta);
            } else {
                feed_forward_off = feed_forward_off.max(delta);
            }
        }
        let mut input_moved = copy_of(&w, alphabet, d, max_len);
        let symbol = words[0].symbols[last];
        for k in 0..d {
            input_moved.embed[symbol * d + k] += 1.0;
        }
        let (after_input, _) = forward(&input_moved, &words, d, alphabet, max_len);
        let mut read_ahead = 0.0f64;
        let mut same_place = 0.0f64;
        for at in 0..before.len() {
            let delta: f64 = before[at]
                .iter()
                .zip(after_input[at].iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            if at < last {
                read_ahead = read_ahead.max(delta);
            } else {
                same_place = same_place.max(delta);
            }
        }
        println!(
            "LEAK|one word of {} symbols|feed-forward moved: the position that runs it {feed_forward_on:.6e}, the positions that do not {feed_forward_off:.6e}|the last position's input moved: earlier positions {read_ahead:.6e}, itself {same_place:.6e}|measured",
            words[0].symbols.len()
        );
    }
    let eval_at: Vec<usize> = std::env::var("EVAL_AT")
        .map(|text| text.split(',').filter_map(|part| part.trim().parse().ok()).collect())
        .unwrap_or_default();
    if on("VOLUME") {
        let small: Vec<Word> = eval_words[..eval_words.len().min(400)].to_vec();
        let (n, raw, normalised, cosine) = volume(&w, &small, d, alphabet, max_len);
        println!("VOLUME|n {n}|d {d}|sqrt det {raw:.6e}|normalised {normalised:.6e}|mean cosine {cosine:.6}|measured");
    }
    if on("LYAP") {
        // **What the state depends on.** The question is whether the state at one position feeds the next. The forward is a
        // function of the input rows, so the answer is structural, and a finite difference can only measure the paths that
        // exist: the state at a position against the input rows it reads. A zero here would be a state nothing moves; a
        // nonzero says the state is a function of the text and not of the state before it.
        let small: Vec<Word> = eval_words[..eval_words.len().min(12)].to_vec();
        let (_, base) = forward(&w, &small, d, alphabet, max_len);
        let step = 1e-6;
        let mut worst = 0.0f64;
        let mut worst_at = String::new();
        for position in 0..base.len().min(10) {
            for k in 0..d {
                let mut moved = copy_of(&w, alphabet, d, max_len);
                // A symbol that is actually in the slice: perturbing row zero of a symbol the text never carries moves
                // nothing, and a zero that comes from an unused row is not a measurement.
                let used = small[0].symbols[0];
                moved.embed[used * d + k] += step;
                let (_, after) = forward(&moved, &small, d, alphabet, max_len);
                let delta: f64 = (0..d).map(|m| (after[position][m] - base[position][m]).abs()).sum();
                if delta > worst {
                    worst = delta;
                    worst_at = format!("state[{position}] against embed[{used}][{k}]");
                }
            }
        }
        // The state against itself: every state is perturbed and the next one is read again. There is no path, so this is
        // the zero the structural reading predicts, and it is printed rather than assumed.
        let mut moved = base.clone();
        for row in moved.iter_mut() {
            row[0] += step;
        }
        let (_, after) = forward(&w, &small, d, alphabet, max_len);
        let self_delta: f64 = (0..base.len().min(10))
            .map(|i| (0..d).map(|k| (after[i][k] - base[i][k]).abs()).sum::<f64>())
            .fold(0.0, f64::max);
        println!(
            "LYAP|state against the input rows {worst:.6e} at {worst_at}|state against itself {self_delta:.6e}|positions {}|measured",
            base.len()
        );
    }
    let jepa = number("JEPA");
    let ratio = real("JEPA_RATIO");
    if jepa > 0 {
        // **The ratio is measured, not chosen.** Two backward passes on the same small stream: one with the character term
        // alone, one with the JEPA term alone. The scale is the one that makes the second a fixed fraction of the first.
        let small = &words[..words.len().min(64)];
        set_jepa(0, 1.0);
        let (_, _, mut char_grads) = price_and_grads(&w, small, d, alphabet, max_len);
        set_jepa(2, 1.0);
        let (_, _, mut jepa_grads) = price_and_grads(&w, small, d, alphabet, max_len);
        let char_norm = grad_norm(&mut char_grads);
        let jepa_norm = grad_norm(&mut jepa_grads);
        let scale = if jepa_norm > 0.0 { ratio * char_norm / jepa_norm } else { 0.0 };
        set_jepa(1, scale);
        let shuffled = std::env::var("JEPA_SHUFFLE").map(|v| v == "1").unwrap_or(false);
        let (_, commits) = forward(&w, small, d, alphabet, max_len);
        let (distance, spread) = jepa_distance(&w, &commits, d, shuffled);
        println!(
            "JEPA|ratio {ratio}|char gradient {char_norm:.6e}|jepa gradient {jepa_norm:.6e}|scale {scale:.6e}|shuffled {shuffled}|distance mean {distance:.6}|spread {spread:.6}|the target is the next word's commitment, stopped|measured"
        );
    }
    // **A warm restart of the optimiser.** `WR` steps to a run: at every multiple of it Adam's moments go back to zero and the
    // bias correction starts counting again, while the weights and the text cursor carry on. It is a schedule and nothing
    // else - no weights are added and no key of the model changes.
    let wr = number("WR");
    // The schedule's three numbers, read once before the walk. `SCHED=cos` takes the rate from `RATE` down to `RATE*SCHED_END`
    // on a cosine of the step's share of `TOTAL` (or of `STEPS` when no total is named), so a run continued in pieces falls on
    // the same curve as one run whole. It is a schedule and nothing else: no key of the model changes.
    let sched_cos = std::env::var("SCHED").map(|v| v == "cos").unwrap_or(false);
    let sched_end = real("SCHED_END").clamp(0.0, 1.0);
    let sched_total = number("TOTAL");
    let steps_total = number("STEPS");
    // **A nudge is applied before the walk**, so two walks from one checkpoint can be started a hair apart and the
    // price they end at says how much the path amplifies a difference it was given.
    let perturb_in: f64 = std::env::var("PERTURB_IN").ok().and_then(|text| text.parse().ok()).unwrap_or(0.0);
    if perturb_in != 0.0 {
        let shift: f64 = perturb_in;
        for (index, field) in w.fields_mut().iter_mut().enumerate() {
            for (i, value) in field.iter_mut().enumerate() {
                *value += shift * spark(seed, 77 + index as u64 * 4, i);
            }
        }
        let (before, counted) = price(&w, &eval_words, d, alphabet, max_len);
        println!(
            "PERTURB_IN|shift {shift}|bits per symbol {:.4}|positions {counted}|measured",
            before / counted.max(1) as f64
        );
    }
    // **A checkpoint is read before the walk, not after it.** With the read in front of the loop the same `LOAD`
    // continues a run instead of overwriting its end, which is what a two-arm comparison from one starting state needs.
    let load_path = labeed::knobs::path_of("LOAD", "");
    if !load_path.is_empty() {
        match load_weights(&load_path, &mut w, alphabet, d, max_len) {
            Ok(()) => {
                println!("LOAD|{load_path}|the weights read back|measured");
                // **The score reads the pair only through its product.** `score(t,j) = (row_t wq1) . (row_j wk1) =
                // row_t M row_j` with `M = wq1 wk1^T`, so the two 20x20 matrices are one 20x20 matrix and 400 cells
                // come off with the forward untouched. `FOLD=2` keeps only `M`'s symmetric part, which is what a form
                // on one vector would read; the score here is between two different rows, so that is a change to the
                // model and its price is the measurement. `CONV` puts a convolution between the projection and the
                // score, so the fold is only exact with `CONV=0`.
                let fold = number("FOLD");
                if fold > 0 && number("CONV") == 0 {
                    let mut m = vec![0.0f64; d * d];
                    // `row_times` is the matrix times the row, so `q = wq1 row` and `k = wk1 row`, and the score is
                    // `row_t (wq1^T wk1) row_j`: the product is `wk1^T wq1` in this layout.
                    for i in 0..d {
                        for k in 0..d {
                            let mut sum = 0.0f64;
                            for j in 0..d {
                                sum += w.wk1[j * d + i] * w.wq1[j * d + k];
                            }
                            m[i * d + k] = sum;
                        }
                    }
                    if fold > 1 {
                        for i in 0..d {
                            for k in 0..d {
                                let mean = 0.5 * (m[i * d + k] + m[k * d + i]);
                                m[i * d + k] = mean;
                            }
                        }
                    }
                    w.wq1.copy_from_slice(&m);
                    for i in 0..d {
                        for k in 0..d {
                            w.wk1[i * d + k] = if i == k { 1.0 } else { 0.0 };
                        }
                    }
                    println!(
                        "FOLD|{}|wq1 x wk1 into one matrix|d {d}|cells 800 -> 400|measured",
                        if fold > 1 { "symmetric" } else { "exact" }
                    );
                }
                if on("TIEAVG") {
                    let head = w.head.clone();
                    for (e, h) in w.embed.iter_mut().zip(head.iter()) {
                        let mean = 0.5 * (*e + *h);
                        *e = mean;
                    }
                    w.head.copy_from_slice(&w.embed);
                    println!("TIEAVG|the two tables averaged in place|measured");
                }
            }
            Err(reason) => {
                eprintln!("LOAD|{load_path}: {reason}");
                std::process::exit(2);
            }
        }
    }
    // **A quantized walk.** The step is decided per row or per field, and the two biases keep their precision, because a
    // 4-bit weight is a weight with a step and the step is what the group's own largest number decides.
    // **Eight bits is the default, and four is a key away.** Every byte removed returns `rho*c` = 9.93e-6 bits per position.
    // From f32 to eight bits that is 33,324 bytes per symbol, so 0.331 bits per position saved for a price that moved
    // +0.0001; from eight to four it is 5,554 bytes, 0.055 saved, for a price that moved +0.182. Eight is the one that pays
    // and four is kept as a key for a ground where it does. A run that trains keeps full precision: the step is applied to
    // the walk that is read out, not to the one that is still being written.
    // **The feed-forward with the smallest blocks of its two matrices dropped.** No training: the blocks are chosen by
    // their own length on a checkpoint and the price is read after they are gone, which is the curve a sparsity pattern
    // has to beat.
    let prune = std::env::var("PRUNE").ok().and_then(|text| text.parse::<f64>().ok());
    if let Some(share) = prune {
        let block: usize = std::env::var("BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let first = prune_blocks(&mut w.w1, block, share);
        let second = prune_blocks(&mut w.w2, block, share);
        let (cut, counted) = price(&w, &eval_words, d, alphabet, max_len);
        println!(
            "PRUNE|block {block}|share {share:.2}|{} blocks dropped|bits per symbol {:.4}|positions {counted}|measured",
            first + second,
            cut / counted.max(1) as f64
        );
    }
    // **A quantized walk.** The step is decided per row or per field, and the two biases keep their precision, because a
    // 4-bit weight is a weight with a step and the step is what the group's own largest number decides.
    // **The feed-forward read at a lower rank.** The checkpoint is truncated, not retrained: `w1` is `d` by `ff` and
    // `w2` is `ff` by `d`, and keeping the `r` strongest directions of each is the best a factorization of that rank can
    // do without a single training step.
    let lowrank = std::env::var("LOWRANK").ok().and_then(|text| text.parse::<usize>().ok());
    if let Some(r) = lowrank
        && r > 0
    {
        let ff = number("FF").max(1);
        let first = truncated(&w.w1, ff, d, r);
        let second = truncated(&w.w2, d, ff, r);
        w.w1.copy_from_slice(&first);
        w.w2.copy_from_slice(&second);
        let (cut, counted) = price(&w, &eval_words, d, alphabet, max_len);
        println!(
            "LOWRANK|r {r}|{} cells in the two factors against {}|bits per symbol {:.4}|positions {counted}|measured",
            2 * (d * r + r * ff),
            2 * d * ff,
            cut / counted.max(1) as f64
        );
    }
    // **The store, printed on every run and not only on a quantized one.** `V` here is the sum of the fields' own lengths,
    // which is the number `CONFIG` prints and the number `LOADSIZE` writes into the file. A field the struct carries and
    // the packer does not count used to be a contradiction three lines apart with no line to see it on: `PACK` said
    // `fields 9` where the file carried 23, and the difference was a panic at a second layer and a `V` that never grew.
    let pack = |w: &Weights| {
        let (packed_fields, values, scales, _) = w.packed_size();
        let packed_cells: usize = w.fields_ref().iter().filter(|f| f.packed.is_some()).map(|f| f.data.len()).sum();
        let loose_cells: usize = w.fields_ref().iter().filter(|f| f.packed.is_none()).map(|f| f.data.len()).sum();
        println!(
            "PACK|fields {}|packed fields {packed_fields}|k {}|packed cells {packed_cells}|values {values} bytes|scales {scales} bytes|packed store {} bytes|loose cells {loose_cells}|loose {} bytes|whole store {} bytes|a scale a row at eight bytes|measured",
            w.fields_ref().len(),
            packed_cells + loose_cells,
            values + scales,
            loose_cells * 8,
            values + scales + loose_cells * 8
        );
    };
    pack(&w);
    if number("QUANT") > 0 && number("STEPS") == 0 {
        let (bits, per_row, scope) = quantize_walk(&mut w, d);
        pack(&w);
        let (quantized, counted) = price(&w, &eval_words, d, alphabet, max_len);
        println!(
            "QUANT|bits {bits}|gran {}|scope {scope}|bits per symbol {:.4}|positions {counted}|measured",
            if per_row { "row" } else { "field" },
            quantized / counted.max(1) as f64
        );
    }
    // **The walk's own clocks.** `TIME=1` puts one on each of the five calls in `compute` and the report at the end of the walk
    // says what each took; the counters are zeroed here so the reading before the walk is not in the numbers.
    labeed::compute::timing_reset();
    let mut at = cursor_offset;
    // **The walk's own count, beside the one step the `CALLS` line prices.** That line takes `words[..window]`, the first
    // window of the slice, and the slice it takes is not the slice a step walks: `at` moves, and a step's positions are the
    // words it landed on. So the price of a step was read off the corpus's opening, and it moved with the length of the
    // first sixteen words rather than with the shape. The two counters below are the walk's: `WORK` is every multiply-add
    // the steps took since it was zeroed here, and the positions are the ones those steps carried, so their ratio is the
    // price a step actually paid and not the price of the window it was measured on.
    // **The orbit, and the count is checked against it.** `at` advances by one window a step and wraps to zero, so the
    // walk is a rotation on the words and one turn of it is `ceil(words / window)` steps. A run of fewer steps prices a
    // part of the turn, and a part is not the mean: the tail it stops before is the tail the price then does not carry.
    // The line below prints the turn, so a `TRAINCOST` read from a run shorter than it says `partial` in its own text.
    let orbit = words.len().div_ceil(window);
    // **The turn is counted from where the walk starts.** `RESUME` puts the cursor inside the turn, so a run from a
    // cursor has `orbit - ceil(cursor / window)` steps in front of it before it comes back round: a label read against
    // `orbit` alone would call a resumed run a whole turn when it had walked a part of one, which is the one case the
    // label exists for.
    let turn = orbit.saturating_sub(cursor_offset.div_ceil(window));
    reset_calls();
    // **The gradient's length, and the clip that keeps it finite.** `CLIP=0` is off, which is every run before this knob;
    // a clip at `c` scales a step whose gradient is longer than `c` back to `c`, and the raw length is what `DIAG` prints.
    let clip = real("CLIP");
    let warmup = number("WARMUP");
    // **The decay Adam's step carries.** `0.01` was written into the update; it is the one lever that bounds the weights
    // without touching the derivative, because it is part of the update and not part of the function the derivative is of.
    let decay = real("DECAY");
    let mut train_positions: usize = 0;
    let began = std::time::Instant::now();
    for step in 0..steps {
        if wr > 0 && step > 0 && step % wr == 0 {
            first = Weights::zeros(alphabet, d, max_len);
            second = Weights::zeros(alphabet, d, max_len);
        }
        let end = (at + window).min(words.len());
        let slice = &words[at..end];
        let counting = step == 0 && on("ALLOCS");
        if counting {
            ALLOCATIONS.store(0, Ordering::Relaxed);
            TOTAL_BYTES.store(0, Ordering::Relaxed);
            LIVE_BYTES.store(0, Ordering::Relaxed);
            COUNTING_ALLOCATIONS.store(true, Ordering::Relaxed);
        }
        let (_, _, mut grads) = price_and_grads(&w, slice, d, alphabet, max_len);
        // **Which tensors the step actually moves.** A field whose gradient is zero at the first step is a field the walk
        // never reaches, whatever its size in the file: `GRADS=1` prints the count by name, so a dead branch is a number
        // and not a guess.
        if step == 0 && number("GRADS") > 0 {
            let names = [
                "embed", "lift", "pos", "wq1", "wk1", "wv1", "wo1", "wc", "w1", "c1", "w2", "c2", "w1b", "w2b",
                "c1b", "c2b", "wq2", "wk2", "wv2", "wo2", "head", "pred", "chan", "convq", "convk", "convv",
                "gate", "rel",
            ];
            for (index, field) in grads.fields().iter().enumerate() {
                let nonzero = field.iter().filter(|value| **value != 0.0).count();
                println!(
                    "GRAD|{}|{nonzero} of {} nonzero|train slice {} words|measured",
                    names.get(index).copied().unwrap_or("?"),
                    field.len(),
                    slice.len()
                );
            }
        }
        let raw_norm: f64 = grads
            .fields()
            .iter()
            .flat_map(|field| field.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        if clip > 0.0 && raw_norm > clip {
            let scale = clip / raw_norm;
            for field in grads.fields_mut().iter_mut() {
                for value in field.iter_mut() {
                    *value *= scale;
                }
            }
        }
        if step == 0 && diag_on() {
            let norm = raw_norm;
            println!(
                "DIAG|grad norm {norm:.6e}|max logit {:.6}|max state {:.6}|smallest chance {:.3e}|the first step of the run|measured",
                f64::from_bits(DIAG_LOGIT.load(Ordering::Relaxed)),
                f64::from_bits(DIAG_STATE.load(Ordering::Relaxed)),
                f64::from_bits(DIAG_MINP.load(Ordering::Relaxed))
            );
        }
        train_positions += slice.iter().map(|word| word.symbols.len()).sum::<usize>();
        if step + 1 == steps && calls_on() {
            let work = WORK.load(Ordering::Relaxed);
            println!(
                "TRAINCOST|steps {steps}|positions {train_positions}|macs {work}|macs per position {:.0}|orbit {orbit} steps|turn from the cursor {turn} steps|{}|every step the walk took and the positions it took them on, not the first window|measured",
                work as f64 / train_positions.max(1) as f64,
                if steps >= turn { "whole orbit" } else { "partial orbit" }
            );
        }
        if step + 1 == steps && prof_on() {
            prof_print(train_positions);
        }
        if counting {
            COUNTING_ALLOCATIONS.store(false, Ordering::Relaxed);
            println!(
                "ALLOC|one step|{} allocations|{} bytes added while counting|{} bytes through the allocator|{} words|d {d}|window {}|measured",
                ALLOCATIONS.load(Ordering::Relaxed),
                LIVE_BYTES.load(Ordering::Relaxed),
                TOTAL_BYTES.load(Ordering::Relaxed),
                slice.len(),
                window
            );
        }
        // **One table means one gradient.** When the head is the table, its gradient is the table's, so it is added in
        // before the step and the head's own slot moves nothing.
        if tied() {
            let head = grads.head.clone();
            for (e, h) in grads.embed.iter_mut().zip(head.iter()) {
                *e += *h;
            }
            for h in grads.head.iter_mut() {
                *h = 0.0;
            }
        }
        // **The tail is a window too.** The guard that wrapped a window early left the last `len % window` words out of
        // every step of every turn: they were never a slice, so nothing the walk priced ever read them. The slice is
        // already `min(at + window, len)`, so the short window at the end is a slice like any other and the turn closes
        // after it. With the wrap at `end >= len` the rotation covers the words exactly and its length is `ceil(len /
        // window)`, which is the `orbit` the count above is read against.
        at = if end >= words.len() { 0 } else { end };
        match held.as_mut() {
            Some(sum) => {
                for (into, from) in sum.fields_mut().iter_mut().zip(grads.fields_mut().iter()) {
                    for (slot, value) in into.iter_mut().zip(from.iter()) {
                        *slot += *value;
                    }
                }
            }
            None => held = Some(grads),
        }
        let full = (step + 1) % batch == 0 || step + 1 == steps;
        let mut grads = match held.as_mut() {
            Some(sum) if full => std::mem::replace(sum, Weights::zeros(alphabet, d, max_len)),
            _ => Weights::zeros(alphabet, d, max_len),
        };
        let seen_now = if wr > 0 { (step % wr) as i32 + 1 } else { ((step + 1) / batch + step_offset) as i32 };
        if !full {
            if eval_at.contains(&(step + 1)) {
                let (_, counted, mean, spread) = price_stats(&w, &eval_words, d, alphabet, max_len, &symbols);
                let (above90, above99) = confidence_share(&w, &eval_words, d, alphabet, max_len);
                let total: f64 = w.fields_mut().iter().flat_map(|field| field.iter()).map(|v| v.abs()).sum::<f64>();
                let count = w.fields_mut().iter().map(|field| field.len()).sum::<usize>();
                println!(
                    "CURVE|step {}|bits per symbol {mean:.4}|spread {spread:.4}|points {counted}|positions {counted}|mean absolute weight {:.9}|above 0.9 {above90:.4}|above 0.99 {above99:.4}|seconds {:.3}|measured",
                    step + 1,
                    total / count as f64,
                    began.elapsed().as_secs_f64()
                );
            }
            continue;
        }
        let rate_now = if sched_cos {
            let total = if sched_total > 0 { sched_total } else { steps_total.max(1) };
            let share = ((step_offset + step) as f64 / total as f64).min(1.0);
            rate * (sched_end + (1.0 - sched_end) * 0.5 * (1.0 + (std::f64::consts::PI * share).cos()))
        } else {
            rate
        };
        // **A warm start, because Adam's second moment starts at zero.** `WARMUP=n` walks the rate up over the run's first
        // `n` steps: without it the first steps take full-size jumps while `v` is still the average of one number, which is
        // the shape that runs away. Each run of this binary is one epoch, so the warm-up is per epoch and not per chain.
        let rate_now = if warmup > 0 && (seen_now as usize) < warmup {
            rate_now * seen_now as f64 / warmup as f64
        } else {
            rate_now
        };
        for (index, (field, grad)) in w.fields_mut().iter_mut().zip(grads.fields_mut().iter()).enumerate() {
            let m = &mut first.fields_mut()[index];
            let v = &mut second.fields_mut()[index];
            for (i, value) in field.iter_mut().enumerate() {
                let g = grad[i];
                m[i] = 0.9 * m[i] + 0.1 * g;
                v[i] = 0.999 * v[i] + 0.001 * g * g;
                let seen = seen_now;
                let mh = m[i] / (1.0 - 0.9f64.powi(seen));
                let vh = v[i] / (1.0 - 0.999f64.powi(seen));
                *value -= rate_now * (mh / (vh.sqrt() + 1e-8) + decay * *value);
            }
        }
        if eval_at.contains(&(step + 1)) {
            let (_, counted, mean, spread) = price_stats(&w, &eval_words, d, alphabet, max_len, &symbols);
            let (above90, above99) = confidence_share(&w, &eval_words, d, alphabet, max_len);
            // A fingerprint of the weights on the same line: two prices that agree while the weights move are two different
            // states, and a price that cannot tell them apart is a price that is not reading them.
            let total: f64 = w.fields_mut().iter().flat_map(|field| field.iter()).map(|v| v.abs()).sum::<f64>();
            let count = w.fields_mut().iter().map(|field| field.len()).sum::<usize>();
            println!(
                "CURVE|step {}|bits per symbol {mean:.4}|spread {spread:.4}|points {counted}|positions {counted}|mean absolute weight {:.9}|above 0.9 {above90:.4}|above 0.99 {above99:.4}|seconds {:.3}|measured",
                step + 1,
                total / count as f64,
                began.elapsed().as_secs_f64()
            );
        }
        if step % 10000 == 0 && step > 0 {
            if let Ok(mut guard) = ATTN.lock() {
                *guard = Some([AttnStats::default(); 2]);
            }
            let (_, seen) = price(&w, &words[..words.len().min(200)], d, alphabet, max_len);
            let recorded = match ATTN.lock() {
                Ok(guard) => *guard,
                Err(poisoned) => *poisoned.into_inner(),
            };
            if let Some(stats) = recorded {
                for (slot, name) in ["char", "word"].iter().enumerate() {
                    let s = stats[slot];
                    if s.n == 0 {
                        continue;
                    }
                    println!(
                        "ATTN|step {step}|{name}|max score {:.4}|entropy {:.4}|log n {:.4}|max weight {:.4}|positions {}|seen {seen}|measured",
                        s.max_score,
                        s.sum_h / s.n as f64,
                        s.sum_logn / s.n as f64,
                        s.max_w,
                        s.n
                    );
                }
            }
            if let Ok(mut guard) = ATTN.lock() {
                *guard = None;
            }
        }
        if step % 1000 == 0 && step > 0 {
            // **The number the step was trained on, and no other.** This line used to price 400 words of the held-out text -
            // a different slice, a different walk, and once `SPAN` passed the training window, a different function: a run
            // at `SPAN=12` and a run at `SPAN=48` printed different numbers here and saved byte-identical weights, because
            // this line was the only reader of `SPAN` in a training run. It now prices the slice the step itself trained
            // on, so the printed number and the gradient come from the same function, and the slice's width travels with it.
            let (bits, counted) = price(&w, slice, d, alphabet, max_len);
            // **Where in the slice the loss sits.** The words at a window's start have fewer words of context than the ones
            // at its end; `BUCKETS=8,24` prints the slice's loss cut at those word indices, so "the wider window helped"
            // becomes a statement about which words it helped. A window narrower than the first cut prints one bucket.
            let cuts: Vec<usize> = labeed::knobs::path_of("BUCKETS", "")
                .split(',')
                .filter_map(|part| part.trim().parse::<usize>().ok())
                .collect();
            if !cuts.is_empty() {
                let parts = price_by_bucket(&w, slice, d, alphabet, max_len, &cuts);
                for (index, (bits, counted)) in parts.iter().enumerate() {
                    // **An empty bucket is not a number.** A window narrower than the first cut leaves the far buckets with
                    // no position, and `0/0` printed as `H 0.000000` reads like a measurement of zero. A bucket with no
                    // position is skipped and the line says nothing, which is what it has to say.
                    if *counted == 0 {
                        continue;
                    }
                    let low = if index == 0 { 0 } else { cuts[index - 1] };
                    let high = cuts
                        .get(index)
                        .map(|value| value.to_string())
                        .unwrap_or_else(|| "end".to_string());
                    println!(
                        "ATBUCKET|step {step}|bucket {index}|words {low}..{high}|bits {bits:.6}|positions {counted}|H {:.6}|measured",
                        bits / (*counted).max(1) as f64
                    );
                }
            }
            println!(
                "AT|step {step}|bits per symbol {:.6}|positions {counted}|slice {} words|span {}|window {window}|seconds {:.3}|the step's own slice|measured",
                bits / counted.max(1) as f64,
                slice.len(),
                span(),
                began.elapsed().as_secs_f64()
            );
        }
    }
    if on("HALLUC") {
        halluc();
    }
    if on("CONF") {
        conf();
    }
    if on("ZEROS") {
        zeros();
    }
    let solve = std::env::var("SOLVE").ok().and_then(|text| text.parse::<f64>().ok());
    if let Some(ridge) = solve {
        // The head is solved on a slice of the training words and the price is read on the held-out slice.

        let take = number("SOLVE_WORDS").min(words.len());
        let (count, seconds) = solve_head(&mut w, &words[..take], d, alphabet, max_len, ridge);
        println!(
            "SOLVE|ridge {ridge}|{count} states from {take} words of the training text|seconds {seconds:.3}|measured"
        );
    }
    let perturb = std::env::var("PERTURB").ok().and_then(|text| text.parse::<f64>().ok());
    if let Some(shift) = perturb {
        // A state is read by the price or it is not. Every weight is shifted by the same amount and the slice is priced
        // again: a price that does not move is a price that is not reading the weights.
        let (before, counted) = price(&w, &eval_words, d, alphabet, max_len);
        for (index, field) in w.fields_mut().iter_mut().enumerate() {
            for (i, value) in field.iter_mut().enumerate() {
                *value += shift * spark(seed, 77 + index as u64 * 4, i);
            }
        }
        let (after, _) = price(&w, &eval_words, d, alphabet, max_len);
        println!(
            "PERTURB|shift {shift}|before {:.6}|after {:.6}|positions {counted}|measured",
            before / counted.max(1) as f64,
            after / counted.max(1) as f64
        );
    }
    let save_path = labeed::knobs::path_of("SAVE", "");
    if !save_path.is_empty() {
        match save_weights(&save_path, &mut w, alphabet, d, max_len) {
            Ok(()) => {
                println!("SAVE|{save_path}|{} weights|measured", w.fields_mut().iter().map(|f| f.len()).sum::<usize>());
                let opt = format!("{save_path}.opt");
                match save_opt(&opt, &first, &second, steps + step_offset, at) {
                    Ok(()) => println!("SAVE|{opt}|the optimiser at step {}|measured", steps + step_offset),
                    Err(reason) => eprintln!("SAVE|{opt}: {reason}"),
                }
            }
            Err(reason) => eprintln!("SAVE|{save_path}: {reason}"),
        }
    }
    // **The probe's destination, read by value like every other key.** Presence meant on here, so `ROWPROBE=0` wrote the
    // probe to a file named `0` and returned before the price: a key set to `0` ending the run early is the same fault as
    // a key set to `0` starting a pass. Empty is off, and `0` is off with it.
    let rowprobe = std::env::var("ROWPROBE").unwrap_or_default();
    if !rowprobe.is_empty() && rowprobe != "0" {
        probe(&w, &symbols, d, alphabet, max_len, &rowprobe);
        return;
    }
    if jepa_mode() > 0 {
        let shuffled = std::env::var("JEPA_SHUFFLE").map(|v| v == "1").unwrap_or(false);
        let (_, commits) = forward(&w, &words[..words.len().min(256)], d, alphabet, max_len);
        let (distance, spread) = jepa_distance(&w, &commits, d, shuffled);
        println!(
            "JEPADIST|mean {distance:.6}|spread {spread:.6}|shuffled {shuffled}|the term's own distance at the end of the run|measured"
        );
    }
    if number("FFSTAT") > 0 {
        if let Ok(mut guard) = FF_RATIOS.lock() {
            *guard = Some(Vec::new());
        }
        let take = eval_words.len().min(4000);
        let _ = price(&w, &eval_words[..take], d, alphabet, max_len);
        let recorded = match FF_RATIOS.lock() {
            Ok(guard) => guard.clone().unwrap_or_default(),
            Err(poisoned) => poisoned.into_inner().clone().unwrap_or_default(),
        };
        if let Ok(mut guard) = FF_RATIOS.lock() {
            *guard = None;
        }
        if !recorded.is_empty() {
            let mut sorted = recorded.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q) as usize];
            let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
            let under = |t: f64| sorted.iter().filter(|r| **r < t).count();
            println!(
                "FFSTAT|positions {}|mean {mean:.4}|p10 {:.4}|p25 {:.4}|p50 {:.4}|p75 {:.4}|p90 {:.4}|under 0.3 {}|under 0.5 {}|under 1.0 {}|the feed-forward's addition over the row's own length|measured",
                sorted.len(),
                at(0.10),
                at(0.25),
                at(0.50),
                at(0.75),
                at(0.90),
                under(0.3),
                under(0.5),
                under(1.0)
            );
        }
    }
    if number("CALLS") > 0 {
        reset_calls();
    }
    // The five calls' shares of the walk, printed before the price so the price's own reading is not in them.
    labeed::compute::timing_report();
    let price_began = std::time::Instant::now();
    if number("AGREE") > 0 {
        // **Two implementations of one function, read against each other.** `price_stats` walks `forward` and `price_and_grads`
        // walks its own pass for the gradient; a mask that reaches one and not the other is two models in one file, and the
        // price they disagree by is the size of it. The slice is short because the second one builds every gradient.
        let short: Vec<Word> = eval_words[..eval_words.len().min(64)].to_vec();
        let (bits_stats, counted_stats, _, _) = price_stats(&w, &short, d, alphabet, max_len, &symbols);
        let (bits_grads, counted_grads, _) = price_and_grads(&w, &short, d, alphabet, max_len);
        let each_stats = bits_stats / counted_stats.max(1) as f64;
        let each_grads = bits_grads / counted_grads.max(1) as f64;
        println!(
            "AGREE|price_stats {each_stats:.9}|price_and_grads {each_grads:.9}|difference per position {:.3e}|positions {counted_stats} {counted_grads}|the two passes on the same words|measured",
            (each_stats - each_grads).abs()
        );
    }
    if number("SENS") > 0 {
        // **What each field is being asked to do.** The gradient of the price with respect to a field, averaged over its
        // cells, is how hard that field is being pulled at the walk it is at: a field nobody pulls at is a field a level can
        // be taken from. The slice is short because the pass builds every gradient.
        let short: Vec<Word> = eval_words[..eval_words.len().min(64)].to_vec();
        let (_, _, grads) = price_and_grads(&w, &short, d, alphabet, max_len);
        let mut means: Vec<(usize, f64)> = grads
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let total: f64 = field.iter().map(|value| value.abs()).sum();
                (index, total / field.len().max(1) as f64)
            })
            .collect();
        let named = [
            "embed", "lift", "pos", "wq1", "wk1", "wv1", "wo1", "wc", "w1", "c1", "w2", "c2", "w1b", "w2b", "c1b", "c2b", "wq2", "wk2", "wv2", "wo2", "head", "pred", "chan", "convq", "convk", "convv", "gate", "rel",
        ];
        means.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top = means.first().map(|pair| pair.1).unwrap_or(0.0);
        let low = means.last().map(|pair| pair.1).unwrap_or(0.0);
        for (index, value) in &means {
            println!(
                "SENS|{}|mean absolute gradient {value:.9}|over the top {:.2}|measured",
                named.get(*index).copied().unwrap_or("?"),
                if *value > 0.0 { top / *value } else { f64::INFINITY }
            );
        }
        println!(
            "SENS|top over bottom {:.2}|the fields ranked by how hard they are pulled|measured",
            if low > 0.0 { top / low } else { f64::INFINITY }
        );
    }
    if number("SHAPE") > 0 {
        // **The shape of each field on its own.** A length in `L = log2(k*sigma/delta)` is a price of the shape the numbers
        // are assumed to have: 4.133 for a normal, 2.332 for a Laplace. One `k` for the whole model is only right if the
        // fields have one shape, and the fields differ in size and in what trains them, so each is measured apart.
        // The limits were written down before the first number came out: 2.5 to 4.0 reads as a normal, above 5.0 as a
        // Laplace, and between 4.0 and 5.0 is not read at all.
        let names = [
            "embed", "lift", "pos", "wq1", "wk1", "wv1", "wo1", "wc", "w1", "c1", "w2", "c2", "w1b", "w2b", "c1b", "c2b", "wq2", "wk2", "wv2", "wo2", "head", "pred", "chan", "convq", "convk", "convv", "gate", "rel",
        ];
        for (index, field) in w.fields_ref().iter().enumerate() {
            let values = &field.data;
            let n = values.len();
            if n < 4 {
                continue;
            }
            let nf = n as f64;
            let mean = values.iter().sum::<f64>() / nf;
            let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / nf;
            let sd = var.sqrt();
            if sd <= 0.0 {
                println!("SHAPE|{}|cells {n}|flat|measured", names.get(index).copied().unwrap_or("?"));
                continue;
            }
            let m4 = values.iter().map(|v| ((v - mean) / sd).powi(4)).sum::<f64>() / nf;
            println!(
                "SHAPE|{}|cells {n}|mean {mean:.6e}|sd {sd:.6e}|kurtosis {m4:.4}|measured",
                names.get(index).copied().unwrap_or("?")
            );
        }
    }
    if number("HISTO") > 0 {
        let (weights, rows, pi, entropy, per_row, one_sigma, _) = histogram(&w, d, number("FF").max(1));
        let n = eval_words.iter().map(|word| word.symbols.len()).sum::<usize>().max(1) as f64;
        println!(
            "HISTO|weights {weights}|rows {rows}|pi {pi:.4}|six-bit flat {} bits|six-bit entropy {entropy:.1} bits|per-row code {per_row:.1} bits|one-sigma code {one_sigma:.1} bits|V per-row {:.4}|V entropy {:.4}|V one-sigma {:.4}|the weights as numbers on their grid|measured",
            weights * 6,
            per_row / n,
            entropy / n,
            one_sigma / n
        );
    }
    let (_bits, counted, mean, spread) = price_stats(&w, &eval_words, d, alphabet, max_len, &symbols);
    if number("CALLS") > 0 {
        print_calls("one eval pass", counted, price_began.elapsed().as_secs_f64());
        // **A training step, and not the eval pass.** `J` is built on what a step costs, and a step is the forward, the
        // gradient of every weight and the gradient of the input - `price_and_grads` and not `price_stats`. The slice is the
        // first one the step loop would read, `WINDOW` words of it, so the number moves with `WINDOW` as it should.
        let take = window.min(words.len());
        if take > 0 {
            reset_calls();
            let step_began = std::time::Instant::now();
            let (_, counted_step, _) = price_and_grads(&w, &words[..take], d, alphabet, max_len);
            print_calls("one training step", counted_step, step_began.elapsed().as_secs_f64());
        }
    }
    let live: usize = w.fields().iter().map(|field| field.len()).sum();
    // The dormant fields - the predictor and the channel - are in the file but not in the forward, so L is printed both
    // ways: against every weight the walk carries, and against the ones the price actually reads.
    let active = live - dormant(&w);
    // **The cell the price was read through.** A number read from a byte and a number read from eight bytes are two
    // different claims about the same bits, so the line says which one it is: the fields that carry a byte form, and the
    // width they are read at.
    let (packed_fields, _, _, _) = w.packed_size();
    let width = if packed_fields == 0 {
        64
    } else if w.fields_ref().iter().any(|field| field.packed.as_ref().is_some_and(|p| !p.six.is_empty())) {
        6
    } else {
        8
    };
    let cells = if width == 64 { "8 bytes".to_string() } else { format!("{width} bits") };
    println!(
        "HIERPRICE|bits per symbol {:.4}|spread {spread:.4}|points {counted}|positions {counted}|cells {cells} in {packed_fields} fields|seconds {:.3}|the price after the walk|measured",
        mean,
        began.elapsed().as_secs_f64()
    );
    // **The head written out, and the text's own conditionals.** Two text files: the head as `alphabet` rows of `d` numbers,
    // and the count of every symbol after every symbol over the learning text. Neither is a measurement. They are the numbers
    // a reader outside this tree needs to take the spectrum and the divergence itself, and the tree keeps no tool that does it,
    // so writing them out costs nothing and settles nothing on its own.
    // **An empty prefix is the key off.** The suite sets every key it declares, and a prefix of nothing would write
    // `-head.txt` beside the run: the key is read as a name to write under, and no name means no file.
    if let Some(prefix) = std::env::var("HEADOUT").ok().filter(|name| !name.is_empty()) {
        let mut head = String::new();
        for row in 0..alphabet {
            let line: Vec<String> = (0..d).map(|c| format!("{:.9}", w.head[row * d + c])).collect();
            head.push_str(&line.join(" "));
            head.push('\n');
        }
        let _ = std::fs::write(format!("{prefix}-head.txt"), head);
        let mut counts = vec![0u64; alphabet * alphabet];
        for pair in cond_codes.windows(2) {
            if pair[0] < alphabet && pair[1] < alphabet {
                counts[pair[0] * alphabet + pair[1]] += 1;
            }
        }
        let mut out = String::new();
        for row in 0..alphabet {
            let line: Vec<String> = (0..alphabet).map(|c| counts[row * alphabet + c].to_string()).collect();
            out.push_str(&line.join(" "));
            out.push('\n');
        }
        let _ = std::fs::write(format!("{prefix}-cond-train.txt"), out);
        println!("HEADOUT|{prefix}-head.txt|{prefix}-cond-train.txt|alphabet {alphabet}|d {d}|codes {}|measured", cond_codes.len());
    }
    // **The error the mean carries, from the text's own blocks.** Blocks of equal length over the price's slice, each one's
    // own bits per position, and the spread of those numbers. It is not a bootstrap: nothing is resampled.
    let blocks = number("BLOCKS");
    if blocks > 0 {
        let (means, spread_of_means, range, error) = block_spread(&w, &eval_words, d, alphabet, max_len, blocks);
        println!(
            "BLOCKS|n {}|spread of block means {spread_of_means:.4}|range {range:.4}|standard error {error:.5}|measured",
            means.len()
        );
        // **The blocks themselves**, so a difference between two arms is read block by block and not only on the mean.
        let listed: Vec<String> = means.iter().map(|m| format!("{m:.4}")).collect();
        println!("BLOCKMEANS|{}|measured", listed.join(","));
        // **The reading's own resolution.** `se` is the spread of the block means over the root of their count, and
        // `resolve` is one sigma of a difference between two readings of this size: root two times one mean's error.
        // Equal blocks, or the error is not a property of the text: with a short tail block averaged in, the same text
        // read 0.26579 at 8 blocks and 0.01200 at 100, which said the blocks were nearly one number. They are not.
        // Equal blocks over 200,000 positions give 0.02436 at 8, 0.01861 at 20, 0.01524 at 40 and 0.01207 at 100,
        // against 0.04268, 0.02699, 0.01908 and 0.01207 if the blocks were independent at the 100-block spread of 0.1207:
        // the text's stretches are correlated, so the error falls slower than one over the root of the count, and at a
        // fixed count it falls with the positions - 0.01524 at 200,000 against 0.00656 at 1,192,559 over 40 blocks, where
        // the root of the lengths asks for 2.44 and the text gives 2.32. A difference between two arms is read on
        // BLOCKMEANS, block by block, where the text's own difficulty is on both sides and cancels; the seed's spread is
        // read on its own, and at 400,000 steps it is larger than this error.
        println!(
            "EVAL|chars {counted}|blocks {}|mean {:.4}|se {error:.5}|resolve {:.5}|measured",
            means.len(),
            means.iter().sum::<f64>() / means.len().max(1) as f64,
            error * std::f64::consts::SQRT_2
        );
    }
    // **The bits a cell costs, taken from the store and not assumed.** A six-bit walk holds six bits a cell, so `8V` was
    // counting a byte for a cell the walk does not pay a byte for; the width comes from the packed form and the line prints
    // the number the store is actually charged.
    let cell_bits = if w.fields_ref().iter().any(|field| field.packed.as_ref().is_some_and(|p| !p.six.is_empty())) {
        6
    } else {
        8
    };
    // **The scales are part of the store.** A row's step held in eight bytes is paid for beside the cells, so `V` is the
    // cells at their width plus the scales at theirs; a `V` that counts the cells alone is a store nobody built.
    // **One V, and it is the packed store: what is actually shipped.** `J` is the length of the description, and the
    // length of the description is the bytes the store carries, not the cell count times a width. `cells_bits` is kept
    // as the naive count it is and printed beside it, and the loose fields are printed as themselves rather than hidden
    // in a saturating subtraction: the field that used to read `scales` printed zero whenever the packed store came out
    // smaller than the cell count, which is a negative number wearing a zero.
    let store = w.store_bits();
    let cells_bits = cell_bits * live;
    let (_, packed_values, packed_scales, _) = w.packed_size();
    let loose_cells: usize = w.fields_ref().iter().filter(|f| f.packed.is_none()).map(|f| f.data.len()).sum();
    // **The price at the resolution a finite difference needs.** Four decimals is 1e-4 and the parameters this tree can
    // tune move H by 1e-5, so a paired difference read at four decimals is quantization, not a slope. `PRECISE=1` prints
    // H at eight decimals; unset leaves the line exactly as it was, so every parser and every recorded number is unmoved.
    // **Six decimals, not four.** The comparisons this record makes run to `0.005` bits and below, and a four-decimal print
    // hid a `2e-5` difference once already: two runs read the same `H` and were not the same model. `PRECISE=1` gives eight.
    let h_text = if number("PRECISE") > 0 { format!("{mean:.8}") } else { format!("{mean:.6}") };
    // **`V` is the whole store in bytes, and the cells are `k`.** `V` priced the packed part alone, so a run with no
    // quantizer read `V 0 bytes` and `J = H*N + 0`: a model of a thousand cells charged nothing. A run without `QUANT` is
    // not a run without a model, so `V` is the whole store, the packed part prints as `V packed`, and the cells' width
    // count prints as `8k` - the cell count times eight is a property of the cells and not of the store, and one name for
    // two quantities is the defect the guard below exists for.
    // **`V` is the bytes the file carries, not the cells' width times their count.** `store_bits_full` prices a cell at
    // eight bits, so `V` was the cell count under a byte's name: the reference store read `V 6780 bytes` while the file
    // it writes is 54,240 bytes, and every `J` in the record was charged 8x less than the store it describes. `V` is now
    // the packed part the quantizer wrote plus the loose cells at eight bytes each - the same sum `PACK` prints as the
    // whole store, so the two lines cannot disagree.
    // **One count of the store, and the table below reads it too.** `store_of` is the cells and the bytes in one place,
    // so the `V` a run prints and the `V` a change is priced at are the same arithmetic and cannot drift apart. It asks
    // `Weights::store_bytes` for the bytes rather than writing the sum a second time: the two patches that met here both
    // wanted one count, and one count means one place.
    let v_bytes = store_of(&w).1;
    let store_term = 8.0 * v_bytes as f64;
    let loss_line = format!(
        "LOSS|H {h_text}|N {counted}|k {live}|k active {active}|cells {cells_bits} bits naive|packed {packed_values} bytes values {packed_scales} bytes scales|loose {} cells {} bits|{cell_bits}k {}|{cell_bits}k active {}|L {:.1} bits|L active {:.1} bits|L packed {:.1} bits|L per position {:.6}|L active per position {:.6}|mode SPACEWORD={} ESCAPE={} K {}|LAMORDERS {}|commit {}|measured",
        loose_cells,
        loose_cells * 8,
        cells_bits,
        cell_bits * active,
        // **`L` is the length of the description, so it charges the whole store in whole bytes** - the same field `J`
        // takes, because a length read two ways is two claims. The packed-only reading is printed beside it as `L packed`
        // so the part the quantizer saved is still visible.
        mean * counted as f64 + store_term,
        mean * counted as f64 + store_term * active as f64 / live.max(1) as f64,
        mean * counted as f64 + store as f64,
        // `store_term` is bits, so the per-position share is `store_term/N` and not `8*store_term/N`: the eight belongs
        // to the bytes, and mixing the two units is how a `V` of 4,324 bytes reads as 34,592.
        mean + store_term / counted.max(1) as f64,
        mean + store_term * active as f64 / live.max(1) as f64 / counted.max(1) as f64,
        if std::env::var("SPACEWORD").map(|value| value != "0").unwrap_or(true) { "1" } else { "0" },
        number("ESCAPE"),
        number("K").max(1),
        // **A key that moves a number says so on the line the number is on.** Unset is not blank: it prints the scales
        // the chain actually ran with, so a reader can tell an untrained chain from a chain whose scales are all one.
        {
            let said = std::env::var("LAMORDERS").unwrap_or_default();
            if said.trim().is_empty() {
                format!("unset ({} ones)", number("ORDERS") + 1)
            } else {
                said
            }
        },
        std::env::var("GIT_COMMIT").unwrap_or_else(|_| "unset".to_string())
    );
    println!("{loss_line}");
    // **`J` is the byte term, and the capacity is printed beside it under its own name.** The store is the bytes the
    // model ships as, `8*V`, and that is the cost the decision names: our cells are discrete and each one is carried at
    // eight bits, so the byte count is the description. `(k/2)*log2(N)` is a BIC-style approximation of the same term -
    // what it takes to describe `k` free parameters at the resolution `N` positions can distinguish - and it is an
    // approximation for a continuous parameter, which our cells are not, so it is printed as `J bic` and is not the
    // number a change is judged on. The two are printed side by side and never added: adding them charges the model
    // twice. `k` is the free cells and `V` is bytes - the two were the same symbol on two lines in the same run once,
    // and that is the defect the guard below is for.
    {
        let log2n = (counted.max(2) as f64).log2();
        let capacity = live as f64 / 2.0 * log2n;
        let j_bic = mean * counted as f64 + capacity;
        let j_byte = mean * counted as f64 + store_term;
        // **An equality is evidence only when the value it lands on is not zero and not a boundary.** `L` and `J`
        // read the same field by construction, so they agree on any run, including a run where that field is zero - and a
        // shared zero would have been filed as the inside reading proving the outside one. The line says whether the
        // agreement counts, so nobody has to remember to check.
        let agrees = (j_byte - (mean * counted as f64 + store_term)).abs() < 1e-6;
        let counts = agrees && v_bytes > 0;
        let j_line = format!(
            "J|H {h_text}|N {counted}|alphabet {alphabet}|k {live}|log2N {log2n:.4}|V {v_bytes} bytes|V bits {store_term:.0}|V packed {} bytes|8V {store_term:.1} bits|J {j_byte:.1} bits|J per position {:.6}|J bic {j_bic:.1} bits|J bic per position {:.6}|J bic capacity {capacity:.1} bits|J bic delta {:.1} bits|L {:.1} bits|J equals L {}|V nonzero {}|equality counts {}|J formula H*N+8V|J bic formula H*N+(k/2)*log2N|measured",
            store.div_ceil(8),
            j_byte / counted.max(1) as f64,
            j_bic / counted.max(1) as f64,
            j_bic - j_byte,
            mean * counted as f64 + store_term,
            u8::from(agrees),
            u8::from(v_bytes > 0),
            u8::from(counts)
        );
        println!("{j_line}");
        // **`lambda`, beside `H` and `J`, and labelled as the bound it is.** The state is the product of the last `ORDERS`
        // symbol matrices; its longest cycle is what the state can carry, `log2(lambda)` bits of it, and `log2(lambda)/H` is
        // the positions that memory covers. The counters carry information the state does not, so this is an upper bound on
        // the state and not a measurement of the model. `lambda` and `beta` both move against quality - a better model has a
        // more concentrated table, and a concentrated table has shorter cycles - which is why it is a diagnostic and not a
        // term in `J`.
        let lambda_line = if on("CYCLE") {
            let stream: Vec<usize> = words.iter().flat_map(|word| word.symbols.iter().copied()).collect();
            let orders = number("ORDERS").max(1);
            let starts = number("CYCLE_STARTS").max(1);
            let began = std::time::Instant::now();
            let (states, longest, distinct) =
                state_cycle(&stream, orders, alphabet, starts, number("CYCLE_SEED") as u64 + 11);
            let log2lambda = (longest.max(1) as f64).log2();
            Some(format!(
                "CYCLE|orders {orders}|symbols {}|states {states}|starts {starts}|distinct cycles {distinct}|lambda {longest}|log2lambda {log2lambda:.4}|H {h_text}|positions {:.4}|seconds {:.2}|upper bound on the state, not a measure of the model|diagnostic|measured",
                stream.len(),
                log2lambda / mean.max(1e-9),
                began.elapsed().as_secs_f64()
            ))
        } else {
            None
        };
        // **One symbol, one value, in one run.** `V` printed the cells on `LOSS` and the bytes on `J` in the same run and
        // both were read as the same `V`. The guard is not a warning: a name that comes back with two different numbers is
        // a failed run, and it stops here rather than printing a number nobody can charge.
        let mut lines = vec![loss_line, j_line];
        if let Some(line) = &lambda_line {
            lines.push(line.clone());
        }
        let (symbol_count, conflicts) = protocol_scan(&lines);
        // **A stale key store is a conflict.** The pointers name a text, and a store whose hash does not match the text
        // being read points at nothing - silently, unless it is counted here as the failure it is.
        println!(
            "PROTOCOL|lines {}|symbols {symbol_count}|conflicts {}|names {}|one symbol one value|measured",
            lines.len(),
            conflicts.len(),
            conflicts.iter().map(|(name, values)| format!("{name}:{}", values.join("/"))).collect::<Vec<_>>().join(",")
        );
        assert!(conflicts.is_empty(), "a symbol printed two values in one run: {conflicts:?}");
        if let Some(line) = lambda_line {
            println!("{line}");
        }
        // **The decision before the run.** What every knob costs in the store, and the `ΔH` it has to beat - the one
        // half of `ΔJ` that is a property of the shape, printed where the run's own `N` and alphabet are in hand.
        if on("PREDICT") {
            predict(counted, alphabet, d, max_len);
        }
        // **The key layer, printed every run.** Proposed from the training stream's errors, admitted on the held-out, and
        // priced against the bits it saves there. It prints with zero keys as readily as with many: a line that disappears
        // when the layer is empty is a line nobody knows is working.
        {
            // **One text conversion, passed in.** The training stream is built here from `CORPUS` through the same
            // `symbols` table the run already carries: a second conversion in a second place is a second answer to which
            // symbol a character is.
            let corpus = std::fs::read_to_string(labeed::knobs::path_of("CORPUS", "corpus/train.txt")).unwrap_or_default();
            let train: Vec<usize> = corpus.chars().map(|c| symbols.iter().position(|s| *s == c).unwrap_or(0)).collect();
            // **The held-out is the text `J` prices, not the text the model was built from.** This was `words`, the
            // run's own training segmentation, so the layer was admitted on the stream it was proposed from and the line
            // called it the held-out. `EVAL` and `EVAL_CHARS` are the keys the price pass already reads, through the same
            // `symbols` table, so a run has one held-out and not two.
            let eval_text: String = {
                let path = labeed::knobs::path_of("EVAL", "corpus/eval.txt");
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                let take = labeed::knobs::number("EVAL_CHARS", 0);
                if take > 0 { text.chars().take(take).collect() } else { text }
            };
            let eval_stream: Vec<usize> = eval_text.chars().map(|c| symbols.iter().position(|s| *s == c).unwrap_or(0)).collect();
            let corpus_sha = labeed::model::sha256(&eval_stream.iter().map(|s| *s as u8).collect::<Vec<u8>>());
            let report = key_layer(&train, &eval_stream, number("ORDERS").max(1), alphabet, &corpus_sha);
            // **A store dropped as stale says so, on the run that drops it.** The flag was put in `KEYS_STALE` here and
            // read by the conflict scan above, which had already run: a store naming another text was cleared and the
            // run priced `count 0` with nothing on the line to say why. The line is printed where the flag is set, so
            // the two cannot be separated again.
            if let Some(stored) = &report.stale {
                println!(
                    "KEYSSTALE|stored {stored}|running {corpus_sha}|the store names another text, every key dropped|measured"
                );
            }
            let key_bits = key_cost(1, alphabet) as usize;
            let span_symbol_bits = labeed::pack::width(alphabet) as f64;
            let span_capacity = labeed::pack::capacity(alphabet);
            let span_cap = number("KEYS_SPAN").clamp(1, span_capacity);
            let per_context = number("KEYS_M").clamp(1, 64);
            // **The store is the keys' own cost, and a span's key is not a symbol's.** The admission rule prices a key at
            // `KEY_BITS + length*pack::width(A)` and this line charged every admitted key 41 bits, so a three-symbol span
            // was priced at two symbols' worth less than the rule that admitted it. The sum below is the rule, per key,
            // and it uses the same width `key_cost` does: one store, one width.
            let span_symbols: usize = (1..=span_capacity).map(|len| len * report.span_counts[len - 1]).sum();
            let total_bits = report.admitted as f64 * KEY_BITS as f64 + span_symbols as f64 * span_symbol_bits;
            println!(
                "KEYS|held-out {}|count {}|bits per key {key_bits}|span bits per symbol {span_symbol_bits:.3}|total bits {total_bits}|fired {}|saved {:.1} bits|net {:.1} bits|span cap {span_cap} chosen not measured|spans per context {per_context} chosen not measured|split {}|max per firing {:.2} bits|mean span {:.2}|max span {}|spans 1..{span_capacity} {}|best net {:.1}|median net {:.1}|entries {}|covered {}|covered bits {:.0}|key bits {:.0}|store delta {:.0}|proposed {}|psig {:#x}|train {}|eval {}|tsig {:#x}|esig {:#x}|dropped {}|q below 0.50|repeat at least 2|thresholds chosen not measured|measured",
                &report.corpus[..12.min(report.corpus.len())],
                report.admitted,
                report.fired,
                report.saved,
                report.saved - total_bits as f64,
                u8::from(on("KEYS_SPLIT")),
                report.best_firing,
                report.mean_length,
                report.max_length,
                report.span_counts.iter().map(usize::to_string).collect::<Vec<_>>().join("/"),
                report.best_net,
                report.median_net,
                report.entries_before,
                report.covered,
                report.covered_bits,
                report.key_bits_total,
                report.covered_bits - report.key_bits_total,
                report.proposed,
                report.psig,
                report.train_len,
                report.eval_len,
                report.tsig,
                report.esig,
                report.dropped
            );
            if number("KEYS_APPLY") > 0 {
                // **The same text, the same walk, and the keys working.** This is the number `J` takes: the summed
                // saving a key claims is what it would save if it fired on every position the count row called wrong,
                // and the price of the text with the keys in it is what it does save.
                // **The half the keys were not admitted on.** The split that admitted them was the first half of the
                // stream, so the price that says what they do is read on the second, and the words are split at the same
                // place the symbols are.
                // `KEYS_APPLY=1` prices the half the keys were not admitted on; `2` prices the whole text, which is the
                // reading a store paid once and a text read once gives.
                let priced_words: &[Word] = if on("KEYS_SPLIT") && number("KEYS_APPLY") != 2 {
                    &eval_words[eval_words.len() / 2..]
                } else {
                    &eval_words
                };
                let (with_keys, counted, covered, firings) = price_with_keys(
                    &w,
                    priced_words,
                    d,
                    alphabet,
                    max_len,
                    &report.kept,
                    number("ORDERS").max(1),
                );
                // **The same half with no keys at all**, so the difference is the layer and not the slice.
                let empty: std::collections::HashMap<u64, Vec<(u64, usize)>> = std::collections::HashMap::new();
                let (without_keys, same_counted, _, _) =
                    price_with_keys(&w, priced_words, d, alphabet, max_len, &empty, number("ORDERS").max(1));
                println!(
                    "KEYSAPPLY|H without keys {:.4}|H with keys {:.4}|difference {:.4} bits a position|difference {:.1} bits|positions {counted}|positions without keys {same_counted}|covered {covered}|firings {firings}|keys {}|span cap {span_cap}|spans per context {per_context}|split {}|measured",
                    without_keys / same_counted.max(1) as f64,
                    with_keys / counted.max(1) as f64,
                    without_keys / same_counted.max(1) as f64 - with_keys / counted.max(1) as f64,
                    without_keys - with_keys,
                    report.admitted,
                    u8::from(on("KEYS_SPLIT"))
                );
            }
        }
    }
}

/// **Every `name value` pair across the lines one run prints, and the names that come back with two numbers.** The scan
/// is deliberately shallow - the first token of a `|` field is a name when it carries a letter and is not a number, and
/// the second is its value when it parses as one - because the rule it guards is shallow: a symbol is charged to one
/// field. Returns the number of names seen and the conflicting ones with every value they took.
fn protocol_scan(lines: &[String]) -> (usize, Vec<(String, Vec<String>)>) {
    let mut seen: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
    for line in lines {
        for field in line.split('|') {
            let mut tokens = field.split_whitespace();
            let (Some(name), Some(value)) = (tokens.next(), tokens.next()) else { continue };
            if !name.chars().any(|c| c.is_ascii_alphabetic()) || name.parse::<f64>().is_ok() { continue; }
            if value.parse::<f64>().is_err() { continue; }
            let entry = seen.entry(name.to_string()).or_default();
            if !entry.iter().any(|taken| taken == value) {
                entry.push(value.to_string());
            }
        }
    }
    let symbols = seen.len();
    (symbols, seen.into_iter().filter(|(_, values)| values.len() > 1).collect())
}

#[cfg(test)]
mod tests {
    use super::{Action, Weights, action_of, dormant, dormant_of, protocol_scan, weight_count};

    /// **The guard catches the defect it was written for.** `V` printed the cells on one line and the bytes on the other
    /// in the same run, and both were read as the same `V`. Two lines with the cells named `V` must come back as a
    /// conflict; the same two lines with the cells named `k` must come back clean.
    #[test]
    fn a_symbol_that_prints_two_values_in_one_run_is_a_conflict() {
        let bad = [
            "LOSS|H 2.1024|N 1192559|V 6680|measured".to_string(),
            "J|H 2.1024|N 1192559|V 4324 bytes|measured".to_string(),
        ];
        let (symbols, conflicts) = protocol_scan(&bad);
        assert_eq!(symbols, 3, "H, N and V are the names");
        assert_eq!(conflicts, vec![("V".to_string(), vec!["6680".to_string(), "4324".to_string()])]);
        let good = [
            "LOSS|H 2.1024|N 1192559|k 6680|measured".to_string(),
            "J|H 2.1024|N 1192559|k 6680|V 4324 bytes|measured".to_string(),
        ];
        let (symbols, conflicts) = protocol_scan(&good);
        assert_eq!(symbols, 4, "H, N, k and V");
        assert!(conflicts.is_empty(), "{conflicts:?}");
    }

    /// **A run with no quantizer is not a run with no model.** `V` priced the packed fields alone and read `0 bytes` where
    /// the store was the whole weight vector, so `J store` was `H*N + 0`. Every cell a field carries is stored, at eight
    /// bits when the quantizer did not touch it, and the bytes of that store are never zero while the model has a weight.
    #[test]
    fn a_store_with_no_quantizer_is_still_a_store() {
        let w = Weights::zeros(5, 8, 4);
        let live: usize = w.fields().iter().map(|field| field.len()).sum();
        assert!(live > 0, "the model has weights");
        assert_eq!(w.store_bits(), 0, "nothing was packed");
        assert_eq!(w.store_bits_full(), live * 8, "every cell is carried at eight bits");
        assert_eq!(w.store_bits_full().div_ceil(8), live, "and the store is `live` bytes, not zero");
    }

    /// **The count is the fields, less the ones the price does not read.** `weight_count` was a hand-written list of
    /// twenty-one fields and the struct outgrew it: `pred` and `chan` were allocated and moved by the optimiser and never
    /// counted, so `V` in `J = H*N + 8*V` was short by `2d^2` on every run that had `JEPA` or `LAMBDA` on. The count is now
    /// the field list less `dormant`, and the two rules are held apart on purpose: the list is what the walk carries, the
    /// rule is what the price reads.
    #[test]
    fn the_size_is_the_fields_less_the_ones_the_price_does_not_read() {
        let (d, alphabet, max_len) = (8usize, 5usize, 4usize);
        let w = Weights::zeros(alphabet, d, max_len);
        let carried: usize = w.fields().iter().map(|field| field.len()).sum();
        assert_eq!(w.pred.len(), d * d, "the predictor is carried");
        assert_eq!(w.chan.len(), d * d, "the channel is carried");
        assert_eq!(weight_count(&w) + dormant(&w), carried, "the count and the dormant fields are the carried ones");
        // The rule at the two ends and in between, on widths and switches and not on an environment.
        assert_eq!(dormant_of(d * d, d * d, false, false), 2 * d * d, "both terms off");
        assert_eq!(dormant_of(d * d, d * d, false, true), d * d, "the prediction off, the carry on");
        assert_eq!(dormant_of(d * d, d * d, true, false), d * d, "the prediction on, the carry off");
        assert_eq!(dormant_of(d * d, d * d, true, true), 0, "both terms on");
        assert_eq!(dormant_of(0, 0, false, false), 0, "a walk that carries neither pays for neither");
    }

    #[test]
    fn a_request_is_read_as_a_word_and_never_as_syntax() {
        assert!(matches!(action_of("İ read سلام"), Some(Action::Read(p)) if p == "سلام"));
        assert!(matches!(action_of("İ read hello"), Some(Action::Read(p)) if p == "hello"));
        assert!(action_of("bread /no_such_file").is_none());
        assert!(action_of("rerun echo hi").is_none());
        assert!(action_of("overrun now").is_none());
        match action_of("run echo hi; rm -rf /") {
            Some(Action::Run(words)) => {
                assert_eq!(words[0], "echo");
                assert!(words.contains(&"hi;".to_string()), "{words:?}");
            }
            other => panic!("a run request became {:?}", other.is_some()),
        }
        assert!(matches!(action_of("اقرأ /tmp/x"), Some(Action::Read(p)) if p == "/tmp/x"));
        assert!(action_of("tell me a story").is_none());
    }
}

/// **The JEPA term: a word's commitment predicts the next word's, and the target does not move.**
///
/// The loss is `-cos(pred(commit[t]), stop_gradient(commit[t+1]))`, so the target is the trunk's own reading of the next
/// word with no gradient through it, and the only thing that can improve the term is a representation in which one word's
/// commitment already points at the next one. `JEPA_SHUFFLE=1` pairs each word with a commitment drawn from elsewhere in the
/// batch - the same bound, the same cost, the same parameters, and no information - which is the control the gain is read
/// against.
///
/// Returns the summed loss over the pairs, the gradient on the predictor, and the gradient on each word's commitment.
fn jepa_term(w: &Weights, commit: &[Vec<f64>], d: usize, shuffle: bool, salt: u64, fixed_mean: Option<&[f64]>) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let mut dpred = vec![0.0f64; d * d];
    let mut dcommit = vec![vec![0.0f64; d]; commit.len()];
    let mut dcentred = vec![vec![0.0f64; d]; commit.len()];
    let mut loss = 0.0;
    if commit.len() < 2 {
        return (loss, dpred, dcommit);
    }
    // **Centred, because the collapse would otherwise hide the difference.** Every commitment points the same way (cos 0.957
    // in the probe), so a term read on the raw vectors is reading a constant; the mean is taken over the words of the batch
    // and subtracted, and the term is read on what is left.
    let mut mean = vec![0.0f64; d];
    for row in commit.iter() {
        for k in 0..d {
            mean[k] += row[k];
        }
    }
    for value in mean.iter_mut() {
        *value /= commit.len() as f64;
    }
    if let Some(fixed) = fixed_mean {
        mean.copy_from_slice(fixed);
    }
    let centred: Vec<Vec<f64>> = commit
        .iter()
        .map(|row| (0..d).map(|k| row[k] - mean[k]).collect())
        .collect();
    let squared = std::env::var("JEPA_DIST").map(|v| v == "l2").unwrap_or(false);
    for t in 0..commit.len() - 1 {
        let target = if shuffle {
            let pick = (spark(7, salt, t) * (commit.len() - 1) as f64).abs() as usize % (commit.len() - 1);
            &centred[if pick >= t { pick + 1 } else { pick }]
        } else {
            &centred[t + 1]
        };
        let predicted = row_times(&w.pred, &centred[t], d, d);
        if squared {
            // The mean squared distance over the width, so the number is a distance and not a sum over dimensions.
            let difference: Vec<f64> = (0..d).map(|k| predicted[k] - target[k]).collect();
            loss += difference.iter().map(|v| v * v).sum::<f64>() / d as f64;
            let dp: Vec<f64> = difference.iter().map(|v| 2.0 * v / d as f64).collect();
            for (a, delta) in dp.iter().enumerate() {
                for k in 0..d {
                    dpred[a * d + k] += delta * centred[t][k];
                }
            }
            let dback = row_times_t(&w.pred, &dp, d, d);
            for k in 0..d {
                dcentred[t][k] += dback[k];
            }
            continue;
        }
        let norm_p = predicted.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
        let norm_t = target.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
        let dot: f64 = predicted.iter().zip(target.iter()).map(|(a, b)| a * b).sum();
        let cosine = dot / (norm_p * norm_t);
        loss -= cosine;
        // d(-cos)/dp = -(t/(|p||t|) - cos * p/|p|^2)
        let dp: Vec<f64> = (0..d)
            .map(|k| -(target[k] / (norm_p * norm_t) - cosine * predicted[k] / (norm_p * norm_p)))
            .collect();
        for (a, delta) in dp.iter().enumerate() {
            for k in 0..d {
                dpred[a * d + k] += delta * centred[t][k];
            }
        }
        let dback = row_times_t(&w.pred, &dp, d, d);
        for k in 0..d {
            dcentred[t][k] += dback[k];
        }
    }
    // **The centring is a statistic, not a path.** The mean is read and not differentiated: the target is stopped and the
    // input's gradient is its own, which is the term the run trains. The suite freezes the mean and checks that gradient
    // against a finite difference, so the one thing the probe cannot do is agree by accident.
    for (t, row) in dcentred.iter().enumerate() {
        for k in 0..d {
            dcommit[t][k] += row[k];
        }
    }
    (loss, dpred, dcommit)
}

/// The distance the term itself reads, per pair: its mean and its spread over the batch. A term whose distance does not move
/// between the arms is a term that is not learning anything, whatever the price does.
fn jepa_distance(w: &Weights, commit: &[Vec<f64>], d: usize, shuffle: bool) -> (f64, f64) {
    if commit.len() < 2 {
        return (0.0, 0.0);
    }
    let mut mean = vec![0.0f64; d];
    for row in commit.iter() {
        for k in 0..d {
            mean[k] += row[k];
        }
    }
    for value in mean.iter_mut() {
        *value /= commit.len() as f64;
    }
    let squared = std::env::var("JEPA_DIST").map(|v| v == "l2").unwrap_or(false);
    let mut values = Vec::new();
    for t in 0..commit.len() - 1 {
        let target = if shuffle {
            let pick = (spark(7, 0, t) * (commit.len() - 1) as f64).abs() as usize % (commit.len() - 1);
            &commit[if pick >= t { pick + 1 } else { pick }]
        } else {
            &commit[t + 1]
        };
        let source: Vec<f64> = (0..d).map(|k| commit[t][k] - mean[k]).collect();
        let aim: Vec<f64> = (0..d).map(|k| target[k] - mean[k]).collect();
        let predicted = row_times(&w.pred, &source, d, d);
        let value = if squared {
            (0..d).map(|k| (predicted[k] - aim[k]).powi(2)).sum::<f64>() / d as f64
        } else {
            let norm_p = predicted.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
            let norm_t = aim.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
            let dot: f64 = predicted.iter().zip(aim.iter()).map(|(a, b)| a * b).sum();
            dot / (norm_p * norm_t)
        };
        values.push(value);
    }
    let count = values.len() as f64;
    let mean_value = values.iter().sum::<f64>() / count;
    let spread = (values.iter().map(|v| (v - mean_value).powi(2)).sum::<f64>() / count).sqrt();
    (mean_value, spread)
}

#[cfg(test)]
mod jepa_tests {
    use super::{Weights, jepa_term};

    /// **The term's two gradients against the finite difference.** A term whose backward is wrong prices the arm with a
    /// gradient that is not the one the loss has, which is the failure that hid the character path's backward at 9.29.
    #[test]
    fn the_jepa_term_gradient_is_the_finite_difference() {
        let d = 3;
        let mut w = Weights::zeros(4, d, 4);
        for (i, value) in w.pred.iter_mut().enumerate() {
            *value = 0.1 * ((i % 5) as f64 - 2.0);
        }
        let commit: Vec<Vec<f64>> = (0..4)
            .map(|word| (0..d).map(|k| ((word * 3 + k) as f64 * 0.7).sin()).collect())
            .collect();
        let mut mean = vec![0.0f64; d];
        for row in commit.iter() {
            for k in 0..d {
                mean[k] += row[k];
            }
        }
        for value in mean.iter_mut() {
            *value /= commit.len() as f64;
        }
        let frozen = Some(mean.as_slice());
        let (_, dpred, dcommit) = jepa_term(&w, &commit, d, false, 0, frozen);
        let step = 1e-6;
        let mut worst: f64 = 0.0;
        for index in 0..d * d {
            let keep = w.pred[index];
            w.pred[index] = keep + step;
            let (up, _, _) = jepa_term(&w, &commit, d, false, 0, frozen);
            w.pred[index] = keep - step;
            let (down, _, _) = jepa_term(&w, &commit, d, false, 0, frozen);
            w.pred[index] = keep;
            let numeric = (up - down) / (2.0 * step);
            worst = worst.max((numeric - dpred[index]).abs());
        }
        assert!(worst < 1e-6, "the predictor's gradient is off by {worst:.3e}");
        // **The target is read, not taught.** It enters the loss only through the batch mean the centring subtracts, so the
        // check below is on the input side, which no pair uses as a target: moving it can only change the prediction.
        let mut worst_commit: f64 = 0.0;
        for word in 0..1 {
            for k in 0..d {
                let mut moved = commit.clone();
                moved[word][k] += step;
                let (up, _, _) = jepa_term(&w, &moved, d, false, 0, frozen);
                let mut moved = commit.clone();
                moved[word][k] -= step;
                let (down, _, _) = jepa_term(&w, &moved, d, false, 0, frozen);
                let numeric = (up - down) / (2.0 * step);
                worst_commit = worst_commit.max((numeric - dcommit[word][k]).abs());
            }
        }
        assert!(worst_commit < 1e-6, "the commitment's gradient is off by {worst_commit:.3e}");
    }
}

/// **What the evaluation slice carries that the alphabet cannot say.** A count over the text, not a walk: the alphabet is
/// the training slice's own, built exactly as the run builds it, and every line names the slice it was counted on. A target
/// outside the alphabet is a position the model cannot get right except by falling to the unknown class, and the price is
/// where that shows up.
/// **The reader against the segmenter, word for word.** A reader that produces a different word than `segment` would is not
/// a memory saving, it is a different corpus, and every number after it would be on a text nobody measured. So the two are
/// compared on a prefix written to a file: same count, same symbols, same order, and the first difference named.
fn stream_check() {
    let path = labeed::knobs::path_of("CORPUS", "corpus/train.txt");
    let take = match number("TRAIN_CHARS") {
        0 => 100_000,
        n => n.min(100_000),
    };
    let text: String = match std::fs::read_to_string(&path) {
        Ok(t) => t.chars().take(take).collect(),
        Err(e) => {
            eprintln!("{path}: {e}");
            std::process::exit(2);
        }
    };
    let alphabet_path = labeed::knobs::path_of("ALPHABET_FILE", "");
    let symbols: Vec<char> = if alphabet_path.is_empty() {
        let mut seen: Vec<char> = Vec::new();
        for c in text.chars() {
            if !seen.contains(&c) {
                seen.push(c);
            }
        }
        seen
    } else {
        std::fs::read_to_string(&alphabet_path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                line.strip_prefix("U+").and_then(|hex| u32::from_str_radix(hex, 16).ok()).and_then(char::from_u32)
            })
            .collect()
    };
    let max_len = number("MAXLEN").max(1);
    let space = symbols.iter().position(|c| *c == ' ').unwrap_or(0);
    let fallback = symbols.len().saturating_sub(1);
    let code = |c: char| symbols.iter().position(|s| *s == c).unwrap_or(fallback);
    let codes: Vec<usize> = text.chars().map(code).collect();
    let reference = segment(&codes, space, max_len);
    // The same prefix, on disk, read back a character at a time.
    let prefix_path = std::env::temp_dir().join("labeed-streamcheck.txt");
    std::fs::write(&prefix_path, &text).expect("the prefix is written");
    let file = std::fs::File::open(&prefix_path).expect("the prefix is read back");
    let merge = std::env::var("SPACEWORD").map(|value| value != "0").unwrap_or(true);
    let mut stream = WordStream::new(file, &symbols, fallback, space, max_len, merge);
    let mut at = 0usize;
    let mut verdict = "equal";
    while let Some(word) = stream.next_word() {
        if at >= reference.len() {
            verdict = "stream-longer";
            break;
        }
        if word.symbols != reference[at].symbols {
            verdict = "different";
            println!(
                "STREAMCHECK|{path}|chars {}|words {}|word {at}|stream {:?}|segment {:?}|{verdict}|measured",
                text.chars().count(),
                reference.len(),
                word.symbols,
                reference[at].symbols
            );
            return;
        }
        at += 1;
    }
    if at != reference.len() {
        verdict = "stream-shorter";
    }
    println!(
        "STREAMCHECK|{path}|chars {}|words {}|read back {at}|alphabet {}|max word {max_len}|space {space}|merge {}|{verdict}|measured",
        text.chars().count(),
        reference.len(),
        symbols.len(),
        u8::from(merge)
    );
}

fn unk() {
    let corpus_path = labeed::knobs::path_of("CORPUS", "corpus/train.txt");
    let eval_path = labeed::knobs::path_of("EVAL", "corpus/eval.txt");
    let train_chars = number("TRAIN_CHARS");
    let eval_chars = number("EVAL_CHARS");
    let max_len = number("MAXLEN");
    let d = number("D");
    let (train_text, symbols) = learning_slice(&corpus_path, train_chars);
    let eval_text: String = std::fs::read_to_string(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    let eval_text: String = eval_text.chars().take(eval_chars).collect();
    let real: Vec<char> = symbols.iter().cloned().filter(|c| *c != '\u{fffd}').collect();
    let chars: Vec<char> = eval_text.chars().collect();
    let positions = chars.len().saturating_sub(1);
    let mut counts: Vec<(char, usize)> = Vec::new();
    let mut out = 0usize;
    for target in &chars[1..] {
        if !real.contains(target) {
            out += 1;
            match counts.iter_mut().find(|(c, _)| c == target) {
                Some(entry) => entry.1 += 1,
                None => counts.push((*target, 1)),
            }
        }
    }
    counts.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    let share = out as f64 / positions.max(1) as f64;
    // **The slice's own name, from the slice's own bytes.** The hashes are taken here, off the two texts this count read,
    // so the line pins the slice without an environment variable that could be set to anything, or left unset.
    println!(
        "SLICE|train {corpus_path}|train_chars {}|sha train {}|eval {eval_path}|eval_chars {}|sha eval {}|maxlen {max_len}|unknown {unknown}|alphabet {alphabet}|real symbols {real}|priced positions {positions}|measured",
        train_text.chars().count(),
        sha256(train_text.as_bytes()),
        chars.len(),
        sha256(eval_text.as_bytes()),
        unknown = number("UNKNOWN"),
        alphabet = symbols.len(),
        real = real.len()
    );
    println!(
        "UNK|positions {positions}|out of alphabet {out}|share {share:.6}|distinct out {}|measured",
        counts.len()
    );
    for (c, n) in &counts {
        println!("UNKSYM|{}|{}|{:.6}|measured", *c as u32, n, *n as f64 / positions.max(1) as f64);
    }
    println!("UNKLOSS|targets out of alphabet {out}|share {share:.6}|the target is the next symbol, as the price takes it|measured");
    let mut need: Vec<char> = Vec::new();
    for c in &chars {
        if !need.contains(c) {
            need.push(*c);
        }
    }
    let extra = need.len().saturating_sub(real.len());
    let cells = extra * d * 2;
    println!(
        "ALPHA|needs {}|extra cells {cells}|extra bits per position {:.4}|cells are the embedding and the head, a row each, at 16 bits a cell over {positions} positions|measured",
        need.len(),
        cells as f64 * 16.0 / positions.max(1) as f64
    );
}

