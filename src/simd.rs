//! **int8 times int8, accumulated in int32, bit for bit the same either way.**
//!
//! The store is six bits a weight written as a byte, and the arithmetic that would read it is integer: an
//! `i8` by an `i8` multiplied and summed into an `i32` is exact - no rounding, no reordering that changes a
//! result - which is why int8 is where a vector unit pays most and where a wrong answer is unmistakable rather
//! than merely close.
//!
//! **This changes no bit number in the tree.** `H`, `V`, `J` and every published line are the model's, and the
//! model's arithmetic is `f64`; this is the primitive a quantised path would use, and its speed is joules and
//! wall time, not bits. Nothing in the model calls it yet, and that is stated here rather than implied.
//!
//! **The vector path is chosen at run time.** `avx2` is detected with `is_x86_feature_detected!`, and a machine
//! without it runs the scalar path - which the tests exercise on every machine, so the fallback is not a code
//! path that only runs where nobody is looking. Both accumulate with wrapping arithmetic, so a sum that leaves
//! `i32` leaves it the same way on both, and the test compares the two bit for bit.

/// **The scalar dot product**, the reference every vector path has to equal.
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut total = 0i32;
    for at in 0..n {
        total = total.wrapping_add(a[at] as i32 * b[at] as i32);
    }
    total
}

/// **The dot product, on the widest path this machine has.** `avx2` when the cpu reports it, the scalar loop
/// otherwise, and the two agree bit for bit.
pub fn dot(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was detected a line ago, and the function's own contract is that both slices
            // are read only up to the shorter of the two.
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_i8(a, b)
}

/// Whether this machine took the vector path, so a run can say which it measured.
pub fn vector_path() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return std::is_x86_feature_detected!("avx2");
    }
    #[allow(unreachable_code)]
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: every intrinsic below is inside this block, and the loop bounds keep every load in range.
    unsafe {
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_si256();
    let mut at = 0usize;
    while at + 32 <= n {
        // SAFETY: `at + 32 <= n`, and both slices hold at least `n` bytes.
        let pa = _mm256_loadu_si256(a.as_ptr().add(at) as *const __m256i);
        let pb = _mm256_loadu_si256(b.as_ptr().add(at) as *const __m256i);
        // Sign-extend each half to sixteen bits and multiply-add pairs into thirty-two: exact for `i8` inputs.
        let alo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(pa));
        let blo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(pb));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(alo, blo));
        let ahi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(pa, 1));
        let bhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(pb, 1));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(ahi, bhi));
        at += 32;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut total = 0i32;
    for lane in lanes {
        total = total.wrapping_add(lane);
    }
    while at < n {
        total = total.wrapping_add(a[at] as i32 * b[at] as i32);
        at += 1;
    }
    total
    }
}
