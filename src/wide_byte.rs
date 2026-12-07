//! Exact negative squared L2 for row-major 1,024-dimensional uint8 vectors.

use std::collections::BinaryHeap;

use crate::packed_arena::WIDE_DIM;

pub(crate) type ByteVector = [u8; WIDE_DIM];

pub(crate) fn routing_vector(query: &ByteVector) -> [f32; WIDE_DIM + 1] {
    let mut routing = [1.0; WIDE_DIM + 1];
    for (coordinate, &value) in routing.iter_mut().zip(query) {
        *coordinate = f32::from(value) / 512.0;
    }
    routing
}

pub(crate) fn encode(query: &[f32]) -> Option<ByteVector> {
    let (&lift, body) = query.split_last()?;
    if lift != 1.0 || body.len() != WIDE_DIM {
        return None;
    }
    let mut bytes = [0; WIDE_DIM];
    for (out, &value) in bytes.iter_mut().zip(body) {
        let raw = value * 512.0;
        if !(0.0..=255.0).contains(&raw) || raw.fract() != 0.0 {
            return None;
        }
        *out = raw as u8;
    }
    Some(bytes)
}

pub(crate) fn scan<K: Ord>(
    vectors: &[u8],
    query: &ByteVector,
    k: usize,
    best: &mut BinaryHeap<(u32, K)>,
    id: impl FnMut(usize) -> crate::EngineResult<Option<K>>,
) -> crate::EngineResult<()> {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // Detect once per leaf. Each scorer receives two complete byte vectors.
        return scan_rows(vectors, query, k, best, id, |q, v| unsafe {
            dotprod_l2(q, v)
        });
    }
    scan_rows(vectors, query, k, best, id, squared_l2)
}

#[inline]
fn scan_rows<K: Ord>(
    vectors: &[u8],
    query: &ByteVector,
    k: usize,
    best: &mut BinaryHeap<(u32, K)>,
    mut id: impl FnMut(usize) -> crate::EngineResult<Option<K>>,
    score: impl Fn(&ByteVector, &ByteVector) -> u32,
) -> crate::EngineResult<()> {
    for (row, vector) in vectors.as_chunks::<WIDE_DIM>().0.iter().enumerate() {
        let distance = score(query, vector);
        if best.len() == k && distance > best.peek().expect("nonempty top-k").0 {
            continue;
        }
        let Some(id) = id(row)? else {
            continue;
        };
        let hit = (distance, id);
        if best.len() < k {
            best.push(hit);
        } else if hit < *best.peek().expect("nonempty top-k") {
            *best.peek_mut().expect("nonempty top-k") = hit;
        }
    }
    Ok(())
}

fn squared_l2(query: &ByteVector, row: &ByteVector) -> u32 {
    #[cfg(target_arch = "aarch64")]
    // NEON is part of the aarch64 baseline. Array lengths bound every load.
    unsafe {
        neon(query, row)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // The caller checked AVX2, and both arrays have a whole number of vectors.
            return unsafe { avx2(query, row) };
        }
        scalar(query, row)
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
fn scalar(query: &ByteVector, row: &ByteVector) -> u32 {
    query
        .iter()
        .zip(row)
        .map(|(&a, &b)| {
            let difference = i32::from(a) - i32::from(b);
            (difference * difference) as u32
        })
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(query: &ByteVector, row: &ByteVector) -> u32 {
    use std::arch::x86_64::*;

    let mut sum = _mm256_setzero_si256();
    for (q, v) in query
        .as_chunks::<16>()
        .0
        .iter()
        .zip(row.as_chunks::<16>().0)
    {
        let (q, v) = unsafe {
            (
                _mm_loadu_si128(q.as_ptr().cast()),
                _mm_loadu_si128(v.as_ptr().cast()),
            )
        };
        let difference = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q), _mm256_cvtepu8_epi16(v));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(difference, difference));
    }
    let mut lanes = [0u32; 8];
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
    lanes.into_iter().sum()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_l2(query: &ByteVector, row: &ByteVector) -> u32 {
    use std::arch::aarch64::*;
    use std::arch::asm;

    let mut sums = [vdupq_n_u32(0); 4];
    for (q, r) in query
        .as_chunks::<64>()
        .0
        .iter()
        .zip(row.as_chunks::<64>().0)
    {
        let q = q.as_chunks::<16>().0;
        let r = r.as_chunks::<16>().0;
        for (lane, sum) in sums.iter_mut().enumerate() {
            // The absolute difference of two bytes fits in one unsigned byte.
            let diff = unsafe { vabdq_u8(vld1q_u8(q[lane].as_ptr()), vld1q_u8(r[lane].as_ptr())) };
            // UDOT accumulates four squares per u32 lane. Even the final sum
            // fits in u32 (at most 1,024 * 255²). Use asm for Rust 1.88.
            unsafe {
                asm!(
                    "udot {acc:v}.4s, {diff:v}.16b, {diff:v}.16b",
                    acc = inout(vreg) *sum,
                    diff = in(vreg) diff,
                    options(pure, nomem, nostack),
                );
            }
        }
    }
    let [a, b, c, d] = sums;
    vaddvq_u32(vaddq_u32(vaddq_u32(a, b), vaddq_u32(c, d)))
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon(query: &ByteVector, row: &ByteVector) -> u32 {
    use std::arch::aarch64::*;

    unsafe {
        let mut a = vdupq_n_s32(0);
        let mut b = a;
        let mut c = a;
        let mut d = a;
        for (q, v) in query
            .as_chunks::<16>()
            .0
            .iter()
            .zip(row.as_chunks::<16>().0)
        {
            let q = vld1q_u8(q.as_ptr());
            let v = vld1q_u8(v.as_ptr());
            let low = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(q), vget_low_u8(v)));
            let high = vreinterpretq_s16_u16(vsubl_high_u8(q, v));
            a = vmlal_s16(a, vget_low_s16(low), vget_low_s16(low));
            b = vmlal_high_s16(b, low, low);
            c = vmlal_s16(c, vget_low_s16(high), vget_low_s16(high));
            d = vmlal_high_s16(d, high, high);
        }
        vaddvq_s32(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d))) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_matches_scalar_at_extremes_and_on_mixed_coordinates() {
        let zero = [0; WIDE_DIM];
        let high = [255; WIDE_DIM];
        assert_eq!(squared_l2(&zero, &high), 1024 * 255 * 255);
        let a = std::array::from_fn(|i| (i * 13 + 101) as u8);
        let b = std::array::from_fn(|i| (i * 29 + 19) as u8);
        assert_eq!(squared_l2(&a, &b), scalar(&a, &b));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dot_product_matches_scalar_across_all_blocks() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mixed = std::array::from_fn(|i| (i * 37 + i / 64) as u8);
        let reversed = std::array::from_fn(|i| 255 - mixed[i]);
        for (query, row) in [
            ([0; WIDE_DIM], [255; WIDE_DIM]),
            (mixed, reversed),
            (reversed, mixed),
            (mixed, mixed),
        ] {
            assert_eq!(unsafe { dotprod_l2(&query, &row) }, scalar(&query, &row));
        }
    }

    #[test]
    fn keeps_exact_order_above_the_f32_integer_boundary() {
        let mut vectors = vec![255; WIDE_DIM];
        vectors.resize(2 * WIDE_DIM, 255);
        vectors[WIDE_DIM - 1] = 1;
        vectors[2 * WIDE_DIM - 1] = 0;
        let mut heap = BinaryHeap::new();
        scan(&vectors, &[0; WIDE_DIM], 1, &mut heap, |row| {
            Ok(Some(row as u64))
        })
        .unwrap();
        assert_eq!(heap.into_sorted_vec(), [(1023 * 255 * 255, 1)]);
    }
}
