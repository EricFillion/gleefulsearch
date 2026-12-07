//! AVX2 and AVX-VNNI exact byte-L2 scans of packed tiles.

use super::{BYTE_DIM, BYTE_SCORE_SCALE, PackedQuery, TILE_ROWS, x86_vnni256};
use std::arch::x86_64::*;

const BYTE_COORDS: usize = BYTE_DIM - 1;
const CODE_TILE_BYTES: usize = BYTE_COORDS * TILE_ROWS;
const NORM_TILE_BYTES: usize = size_of::<i32>() * TILE_ROWS;
const GROUP_BYTES: usize = 4 * TILE_ROWS;
const HALF_BYTES: usize = GROUP_BYTES / 2;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn accumulate<const VNNI: bool>(
    acc: __m256i,
    codes: __m256i,
    query: __m256i,
    code_mask: __m256i,
    ones: __m256i,
) -> __m256i {
    let codes = _mm256_xor_si256(codes, code_mask);
    if VNNI {
        // The caller also verified AVX-VNNI for this specialization.
        return unsafe { x86_vnni256::dot(acc, codes, query) };
    }

    // Query magnitudes are at most 128 and masked codes are signed, so each pair
    // sum is in [-32768, 32512]. Widen before adding pairs together.
    let pairs = _mm256_maddubs_epi16(query, codes);
    _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones))
}

/// The caller must verify AVX2, plus AVX-VNNI when `VNNI` is true.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scan<const VNNI: bool, T>(
    query: &PackedQuery,
    codes: &[u8],
    norms: &[u8],
    rows: usize,
    top: &mut T,
    mut cutoff: impl FnMut(&T) -> f32,
    mut emit: impl FnMut(&mut T, usize, f32),
) {
    let values: &[i8; BYTE_COORDS] = query.values.as_slice().try_into().unwrap();
    let query_groups = values.as_chunks::<4>().0;
    let avx2_words: Option<[(i32, i32); BYTE_COORDS / 4]> = (!VNNI).then(|| {
        std::array::from_fn(|group| {
            let bytes = query_groups[group];
            let magnitudes = bytes.map(i8::unsigned_abs);
            let flip = bytes.map(|byte| if byte < 0 { 0xff } else { 0 });
            (i32::from_le_bytes(magnitudes), i32::from_le_bytes(flip))
        })
    });
    let code_tiles = codes.as_chunks::<CODE_TILE_BYTES>().0;
    let norm_tiles = norms.as_chunks::<NORM_TILE_BYTES>().0;
    let sign_bit = _mm256_set1_epi8(i8::MIN);
    let ones = _mm256_set1_epi16(1);
    let offset = if VNNI {
        // Unsigned stored codes absorb the query-dependent part of the offset.
        (128 * 128 * BYTE_COORDS) as i32
    } else {
        // For a negative query byte, flipping every code bit forms -code - 1.
        // Add back its query magnitude to recover the signed product.
        let correction: i32 = values.iter().map(|&value| -i32::from(value).min(0)).sum();
        query.byte_offset.unwrap() + 2 * correction
    };
    let offset = _mm256_set1_epi32(offset);
    let scale = _mm256_set1_ps(BYTE_SCORE_SCALE);

    for (tile, (codes, norms)) in code_tiles.iter().zip(norm_tiles).enumerate() {
        let start = tile * TILE_ROWS;
        let threshold = _mm256_set1_ps(cutoff(top));
        let mut first = _mm256_setzero_si256();
        let mut second = _mm256_setzero_si256();

        for (group, code_group) in codes.as_chunks::<GROUP_BYTES>().0.iter().enumerate() {
            let (query_word, code_mask) = if VNNI {
                let bytes = query_groups[group].map(|byte| byte as u8);
                (i32::from_le_bytes(bytes), sign_bit)
            } else {
                let (word, flip) = avx2_words.as_ref().unwrap()[group];
                (word, _mm256_set1_epi32(flip))
            };
            let query = _mm256_set1_epi32(query_word);
            // This group contains one full pair of eight-row vectors.
            let (first_codes, second_codes) = unsafe {
                let ptr = code_group.as_ptr();
                (
                    _mm256_loadu_si256(ptr.cast()),
                    _mm256_loadu_si256(ptr.add(HALF_BYTES).cast()),
                )
            };
            unsafe {
                first = accumulate::<VNNI>(first, first_codes, query, code_mask, ones);
                second = accumulate::<VNNI>(second, second_codes, query, code_mask, ones);
            }
        }

        // Each norm tile stores sixteen i32 values, including in the last tile.
        let (first_norm, second_norm) = unsafe {
            let ptr = norms.as_ptr();
            (
                _mm256_loadu_si256(ptr.cast()),
                _mm256_loadu_si256(ptr.add(NORM_TILE_BYTES / 2).cast()),
            )
        };
        let finish = |dot, norm| {
            let twice_dot = _mm256_slli_epi32::<1>(dot);
            let score = _mm256_add_epi32(_mm256_sub_epi32(twice_dot, norm), offset);
            _mm256_mul_ps(_mm256_cvtepi32_ps(score), scale)
        };
        let first = finish(first, first_norm);
        let second = finish(second, second_norm);
        unsafe {
            emit_scores(first, second, threshold, start, rows, top, &mut emit);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn emit_scores<T>(
    first: __m256,
    second: __m256,
    threshold: __m256,
    start: usize,
    rows: usize,
    top: &mut T,
    emit: &mut impl FnMut(&mut T, usize, f32),
) {
    let first_passing = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(first, threshold));
    let second_passing = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(second, threshold));
    let valid = (rows - start).min(TILE_ROWS);
    let mut passing = (first_passing | (second_passing << (TILE_ROWS / 2))) as u32;
    passing &= (1 << valid) - 1;
    if passing == 0 {
        return;
    }
    let mut scores = [0.0; TILE_ROWS];
    unsafe {
        _mm256_storeu_ps(scores.as_mut_ptr(), first);
        _mm256_storeu_ps(scores.as_mut_ptr().add(TILE_ROWS / 2), second);
    }
    while passing != 0 {
        let lane = passing.trailing_zeros() as usize;
        emit(top, start + lane, scores[lane]);
        passing &= passing - 1;
    }
}
