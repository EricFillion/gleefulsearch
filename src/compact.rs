use half::{bf16, f16};

fn half_value(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

pub(crate) fn scan_f16(query: &[f32], rows: &[u8], emit: impl FnMut(usize, f32)) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // The runtime check enables NEON and the leaf bytes are little-endian.
        unsafe { arm::scan_f16_pairs(query, rows, emit) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // The runtime checks cover the scan and packed half conversion.
        unsafe { x86::scan::<2>(query, rows, emit, x86::halves, half_value) };
        return;
    }
    scan_rows::<2>(query, rows, emit, |q, x| scalar::<2>(q, x, half_value));
}

pub(crate) fn scan_bf16(query: &[f32], rows: &[u8], mut emit: impl FnMut(usize, f32)) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if query.len() >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // The runtime check enables NEON and the leaf bytes are little-endian.
        unsafe { arm::scan_bf16(query, rows, emit) };
        return;
    }
    for (row_id, row) in rows.chunks_exact(query.len() * 2).enumerate() {
        emit(row_id, scalar_bf16_score(query, row));
    }
}

#[inline]
fn scalar_bf16_score(query: &[f32], row: &[u8]) -> f32 {
    query
        .iter()
        .zip(row.as_chunks::<2>().0)
        .map(|(q, x)| q * bf16::from_le_bytes(*x).to_f32())
        .sum()
}

#[inline(always)]
fn scan_rows<const WIDTH: usize>(
    query: &[f32],
    rows: &[u8],
    mut emit: impl FnMut(usize, f32),
    score: impl Fn(&[f32], &[u8]) -> f32,
) {
    for (index, row) in rows.chunks_exact(query.len() * WIDTH).enumerate() {
        emit(index, score(query, row));
    }
}

fn scalar<const WIDTH: usize>(query: &[f32], row: &[u8], decode: impl Fn(&[u8]) -> f32) -> f32 {
    query
        .iter()
        .zip(row.chunks_exact(WIDTH))
        .map(|(q, x)| q * decode(x))
        .sum()
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm {
    use super::{bf16, half_value, scalar, scalar_bf16_score, scan_rows};
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan<const WIDTH: usize>(
        query: &[f32],
        rows: &[u8],
        emit: impl FnMut(usize, f32),
        decode: unsafe fn(*const u8) -> (float32x4_t, float32x4_t),
        tail: fn(&[u8]) -> f32,
    ) {
        scan_rows::<WIDTH>(query, rows, emit, |query, row| {
            let end = query.len() / 16 * 16;
            let mut acc = [vdupq_n_f32(0.0); 4];
            for offset in (0..end).step_by(16) {
                // Both decodes and all query loads fit in this 16-coordinate block.
                unsafe {
                    let (a, b) = decode(row.as_ptr().add(offset * WIDTH));
                    let (c, d) = decode(row.as_ptr().add((offset + 8) * WIDTH));
                    for (lane, value) in [a, b, c, d].into_iter().enumerate() {
                        let q = vld1q_f32(query.as_ptr().add(offset + 4 * lane));
                        acc[lane] = vfmaq_f32(acc[lane], q, value);
                    }
                }
            }
            let [a, b, c, d] = acc;
            vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)))
                + scalar::<WIDTH>(&query[end..], &row[end * WIDTH..], tail)
        });
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_f16_pairs(
        query: &[f32],
        rows: &[u8],
        mut emit: impl FnMut(usize, f32),
    ) {
        let stride = query.len() * 2;
        let mut pairs = rows.chunks_exact(stride * 2);
        let end = query.len() / 16 * 16;
        let tail = &query[end..];
        let mut row_index = 0;

        for pair in pairs.by_ref() {
            let (left, right) = pair.split_at(stride);
            let mut left_sums = [vdupq_n_f32(0.0); 4];
            let mut right_sums = [vdupq_n_f32(0.0); 4];
            for position in (0..end).step_by(16) {
                // Each row and query contain 16 coordinates at this position.
                unsafe {
                    let (a, b) = halves(left.as_ptr().add(position * 2));
                    let (c, d) = halves(left.as_ptr().add((position + 8) * 2));
                    let (e, f) = halves(right.as_ptr().add(position * 2));
                    let (g, h) = halves(right.as_ptr().add((position + 8) * 2));
                    for (lane, (left_values, right_values)) in
                        [a, b, c, d].into_iter().zip([e, f, g, h]).enumerate()
                    {
                        let q = vld1q_f32(query.as_ptr().add(position + lane * 4));
                        left_sums[lane] = vfmaq_f32(left_sums[lane], q, left_values);
                        right_sums[lane] = vfmaq_f32(right_sums[lane], q, right_values);
                    }
                }
            }

            for (sums, row) in [(left_sums, left), (right_sums, right)] {
                let [a, b, c, d] = sums;
                let score = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)))
                    + scalar::<2>(tail, &row[end * 2..], half_value);
                emit(row_index, score);
                row_index += 1;
            }
        }
        if pairs.remainder().len() >= stride {
            // Use the original one-row kernel for a final unpaired row.
            unsafe {
                scan::<2>(
                    query,
                    pairs.remainder(),
                    |index, score| emit(row_index + index, score),
                    halves,
                    half_value,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn halves(ptr: *const u8) -> (float32x4_t, float32x4_t) {
        let low;
        let high;
        // Use the widening conversions available on AArch64 NEON. Loading
        // bytes keeps the operation valid for a row on an unaligned boundary.
        unsafe {
            let packed = vld1q_u8(ptr);
            asm!(
                "fcvtl {low:v}.4s, {packed:v}.4h",
                "fcvtl2 {high:v}.4s, {packed:v}.8h",
                low = out(vreg) low,
                high = out(vreg) high,
                packed = in(vreg) packed,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        (low, high)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn sum_in_order(sum: f32, products: float32x4_t) -> f32 {
        // Preserve the scalar dot product's left-to-right accumulation order.
        let sum = sum + vgetq_lane_f32::<0>(products);
        let sum = sum + vgetq_lane_f32::<1>(products);
        let sum = sum + vgetq_lane_f32::<2>(products);
        sum + vgetq_lane_f32::<3>(products)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ordered_bf16_products(
        sum: f32,
        input: *const u8,
        low_query: float32x4_t,
        high_query: float32x4_t,
    ) -> f32 {
        // A full block is eight coordinates. Byte loads accept unaligned rows.
        let bits = vreinterpretq_u16_u8(unsafe { vld1q_u8(input) });
        let nan = vcgtq_u16(vandq_u16(bits, vdupq_n_u16(0x7fff)), vdupq_n_u16(0x7f80));
        // Quiet signaling NaNs while retaining the payload, matching half::bf16.
        let bits = vorrq_u16(bits, vandq_u16(nan, vdupq_n_u16(0x0040)));
        let low = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(bits))));
        let high = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(bits)));
        let sum = sum_in_order(sum, vmulq_f32(low_query, low));
        sum_in_order(sum, vmulq_f32(high_query, high))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ordered_bf16_tile<const ROWS: usize>(
        groups: &[[f32; 8]],
        tail_query: &[f32],
        rows: [&[u8]; ROWS],
    ) -> [f32; ROWS] {
        // f32::sum starts at negative zero to retain a negative-zero dot product.
        let mut sums = [-0.0_f32; ROWS];
        for (index, q) in groups.iter().enumerate() {
            let offset = index * 16;
            // The tile holds full rows, so all eight lanes of each row and query are present.
            unsafe {
                let low_query = vld1q_f32(q.as_ptr());
                let high_query = vld1q_f32(q.as_ptr().add(4));
                for (sum, row) in sums.iter_mut().zip(rows) {
                    *sum = ordered_bf16_products(
                        *sum,
                        row.as_ptr().add(offset),
                        low_query,
                        high_query,
                    );
                }
            }
        }
        let tail_offset = groups.len() * 16;
        for (sum, row) in sums.iter_mut().zip(rows) {
            for (q, &x) in tail_query.iter().zip(row[tail_offset..].as_chunks::<2>().0) {
                *sum += q * bf16::from_le_bytes(x).to_f32();
            }
        }
        sums
    }

    #[cold]
    #[inline(never)]
    fn legacy_bf16_nan_score(query: &[f32], row: &[u8]) -> f32 {
        // The SIMD arithmetic can select a different NaN payload when several
        // products are NaNs. Keep the legacy scalar order for ranking such rows.
        scalar_bf16_score(query, row)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_bf16(query: &[f32], rows: &[u8], mut emit: impl FnMut(usize, f32)) {
        let stride = query.len() * 2;
        let (groups, tail_query) = query.as_chunks::<8>();
        let mut tiles = rows.chunks_exact(stride * 4);
        let mut index = 0;
        for tile in tiles.by_ref() {
            let (left, right) = tile.split_at(stride * 2);
            let (first, second) = left.split_at(stride);
            let (third, fourth) = right.split_at(stride);
            // Each slice has exactly one row of query.len() BF16 values.
            let tile_rows = [first, second, third, fourth];
            let scores = unsafe { ordered_bf16_tile(groups, tail_query, tile_rows) };
            for (row, score) in tile_rows.into_iter().zip(scores) {
                let score = if score.is_nan() {
                    legacy_bf16_nan_score(query, row)
                } else {
                    score
                };
                emit(index, score);
                index += 1;
            }
        }
        for row in tiles.remainder().chunks_exact(stride) {
            // chunks_exact returned a complete row.
            let [score] = unsafe { ordered_bf16_tile(groups, tail_query, [row]) };
            let score = if score.is_nan() {
                legacy_bf16_nan_score(query, row)
            } else {
                score
            };
            emit(index, score);
            index += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{scalar, scan_rows};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scan<const WIDTH: usize>(
        query: &[f32],
        rows: &[u8],
        emit: impl FnMut(usize, f32),
        decode: unsafe fn(*const u8) -> __m256,
        tail: fn(&[u8]) -> f32,
    ) {
        scan_rows::<WIDTH>(query, rows, emit, |query, row| {
            let end = query.len() / 32 * 32;
            let mut acc = [_mm256_setzero_ps(); 4];
            for offset in (0..end).step_by(32) {
                for (lane, sum) in acc.iter_mut().enumerate() {
                    let index = offset + 8 * lane;
                    // Each load fits in this 32-coordinate block.
                    unsafe {
                        let q = _mm256_loadu_ps(query.as_ptr().add(index));
                        let x = decode(row.as_ptr().add(index * WIDTH));
                        *sum = _mm256_fmadd_ps(q, x, *sum);
                    }
                }
            }
            let [a, b, c, d] = acc;
            let sum = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
            let mut lanes = [0.0; 8];
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
            lanes.iter().sum::<f32>() + scalar::<WIDTH>(&query[end..], &row[end * WIDTH..], tail)
        });
    }

    #[target_feature(enable = "avx,f16c")]
    #[inline]
    pub(super) unsafe fn halves(ptr: *const u8) -> __m256 {
        _mm256_cvtph_ps(unsafe { _mm_loadu_si128(ptr.cast()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn half_pair_scan_matches_single_row_kernel_score_bits() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        for dim in [1, 15, 16, 17, 31, 32, 129, 384, 385] {
            let query: Vec<_> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) / 11.0).collect();
            for row_count in [0, 1, 2, 5] {
                let mut data = vec![0];
                for i in 0..row_count * dim {
                    let value = ((i * 1237 % 1663) as f32 - 831.0) / 337.0;
                    data.extend_from_slice(&f16::from_f32(value).to_le_bytes());
                }
                let mut expected = Vec::new();
                // Compare to the original NEON FP16 implementation.
                unsafe {
                    arm::scan::<2>(
                        &query,
                        &data[1..],
                        |row, score| {
                            expected.push((row, score.to_bits()));
                        },
                        arm::halves,
                        half_value,
                    );
                }
                let mut actual = Vec::new();
                scan_f16(&query, &data[1..], |row, score| {
                    actual.push((row, score.to_bits()));
                });
                assert_eq!(actual, expected, "dimension {dim}, rows {row_count}");
            }
        }
    }

    #[test]
    fn bf16_scan_matches_scalar_score_bits_and_locators() {
        for dim in [1, 7, 8, 9, 15, 16, 17, 129, 384, 385] {
            let query: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) / 11.0).collect();
            let mut rows = vec![0];
            for i in 0..5 * dim {
                let value = ((i * 1237 % 1663) as f32 - 831.0) / 337.0;
                rows.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
            // The final vector block can start at an unaligned byte offset.
            let data = &rows[1..];
            let expected: Vec<_> = data
                .chunks_exact(dim * 2)
                .map(|row| {
                    query
                        .iter()
                        .zip(row.as_chunks::<2>().0)
                        .map(|(q, &x)| q * bf16::from_le_bytes(x).to_f32())
                        .sum::<f32>()
                        .to_bits()
                })
                .collect();
            let mut seen = 0;
            scan_bf16(&query, data, |row, actual| {
                assert_eq!(row, seen);
                assert_eq!(
                    actual.to_bits(),
                    expected[row],
                    "dimension {dim}, row {row}"
                );
                seen += 1;
            });
            assert_eq!(seen, expected.len());
        }
    }

    #[test]
    fn bf16_scan_preserves_signed_zero_and_quiets_nan() {
        let query = [1.0_f32; 17];
        let mut rows = Vec::new();
        for bits in [0x8000_u16, 0x7f81, 0xff82, 0x7f80, 0xff80, 0x0001] {
            let row = [bits.to_le_bytes(); 17];
            let expected: f32 = query
                .iter()
                .zip(&row)
                .map(|(q, &x)| q * bf16::from_le_bytes(x).to_f32())
                .sum();
            rows.clear();
            rows.extend(row.into_iter().flatten());
            scan_bf16(&query, &rows, |row, actual| {
                assert_eq!(row, 0);
                assert_eq!(actual.to_bits(), expected.to_bits(), "BF16 bits {bits:x}");
            });
        }
    }

    #[test]
    fn bf16_scan_matches_scalar_nan_order_in_full_and_trailing_rows() {
        let query = [1.0_f32; 8];
        let positive_first = [0x7fc1_u16, 0xffc2, 0, 0, 0, 0, 0, 0];
        let negative_first = [0xffc3_u16, 0x7fc4, 0, 0, 0, 0, 0, 0];
        let data: Vec<_> = [
            positive_first,
            negative_first,
            [0x3f80; 8],
            [0; 8],
            positive_first,
        ]
        .into_iter()
        .flatten()
        .flat_map(u16::to_le_bytes)
        .collect();
        let data = std::hint::black_box(data);
        let expected: Vec<_> = data
            .chunks_exact(16)
            .map(|row| scalar_bf16_score(&query, row).to_bits())
            .collect();
        let mut actual = Vec::new();
        scan_bf16(&query, &data, |row, score| {
            assert_eq!(actual.len(), row);
            actual.push(score.to_bits());
        });
        assert_eq!(actual, expected);
    }

    #[test]
    fn compact_kernels_match_decoded_scores_for_signed_and_unaligned_rows() {
        for dim in [1, 15, 16, 31, 32, 129, 384] {
            let query: Vec<f32> = (0..dim).map(|i| ((i % 11) as f32 - 5.0) / 16.0).collect();
            let values: Vec<i8> = (0..5 * dim).map(|i| (i % 255 - 127) as i8).collect();
            let mut halves = vec![0];
            halves.extend(
                values
                    .iter()
                    .flat_map(|&x| f16::from_f32(x as f32 / 32.0).to_le_bytes()),
            );

            let expected: Vec<f32> = values
                .chunks_exact(dim as usize)
                .map(|row| query.iter().zip(row).map(|(&q, &x)| q * x as f32).sum())
                .collect();
            let mut half_scores = Vec::new();
            scan_f16(&query, &halves[1..], |row, score| {
                assert_eq!(half_scores.len(), row);
                half_scores.push(score * 32.0);
            });
            assert_eq!(half_scores, expected);
        }
    }
}
