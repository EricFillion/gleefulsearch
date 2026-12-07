/// Dispatch once per leaf and keep the scoring and result loop together so
/// fixed-size rows can be scored without an indirect call per vector.
pub(crate) fn scan_f32(query: &[f32], rows: &[f32], mut emit: impl FnMut(usize, f32)) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // The runtime check guarantees the NEON instructions are available.
        unsafe { scan_neon(query, rows, emit) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // The runtime checks guarantee both target features are available.
        unsafe { scan_avx2(query, rows, emit) };
        return;
    }
    for (index, row) in rows.chunks_exact(query.len()).enumerate() {
        emit(index, scalar(query, row));
    }
}

fn scalar(query: &[f32], row: &[f32]) -> f32 {
    query.iter().zip(row).map(|(q, x)| q * x).sum()
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn scan_rows(
    query: &[f32],
    rows: &[f32],
    mut emit: impl FnMut(usize, f32),
    score: impl Fn(&[f32], &[f32]) -> f32,
) {
    // Common embedding dimensions and SIFT's one-coordinate L2 lift.
    match query.len() {
        128 => scan_fixed::<128>(query, rows, emit, score),
        129 => scan_fixed::<129>(query, rows, emit, score),
        384 => scan_fixed::<384>(query, rows, emit, score),
        _ => {
            for (index, row) in rows.chunks_exact(query.len()).enumerate() {
                emit(index, score(query, row));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn scan_fixed<const DIM: usize>(
    query: &[f32],
    rows: &[f32],
    mut emit: impl FnMut(usize, f32),
    score: impl Fn(&[f32], &[f32]) -> f32,
) {
    let query: &[f32; DIM] = query.try_into().expect("validated query dimension");
    for (index, row) in rows.as_chunks::<DIM>().0.iter().enumerate() {
        emit(index, score(query, row));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_neon(query: &[f32], rows: &[f32], emit: impl FnMut(usize, f32)) {
    match query.len() {
        128 => unsafe { scan_neon_fixed::<128>(query, rows, emit) },
        129 => unsafe { scan_neon_fixed::<129>(query, rows, emit) },
        384 => unsafe { scan_neon_fixed::<384>(query, rows, emit) },
        _ => scan_rows(query, rows, emit, |query, row| unsafe { neon(query, row) }),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn scan_neon_fixed<const DIM: usize>(
    query: &[f32],
    rows: &[f32],
    mut emit: impl FnMut(usize, f32),
) {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let query: &[f32; DIM] = query.try_into().expect("validated query dimension");
    let (groups, trailing_rows) = rows.as_chunks::<DIM>().0.as_chunks::<4>();
    let end = DIM / 16 * 16;
    for (group_index, group) in groups.iter().enumerate() {
        // Keep four independent accumulators per row and reuse query loads
        // across four consecutive vectors.
        let mut accumulators = [[vdupq_n_f32(0.0); 4]; 4];
        for offset in (0..end).step_by(16) {
            for lane in 0..4 {
                let index = offset + lane * 4;
                // Every load lies inside this sixteen-float block.
                let q = unsafe { vld1q_f32(query.as_ptr().add(index)) };
                for (row, acc) in group.iter().zip(&mut accumulators) {
                    let x = unsafe { vld1q_f32(row.as_ptr().add(index)) };
                    acc[lane] = vfmaq_f32(acc[lane], q, x);
                }
            }
        }
        for (within_group, (row, [a, b, c, d])) in group.iter().zip(accumulators).enumerate() {
            let score = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
            emit(
                group_index * 4 + within_group,
                score + scalar(&query[end..], &row[end..]),
            );
        }
    }
    for (index, row) in trailing_rows.iter().enumerate() {
        emit(groups.len() * 4 + index, unsafe { neon(query, row) });
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon(query: &[f32], row: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut accumulators = [vdupq_n_f32(0.0); 4];
    let end = query.len().min(row.len()) / 16 * 16;
    for offset in (0..end).step_by(16) {
        for (lane, accumulator) in accumulators.iter_mut().enumerate() {
            let index = offset + lane * 4;
            // Each four-float load is inside the current sixteen-float block.
            let (q, x) = unsafe {
                (
                    vld1q_f32(query.as_ptr().add(index)),
                    vld1q_f32(row.as_ptr().add(index)),
                )
            };
            *accumulator = vfmaq_f32(*accumulator, q, x);
        }
    }
    let [a, b, c, d] = accumulators;
    vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d))) + scalar(&query[end..], &row[end..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_avx2(query: &[f32], rows: &[f32], mut emit: impl FnMut(usize, f32)) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    // Interleave two independent dot products, sharing each query load.
    // Keep the four accumulator lanes and final addition order of avx2.
    let dim = query.len();
    let end = dim / 32 * 32;
    let mut pairs = rows.chunks_exact(dim * 2);
    for (pair, rows) in pairs.by_ref().enumerate() {
        let (left, right) = rows.split_at(dim);
        let mut a = [_mm256_setzero_ps(); 4];
        let mut b = [_mm256_setzero_ps(); 4];
        for offset in (0..end).step_by(32) {
            for lane in 0..4 {
                let index = offset + lane * 8;
                // Each row is dim floats and every load fits in this block.
                unsafe {
                    let q = _mm256_loadu_ps(query.as_ptr().add(index));
                    a[lane] =
                        _mm256_fmadd_ps(q, _mm256_loadu_ps(left.as_ptr().add(index)), a[lane]);
                    b[lane] =
                        _mm256_fmadd_ps(q, _mm256_loadu_ps(right.as_ptr().add(index)), b[lane]);
                }
            }
        }
        for (i, (row, [a, b, c, d])) in [(left, a), (right, b)].into_iter().enumerate() {
            let mut lanes = [0.0_f32; 8];
            unsafe {
                _mm256_storeu_ps(
                    lanes.as_mut_ptr(),
                    _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)),
                );
            }
            emit(
                2 * pair + i,
                lanes.iter().sum::<f32>() + scalar(&query[end..], &row[end..]),
            );
        }
    }
    if let Some(row) = pairs.remainder().get(..dim) {
        emit(rows.len() / dim - 1, unsafe { avx2(query, row) });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2(query: &[f32], row: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let mut accumulators = [_mm256_setzero_ps(); 4];
    let end = query.len().min(row.len()) / 32 * 32;
    for offset in (0..end).step_by(32) {
        for (lane, accumulator) in accumulators.iter_mut().enumerate() {
            let index = offset + lane * 8;
            // Each eight-float load is inside the current thirty-two-float block.
            let (q, x) = unsafe {
                (
                    _mm256_loadu_ps(query.as_ptr().add(index)),
                    _mm256_loadu_ps(row.as_ptr().add(index)),
                )
            };
            *accumulator = _mm256_fmadd_ps(q, x, *accumulator);
        }
    }
    let [a, b, c, d] = accumulators;
    let mut lanes = [0.0_f32; 8];
    // The destination has space for the complete AVX register.
    unsafe {
        _mm256_storeu_ps(
            lanes.as_mut_ptr(),
            _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)),
        );
    }
    lanes.iter().sum::<f32>() + scalar(&query[end..], &row[end..])
}

#[cfg(test)]
mod tests {
    use super::{scalar, scan_f32};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn paired_avx2_scores_match_individual_rows_bit_for_bit() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        for dim in [1, 7, 32, 65, 100, 317, 768, 1536] {
            let query: Vec<_> = (0..dim)
                .map(|i| ((i * 17 % 37) as f32 - 19.0) / 37.0)
                .collect();
            let rows: Vec<_> = (0..5 * dim)
                .map(|i| ((i * 23 % 227) as f32 - 100.0) / 151.0)
                .collect();
            let mut paired = Vec::new();
            unsafe {
                super::scan_avx2(&query, &rows, |i, score| paired.push((i, score.to_bits())))
            };
            let individual: Vec<_> = rows
                .chunks_exact(dim)
                .enumerate()
                .map(|(i, row)| (i, unsafe { super::avx2(&query, row) }.to_bits()))
                .collect();
            assert_eq!(paired, individual, "dimension {dim}");
        }
    }

    #[test]
    fn selected_kernel_matches_scalar_with_and_without_a_tail() {
        let query: Vec<f32> = (0..384).map(|i| (i % 13) as f32 * 0.031).collect();
        for dim in [1, 15, 16, 31, 32, 128, 129, 384] {
            let rows: Vec<f32> = (0..dim * 5)
                .map(|i| (i % 7) as f32 * -0.023 + 0.1)
                .collect();
            let mut observed = 0;
            scan_f32(&query[..dim], &rows, |index, actual| {
                assert_eq!(index, observed);
                let expected = scalar(&query[..dim], &rows[dim * index..dim * (index + 1)]);
                assert!(
                    (actual - expected).abs() < 5.0e-6,
                    "{dim}: {actual} vs {expected}"
                );
                observed += 1;
            });
            assert_eq!(observed, 5);
        }
    }
}
