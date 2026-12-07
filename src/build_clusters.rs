//! Sampled spherical k-means used at both levels of an IVF2 build.

use std::collections::HashSet;
use std::thread;

const TRAIN_BATCH: usize = 1024;
const ITERATIONS: usize = 16;

/// SplitMix64 keeps sampling repeatable across platforms and worker counts.
fn random_index(state: &mut u64, limit: usize) -> usize {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut bits = *state;
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((u128::from(bits ^ (bits >> 31)) * limit as u128) >> 64) as usize
}

fn sample_rows(rows: &[usize], size: usize, mut seed: u64) -> Vec<usize> {
    if size >= rows.len() / 2 {
        let mut shuffled = rows.to_vec();
        for first in 0..size {
            let other = first + random_index(&mut seed, rows.len() - first);
            shuffled.swap(first, other);
        }
        shuffled.truncate(size);
        return shuffled;
    }
    let mut seen = HashSet::with_capacity(size);
    let mut sample = Vec::with_capacity(size);
    while sample.len() < size {
        let index = random_index(&mut seed, rows.len());
        if seen.insert(index) {
            sample.push(rows[index]);
        }
    }
    sample
}

fn normalize(row: &mut [f32]) {
    // Use f64 for norms so both tiny and very large finite FP32 inputs are safe.
    let norm = row
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    let scale = norm.max(1e-8).recip();
    for x in row {
        *x = (f64::from(*x) * scale) as f32;
    }
}

fn gather_normalized(vectors: &[f32], dim: usize, rows: &[usize], out: &mut Vec<f32>) {
    out.clear();
    out.reserve(rows.len() * dim);
    for &row in rows {
        let offset = row * dim;
        out.extend_from_slice(&vectors[offset..offset + dim]);
    }
    for row in out.chunks_exact_mut(dim) {
        normalize(row);
    }
}

/// Multiply row-major vectors by the transpose of the row-major centroid table.
fn score(points: &[f32], centers: &[f32], dim: usize, scores: &mut [f32]) {
    let rows = points.len() / dim;
    let count = centers.len() / dim;
    assert_eq!(points.len(), rows * dim);
    assert_eq!(centers.len(), count * dim);
    assert_eq!(scores.len(), rows * count);
    // The validated slice lengths cover every element of A, B and C. Output
    // strides describe disjoint row-major elements, and the inputs are read-only.
    unsafe {
        matrixmultiply::sgemm(
            rows,
            dim,
            count,
            1.0,
            points.as_ptr(),
            dim as isize,
            1,
            centers.as_ptr(),
            1,
            dim as isize,
            0.0,
            scores.as_mut_ptr(),
            count as isize,
            1,
        );
    }
}

fn score_training_batch(
    points: &[f32],
    centers: &[f32],
    dim: usize,
    scores: &mut [f32],
    threads: usize,
) {
    let rows = points.len() / dim;
    let count = centers.len() / dim;
    let workers = threads.min(rows.div_ceil(128));
    if workers <= 1 || points.len().saturating_mul(count) < 2_000_000 {
        score(points, centers, dim, scores);
        return;
    }
    let block = rows.div_ceil(workers);
    thread::scope(|scope| {
        for (x, y) in points
            .chunks(block * dim)
            .zip(scores.chunks_mut(block * count))
        {
            scope.spawn(move || score(x, centers, dim, y));
        }
    });
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &value) in values.iter().enumerate().skip(1) {
        if value > values[best] {
            best = i;
        }
    }
    best
}

fn train(sample: &[f32], dim: usize, count: usize, threads: usize) -> Vec<f32> {
    let sample_rows = sample.len() / dim;
    let mut centers = Vec::with_capacity(count * dim);
    for i in 0..count {
        let offset = (i % sample_rows) * dim;
        centers.extend_from_slice(&sample[offset..offset + dim]);
    }
    let mut sums = vec![0.0; centers.len()];
    let mut counts = vec![0usize; count];
    let mut penalties = vec![0.0; count];
    let mut scores = vec![0.0; TRAIN_BATCH.min(sample_rows) * count];
    for _ in 0..ITERATIONS {
        sums.fill(0.0);
        counts.fill(0);
        for points in sample.chunks(TRAIN_BATCH * dim) {
            let batch_scores = &mut scores[..(points.len() / dim) * count];
            score_training_batch(points, &centers, dim, batch_scores, threads);
            // Match the reference trainer's occupancy penalty at each batch boundary.
            let largest = counts.iter().copied().max().unwrap().max(1) as f32;
            for (penalty, &seen) in penalties.iter_mut().zip(&counts) {
                *penalty = 0.1 * (seen as f32 / largest);
            }
            for (point, candidates) in points
                .chunks_exact(dim)
                .zip(batch_scores.chunks_exact_mut(count))
            {
                for (s, &penalty) in candidates.iter_mut().zip(&penalties) {
                    *s -= penalty;
                }
                let label = argmax(candidates);
                counts[label] += 1;
                let sum = &mut sums[label * dim..(label + 1) * dim];
                for (a, b) in sum.iter_mut().zip(point) {
                    *a += b;
                }
            }
        }
        for ((sum, old), &n) in sums
            .chunks_exact_mut(dim)
            .zip(centers.chunks_exact(dim))
            .zip(&counts)
        {
            if n == 0 {
                sum.copy_from_slice(old);
            } else {
                let inverse = 1.0 / n as f32;
                for x in sum.iter_mut() {
                    *x *= inverse;
                }
                normalize(sum);
            }
        }
        if counts.contains(&0) {
            // Re-seed empty clusters with members of the largest cluster under the updated tree.
            let most = counts.iter().copied().max().unwrap();
            let largest = counts.iter().position(|&n| n == most).unwrap();
            let empty: Vec<usize> = (0..count).filter(|&i| counts[i] == 0).collect();
            let mut donors = Vec::with_capacity(empty.len());
            for (batch, points) in sample.chunks(TRAIN_BATCH * dim).enumerate() {
                let batch_scores = &mut scores[..(points.len() / dim) * count];
                score_training_batch(points, &sums, dim, batch_scores, threads);
                for (i, row) in batch_scores.chunks_exact(count).enumerate() {
                    if argmax(row) == largest {
                        donors.push(batch * TRAIN_BATCH + i);
                        if donors.len() == empty.len() {
                            break;
                        }
                    }
                }
                if donors.len() == empty.len() {
                    break;
                }
            }
            if donors.is_empty() {
                donors.extend(0..empty.len().min(sample_rows));
            }
            for (target, donor) in empty.into_iter().zip(donors) {
                sums[target * dim..(target + 1) * dim]
                    .copy_from_slice(&sample[donor * dim..(donor + 1) * dim]);
            }
        }
        if centers == sums {
            break;
        }
        std::mem::swap(&mut centers, &mut sums);
    }
    centers
}

fn assign(vectors: &[f32], dim: usize, centers: &[f32], rows: &[usize], labels: &mut [usize]) {
    let count = centers.len() / dim;
    let mut points = Vec::new();
    let mut scores = vec![0.0; TRAIN_BATCH.min(rows.len()) * count];
    for (batch, output) in rows.chunks(TRAIN_BATCH).zip(labels.chunks_mut(TRAIN_BATCH)) {
        gather_normalized(vectors, dim, batch, &mut points);
        let tiles = &mut scores[..batch.len() * count];
        score(&points, centers, dim, tiles);
        for (label, tile) in output.iter_mut().zip(tiles.chunks_exact(count)) {
            *label = argmax(tile);
        }
    }
}

pub(crate) fn split(
    vectors: &[f32],
    dim: usize,
    rows: &[usize],
    count: usize,
    seed: u64,
    threads: usize,
) -> (Vec<f32>, Vec<Vec<usize>>) {
    let mut groups = vec![Vec::new(); count];
    if rows.is_empty() {
        return (vec![0.0; count * dim], groups);
    }
    let size = rows.len().min(4096.max(16 * count));
    let mut sample = Vec::new();
    gather_normalized(vectors, dim, &sample_rows(rows, size, seed), &mut sample);
    let centers = train(&sample, dim, count, threads);
    drop(sample);
    if count == 1 {
        groups[0].extend_from_slice(rows);
        return (centers, groups);
    }
    let mut labels = vec![0; rows.len()];
    let workers = threads.min(rows.len().div_ceil(TRAIN_BATCH)).max(1);
    if workers == 1 {
        assign(vectors, dim, &centers, rows, &mut labels);
    } else {
        let block = rows.len().div_ceil(workers);
        let centers = &centers;
        thread::scope(|scope| {
            for (chunk, labels) in rows.chunks(block).zip(labels.chunks_mut(block)) {
                scope.spawn(move || assign(vectors, dim, centers, chunk, labels));
            }
        });
    }
    for (&row, label) in rows.iter().zip(labels) {
        groups[label].push(row);
    }
    (centers, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_assignments_preserve_order_and_cover_degenerate_groups() {
        let vectors = [1., 0., 0., 2., 100., 0., 0., 0., 0., 1.];
        let (centers, groups) = split(&vectors, 2, &[0, 1, 2, 3, 4], 2, 317, 1);
        assert_eq!(centers.len(), 4);
        assert!(groups.iter().all(|rows| rows.is_sorted()));
        assert!(
            groups
                .iter()
                .any(|rows| rows.contains(&0) && rows.contains(&2))
        );
        assert!(
            groups
                .iter()
                .any(|rows| rows.contains(&1) && rows.contains(&4))
        );
        assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), 5);
        assert_eq!(
            split(&vectors, 2, &[], 3, 317, 1),
            (vec![0.; 6], vec![vec![]; 3])
        );
        let (centers, groups) = split(&vectors, 2, &[3], 3, 317, 1);
        assert_eq!(centers, vec![0.; 6]);
        assert_eq!(groups, vec![vec![3], vec![], vec![]]);
    }
}
