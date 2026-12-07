use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::{IndexError, LeafId, dot, error::Result};

#[derive(Default)]
struct RouteScratch {
    parents: Vec<usize>,
    joint_scores: Vec<(usize, f64)>,
    normalized: Vec<f32>,
}

thread_local! {
    // Queries on different caller threads can route without a shared lock.
    static ROUTE_SCRATCH: RefCell<RouteScratch> = RefCell::default();
}

pub(crate) struct NativeRouter {
    top: Arc<[f32]>,
    children: Arc<[Vec<f32>]>,
    dim: usize,
    max_norm: f64,
}

impl NativeRouter {
    pub(crate) fn coarse_centroids(&self) -> &[f32] {
        &self.top
    }

    pub(crate) fn from_centroids(top: Vec<f32>, children: Vec<Vec<f32>>, dim: usize) -> Self {
        let mut max_norm = 1.0_f64;
        for row in std::iter::once(&top)
            .chain(&children)
            .flat_map(|matrix| matrix.chunks_exact(dim))
        {
            let row_norm = norm(row);
            if !row_norm.is_finite() {
                max_norm = f64::INFINITY;
                break;
            }
            max_norm = max_norm.max(row_norm);
        }
        Self {
            top: top.into(),
            children: children.into(),
            dim,
            max_norm,
        }
    }

    pub(crate) fn joint_leaves(&self, query: &[f32], leaf_count: usize) -> Option<Vec<LeafId>> {
        self.joint_leaves_where(query, leaf_count, |_| true, |_, _| true)
    }

    pub(crate) fn joint_leaves_where(
        &self,
        query: &[f32],
        leaf_count: usize,
        parent_matches: impl Fn(usize) -> bool,
        leaf_matches: impl Fn(usize, usize) -> bool,
    ) -> Option<Vec<LeafId>> {
        if query.len() != self.dim || !self.max_norm.is_finite() {
            return None;
        }
        if leaf_count == 0 {
            return Some(Vec::new());
        }
        let length = norm(query);
        if !length.is_finite() {
            return None;
        }
        let scale = length.max(1e-8).recip();
        let margin = self.max_norm * 4.0 * self.dim as f64 * f64::from(f32::EPSILON);
        let top_count = leaf_count.isqrt().max(1);
        let children_per_parent = self.children[0].len() / self.dim;
        // Joint leaf IDs use a rectangular centroid hierarchy.
        if self
            .children
            .iter()
            .any(|rows| rows.len() / self.dim != children_per_parent)
        {
            return None;
        }
        ROUTE_SCRATCH.with(|scratch| {
            let RouteScratch {
                parents,
                joint_scores,
                normalized,
                ..
            } = &mut *scratch.borrow_mut();
            normalized.clear();
            normalized.extend(query.iter().map(|&value| (f64::from(value) * scale) as f32));

            joint_scores.clear();
            dot::scan_f32(normalized, &self.top, |id, score| {
                if parent_matches(id) {
                    joint_scores.push((id, f64::from(score)));
                }
            });
            select_joint_prefix(
                joint_scores,
                top_count,
                margin,
                |id| &self.top[id * self.dim..(id + 1) * self.dim],
                normalized,
            );
            parents.clear();
            parents.extend(joint_scores.iter().map(|&(id, _)| id));

            joint_scores.clear();
            for &parent in parents.iter() {
                dot::scan_f32(normalized, &self.children[parent], |id, score| {
                    if leaf_matches(parent, id) {
                        joint_scores.push((parent * children_per_parent + id, f64::from(score)));
                    }
                });
            }
            select_joint_prefix(
                joint_scores,
                leaf_count,
                margin,
                |id| {
                    let child = id % children_per_parent;
                    &self.children[id / children_per_parent]
                        [child * self.dim..(child + 1) * self.dim]
                },
                normalized,
            );
            Some(
                joint_scores
                    .iter()
                    .map(|&(id, _)| (id / children_per_parent, id % children_per_parent))
                    .collect(),
            )
        })
    }

    pub(crate) fn open(root: &Path) -> Result<Self> {
        let path = root.join("centroids.safetensors");
        let data = std::fs::read(&path)?;
        let invalid = |error| IndexError::invalid(format!("{}: {error}", path.display()));
        let tensors = SafeTensors::deserialize(&data).map_err(invalid)?;
        let parents = tensors.tensor("ivf0").map_err(invalid)?;
        let children = tensors.tensor("ivf1").map_err(invalid)?;
        let &[parent_count, leaves_per_parent, dim] = children.shape() else {
            return Err(IndexError::invalid(
                "ivf1 must be a rectangular centroid hierarchy",
            ));
        };
        if parents.shape() != [parent_count, dim]
            || parent_count == 0
            || leaves_per_parent == 0
            || dim == 0
        {
            return Err(IndexError::invalid("invalid centroid dimensions"));
        }
        let top = centroid_values(&parents)?;
        let children = centroid_values(&children)?
            .chunks_exact(leaves_per_parent * dim)
            .map(<[f32]>::to_vec)
            .collect();
        Ok(Self::from_centroids(top, children, dim))
    }

    pub(crate) fn shape(&self) -> (usize, usize, usize) {
        (
            self.children.len(),
            self.children[0].len() / self.dim,
            self.dim,
        )
    }
}

fn select_joint_prefix<'a>(
    scores: &mut Vec<(usize, f64)>,
    count: usize,
    margin: f64,
    centroid: impl Fn(usize) -> &'a [f32],
    query: &[f32],
) {
    let order =
        |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if count < scores.len() {
        let (_, &mut (_, cutoff), omitted) = scores.select_nth_unstable_by(count - 1, order);
        // Resolve close membership decisions in higher precision without
        // rerouting the whole query or calling back into Python.
        if omitted.iter().any(|&(_, score)| cutoff - score <= margin) {
            for (id, score) in scores
                .iter_mut()
                .filter(|(_, score)| (*score - cutoff).abs() <= margin)
            {
                *score = query
                    .iter()
                    .zip(centroid(*id))
                    .map(|(&q, &c)| f64::from(q) * f64::from(c))
                    .sum();
            }
            scores.select_nth_unstable_by(count - 1, order);
        }
        scores.truncate(count);
    }
    scores.sort_unstable_by(order);
}

fn norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn centroid_values(tensor: &TensorView<'_>) -> Result<Vec<f32>> {
    if tensor.dtype() != Dtype::F32 {
        return Err(IndexError::invalid("expected FP32 centroids"));
    }
    tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| {
            let value = f32::from_le_bytes(bytes);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(IndexError::invalid("centroids must be finite"))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::select_joint_prefix;

    #[test]
    fn joint_prefix_refines_close_cutoffs_and_breaks_exact_ties_by_id() {
        let centroids = [[0.999], [1.001], [1.001]];
        let mut scores = vec![(0, 1.002), (2, 1.0), (1, 1.0)];
        select_joint_prefix(&mut scores, 1, 0.01, |id| &centroids[id], &[1.0]);
        assert_eq!(scores, [(1, f64::from(centroids[1][0]))]);
    }
}
