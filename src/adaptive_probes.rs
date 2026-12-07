use crate::error::{IndexError, Result};
use serde::Deserialize;
use std::{fs::File, io::Read, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tree {
    version: usize,
    generation: String,
    k: usize,
    reference: usize,
    secondary: bool,
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Node {
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
    Leaf {
        effort: usize,
    },
}

pub(crate) struct AdaptiveProbes {
    tree: Tree,
    fingerprint: u64,
}

impl AdaptiveProbes {
    pub(crate) fn load(
        path: &Path,
        generation: &str,
        leaves: usize,
        secondary: bool,
    ) -> Result<Self> {
        const MAX_BYTES: usize = 16 * 1024;
        let mut bytes = Vec::new();
        File::open(path)?
            .take((MAX_BYTES + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_BYTES {
            return Err(IndexError::invalid("adaptive probe policy exceeds 16 KiB"));
        }
        Self::parse(&bytes, generation, leaves, secondary)
    }

    fn parse(bytes: &[u8], generation: &str, leaves: usize, secondary: bool) -> Result<Self> {
        let tree: Tree = serde_json::from_slice(bytes)
            .map_err(|e| IndexError::invalid(format!("invalid adaptive probe policy: {e}")))?;
        if tree.version != 1
            || generation.len() != 32
            || !generation.bytes().all(|b| b.is_ascii_hexdigit())
            || tree.generation != generation
            || tree.secondary != secondary
            || tree.k == 0
            || tree.reference == 0
            || tree.reference >= leaves
            || !(1..=15).contains(&tree.nodes.len())
        {
            return Err(IndexError::invalid(
                "adaptive probe policy does not match the active index",
            ));
        }
        let mut visited = [false; 15];
        let mut pending = vec![0];
        while let Some(id) = pending.pop() {
            if id >= tree.nodes.len() || visited[id] {
                return Err(IndexError::invalid("invalid adaptive probe tree edge"));
            }
            visited[id] = true;
            match tree.nodes[id] {
                Node::Leaf { effort } if (1..=leaves).contains(&effort) => {}
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } if feature < 8 && threshold.is_finite() => {
                    pending.extend([left, right]);
                }
                _ => return Err(IndexError::invalid("invalid adaptive probe tree node")),
            }
        }
        if visited[..tree.nodes.len()].contains(&false) {
            return Err(IndexError::invalid("unreachable adaptive probe tree node"));
        }
        Ok(Self {
            tree,
            fingerprint: fingerprint(bytes),
        })
    }

    pub(crate) fn generation(&self, base: Option<&str>) -> String {
        format!(
            "adaptive-{:016x}-{:016x}",
            self.fingerprint,
            fingerprint(base.unwrap_or("prepared").as_bytes())
        )
    }

    pub(crate) fn info(&self) -> serde_json::Value {
        serde_json::json!({"version":1, "k":self.tree.k, "reference":self.tree.reference,
            "secondary":self.tree.secondary, "nodes":self.tree.nodes.len(), "fingerprint":format!("{:016x}",self.fingerprint)})
    }

    pub(crate) fn select(
        &self,
        query: &[f32],
        coarse: &[f32],
        dimension: usize,
        k: usize,
        probes: usize,
        secondary: bool,
    ) -> usize {
        if self.tree.k != k
            || self.tree.reference != probes
            || self.tree.secondary != secondary
            || query.len() != dimension
        {
            return probes;
        }
        let norm = query
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() {
            return probes;
        }
        let unit: Vec<f32> = query
            .iter()
            .map(|&x| (f64::from(x) / norm.max(1e-8)) as f32)
            .collect();
        let mut scores = Vec::with_capacity(coarse.len() / dimension);
        crate::dot::scan_f32(&unit, coarse, |_, s| scores.push(s));
        if scores.is_empty() || scores.iter().any(|s| !s.is_finite()) {
            return probes;
        }
        let n = scores.len();
        let mean = scores.iter().map(|&s| f64::from(s)).sum::<f64>() / n as f64;
        let std = (scores
            .iter()
            .map(|&s| (f64::from(s) - mean).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt()
            .max(1e-8);
        scores.sort_unstable_by(|a, b| b.total_cmp(a));
        let top = scores[0];
        let margin = |i| f64::from(top - scores[i]) / std;
        // The calibration tree consumes float32 features, including its population standard deviation.
        let features = [
            top,
            mean as f32,
            std as f32,
            margin(1.min(n - 1)) as f32,
            margin(4.min(n - 1)) as f32,
            margin(n / 4) as f32,
            unit.iter().fold(0f32, |s, x| s.max(x.abs())),
            (unit.iter().map(|x| f64::from(x.abs())).sum::<f64>() / dimension as f64) as f32,
        ];
        let mut id = 0;
        loop {
            match self.tree.nodes[id] {
                Node::Leaf { effort } => return effort,
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    id = if f64::from(features[feature]) <= threshold {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }
}

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_tree_edges_and_request_profile() {
        let g = "123456789012345678901234567890ab";
        let mut model = json!({"version":1,"generation":g,"k":3,"reference":4,"secondary":false,
            "nodes":[{"feature":0,"threshold":0.5,"left":1,"right":2},{"effort":2},{"effort":6}]});
        let parse =
            |v: &serde_json::Value| AdaptiveProbes::parse(v.to_string().as_bytes(), g, 8, false);
        let policy = parse(&model).unwrap();
        let coarse = [1., 0., 0., 1.];
        assert_eq!(policy.select(&[0., 0.], &coarse, 2, 3, 4, false), 2);
        assert_eq!(policy.select(&[9., 0.], &coarse, 2, 3, 4, false), 6);
        assert_eq!(policy.select(&[9., 0.], &coarse, 2, 1, 4, false), 4);
        assert_eq!(policy.select(&[9., 0.], &coarse, 2, 3, 8, false), 8);
        assert_eq!(policy.select(&[9., 0.], &coarse, 2, 3, 4, true), 4);
        for edge in [0, 1, 99] {
            model["nodes"][0]["right"] = json!(edge);
            assert!(parse(&model).is_err());
        }
        model["nodes"][0]["right"] = json!(2);
        model["nodes"][1]["effort"] = json!(0);
        assert!(parse(&model).is_err());
    }
}
