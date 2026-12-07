use std::cmp::Reverse;
use std::fs::{self, File};
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

use crate::document_ids::DocumentIds;
use crate::error::{IndexError, Result};
use crate::{IndexStorage, LeafId, Match, TopHits, dot, sorted_matches};

const HEADER: usize = 64;

#[derive(Deserialize)]
struct Policy {
    enabled: bool,
    generation: String,
    dimension: usize,
    rank: usize,
    rows: usize,
    k: usize,
    multiplier: Option<usize>,
    file: Option<String>,
}

pub(crate) struct Projection {
    map: Mmap,
    basis_end: usize,
    rank: usize,
    dim: usize,
    pub(crate) k: usize,
    shortlist: usize,
    identity: String,
}

pub(crate) struct ProjectedQuery {
    values: Vec<f32>,
}

impl ProjectedQuery {
    pub(crate) fn scan(
        &self,
        bytes: &[u8],
        range: std::ops::Range<usize>,
        top: &mut TopHits,
        mut emit: impl FnMut(&mut TopHits, usize, f32),
    ) {
        if range.is_empty() {
            return;
        }
        let rank = self.values.len();
        let rows = bytemuck::cast_slice::<u8, f32>(bytes);
        dot::scan_f32(
            &self.values,
            &rows[range.start * rank..range.end * rank],
            |lane, score| {
                if crate::score_key(score) >= top.cutoff {
                    emit(top, range.start + lane, score);
                }
            },
        );
    }
}

impl Projection {
    pub(crate) fn open(root: &Path, dim: usize, ids: &DocumentIds) -> Result<Option<Self>> {
        let policy_bytes = match fs::read(root.join("projection-policy.json")) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let policy: Policy = serde_json::from_slice(&policy_bytes)
            .map_err(|e| IndexError::invalid(format!("invalid projection policy: {e}")))?;
        let invalid = || IndexError::invalid("projection does not match the prepared index");
        let generation = fs::read_to_string(root.join("index-generation"))?;
        if policy.generation != generation.trim()
            || policy.dimension != dim
            || ids.mapped_rows() != Some(policy.rows as u64)
        {
            return Err(invalid());
        }
        if !policy.enabled {
            return Ok(None);
        }
        let filename = policy.file.as_deref().ok_or_else(invalid)?;
        let key = filename
            .strip_prefix("projection-")
            .and_then(|s| s.strip_suffix(".bin"));
        if key.is_none_or(|key| key.len() != 32 || !key.bytes().all(|b| b.is_ascii_hexdigit()))
            || policy.k == 0
            || policy.rank == 0
            || policy.rank >= dim
        {
            return Err(invalid());
        }
        if cfg!(target_endian = "big") {
            return Err(IndexError::invalid(
                "projected FP32 scans require little-endian floats",
            ));
        }
        let shortlist = policy
            .multiplier
            .filter(|&m| m > 0)
            .and_then(|m| m.checked_mul(policy.k))
            .ok_or_else(invalid)?;
        let file = File::open(root.join(filename))?;
        // As for the other prepared index files, callers keep the published payload immutable.
        let map = unsafe { Mmap::map(&file)? };
        let basis_end = dim
            .checked_mul(policy.rank)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(HEADER))
            .ok_or_else(invalid)?;
        let expected = policy
            .rows
            .checked_mul(policy.rank)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(basis_end));
        if expected != Some(map.len())
            || map.len() < HEADER
            || &map[..8] != b"GPCAFP1\0"
            || &map[32..HEADER] != generation.trim().as_bytes()
        {
            return Err(invalid());
        }
        for (bytes, value) in map[8..32]
            .chunks_exact(8)
            .zip([dim, policy.rank, policy.rows])
        {
            if u64::from_le_bytes(bytes.try_into().unwrap()) != value as u64 {
                return Err(invalid());
            }
        }
        let basis =
            bytemuck::try_cast_slice::<u8, f32>(&map[HEADER..basis_end]).map_err(|_| invalid())?;
        if basis.iter().any(|x| !x.is_finite()) {
            return Err(invalid());
        }
        Ok(Some(Self {
            map,
            basis_end,
            rank: policy.rank,
            dim,
            k: policy.k,
            shortlist,
            identity: key.expect("validated payload identity").to_owned(),
        }))
    }

    pub(crate) fn generation(&self, base: Option<&str>) -> String {
        // The payload name already binds its bytes and source generation. This
        // stable FNV-1a change detector covers caller aliases and filter versions
        // without exceeding the HTTP generation bound when both filters exist.
        let alias = base
            .unwrap_or("prepared")
            .bytes()
            .fold(0xcbf29ce484222325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        format!(
            "prj-{}-{alias:016x}-{:x}-{:x}",
            self.identity, self.k, self.shortlist
        )
    }

    pub(crate) fn info(&self) -> serde_json::Value {
        serde_json::json!({
            "precision": "fp32",
            "rank": self.rank, "k": self.k, "shortlist": self.shortlist,
            "payload": self.identity,
        })
    }

    pub(crate) fn prepare(&self, query: &[f32]) -> Option<ProjectedQuery> {
        let basis = bytemuck::cast_slice::<u8, f32>(&self.map[HEADER..self.basis_end]);
        let mut values = vec![0.; self.rank];
        dot::scan_f32(query, basis, |i, s| values[i] = s);
        if values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(ProjectedQuery { values })
    }

    pub(crate) fn codes(&self) -> &[u8] {
        &self.map[self.basis_end..]
    }
    pub(crate) fn limit(&self) -> usize {
        self.shortlist
    }
    pub(crate) fn precision(&self) -> &'static str {
        "fp32"
    }

    // Place the projected FP32 rows in the supplied posting order.
    pub(crate) fn reordered_codes(&self, order: &[u32]) -> Vec<u32> {
        let original = bytemuck::cast_slice::<u8, u32>(self.codes());
        let mut rows = Vec::with_capacity(original.len());
        for &physical in order {
            let src = physical as usize * self.rank;
            rows.extend_from_slice(&original[src..src + self.rank]);
        }
        rows
    }

    pub(crate) fn rerank(
        &self,
        index: &IndexStorage,
        query: &[f32],
        shortlist: TopHits,
        canonical_id: impl Fn(usize) -> LeafId,
    ) -> Result<Vec<Match>> {
        let mut best = TopHits::new(self.k);
        for Reverse(mut hit) in shortlist.hits {
            let leaf = index.leaf(canonical_id(hit.leaf))?;
            if leaf.dtype != safetensors::Dtype::F32 || hit.row >= leaf.data.len() / 4 / self.dim {
                return Err(IndexError::invalid(
                    "missing canonical FP32 row for projection",
                ));
            }
            hit.score = leaf.row_score(query, hit.row);
            if best.hits.len() < self.k || best.hits.peek().is_some_and(|worst| hit > worst.0) {
                best.push_better(hit);
            }
        }
        Ok(sorted_matches(best.hits))
    }

    pub(crate) fn search(
        &self,
        index: &IndexStorage,
        ids: &DocumentIds,
        children: usize,
        query: &[f32],
        leaves: &[LeafId],
        live: impl Fn(LeafId, usize) -> bool,
    ) -> Result<Option<Vec<Match>>> {
        let Some(q) = self.prepare(query) else {
            return Ok(None);
        };
        let mut shortlist = TopHits::new(self.shortlist);
        for (ordinal, &id) in leaves.iter().enumerate() {
            let range = ids
                .leaf_rows(id.0 * children + id.1)
                .ok_or_else(|| IndexError::invalid("missing projection row offsets"))?;
            let first = range.start;
            q.scan(self.codes(), range, &mut shortlist, |top, pos, score| {
                let row = pos - first;
                if live(id, row) {
                    top.consider_ordered(ordinal, row, score);
                }
            });
        }
        self.rerank(index, query, shortlist, |i| leaves[i])
            .map(Some)
    }
}
