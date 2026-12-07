//! Best-first search from IVF leaves over a corpus-built document graph.
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::path::Path;

use memmap2::Mmap;

use crate::document_ids::DocumentIds;
use crate::error::{IndexError, Result};
use crate::{Hit, IndexStorage, LeafId, Match, TopHits, dot, sorted_matches};

const HEADER: usize = 80;

pub(crate) struct IvfGraph {
    map: Mmap,
    rank: usize,
    dim: usize,
    degree: usize,
    basis_end: usize,
    links_end: usize,
    starts: Vec<usize>,
    owners: Vec<u32>,
    children: usize,
    pub(crate) beam: usize,
    shortlist: Option<(usize, usize)>,
    fingerprint: u64,
}

#[derive(Default)]
struct Frontier {
    visited: Vec<u32>,
    epoch: u32,
    next: BinaryHeap<Hit>,
    best: BinaryHeap<Reverse<Hit>>,
}

thread_local! {
    static FRONTIER: RefCell<Frontier> = RefCell::default();
}

impl Frontier {
    fn reset(&mut self, rows: usize) {
        self.next.clear();
        self.best.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 || self.visited.len() != rows {
            self.visited.clear();
            self.visited.resize(rows, 0);
            self.epoch = 1;
        }
    }

    fn visit(&mut self, row: usize, beam: usize, score: &impl Fn(usize) -> f32) {
        if self.visited[row] == self.epoch {
            return;
        }
        self.visited[row] = self.epoch;
        let hit = Hit {
            leaf: 0,
            row,
            score: score(row),
        };
        if self.best.len() < beam || self.best.peek().is_some_and(|worst| hit > worst.0) {
            if self.best.len() == beam {
                self.best.pop();
            }
            self.best.push(Reverse(hit));
            self.next.push(hit);
        }
    }
}

impl IvfGraph {
    pub(crate) fn open(
        root: &Path,
        ids: &DocumentIds,
        dim: usize,
        children: usize,
        beam: usize,
        shortlist: Option<(usize, usize)>,
    ) -> Result<Self> {
        let invalid = || IndexError::invalid("invalid or stale IVF document graph");
        let file = File::open(root.join("ivf-graph-fp32.bin"))?;
        // The prepared index and its sidecars are immutable for the reader's lifetime.
        let map = unsafe { Mmap::map(&file)? };
        let generation = fs::read_to_string(root.join("index-generation"))?;
        if cfg!(target_endian = "big")
            || map.len() < HEADER
            || &map[..8] != b"GIVGR1\0\0"
            || &map[48..HEADER] != generation.trim().as_bytes()
            || beam == 0
            || shortlist.is_some_and(|(k, limit)| k == 0 || limit < k)
        {
            return Err(invalid());
        }
        let fields: &[u64] = bytemuck::try_cast_slice(&map[8..48]).map_err(|_| invalid())?;
        let n = ids
            .mapped_rows()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(invalid)?;
        let rank = usize::try_from(fields[2]).map_err(|_| invalid())?;
        let degree = usize::try_from(fields[3]).map_err(|_| invalid())?;
        if fields[0] != n as u64
            || n == 0
            || n > i32::MAX as usize
            || fields[1] != dim as u64
            || !(1..=dim.min(16384)).contains(&rank)
            || degree != 32
            || fields[4] != 0
        {
            return Err(invalid());
        }
        let end = |from: usize, count: usize, width: usize| {
            count
                .checked_mul(width)
                .and_then(|n| from.checked_add(n))
                .ok_or_else(invalid)
        };
        let basis_end = end(HEADER, rank, dim.checked_mul(4).ok_or_else(invalid)?)?;
        let links_end = end(basis_end, n, degree * 4)?;
        if end(links_end, n, rank * 4)? != map.len() {
            return Err(invalid());
        }
        let basis: &[f32] = bytemuck::cast_slice(&map[HEADER..basis_end]);
        let links: &[u32] = bytemuck::cast_slice(&map[basis_end..links_end]);
        if basis.iter().any(|v| !v.is_finite())
            || links.iter().any(|&r| r as usize >= n)
            || bytemuck::cast_slice::<u8, f32>(&map[links_end..])
                .iter()
                .any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        let mut starts = Vec::with_capacity(ids.len() + 1);
        let mut owners = Vec::with_capacity(n);
        for owner in 0..ids.len() {
            let leaf = u32::try_from(owner).map_err(|_| invalid())?;
            starts.push(owners.len());
            owners.extend(std::iter::repeat_n(leaf, ids.stored_rows(owner)));
        }
        starts.push(owners.len());
        if owners.len() != n {
            return Err(invalid());
        }
        let fingerprint = map.iter().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        });
        Ok(Self {
            map,
            rank,
            dim,
            degree,
            basis_end,
            links_end,
            starts,
            owners,
            children,
            beam,
            shortlist,
            fingerprint,
        })
    }

    pub(crate) fn generation(&self, base: Option<&str>) -> String {
        let alias = base
            .unwrap_or("prepared")
            .bytes()
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        let full = format!(
            "graph-{:016x}-{alias:016x}-{:x}",
            self.fingerprint, self.beam
        );
        match self.shortlist {
            Some((k, limit)) => format!("{full}-k{k}-n{limit}"),
            None => full,
        }
    }

    pub(crate) fn info(&self) -> serde_json::Value {
        serde_json::json!({"beam": self.beam, "degree": self.degree, "rank": self.rank,
            "precision": "fp32", "sidecar_bytes": self.map.len(),
            "visited_bytes_per_active_worker": self.owners.len() * 4,
            "rerank_shortlist": self.shortlist.map(|(k, limit)| serde_json::json!({"k": k, "limit": limit}))})
    }

    pub(crate) fn search(
        &self,
        index: &IndexStorage,
        query: &[f32],
        seeds: &[LeafId],
        k: usize,
    ) -> Result<Vec<Match>> {
        let mut projected = vec![0.; self.rank];
        dot::scan_f32(
            query,
            bytemuck::cast_slice(&self.map[HEADER..self.basis_end]),
            |j, x| projected[j] = x,
        );
        if projected.iter().any(|x| !x.is_finite()) {
            return Err(IndexError::InvalidQuery("query projection overflow"));
        }
        let bytes = &self.map[self.links_end..];
        FRONTIER.with(|state| {
            let mut state = state.borrow_mut();
            state.reset(self.owners.len());
            let codes: &[f32] = bytemuck::cast_slice(bytes);
            self.walk(&mut state, seeds, |r| {
                let mut score = 0.;
                dot::scan_f32(
                    &projected,
                    &codes[r * self.rank..(r + 1) * self.rank],
                    |_, value| score = value,
                );
                score
            });
            // Walk the entire beam before discarding the least promising finalists.
            if let Some((_, limit)) = self.shortlist.filter(|(audited_k, _)| *audited_k == k) {
                while state.best.len() > limit {
                    state.best.pop();
                }
            }
            let mut final_hits = TopHits::new(k);
            for &Reverse(hit) in state.best.iter() {
                let owner = self.owners[hit.row] as usize;
                let row = hit.row - self.starts[owner];
                let original = index.leaf((owner / self.children, owner % self.children))?;
                if original.dtype != safetensors::Dtype::F32
                    || row >= original.data.len() / 4 / self.dim
                {
                    return Err(IndexError::invalid("invalid canonical FP32 graph row"));
                }
                let exact = Hit {
                    leaf: owner,
                    row,
                    score: original.row_score(query, row),
                };
                if final_hits.hits.len() < k || final_hits.hits.peek().is_some_and(|w| exact > w.0)
                {
                    final_hits.push_better(exact);
                }
            }
            Ok(sorted_matches(final_hits.hits))
        })
    }

    fn walk(&self, state: &mut Frontier, seeds: &[LeafId], score: impl Fn(usize) -> f32) {
        for &(parent, child) in seeds {
            let owner = parent * self.children + child;
            for row in self.starts[owner]..self.starts[owner + 1] {
                state.visit(row, self.beam, &score);
            }
        }
        let links: &[u32] = bytemuck::cast_slice(&self.map[self.basis_end..self.links_end]);
        while let Some(current) = state.next.pop() {
            if state.best.len() == self.beam && state.best.peek().is_some_and(|w| current < w.0) {
                break;
            }
            for &id in &links[current.row * self.degree..(current.row + 1) * self.degree] {
                state.visit(id as usize, self.beam, &score);
            }
        }
    }
}
