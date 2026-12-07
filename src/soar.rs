//! One secondary IVF posting for every canonical record. The map contains only row ordinals.
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::Path,
};

use crate::{
    IndexStorage, LeafId, Match, TopHits,
    document_ids::DocumentIds,
    error::{IndexError, Result},
    score_key, sorted_matches,
};
use memmap2::Mmap;

const HEADER: usize = 64;

pub(crate) struct Soar {
    map: Mmap,
    entries: usize,
    primary_offsets: Vec<usize>,
    children: usize,
    fingerprint: u64,
    cache: Option<SecondaryCache>,
    projected: Option<ProjectedCache>,
}

struct ProjectedCache {
    codes: Vec<u32>,
    owners: Vec<u32>,
    precision: &'static str,
}

struct SecondaryCache {
    vectors: Vec<f32>,
    owners: Vec<u32>,
}

fn offsets(bytes: &[u8]) -> &[u64] {
    bytemuck::cast_slice(bytes)
}
fn postings(bytes: &[u8]) -> &[u32] {
    bytemuck::cast_slice(bytes)
}

impl Soar {
    pub(crate) fn open(root: &Path, ids: &DocumentIds, children: usize) -> Result<Option<Self>> {
        let file = match File::open(root.join("soar-postings.bin")) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let invalid = || IndexError::invalid("invalid or stale SOAR secondary posting index");
        let generation = fs::read_to_string(root.join("index-generation"))?;
        let rows = ids
            .mapped_rows()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(invalid)?;
        let leaves = ids.len();
        if cfg!(target_endian = "big") || rows as u64 > u64::from(u32::MAX) + 1 {
            return Err(invalid());
        }
        let entries = leaves
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(HEADER))
            .ok_or_else(invalid)?;
        // Prepared files are immutable while a SearchIndex is open.
        let map = unsafe { Mmap::map(&file)? };
        if rows.checked_mul(4).and_then(|n| n.checked_add(entries)) != Some(map.len())
            || &map[..8] != b"GSOAR1\0\0"
            || &map[32..HEADER] != generation.trim().as_bytes()
        {
            return Err(invalid());
        }
        for (&value, expected) in
            offsets(&map[8..32])
                .iter()
                .zip([leaves / children, children, rows])
        {
            if value != expected as u64 {
                return Err(invalid());
            }
        }
        let directory = offsets(&map[HEADER..entries]);
        if directory[0] != 0 || directory[leaves] != rows as u64 || !directory.is_sorted() {
            return Err(invalid());
        }
        let mut primary_offsets = Vec::with_capacity(leaves + 1);
        primary_offsets.push(0);
        for leaf in 0..leaves {
            primary_offsets.push(primary_offsets[leaf] + ids.stored_rows(leaf));
        }
        let mut seen = vec![0_u64; rows.div_ceil(64)];
        let all = postings(&map[entries..]);
        for leaf in 0..leaves {
            let list = &all[directory[leaf] as usize..directory[leaf + 1] as usize];
            if !list.is_sorted() {
                return Err(invalid());
            }
            for &id in list {
                let row = id as usize;
                if row >= rows
                    || (primary_offsets[leaf]..primary_offsets[leaf + 1]).contains(&row)
                    || seen[row / 64] & (1 << (row % 64)) != 0
                {
                    return Err(invalid());
                }
                seen[row / 64] |= 1 << (row % 64);
            }
        }
        let fingerprint = map.iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
        Ok(Some(Self {
            map,
            entries,
            primary_offsets,
            children,
            fingerprint,
            cache: None,
            projected: None,
        }))
    }

    pub(crate) fn cache_vectors(&mut self, storage: &IndexStorage, max_bytes: usize) -> Result<()> {
        let n = *self.primary_offsets.last().unwrap();
        let Some(size) = n
            .checked_mul(storage.dim)
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_mul(4))
        else {
            return Ok(());
        };
        if size > max_bytes {
            return Ok(());
        }
        let mut placement = vec![0u32; n];
        let mut owners = vec![0u32; n];
        let mut vectors = vec![0f32; n * storage.dim];
        for (pos, &physical) in postings(&self.map[self.entries..]).iter().enumerate() {
            placement[physical as usize] = pos as u32;
        }
        for (owner, bounds) in self.primary_offsets.windows(2).enumerate() {
            if bounds[0] == bounds[1] {
                continue;
            }
            let leaf = storage.leaf((owner / self.children, owner % self.children))?;
            if leaf.dtype != safetensors::Dtype::F32
                || leaf.data.len() / 4 / storage.dim != bounds[1] - bounds[0]
            {
                return Err(IndexError::invalid(
                    "SOAR cache requires canonical FP32 rows",
                ));
            }
            let rows = bytemuck::try_cast_slice::<u8, f32>(&leaf.map[leaf.data.clone()])
                .map_err(|_| IndexError::invalid("unaligned SOAR canonical rows"))?;
            for (row, &dest) in rows
                .chunks_exact(storage.dim)
                .zip(&placement[bounds[0]..bounds[1]])
            {
                let dest = dest as usize;
                vectors[dest * storage.dim..(dest + 1) * storage.dim].copy_from_slice(row);
                owners[dest] = owner as u32;
            }
        }
        self.cache = Some(SecondaryCache { vectors, owners });
        Ok(())
    }

    fn search_cached(
        &self,
        cache: &SecondaryCache,
        storage: &IndexStorage,
        query: &[f32],
        leaves: &[LeafId],
        k: usize,
        eligible: impl Fn(LeafId, usize) -> bool,
    ) -> Result<Vec<Match>> {
        let mut full = vec![false; self.primary_offsets.len() - 1];
        for &(p, c) in leaves {
            full[p * self.children + c] = true;
        }
        let directory = offsets(&self.map[HEADER..self.entries]);
        let list = postings(&self.map[self.entries..]);
        let mut top = TopHits::new(k);
        let consider = |top: &mut TopHits, owner: usize, row: usize, score: f32| {
            let hit = crate::Hit {
                leaf: owner,
                row,
                score,
            };
            if (top.hits.len() < k || top.hits.peek().is_some_and(|w| hit > w.0))
                && eligible((owner / self.children, owner % self.children), row)
            {
                top.push_better(hit);
            }
        };
        for &id in leaves {
            let owner = id.0 * self.children + id.1;
            let vectors = storage.leaf(id)?;
            vectors.scan(query, |row, score| {
                if score_key(score) >= top.cutoff {
                    consider(&mut top, owner, row, score);
                }
            });
            let start = directory[owner] as usize;
            let end = directory[owner + 1] as usize;
            let mut cursor = start;
            while cursor < end {
                while cursor < end && full[cache.owners[cursor] as usize] {
                    cursor += 1;
                }
                let first = cursor;
                while cursor < end && !full[cache.owners[cursor] as usize] {
                    cursor += 1;
                }
                if first < cursor {
                    crate::dot::scan_f32(
                        query,
                        &cache.vectors[first * storage.dim..cursor * storage.dim],
                        |lane, score| {
                            if score_key(score) >= top.cutoff {
                                let pos = first + lane;
                                let canonical = cache.owners[pos] as usize;
                                consider(
                                    &mut top,
                                    canonical,
                                    list[pos] as usize - self.primary_offsets[canonical],
                                    score,
                                );
                            }
                        },
                    );
                }
            }
        }
        Ok(sorted_matches(top.hits))
    }

    pub(crate) fn cache_projection(
        &mut self,
        projection: &crate::projection::Projection,
        max_bytes: usize,
    ) -> bool {
        let list = postings(&self.map[self.entries..]);
        if list
            .len()
            .checked_mul(4)
            .and_then(|n| n.checked_add(projection.codes().len()))
            .is_none_or(|n| n > max_bytes)
        {
            return false;
        }
        let mut primary = vec![0u32; list.len()];
        for (owner, bounds) in self.primary_offsets.windows(2).enumerate() {
            primary[bounds[0]..bounds[1]].fill(owner as u32);
        }
        let owners = list.iter().map(|&row| primary[row as usize]).collect();
        self.projected = Some(ProjectedCache {
            codes: projection.reordered_codes(list),
            owners,
            precision: projection.precision(),
        });
        true
    }

    pub(crate) fn search_projected(
        &self,
        projection: &crate::projection::Projection,
        storage: &IndexStorage,
        query: &[f32],
        leaves: &[LeafId],
        eligible: impl Fn(LeafId, usize) -> bool,
    ) -> Result<Option<Vec<Match>>> {
        let cache = self
            .projected
            .as_ref()
            .ok_or_else(|| IndexError::invalid("missing secondary projected codes"))?;
        let Some(q) = projection.prepare(query) else {
            return Ok(None);
        };
        let mut full = vec![false; self.primary_offsets.len() - 1];
        for &(p, c) in leaves {
            full[p * self.children + c] = true;
        }
        let directory = offsets(&self.map[HEADER..self.entries]);
        let list = postings(&self.map[self.entries..]);
        let limit = projection.limit();
        let mut top = TopHits::new(limit);
        let consider = |heap: &mut TopHits, owner: usize, row: usize, score: f32| {
            let hit = crate::Hit {
                leaf: owner,
                row,
                score,
            };
            if (heap.hits.len() < limit || heap.hits.peek().is_some_and(|worst| hit > worst.0))
                && eligible((owner / self.children, owner % self.children), row)
            {
                heap.push_better(hit);
            }
        };
        let secondary = bytemuck::cast_slice::<u32, u8>(&cache.codes);
        for &(p, c) in leaves {
            let owner = p * self.children + c;
            let first = self.primary_offsets[owner];
            q.scan(
                projection.codes(),
                first..self.primary_offsets[owner + 1],
                &mut top,
                |heap, pos, score| consider(heap, owner, pos - first, score),
            );
            let mut cursor = directory[owner] as usize;
            let end = directory[owner + 1] as usize;
            while cursor < end {
                while cursor < end && full[cache.owners[cursor] as usize] {
                    cursor += 1;
                }
                let start = cursor;
                while cursor < end && !full[cache.owners[cursor] as usize] {
                    cursor += 1;
                }
                if start < cursor {
                    q.scan(secondary, start..cursor, &mut top, |heap, pos, score| {
                        let src = cache.owners[pos] as usize;
                        consider(
                            heap,
                            src,
                            list[pos] as usize - self.primary_offsets[src],
                            score,
                        );
                    });
                }
            }
        }
        projection
            .rerank(storage, query, top, |owner| {
                (owner / self.children, owner % self.children)
            })
            .map(Some)
    }

    pub(crate) fn info(&self) -> serde_json::Value {
        let (precision, bytes) = if let Some(p) = &self.projected {
            (p.precision, 4 * (p.codes.len() + p.owners.len()))
        } else {
            (
                "fp32",
                self.cache
                    .as_ref()
                    .map_or(0, |c| 4 * (c.owners.len() + c.vectors.len())),
            )
        };
        serde_json::json!({"candidate_precision":precision,"calibrated_projection":self.projected.is_some(),
            "lambda":1,"postings_per_row":1,"bytes":self.map.len(),"resident_secondary_bytes":bytes,
            "fingerprint":format!("{:016x}",self.fingerprint)})
    }

    pub(crate) fn generation(&self, base: Option<&str>) -> String {
        let alias = base
            .unwrap_or("prepared")
            .bytes()
            .fold(0xcbf29ce484222325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        format!("soar-{:016x}-{alias:016x}", self.fingerprint)
    }

    pub(crate) fn search(
        &self,
        storage: &IndexStorage,
        query: &[f32],
        leaves: &[LeafId],
        k: usize,
        eligible: impl Fn(LeafId, usize) -> bool,
    ) -> Result<Vec<Match>> {
        if let Some(cache) = &self.cache {
            return self.search_cached(cache, storage, query, leaves, k, eligible);
        }
        let row_count = *self.primary_offsets.last().unwrap();
        let mut full = vec![false; self.primary_offsets.len() - 1];
        let mut selected = vec![0_u64; row_count.div_ceil(64)];
        let directory = offsets(&self.map[HEADER..self.entries]);
        let list = postings(&self.map[self.entries..]);
        for &(parent, child) in leaves {
            let leaf = parent * self.children + child;
            full[leaf] = true;
            for &row in &list[directory[leaf] as usize..directory[leaf + 1] as usize] {
                let row = row as usize;
                selected[row / 64] |= 1 << (row % 64);
            }
        }
        let mut top = TopHits::new(k);
        for (owner, bounds) in self.primary_offsets.windows(2).enumerate() {
            let (start, end) = (bounds[0], bounds[1]);
            if start == end {
                continue;
            }
            let id = (owner / self.children, owner % self.children);
            let mut sparse = selected[start / 64..end.div_ceil(64)]
                .iter()
                .enumerate()
                .flat_map(|(word, &bits)| {
                    let base = (start / 64 + word) * 64;
                    let mut active = bits;
                    if base < start {
                        active &= u64::MAX << (start - base);
                    }
                    if end - base < 64 {
                        active &= (1 << (end - base)) - 1;
                    }
                    std::iter::from_fn(move || {
                        if active == 0 {
                            return None;
                        }
                        let row = base + active.trailing_zeros() as usize - start;
                        active &= active - 1;
                        Some(row)
                    })
                })
                .peekable();
            if !full[owner] && sparse.peek().is_none() {
                continue;
            }
            let vectors = storage.leaf(id)?;
            if vectors.dtype != safetensors::Dtype::F32
                || vectors.data.len() / 4 / storage.dim != end - start
            {
                return Err(IndexError::invalid(
                    "SOAR requires aligned canonical FP32 rows",
                ));
            }
            let mut emit = |row, score| {
                if score_key(score) > top.cutoff && eligible(id, row) {
                    top.consider_ordered(owner, row, score);
                }
            };
            if full[owner] {
                vectors.scan(query, &mut emit);
            } else {
                for row in sparse {
                    emit(row, vectors.row_score(query, row));
                }
            }
        }
        Ok(sorted_matches(top.hits))
    }
}
