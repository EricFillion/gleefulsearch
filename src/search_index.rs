use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::{collections::BinaryHeap, fs};

use crate::document_ids::DocumentIds;
use crate::error::{IndexError, Result};
use crate::packed_arena::{WIDE_DIM, WideArena};
use crate::tombstones::Tombstones;
use crate::wide_byte;
use crate::{
    DEFAULT_LEAF_CACHE_LEAVES, IndexStorage, SearchHits, routing::NativeRouter, sorted_matches,
};
use crate::{DateRange, date_index::DateIndex};
#[cfg(unix)]
use crate::{Hit, TopHits, cold_reads::ColdReader, packed};

/// An immutable IVF2 index with numeric document IDs.
/// Keep the index files immutable for the lifetime of this reader.
pub struct SearchIndex {
    root: PathBuf,
    storage: Storage,
    dimension: usize,
    router: NativeRouter,
    lifted_l2: bool,
    canonical_prefault: Option<serde_json::Value>,
    projection: Option<crate::projection::Projection>,
    soar: Option<crate::soar::Soar>,
    graph: Option<crate::ivf_graph::IvfGraph>,
    adaptive: Option<crate::adaptive_probes::AdaptiveProbes>,
    ids: DocumentIds,
    leaves_per_parent: usize,
    tombstones: Option<Tombstones>,
    dates: Option<DateIndex>,
    #[cfg(unix)]
    cold: Option<ColdReader>,
}

#[derive(serde::Serialize)]
pub struct TraceHit {
    // Decimal strings preserve all 64 document-ID bits in JavaScript.
    pub id: String,
    pub score: f64,
    pub leaf: (usize, usize),
}

#[derive(serde::Serialize)]
pub struct SearchTrace {
    pub leaves: Vec<(usize, usize)>,
    pub hits: Vec<TraceHit>,
}

enum Storage {
    Native(IndexStorage),
    Wide(WideArena),
}

impl SearchIndex {
    /// Open an existing IVF2 index and load its centroids and document IDs.
    ///
    /// # Safety
    /// The index files must remain immutable while the reader is in use, including
    /// when leaf files are mapped on demand.
    pub unsafe fn open(root: &Path) -> Result<Self> {
        unsafe { Self::open_with_leaf_cache(root, DEFAULT_LEAF_CACHE_LEAVES) }
    }

    /// Open an index with the given capacity for each leaf-mapping cache.
    ///
    /// # Safety
    /// The index files must remain immutable while the reader is in use, including
    /// when leaf files are mapped on demand.
    pub unsafe fn open_with_leaf_cache(root: &Path, capacity: NonZeroUsize) -> Result<Self> {
        unsafe { Self::open_configured(root, Some(capacity), None) }
    }

    /// Open an index with an optional cold read pool.
    ///
    /// # Safety
    /// Keep the index files immutable for the lifetime of the reader.
    pub unsafe fn open_configured(
        root: &Path,
        capacity: Option<NonZeroUsize>,
        cold_workers: Option<NonZeroUsize>,
    ) -> Result<Self> {
        #[cfg(not(unix))]
        if cold_workers.is_some() {
            return Err(IndexError::invalid(
                "cold reads require Unix page residency support",
            ));
        }
        let router = NativeRouter::open(root)?;
        let (parent_count, leaves_per_parent, dim) = router.shape();
        let ids = DocumentIds::open(root, parent_count, leaves_per_parent)?;
        let tombstones = Tombstones::open(root, ids.mapped_rows())?;
        let dates = DateIndex::open(root, &ids, leaves_per_parent)?;
        let storage = if let Some(arena) = WideArena::open_if_present(root)? {
            if dim != WIDE_DIM + 1
                || !matches!(ids, DocumentIds::Mapped(_))
                || arena.len() != ids.len()
            {
                return Err(IndexError::invalid(
                    "wide byte-L2 requires 1,025 routing dimensions and binary document IDs",
                ));
            }
            ids.validate_leaf_rows(|leaf| arena.range(leaf).map(|(rows, _)| *rows))?;
            Storage::Wide(arena)
        } else {
            let index = IndexStorage::open(root, dim, (parent_count, leaves_per_parent), capacity)?;
            if let Some(arena) = &index.packed_arena {
                ids.validate_arena(arena)?;
            }
            Storage::Native(index)
        };
        #[cfg(unix)]
        let cold = match (cold_workers, &storage) {
            (Some(workers), Storage::Wide(arena)) => {
                Some(ColdReader::new(arena.file.try_clone()?, workers.get())?)
            }
            (Some(workers), Storage::Native(index)) => index
                .packed_arena
                .as_ref()
                .map(|arena| arena.cold_reader(workers.get()))
                .transpose()?,
            (None, _) => None,
        };
        let details = optional_index_json(&root.join("gleeful_details.json"))?;
        let lifted_l2 = if let Some(encoding) = details.get("routing_encoding") {
            if encoding != "squared_l2_lift" {
                return Err(IndexError::invalid("unknown index routing encoding"));
            }
            true
        } else {
            // Older prepared FP32 benchmarks identified the lift in their build report.
            let report = optional_index_json(&root.join("build-report.json"))?;
            let config = &report["config"];
            config["metric"] == "l2" && config["input_dimension"].as_u64() == Some((dim - 1) as u64)
        };
        if lifted_l2 && !matches!(storage, Storage::Native(_)) {
            return Err(IndexError::invalid(
                "squared-L2 lift requires a float scoring index",
            ));
        }
        Ok(Self {
            root: root.to_path_buf(),
            lifted_l2,
            canonical_prefault: None,
            projection: None,
            soar: None,
            graph: None,
            adaptive: None,
            storage,
            dimension: dim,
            router,
            ids,
            leaves_per_parent,
            tombstones,
            dates,
            #[cfg(unix)]
            cold,
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Load the projection accepted on this prepared index's corpus calibration and audit.
    /// When calibration rejected it, or k differs at query time, ordinary routing and scoring apply.
    pub fn load_calibrated_projection(&mut self) -> Result<bool> {
        let Storage::Native(index) = &self.storage else {
            return Ok(false);
        };
        if self.ids.mapped_rows().is_none() || self.lifted_l2 || index.packed.is_some() {
            return Ok(false);
        }
        self.projection =
            crate::projection::Projection::open(&self.root, self.dimension, &self.ids)?;
        if self.projection.is_some() {
            // Loading a new policy invalidates any cache built for the previous candidate representation.
            self.soar = None;
        }
        Ok(self.projection.is_some())
    }

    pub fn uses_lifted_l2_routing(&self) -> bool {
        self.lifted_l2
    }

    pub fn calibrated_projection(&self) -> Option<serde_json::Value> {
        self.projection.as_ref().map(|projection| projection.info())
    }

    /// Fault the existing canonical mappings into this process before it serves queries.
    /// A bounded mapping cache would evict the initial leaves while loading later ones.
    pub fn prefault_canonical_vectors(&mut self) -> Result<bool> {
        if self.canonical_prefault.is_some() {
            return Ok(true);
        }
        let Storage::Native(index) = &self.storage else {
            return Ok(false);
        };
        if index.resident.is_none() || self.ids.mapped_rows().is_none() || index.packed.is_some() {
            return Ok(false);
        }
        #[cfg(unix)]
        let page_bytes = {
            // sysconf reads this process's page size and has no pointer arguments.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            usize::try_from(size)
                .ok()
                .filter(|size| *size > 0)
                .unwrap_or(4096)
        };
        #[cfg(not(unix))]
        let page_bytes = 4096;
        let started = std::time::Instant::now();
        let mut vector_bytes = 0u64;
        let mut leaves = 0u64;
        let mut pages = 0u64;
        let mut checksum = 0u8;
        for ordinal in 0..self.leaf_count() {
            if self.ids.stored_rows(ordinal) == 0 {
                continue;
            }
            let leaf = index.leaf((
                ordinal / self.leaves_per_parent,
                ordinal % self.leaves_per_parent,
            ))?;
            for offset in (0..leaf.map.len()).step_by(page_bytes) {
                checksum ^= leaf.map[offset];
            }
            leaves += 1;
            vector_bytes += leaf.data.len() as u64;
            pages += leaf.map.len().div_ceil(page_bytes) as u64;
        }
        std::hint::black_box(checksum);
        self.canonical_prefault = Some(serde_json::json!({
            "vector_bytes": vector_bytes, "leaves": leaves, "pages": pages,
            "page_bytes": page_bytes, "seconds": started.elapsed().as_secs_f64()
        }));
        Ok(true)
    }

    pub fn canonical_prefault(&self) -> Option<&serde_json::Value> {
        self.canonical_prefault.as_ref()
    }

    pub fn load_soar_postings(&mut self, cache_bytes: usize) -> Result<bool> {
        self.soar = None;
        let Storage::Native(index) = &self.storage else {
            return Ok(false);
        };
        if self.lifted_l2 || self.ids.mapped_rows().is_none() || index.packed.is_some() {
            return Ok(false);
        }
        let Some(mut soar) =
            crate::soar::Soar::open(&self.root, &self.ids, self.leaves_per_parent)?
        else {
            return Ok(false);
        };
        if let Some(p) = &self.projection {
            if !soar.cache_projection(p, cache_bytes) {
                return Ok(false);
            }
        } else {
            soar.cache_vectors(index, cache_bytes)?;
        }
        self.soar = Some(soar);
        Ok(self.soar.is_some())
    }

    pub fn soar_postings(&self) -> Option<serde_json::Value> {
        self.soar.as_ref().map(|soar| soar.info())
    }

    /// Enable graph expansion for unfiltered approximate searches on a prepared cosine index.
    pub fn load_ivf_graph(&mut self, beam: NonZeroUsize) -> Result<()> {
        self.load_ivf_graph_with_shortlist(beam, None)
    }

    /// Restrict final FP32 scoring only for the specified requested result count.
    pub fn load_ivf_graph_with_shortlist(
        &mut self,
        beam: NonZeroUsize,
        shortlist: Option<(NonZeroUsize, NonZeroUsize)>,
    ) -> Result<()> {
        let Storage::Native(index) = &self.storage else {
            return Err(IndexError::invalid(
                "IVF graph requires a native cosine index",
            ));
        };
        if self.lifted_l2
            || self.ids.mapped_rows().is_none()
            || self.tombstones.is_some()
            || self.projection.is_some()
            || self.soar.is_some()
            || index.packed.is_some()
        {
            return Err(IndexError::invalid(
                "IVF graph requires canonical FP32 rows",
            ));
        }
        self.graph = Some(crate::ivf_graph::IvfGraph::open(
            &self.root,
            &self.ids,
            self.dimension,
            self.leaves_per_parent,
            beam.get(),
            shortlist.map(|(k, limit)| (k.get(), limit.get())),
        )?);
        Ok(())
    }

    pub fn ivf_graph(&self) -> Option<serde_json::Value> {
        self.graph.as_ref().map(|g| g.info())
    }

    /// Use an audited policy only for its generation, reference budget and k.
    pub fn load_adaptive_probes(&mut self, path: &Path) -> Result<()> {
        if self.lifted_l2
            || self.uses_integer_scores()
            || self.graph.is_some()
            || self.projection.is_some()
        {
            return Err(IndexError::invalid(
                "adaptive probes require cosine IVF routing",
            ));
        }
        let generation = fs::read_to_string(self.root.join("index-generation"))?;
        self.adaptive = Some(crate::adaptive_probes::AdaptiveProbes::load(
            path,
            generation.trim(),
            self.leaf_count(),
            self.soar.is_some(),
        )?);
        Ok(())
    }

    pub fn adaptive_probes(&self) -> Option<serde_json::Value> {
        self.adaptive.as_ref().map(|policy| policy.info())
    }

    fn query_probes(&self, query: &[f32], probes: usize, k: usize) -> usize {
        let Some(policy) = &self.adaptive else {
            return probes;
        };
        if self.graph.is_some()
            || self.projection.is_some()
            || self.deleted_rows().is_some_and(|n| n > 0)
        {
            return probes;
        }
        policy.select(
            query,
            self.coarse_centroids(),
            self.dimension,
            k,
            probes,
            self.soar.is_some(),
        )
    }

    pub fn leaf_count(&self) -> usize {
        self.ids.len()
    }

    /// Row-major parent centroids in the index's query coordinates.
    pub fn coarse_centroids(&self) -> &[f32] {
        self.router.coarse_centroids()
    }

    /// Whether this index ranks and returns exact integer negative squared-L2 scores.
    pub fn uses_integer_scores(&self) -> bool {
        matches!(self.storage, Storage::Wide(_))
    }

    /// The wire generation covers all immutable search data attached to the index.
    pub fn reported_generation(&self, base: Option<&str>) -> Option<String> {
        let dates = self.dates.as_ref().map(|dates| dates.generation(base));
        let base = dates.as_deref().or(base);
        let filtered = self
            .tombstones
            .as_ref()
            .map(|bitmap| bitmap.generation(base))
            .or_else(|| base.map(str::to_owned));
        let generation = match &self.projection {
            Some(p) => Some(p.generation(filtered.as_deref())),
            None => filtered,
        };
        let generation = match &self.soar {
            Some(s) => Some(s.generation(generation.as_deref())),
            None => generation,
        };
        let generation = match &self.graph {
            Some(g) => Some(g.generation(generation.as_deref())),
            None => generation,
        };
        match &self.adaptive {
            Some(policy) => Some(policy.generation(generation.as_deref())),
            None => generation,
        }
    }

    pub fn has_date_index(&self) -> bool {
        self.dates.is_some()
    }

    pub fn deleted_rows(&self) -> Option<u64> {
        self.tombstones.as_ref().map(Tombstones::count)
    }

    pub fn cold_read_searches(&self) -> Option<u64> {
        #[cfg(unix)]
        {
            self.cold.as_ref().map(ColdReader::completed)
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// Return stable IDs and inner-product scores, ordered by descending score.
    pub fn search(&self, query: &[f32], probes: usize, k: usize) -> Result<Vec<(u64, f32)>> {
        let probes = self.query_probes(query, probes, k);
        if let Some((_, hits)) = self.secondary_matches(query, probes, k)? {
            return self.canonical_hits(hits);
        }
        self.document_hits(self.routed_matches(query, probes, k)?)
    }

    fn secondary_matches(
        &self,
        query: &[f32],
        probes: usize,
        k: usize,
    ) -> Result<Option<SearchHits>> {
        if let Some(graph) = self.graph.as_ref()
            && k > 0
            && k <= graph.beam
            && probes > 0
            && probes < self.leaf_count()
            && let Storage::Native(index) = &self.storage
        {
            index.validate_query(query)?;
            let leaves = self.routed(query, probes)?;
            let hits = graph.search(index, query, &leaves, k)?;
            return Ok(Some((leaves, hits)));
        }
        self.soar_matches(query, probes, k, |id, row| self.live(id, row))
    }

    fn soar_matches(
        &self,
        query: &[f32],
        probes: usize,
        k: usize,
        eligible: impl Fn(crate::LeafId, usize) -> bool,
    ) -> Result<Option<SearchHits>> {
        let Some(soar) = self.soar.as_ref() else {
            return Ok(None);
        };
        let Storage::Native(index) = &self.storage else {
            unreachable!("checked when loading SOAR")
        };
        index.validate_query(query)?;
        if k == 0 || probes == 0 {
            return Ok(Some((vec![], vec![])));
        }
        if self.projection.as_ref().is_some_and(|p| p.k != k) {
            return Ok(None);
        }
        let leaves = self.routed(query, probes)?;
        let hits = if let Some(p) = &self.projection {
            let Some(hits) = soar.search_projected(p, index, query, &leaves, eligible)? else {
                return Ok(None);
            };
            hits
        } else {
            soar.search(index, query, &leaves, k, eligible)?
        };
        Ok(Some((leaves, hits)))
    }

    fn canonical_hits(&self, hits: Vec<crate::Match>) -> Result<Vec<(u64, f32)>> {
        hits.into_iter()
            .map(|(leaf, row, score)| {
                let id = (leaf / self.leaves_per_parent, leaf % self.leaves_per_parent);
                Ok((self.document_id(id, row)?, score))
            })
            .collect()
    }

    /// Physical row counts in parent/child order, including tombstoned rows.
    pub fn leaf_layout(&self) -> Vec<Vec<usize>> {
        (0..self.ids.len())
            .step_by(self.leaves_per_parent)
            .map(|start| {
                (start..start + self.leaves_per_parent)
                    .map(|i| self.ids.stored_rows(i))
                    .collect()
            })
            .collect()
    }

    pub fn index_name(&self) -> &str {
        self.root
            .file_name()
            .and_then(|v| v.to_str())
            .unwrap_or("Prepared index")
    }

    pub fn parent_count(&self) -> usize {
        self.leaf_count() / self.leaves_per_parent
    }

    pub fn leaf_rows(&self, parent: usize) -> Option<impl Iterator<Item = usize> + '_> {
        if parent >= self.parent_count() {
            return None;
        }
        let start = parent * self.leaves_per_parent;
        Some((start..start + self.leaves_per_parent).map(|i| self.ids.stored_rows(i)))
    }

    pub fn trace(&self, query: &[f32], probes: usize, k: usize) -> Result<SearchTrace> {
        let probes = self.query_probes(query, probes, k);
        if let Some((leaves, matches)) = self.secondary_matches(query, probes, k)? {
            let hits = matches
                .into_iter()
                .map(|(owner, row, score)| {
                    let leaf = (
                        owner / self.leaves_per_parent,
                        owner % self.leaves_per_parent,
                    );
                    Ok(TraceHit {
                        id: self.document_id(leaf, row)?.to_string(),
                        leaf,
                        score: f64::from(score),
                    })
                })
                .collect::<Result<_>>()?;
            return Ok(SearchTrace { leaves, hits });
        }
        if self.uses_integer_scores() {
            let bytes = wide_byte::encode(query).ok_or(IndexError::InvalidQuery(
                "expected 1,024 byte coordinates divided by 512, followed by 1.0",
            ))?;
            let leaves = self.routed(query, probes)?;
            let best = self.wide_heap(
                &bytes,
                k,
                Some(&leaves),
                |id, row| self.live(id, row),
                |id, leaf| (id, leaf),
            )?;
            let hits = best
                .into_sorted_vec()
                .into_iter()
                .map(|(distance, (id, leaf))| TraceHit {
                    id: id.to_string(),
                    score: -f64::from(distance),
                    leaf,
                })
                .collect();
            return Ok(SearchTrace { leaves, hits });
        }
        let (leaves, matches) = self.routed_matches(query, probes, k)?;
        let hits = matches
            .into_iter()
            .map(|(ordinal, row, score)| {
                let leaf = leaves[ordinal];
                Ok(TraceHit {
                    id: self.document_id(leaf, row)?.to_string(),
                    score: f64::from(score),
                    leaf,
                })
            })
            .collect::<Result<_>>()?;
        Ok(SearchTrace { leaves, hits })
    }

    fn routed_matches(&self, query: &[f32], probes: usize, k: usize) -> Result<SearchHits> {
        let Storage::Native(index) = &self.storage else {
            return Err(IndexError::invalid("use search_byte_l2 for integer scores"));
        };
        if k == 0 {
            index.validate_query(query)?;
            return Ok((vec![], vec![]));
        }
        let routing = self
            .lifted_l2
            .then(|| squared_l2_routing_query(query))
            .transpose()?;
        let routing = routing.as_deref().unwrap_or(query);
        if let Some(projection) = self.projection.as_ref().filter(|p| p.k == k) {
            index.validate_query(query)?;
            let leaves = self.routed(routing, probes)?;
            let hits = projection.search(
                index,
                &self.ids,
                self.leaves_per_parent,
                query,
                &leaves,
                |id, row| self.live(id, row),
            )?;
            if let Some(hits) = hits {
                return Ok((leaves, hits));
            }
        }
        #[cfg(unix)]
        if let Some(reader) = &self.cold
            && let Some(arena) = &index.packed_arena
            && let Some(encoded) = index
                .packed
                .as_ref()
                .and_then(|format| format.encode(query))
        {
            let leaves = self.routed(routing, probes)?;
            let ranges = leaves
                .iter()
                .enumerate()
                .map(|(ordinal, &id)| {
                    let (rows, range) = arena.range(id).ok_or_else(|| missing_leaf(id))?;
                    Ok((ordinal, rows, range))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut top = TopHits::new(k);
            let read = reader.scan(arena.bytes(), ranges, |ordinal, rows, bytes| {
                let (codes, norms) = bytes.split_at(rows.next_multiple_of(16) * 128);
                packed::scan(
                    &encoded,
                    codes,
                    Some(norms),
                    rows,
                    &mut top,
                    TopHits::cutoff_score,
                    |top, row, score| {
                        if !self.live(leaves[ordinal], row) {
                            return;
                        }
                        let hit = Hit {
                            leaf: ordinal,
                            row,
                            score,
                        };
                        if top.hits.len() < k || top.hits.peek().is_some_and(|worst| hit > worst.0)
                        {
                            top.push_better(hit);
                        }
                    },
                );
                Ok(())
            })?;
            let hits = if read {
                sorted_matches(top.hits)
            } else {
                self.scan_selected(index, query, &leaves, k)?
            };
            return Ok((leaves, hits));
        }
        if self.deleted_rows().is_some_and(|count| count != 0) {
            index.validate_query(query)?;
            let leaves = self.routed(routing, probes)?;
            let hits = self.scan_selected(index, query, &leaves, k)?;
            return Ok((leaves, hits));
        }
        let hits = index
            .search_joint_inline(query, routing, &self.router, probes, k)?
            .ok_or_else(|| IndexError::state("unable to route query"))?;
        Ok(hits)
    }

    /// Score the full corpus against the canonical FP32 or FP16 leaves.
    pub fn search_exact(&self, query: &[f32], k: usize) -> Result<Vec<(u64, f32)>> {
        let Storage::Native(index) = &self.storage else {
            return Err(IndexError::invalid("use search_byte_l2 for integer scores"));
        };
        index.validate_query(query)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let leaves = self.all_leaves().collect::<Vec<_>>();
        let hits = sorted_matches(if self.deleted_rows().is_some_and(|count| count != 0) {
            index.scan_exact_inline(query, &leaves, k, |id, row| self.live(id, row))?
        } else {
            index.scan_exact_inline(query, &leaves, k, |_, _| true)?
        });
        self.document_hits((leaves, hits))
    }

    /// Search eligible rows on CPU. None as a probe budget requests exact scoring.
    pub fn search_dates(
        &self,
        query: &[f32],
        probes: Option<usize>,
        k: usize,
        range: DateRange,
    ) -> Result<Vec<(u64, f32)>> {
        let Storage::Native(index) = &self.storage else {
            return Err(IndexError::invalid(
                "use search_byte_l2_dates for integer scores",
            ));
        };
        index.validate_query(query)?;
        let dates = self.date_index()?;
        if let Some(probes) = probes
            && let Some((_, hits)) = self.soar_matches(query, probes, k, |id, row| {
                self.date_eligible(id, row, dates, range)
            })?
        {
            return self.canonical_hits(hits);
        }
        let routing = if self.lifted_l2 && probes.is_some() {
            Some(squared_l2_routing_query(query)?)
        } else {
            None
        };
        let leaves = self.date_leaves(routing.as_deref().unwrap_or(query), probes, dates, range)?;
        if k == 0 || leaves.is_empty() {
            return Ok(Vec::new());
        }
        let eligible = |id, row| self.date_eligible(id, row, dates, range);
        let hits = if probes.is_some() {
            index.scan_selected_filtered(query, &leaves, k, eligible)?
        } else {
            sorted_matches(index.scan_exact_inline(query, &leaves, k, eligible)?)
        };
        self.document_hits((leaves, hits))
    }

    /// Score byte vectors exactly. Use `None` for a full scan or a probe count for IVF routing.
    pub fn search_byte_l2(
        &self,
        query: &[f32],
        probes: Option<usize>,
        k: usize,
    ) -> Result<Vec<(u64, i32)>> {
        let bytes = wide_byte::encode(query).ok_or(IndexError::InvalidQuery(
            "expected 1,024 byte coordinates divided by 512, followed by 1.0",
        ))?;
        self.scan_wide(&bytes, probes, k, || {
            self.routed(query, probes.unwrap_or(0))
        })
    }

    /// Score a raw byte query, decoding the routing lift only for routed search.
    pub fn search_raw_byte_l2(
        &self,
        query: &wide_byte::ByteVector,
        probes: Option<usize>,
        k: usize,
    ) -> Result<Vec<(u64, i32)>> {
        self.scan_wide(query, probes, k, || {
            let routing = wide_byte::routing_vector(query);
            self.routed(&routing, probes.unwrap_or(0))
        })
    }

    pub fn search_byte_l2_dates(
        &self,
        query: &[f32],
        probes: Option<usize>,
        k: usize,
        range: DateRange,
    ) -> Result<Vec<(u64, i32)>> {
        let bytes = wide_byte::encode(query).ok_or(IndexError::InvalidQuery(
            "expected 1,024 byte coordinates divided by 512, followed by 1.0",
        ))?;
        self.search_raw_byte_l2_dates(&bytes, probes, k, range)
    }

    pub fn search_raw_byte_l2_dates(
        &self,
        query: &wide_byte::ByteVector,
        probes: Option<usize>,
        k: usize,
        range: DateRange,
    ) -> Result<Vec<(u64, i32)>> {
        let dates = self.date_index()?;
        self.scan_wide_where(
            query,
            true,
            k,
            || {
                let routing = probes.map(|_| wide_byte::routing_vector(query));
                self.date_leaves(
                    routing.as_ref().map_or(&[], |vector| vector.as_slice()),
                    probes,
                    dates,
                    range,
                )
            },
            |id, row| self.date_eligible(id, row, dates, range),
        )
    }

    fn scan_wide(
        &self,
        bytes: &wide_byte::ByteVector,
        probes: Option<usize>,
        k: usize,
        route: impl FnOnce() -> Result<Vec<crate::LeafId>>,
    ) -> Result<Vec<(u64, i32)>> {
        self.scan_wide_where(bytes, probes.is_some(), k, route, |id, row| {
            self.live(id, row)
        })
    }

    fn scan_wide_where(
        &self,
        bytes: &wide_byte::ByteVector,
        use_route: bool,
        k: usize,
        route: impl FnOnce() -> Result<Vec<crate::LeafId>>,
        eligible: impl Fn(crate::LeafId, usize) -> bool,
    ) -> Result<Vec<(u64, i32)>> {
        let leaves = (use_route && k != 0).then(route).transpose()?;
        Ok(wide_hits(self.wide_heap(
            bytes,
            k,
            leaves.as_deref(),
            eligible,
            |id, _| id,
        )?))
    }

    fn wide_heap<K: Ord>(
        &self,
        bytes: &wide_byte::ByteVector,
        k: usize,
        leaves: Option<&[crate::LeafId]>,
        eligible: impl Fn(crate::LeafId, usize) -> bool,
        key: impl Fn(u64, crate::LeafId) -> K,
    ) -> Result<BinaryHeap<(u32, K)>> {
        let Storage::Wide(arena) = &self.storage else {
            return Err(IndexError::invalid(
                "integer byte-L2 requires a wide byte index",
            ));
        };
        if k == 0 {
            return Ok(BinaryHeap::new());
        }
        let mut best = BinaryHeap::new();
        let mut visit = |(parent, child), payload: &[u8]| {
            let leaf = parent * self.leaves_per_parent + child;
            wide_byte::scan(payload, bytes, k, &mut best, |row| {
                if !eligible((parent, child), row) {
                    return Ok(None);
                }
                self.ids
                    .get(leaf, row)
                    .map(|id| Some(key(id, (parent, child))))
                    .ok_or_else(|| IndexError::invalid("missing wide byte document ID"))
            })
        };
        if let Some(leaves) = leaves {
            #[cfg(unix)]
            if let Some(reader) = &self.cold {
                let ranges = leaves
                    .iter()
                    .enumerate()
                    .map(|(ordinal, &id)| {
                        let (rows, range) = arena.range(id).ok_or_else(|| missing_leaf(id))?;
                        Ok((ordinal, *rows, range.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                if reader.scan(&arena.map, ranges, |ordinal, _, payload| {
                    visit(leaves[ordinal], payload)
                })? {
                    return Ok(best);
                }
            }
            for &id in leaves {
                let (_, range) = arena.range(id).ok_or_else(|| missing_leaf(id))?;
                visit(id, &arena.map[range.clone()])?;
            }
        } else {
            for id in self.all_leaves() {
                let (_, range) = arena.range(id).ok_or_else(|| missing_leaf(id))?;
                visit(id, &arena.map[range.clone()])?;
            }
        }
        Ok(best)
    }

    fn all_leaves(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.ids.len()).map(|ordinal| {
            (
                ordinal / self.leaves_per_parent,
                ordinal % self.leaves_per_parent,
            )
        })
    }

    fn date_index(&self) -> Result<&DateIndex> {
        self.dates
            .as_ref()
            .ok_or(IndexError::InvalidQuery("this index has no date index"))
    }

    fn date_leaves(
        &self,
        query: &[f32],
        probes: Option<usize>,
        dates: &DateIndex,
        range: DateRange,
    ) -> Result<Vec<crate::LeafId>> {
        let leaf_matches =
            |parent, child| dates.leaf_matches(parent * self.leaves_per_parent + child, range);
        if let Some(probes) = probes {
            self.router
                .joint_leaves_where(
                    query,
                    probes,
                    |parent| dates.parent_matches(parent, range),
                    leaf_matches,
                )
                .ok_or_else(|| IndexError::state("unable to route query"))
        } else {
            Ok(self
                .all_leaves()
                .filter(|&(parent, child)| leaf_matches(parent, child))
                .collect())
        }
    }

    fn date_eligible(
        &self,
        (parent, child): crate::LeafId,
        row: usize,
        dates: &DateIndex,
        range: DateRange,
    ) -> bool {
        self.ids
            .row_ordinal(parent * self.leaves_per_parent + child, row)
            .is_some_and(|ordinal| dates.row_matches(ordinal, range))
            && self.live((parent, child), row)
    }

    fn routed(&self, query: &[f32], probes: usize) -> Result<Vec<(usize, usize)>> {
        self.router
            .joint_leaves(query, probes)
            .ok_or_else(|| IndexError::state("unable to route query"))
    }

    fn live(&self, (parent, child): crate::LeafId, row: usize) -> bool {
        self.tombstones.as_ref().is_none_or(|bitmap| {
            bitmap.count() == 0
                || self
                    .ids
                    .row_ordinal(parent * self.leaves_per_parent + child, row)
                    .is_none_or(|ordinal| !bitmap.deleted(ordinal))
        })
    }

    fn scan_selected(
        &self,
        index: &IndexStorage,
        query: &[f32],
        leaves: &[crate::LeafId],
        k: usize,
    ) -> Result<Vec<crate::Match>> {
        if self.deleted_rows().is_some_and(|count| count != 0) {
            index.scan_selected_filtered(query, leaves, k, |id, row| self.live(id, row))
        } else {
            index.scan_selected_inline(query, leaves, k)
        }
    }

    fn document_id(&self, (parent, child): crate::LeafId, row: usize) -> Result<u64> {
        self.ids
            .get(parent * self.leaves_per_parent + child, row)
            .ok_or_else(|| {
                IndexError::invalid(format!(
                    "missing document ID for leaf {parent}/{child} row {row}"
                ))
            })
    }

    fn document_hits(&self, (leaves, hits): SearchHits) -> Result<Vec<(u64, f32)>> {
        hits.into_iter()
            .map(|(ordinal, row, score)| {
                let (parent, child) = leaves[ordinal];
                let id = self.document_id((parent, child), row)?;
                Ok((id, score))
            })
            .collect()
    }
}

/// Convert `[q, 1]` from scoring coordinates to the coordinates used to train
/// squared-L2 centroids: `[q, -||q||² / 2]`. Both use the same scaled q.
pub fn squared_l2_routing_query(query: &[f32]) -> Result<Vec<f32>> {
    let Some((&1.0, coordinates)) = query.split_last() else {
        return Err(IndexError::InvalidQuery(
            "squared-L2 scoring queries must end in 1",
        ));
    };
    let norm_sq: f64 = coordinates.iter().map(|&x| f64::from(x).powi(2)).sum();
    // The corpus encoding of the origin has no direction. Its scoring
    // coordinate still distinguishes short vectors when ranking centroids.
    if norm_sq == 0.0 {
        return Ok(query.to_vec());
    }
    let lift = (-0.5 * norm_sq) as f32;
    if !lift.is_finite() {
        return Err(IndexError::InvalidQuery(
            "squared-L2 routing norm exceeds FP32 range",
        ));
    }
    let mut routing = query.to_vec();
    *routing.last_mut().unwrap() = lift;
    Ok(routing)
}

fn optional_index_json(path: &Path) -> Result<serde_json::Value> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|e| IndexError::invalid(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(serde_json::Value::Null),
        Err(e) => Err(e.into()),
    }
}

fn missing_leaf((parent, child): (usize, usize)) -> IndexError {
    IndexError::invalid(format!("missing packed leaf {parent}/{child}"))
}

fn wide_hits(heap: BinaryHeap<(u32, u64)>) -> Vec<(u64, i32)> {
    heap.into_sorted_vec()
        .into_iter()
        .map(|(distance, id)| (id, -(distance as i32)))
        .collect()
}
