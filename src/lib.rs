mod adaptive_probes;
mod build_clusters;
mod build_index;
#[cfg(unix)]
mod cold_reads;
mod compact;
mod date;
mod date_index;
mod document_ids;
mod dot;
mod error;
mod ivf_graph;
mod packed;
mod packed_arena;
mod projection;
mod routing;
mod search_index;
mod soar;
mod tombstones;
mod wide_byte;

pub use build_index::write_fp32_index;
pub use date::{CalendarDate, DateRange};
pub use error::IndexError;
pub use search_index::{SearchIndex, squared_l2_routing_query};

pub const WIDE_BYTE_DIMENSION: usize = packed_arena::WIDE_DIM;

use error::Result as EngineResult;

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::fs::File;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use memmap2::Mmap;
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use safetensors::{Dtype, SafeTensors};

type LeafId = (usize, usize);
type Match = (usize, usize, f32);
type SearchHits = (Vec<LeafId>, Vec<Match>);
type HitHeap = BinaryHeap<Reverse<Hit>>;

struct Leaf {
    map: Mmap,
    data: Range<usize>,
    dtype: Dtype,
    packed: OnceLock<Arc<packed::PackedLeaf>>,
}

enum PreparedPackedLeaf {
    Paired(Arc<Leaf>),
    PackedOnly(Arc<packed::PackedLeaf>),
}

impl PreparedPackedLeaf {
    fn packed(&self) -> &packed::PackedLeaf {
        match self {
            Self::Paired(leaf) => leaf.packed.get().expect("packed leaf mapping was prepared"),
            Self::PackedOnly(leaf) => leaf,
        }
    }
}

impl Leaf {
    fn open(path: &Path, dim: usize) -> EngineResult<Self> {
        let io_error = |error| {
            IndexError::from(std::io::Error::other(format!(
                "{}: {error}",
                path.display()
            )))
        };
        let file = File::open(path).map_err(io_error)?;
        // The caller keeps the index files immutable while the reader is open.
        let map = unsafe { Mmap::map(&file) }.map_err(io_error)?;
        let invalid_index = |error| IndexError::invalid(format!("{}: {error}", path.display()));
        let tensors = SafeTensors::deserialize(&map).map_err(invalid_index)?;
        let name = "embeddings";
        let tensor = tensors.tensor(name).map_err(invalid_index)?;
        let dtype = tensor.dtype();
        if tensor.shape().len() != 2 || tensor.shape()[1] != dim {
            return Err(IndexError::invalid(format!(
                "{}: expected {name} with shape [rows, {dim}], got {:?}",
                path.display(),
                tensor.shape(),
            )));
        }
        if !matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16 | Dtype::F64) {
            return Err(IndexError::invalid(format!(
                "{}: unsupported embeddings dtype {dtype:?}",
                path.display(),
            )));
        }
        let data_start = tensor.data().as_ptr() as usize - map.as_ptr() as usize;
        let data = data_start..data_start + tensor.data().len();
        Ok(Self {
            map,
            data,
            dtype,
            packed: OnceLock::new(),
        })
    }

    fn scan(&self, query: &[f32], emit: impl FnMut(usize, f32)) {
        self.scan_bytes(&self.map[self.data.clone()], query, emit);
    }

    fn row_score(&self, query: &[f32], row: usize) -> f32 {
        let row_bytes = query.len() * (self.dtype.bitsize() / 8);
        let start = self.data.start + row * row_bytes;
        let mut score = 0.0;
        self.scan_bytes(&self.map[start..start + row_bytes], query, |_, value| {
            score = value;
        });
        score
    }

    fn scan_bytes(&self, bytes: &[u8], query: &[f32], emit: impl FnMut(usize, f32)) {
        match self.dtype {
            Dtype::F32 => {
                #[cfg(target_endian = "little")]
                if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                    dot::scan_f32(query, floats, emit);
                    return;
                }
                scan_encoded(bytes, query, f32::from_le_bytes, emit);
            }
            Dtype::F16 => compact::scan_f16(query, bytes, emit),
            Dtype::BF16 => compact::scan_bf16(query, bytes, emit),
            Dtype::F64 => {
                scan_encoded(bytes, query, |value| f64::from_le_bytes(value) as f32, emit)
            }
            _ => unreachable!("validated in Leaf::open"),
        }
    }
}

fn scan_encoded<const WIDTH: usize>(
    bytes: &[u8],
    query: &[f32],
    decode: impl Fn([u8; WIDTH]) -> f32,
    mut emit: impl FnMut(usize, f32),
) {
    for (row_id, row) in bytes.chunks_exact(query.len() * WIDTH).enumerate() {
        let score = query
            .iter()
            .zip(row.as_chunks::<WIDTH>().0)
            .map(|(q, x)| q * decode(*x))
            .sum();
        emit(row_id, score);
    }
}

#[derive(Clone, Copy)]
struct Hit {
    leaf: usize,
    row: usize,
    score: f32,
}

fn score_key(score: f32) -> i64 {
    // Match f32::total_cmp and leave a sentinel below all possible scores.
    let bits = score.to_bits() as i32;
    i64::from(bits ^ (((bits >> 31) as u32 >> 1) as i32))
}

impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.leaf.cmp(&self.leaf))
            .then_with(|| other.row.cmp(&self.row))
    }
}

impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Hit {}

struct IndexStorage {
    root: PathBuf,
    dim: usize,
    packed: Option<packed::PackedFormat>,
    packed_arena: Option<packed_arena::PackedArena>,
    resident: Option<ResidentLeaves>,
    mapped: RwLock<LeafMappings<Leaf>>,
}

// A packed leaf can retain two mappings. Keep a bounded default for large indexes.
const DEFAULT_LEAF_CACHE_LEAVES: NonZeroUsize = NonZeroUsize::new(32_768).unwrap();

/// A prepared rectangular hierarchy that fits in the mapping budget needs
/// neither eviction nor a shared lock between unrelated leaf lookups.
struct ResidentLeaves {
    columns: usize,
    slots: Box<[OnceLock<Arc<Leaf>>]>,
}

impl ResidentLeaves {
    fn new(shape: (usize, usize), capacity: NonZeroUsize) -> Option<Self> {
        let (rows, columns) = shape;
        let size = rows.checked_mul(columns)?;
        if size == 0 || size > capacity.get() {
            return None;
        }
        Some(Self {
            columns,
            slots: (0..size).map(|_| OnceLock::new()).collect(),
        })
    }

    fn get(
        &self,
        id: LeafId,
        open: impl FnOnce() -> EngineResult<Leaf>,
    ) -> EngineResult<&Arc<Leaf>> {
        let slot =
            id.0.checked_mul(self.columns)
                .and_then(|start| start.checked_add(id.1))
                .filter(|_| id.1 < self.columns)
                .and_then(|index| self.slots.get(index))
                .ok_or_else(|| IndexError::invalid("leaf outside the centroid hierarchy"))?;
        if let Some(leaf) = slot.get() {
            return Ok(leaf);
        }
        // A failed open stays retryable. Concurrent successful readers agree
        // on the single published mapping of this immutable leaf.
        let _ = slot.set(Arc::new(open()?));
        Ok(slot.get().expect("successful leaf mapping was published"))
    }
}

struct LeafMappings<T> {
    capacity: NonZeroUsize,
    leaves: HashMap<LeafId, Arc<T>>,
    order: VecDeque<LeafId>,
}

impl<T> LeafMappings<T> {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            leaves: HashMap::new(),
            order: VecDeque::new(),
        }
    }
}

fn sorted_matches(best: HitHeap) -> Vec<Match> {
    best.into_sorted_vec()
        .into_iter()
        .map(|Reverse(hit)| (hit.leaf, hit.row, hit.score))
        .collect()
}

impl IndexStorage {
    fn open(
        root: &Path,
        dim: usize,
        hierarchy_shape: (usize, usize),
        capacity: Option<NonZeroUsize>,
    ) -> EngineResult<Self> {
        let capacity = capacity.unwrap_or(DEFAULT_LEAF_CACHE_LEAVES);
        if root.join("vector_scales.safetensors").try_exists()? {
            return Err(IndexError::invalid(
                "compact quantized indexes must be rebuilt from floating-point vectors",
            ));
        }
        let packed = packed::PackedFormat::open(root, dim)?;
        let packed_arena = if packed.as_ref().is_some_and(packed::PackedFormat::supported) {
            packed_arena::PackedArena::open_if_present(&root.join(packed_arena::PACKED_ARENA_FILE))?
        } else {
            None
        };
        let root = root.join("ivf").canonicalize()?;
        if !root.is_dir() {
            return Err(IndexError::invalid(format!(
                "index is not a directory: {}",
                root.display()
            )));
        }
        Ok(Self {
            root,
            dim,
            packed,
            packed_arena,
            resident: ResidentLeaves::new(hierarchy_shape, capacity),
            mapped: RwLock::new(LeafMappings::new(capacity)),
        })
    }

    fn validate_query(&self, query: &[f32]) -> EngineResult<()> {
        if query.len() != self.dim || query.iter().any(|value| !value.is_finite()) {
            return Err(IndexError::invalid(format!(
                "query must contain {} finite float values",
                self.dim
            )));
        }
        Ok(())
    }

    fn search_joint_inline(
        &self,
        query: &[f32],
        routing_query: &[f32],
        router: &routing::NativeRouter,
        leaf_count: usize,
        k: usize,
    ) -> EngineResult<Option<SearchHits>> {
        self.validate_query(query)?;
        let Some(leaves) = router.joint_leaves(routing_query, leaf_count) else {
            return Ok(None);
        };
        let hits = self.scan_selected_inline(query, &leaves, k)?;
        Ok(Some((leaves, hits)))
    }

    fn scan_selected_inline(
        &self,
        query: &[f32],
        leaves: &[LeafId],
        k: usize,
    ) -> EngineResult<Vec<Match>> {
        self.scan_selected_filtered(query, leaves, k, |_, _| true)
    }

    fn scan_selected_filtered(
        &self,
        query: &[f32],
        leaves: &[LeafId],
        k: usize,
        live: impl Fn(LeafId, usize) -> bool,
    ) -> EngineResult<Vec<Match>> {
        let hits = if let Some((encoded, mapped)) = self.prepare_packed(query, leaves)? {
            let hits = scan_packed_filtered(&encoded, &mapped, k, |ordinal, row| {
                live(leaves[ordinal], row)
            });
            sorted_matches(hits)
        } else {
            sorted_matches(self.scan_inline_filtered(query, leaves, k, live)?)
        };
        Ok(hits)
    }

    fn prepare_packed(
        &self,
        query: &[f32],
        leaves: &[LeafId],
    ) -> EngineResult<Option<(packed::PackedQuery, Vec<PreparedPackedLeaf>)>> {
        let Some(format) = &self.packed else {
            return Ok(None);
        };
        let Some(encoded) = format.encode(query) else {
            return Ok(None);
        };
        if let Some(arena) = &self.packed_arena {
            let mapped = leaves
                .iter()
                .map(|&id| arena.leaf(id).map(PreparedPackedLeaf::PackedOnly))
                .collect::<EngineResult<Vec<_>>>()?;
            return Ok(Some((encoded, mapped)));
        }
        let mapped = self.map_selected_leaves(leaves)?;
        for (&id, leaf) in leaves.iter().zip(&mapped) {
            if leaf.packed.get().is_some() {
                continue;
            }
            if leaf.dtype != Dtype::F32 {
                return Err(IndexError::invalid(format!(
                    "packed byte-L2 search requires a canonical FP32 leaf at {}/{}",
                    id.0, id.1
                )));
            }
            let rows = leaf.data.len() / (self.dim * size_of::<f32>());
            let packed_leaf = Arc::new(packed::PackedLeaf::open(
                &self.leaf_dir(id).join("packed_int8.safetensors"),
                format,
                rows,
            )?);
            // Concurrent searches may open the same immutable mapping before it is published.
            let _ = leaf.packed.set(packed_leaf);
        }
        let mapped = mapped.into_iter().map(PreparedPackedLeaf::Paired).collect();
        Ok(Some((encoded, mapped)))
    }

    fn scan_inline_filtered(
        &self,
        query: &[f32],
        leaves: &[LeafId],
        k: usize,
        live: impl Fn(LeafId, usize) -> bool,
    ) -> EngineResult<HitHeap> {
        let mut top = TopHits::new(k);
        for (ordinal, &id) in leaves.iter().enumerate() {
            self.leaf(id)?.scan(query, |row, score| {
                if score_key(score) > top.cutoff && live(id, row) {
                    top.consider_ordered(ordinal, row, score);
                }
            });
        }
        Ok(top.hits)
    }

    fn scan_exact_inline(
        &self,
        query: &[f32],
        leaves: &[LeafId],
        k: usize,
        live: impl Fn(LeafId, usize) -> bool,
    ) -> EngineResult<HitHeap> {
        let mut top = TopHits::new(k);
        for (ordinal, &id) in leaves.iter().enumerate() {
            let leaf = self.leaf(id)?;
            if !matches!(leaf.dtype, Dtype::F32 | Dtype::F16) {
                return Err(IndexError::invalid(
                    "Exact search requires FP32 or FP16 leaf vectors",
                ));
            }
            leaf.scan(query, |row, score| {
                if score_key(score) > top.cutoff && live(id, row) {
                    top.consider_ordered(ordinal, row, score);
                }
            });
        }
        Ok(top.hits)
    }

    fn leaf(&self, id: LeafId) -> EngineResult<Arc<Leaf>> {
        let open = || {
            let path = self.leaf_dir(id).join("embeddings.safetensors");
            Leaf::open(&path, self.dim)
        };
        if let Some(resident) = &self.resident {
            return resident.get(id, open).map(Arc::clone);
        }
        open_cached_leaf(&self.mapped, id, open)
    }

    fn leaf_dir(&self, id: LeafId) -> PathBuf {
        self.root.join(id.0.to_string()).join(id.1.to_string())
    }

    fn map_selected_leaves(&self, leaves: &[LeafId]) -> EngineResult<Vec<Arc<Leaf>>> {
        if self.resident.is_some() {
            return leaves.iter().map(|&id| self.leaf(id)).collect();
        }
        map_selected(&self.mapped, leaves, |id| self.leaf(id))
    }
}

fn open_cached_leaf<T>(
    cache: &RwLock<LeafMappings<T>>,
    id: LeafId,
    open: impl FnOnce() -> EngineResult<T>,
) -> EngineResult<Arc<T>> {
    let lock_error = || IndexError::state("index mapping cache is poisoned");
    if let Some(leaf) = cache.read().map_err(|_| lock_error())?.leaves.get(&id) {
        return Ok(Arc::clone(leaf));
    }
    // Open immutable files outside the lock so hits and other misses can proceed.
    let leaf = Arc::new(open()?);
    let mut cache = cache.write().map_err(|_| lock_error())?;
    if let Some(existing) = cache.leaves.get(&id).cloned() {
        drop(cache);
        return Ok(existing);
    }
    let evicted = if cache.leaves.len() == cache.capacity.get()
        && let Some(previous) = cache.order.pop_front()
    {
        cache.leaves.remove(&previous)
    } else {
        None
    };
    cache.leaves.insert(id, Arc::clone(&leaf));
    cache.order.push_back(id);
    drop(cache);
    drop(evicted);
    Ok(leaf)
}

fn map_selected<T>(
    cache: &RwLock<LeafMappings<T>>,
    leaves: &[LeafId],
    open: impl Fn(LeafId) -> EngineResult<Arc<T>>,
) -> EngineResult<Vec<Arc<T>>> {
    let mapped: Vec<_> = {
        let cache = cache
            .read()
            .map_err(|_| IndexError::state("index mapping cache is poisoned"))?;
        leaves
            .iter()
            .map(|id| cache.leaves.get(id).cloned())
            .collect()
    };
    mapped
        .into_iter()
        .zip(leaves)
        .map(|(leaf, &id)| match leaf {
            Some(leaf) => Ok(leaf),
            None => open(id),
        })
        .collect()
}

struct TopHits {
    hits: HitHeap,
    cutoff: i64,
    k: usize,
}

impl TopHits {
    fn new(k: usize) -> Self {
        Self {
            hits: BinaryHeap::new(),
            cutoff: i64::MIN,
            k,
        }
    }

    fn consider_ordered(&mut self, leaf: usize, row: usize, score: f32) {
        // Scans visit (leaf, row) in order, so later rows lose exact ties.
        if score_key(score) > self.cutoff {
            self.push_better(Hit { leaf, row, score });
        }
    }

    fn push_better(&mut self, hit: Hit) {
        if self.hits.len() < self.k {
            self.hits.push(Reverse(hit));
        } else {
            *self.hits.peek_mut().expect("nonempty top-k") = Reverse(hit);
        }
        if self.hits.len() == self.k {
            self.cutoff = score_key(self.hits.peek().expect("nonempty top-k").0.score);
        }
    }

    fn cutoff_score(&self) -> f32 {
        if self.hits.len() == self.k {
            self.hits.peek().expect("nonempty top-k").0.score
        } else {
            f32::NEG_INFINITY
        }
    }
}

fn scan_packed_filtered(
    query: &packed::PackedQuery,
    leaves: &[PreparedPackedLeaf],
    limit: usize,
    live: impl Fn(usize, usize) -> bool,
) -> HitHeap {
    let mut top = TopHits::new(limit);
    for (ordinal, leaf) in leaves.iter().enumerate() {
        leaf.packed()
            .scan(query, &mut top, TopHits::cutoff_score, |top, row, score| {
                if live(ordinal, row) {
                    top.consider_ordered(ordinal, row, score);
                }
            });
    }
    top.hits
}

/// In-process access to the same immutable index used by the Rust API.
#[cfg(feature = "python")]
#[pyclass(frozen)]
struct VectorReader(SearchIndex);

#[cfg(feature = "python")]
#[pymethods]
impl VectorReader {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        // The public API requires immutable index files for the reader's lifetime.
        Ok(Self(py.detach(|| unsafe { SearchIndex::open(&path) })?))
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[getter]
    fn leaf_count(&self) -> usize {
        self.0.leaf_count()
    }

    #[pyo3(signature = (query, k, probes))]
    fn search(
        &self,
        py: Python<'_>,
        query: Vec<f32>,
        k: usize,
        probes: Option<usize>,
    ) -> PyResult<Vec<(u64, f64)>> {
        if query.len() != self.0.dimension() || !query.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err(
                "expected a finite vector with the index dimension",
            ));
        }
        Ok(py.detach(|| -> EngineResult<_> {
            let probes = probes.map(|n| n.min(self.0.leaf_count()));
            if probes == Some(0) || k == 0 {
                return Ok(Vec::new());
            }
            if self.0.uses_integer_scores() {
                return Ok(self
                    .0
                    .search_byte_l2(&query, probes, k)?
                    .into_iter()
                    .map(|(id, score)| (id, f64::from(score)))
                    .collect());
            }
            let hits = match probes {
                Some(count) => self.0.search(&query, count, k)?,
                None => self.0.search_exact(&query, k)?,
            };
            Ok(hits
                .into_iter()
                .map(|(id, score)| (id, f64::from(score)))
                .collect())
        })?)
    }
}

#[cfg(feature = "python")]
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<VectorReader>()?;
    module.add_function(wrap_pyfunction!(build_index::build_fp32_index, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn distinct_leaf_misses_can_open_concurrently() {
        let cache = &RwLock::new(LeafMappings::new(NonZeroUsize::new(2).unwrap()));
        let timeout = Duration::from_secs(5);
        thread::scope(|scope| {
            let (opening, started) = mpsc::channel();
            let (resume, paused) = mpsc::channel();
            let first = scope.spawn(move || {
                open_cached_leaf(cache, (0, 0), || {
                    opening.send(()).unwrap();
                    paused.recv().unwrap();
                    Ok(1)
                })
                .unwrap()
            });
            started.recv_timeout(timeout).unwrap();

            let (opened, finished) = mpsc::channel();
            let second = scope.spawn(move || {
                let leaf = open_cached_leaf(cache, (0, 1), || Ok(2)).unwrap();
                opened.send(*leaf).unwrap();
            });
            let concurrent = finished.recv_timeout(timeout);
            resume.send(()).unwrap();

            assert_eq!(concurrent.unwrap(), 2);
            assert_eq!(*first.join().unwrap(), 1);
            second.join().unwrap();
        });
    }

    #[test]
    fn cache_evicts_only_after_a_successful_open() {
        let cache = RwLock::new(LeafMappings::new(NonZeroUsize::new(1).unwrap()));
        let original = open_cached_leaf(&cache, (0, 0), || Ok(1)).unwrap();
        assert!(open_cached_leaf(&cache, (0, 1), || Err(IndexError::invalid("bad leaf"))).is_err());
        let cached = open_cached_leaf(&cache, (0, 0), || panic!("existing leaf was evicted"));
        assert!(Arc::ptr_eq(&original, &cached.unwrap()));

        open_cached_leaf(&cache, (0, 1), || Ok(2)).unwrap();
        assert_eq!(cache.read().unwrap().leaves.len(), 1);
        assert_eq!(*original, 1);
        assert_eq!(*open_cached_leaf(&cache, (0, 0), || Ok(3)).unwrap(), 3);
    }
}
