//! Persisted directories over contiguous byte-L2 payloads.

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use crate::error::{IndexError, Result};
use memmap2::Mmap;

use crate::{LeafId, packed::PackedLeaf};

pub(crate) const PACKED_ARENA_FILE: &str = "packed_int8.bin";
const ARENA_MAGIC: &[u8; 8] = b"GPAK1\0\0\0";
const WIDE_MAGIC: &[u8; 8] = b"GPAK2\0\0\0";
pub(crate) const WIDE_FILE: &str = "packed_u8_1024.bin";
pub(crate) const WIDE_DIM: usize = 1024;
const HEADER_BYTES: usize = 16;
const ARENA_RECORD_BYTES: usize = 32;
const BYTE_L2_TILE_BYTES: usize = 16 * (128 + 4);

pub(crate) struct PackedArena {
    map: Arc<Mmap>,
    leaves: Directory<Arc<PackedLeaf>>,
    #[cfg(unix)]
    file: File,
}

impl PackedArena {
    pub(crate) fn open_if_present(path: &Path) -> Result<Option<Self>> {
        match File::open(path) {
            Ok(file) => Self::from_file(path, file).map(Some),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(file_error(path, error)),
        }
    }

    fn from_file(path: &Path, file: File) -> Result<Self> {
        // Readers require the arena to remain immutable while its mappings are open.
        let map = Arc::new(unsafe { Mmap::map(&file) }.map_err(|error| file_error(path, error))?);
        let leaves = arena_directory(
            path,
            &map,
            ARENA_MAGIC,
            |rows| rows.div_ceil(16).checked_mul(BYTE_L2_TILE_BYTES),
            |rows, range| Arc::new(PackedLeaf::from_byte_arena(Arc::clone(&map), range, rows)),
        )?;
        Ok(Self {
            map,
            leaves,
            #[cfg(unix)]
            file,
        })
    }

    #[cfg(unix)]
    pub(crate) fn cold_reader(&self, workers: usize) -> Result<crate::cold_reads::ColdReader> {
        Ok(crate::cold_reads::ColdReader::new(
            self.file.try_clone()?,
            workers,
        )?)
    }

    pub(crate) fn leaf(&self, id: LeafId) -> Result<Arc<PackedLeaf>> {
        self.leaves.get(id).cloned().ok_or_else(|| {
            IndexError::invalid(format!("Missing packed arena leaf {}/{}", id.0, id.1))
        })
    }

    pub(crate) fn range(&self, id: LeafId) -> Option<(usize, Range<usize>)> {
        self.leaves.get(id).map(|leaf| leaf.byte_payload())
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.map
    }
}

pub(crate) struct WideArena {
    pub(crate) map: Mmap,
    leaves: Directory<(usize, Range<usize>)>,
    #[cfg(unix)]
    pub(crate) file: File,
}

impl WideArena {
    pub(crate) fn open_if_present(root: &Path) -> Result<Option<Self>> {
        let path = root.join(WIDE_FILE);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(file_error(&path, error)),
        };
        let map = unsafe { Mmap::map(&file) }.map_err(|error| file_error(&path, error))?;
        let leaves = arena_directory(
            &path,
            &map,
            WIDE_MAGIC,
            |rows| rows.checked_mul(WIDE_DIM),
            |rows, range| (rows, range),
        )?;
        Ok(Some(Self {
            map,
            leaves,
            #[cfg(unix)]
            file,
        }))
    }

    pub(crate) fn range(&self, id: LeafId) -> Option<&(usize, Range<usize>)> {
        self.leaves.get(id)
    }

    pub(crate) fn len(&self) -> usize {
        self.leaves.len()
    }
}

enum Directory<T> {
    Flat {
        children: usize,
        count: usize,
        entries: Vec<Option<T>>,
    },
    Sparse(HashMap<LeafId, T>),
}

impl<T> Directory<T> {
    fn new(leaves: Vec<(LeafId, T)>) -> Option<Self> {
        let count = leaves.len();
        let parents = leaves
            .iter()
            .map(|((parent, _), _)| *parent)
            .max()?
            .checked_add(1);
        let children = leaves
            .iter()
            .map(|((_, child), _)| *child)
            .max()?
            .checked_add(1);
        if let Some((children, size)) = parents
            .zip(children)
            .and_then(|(p, c)| p.checked_mul(c).map(|size| (c, size)))
            .filter(|(_, size)| *size <= count.saturating_mul(2))
        {
            let mut entries = Vec::with_capacity(size);
            entries.resize_with(size, || None);
            for ((parent, child), value) in leaves {
                if entries[parent * children + child].replace(value).is_some() {
                    return None;
                }
            }
            Some(Self::Flat {
                children,
                count,
                entries,
            })
        } else {
            let entries: HashMap<_, _> = leaves.into_iter().collect();
            (entries.len() == count).then_some(Self::Sparse(entries))
        }
    }

    fn get(&self, (parent, child): LeafId) -> Option<&T> {
        match self {
            Self::Flat {
                children, entries, ..
            } => {
                if child >= *children {
                    return None;
                }
                let offset = parent.checked_mul(*children)?.checked_add(child)?;
                entries.get(offset)?.as_ref()
            }
            Self::Sparse(entries) => entries.get(&(parent, child)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Flat { count, .. } => *count,
            Self::Sparse(entries) => entries.len(),
        }
    }

    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = (LeafId, &T)> {
        let (children, flat, sparse) = match self {
            Self::Flat {
                children, entries, ..
            } => (*children, Some(entries), None),
            Self::Sparse(entries) => (1, None, Some(entries)),
        };
        flat.into_iter()
            .flatten()
            .enumerate()
            .filter_map(move |(i, value)| {
                value
                    .as_ref()
                    .map(|value| ((i / children, i % children), value))
            })
            .chain(sparse.into_iter().flatten().map(|(&id, value)| (id, value)))
    }
}

fn arena_directory<T>(
    path: &Path,
    map: &[u8],
    magic: &[u8; 8],
    expected: impl Fn(usize) -> Option<usize>,
    build: impl Fn(usize, Range<usize>) -> T,
) -> Result<Directory<T>> {
    let invalid = || IndexError::invalid(format!("Invalid packed arena at {}", path.display()));
    let (count, directory_end) =
        directory_header(map, magic, ARENA_RECORD_BYTES).ok_or_else(invalid)?;
    let mut leaves = Vec::with_capacity(count);
    let mut end = directory_end;
    for entry in map[HEADER_BYTES..directory_end].chunks_exact(ARENA_RECORD_BYTES) {
        let (id, rows) = leaf_header(entry);
        let start = usize::try_from(u64_at(entry, 16)).map_err(|_| invalid())?;
        let length = usize::try_from(u64_at(entry, 24)).map_err(|_| invalid())?;
        let range_end = start.checked_add(length).ok_or_else(invalid)?;
        if u32_at(entry, 12) != 0
            || start < end
            || range_end > map.len()
            || expected(rows) != Some(length)
        {
            return Err(invalid());
        }
        leaves.push((id, build(rows, start..range_end)));
        end = range_end;
    }
    Directory::new(leaves).ok_or_else(invalid)
}

fn file_error(path: &Path, error: std::io::Error) -> IndexError {
    IndexError::from(std::io::Error::other(format!(
        "{}: {error}",
        path.display()
    )))
}

fn directory_header(bytes: &[u8], magic: &[u8; 8], record: usize) -> Option<(usize, usize)> {
    if bytes.len() < HEADER_BYTES || &bytes[..8] != magic {
        return None;
    }
    let count = usize::try_from(u64_at(bytes, 8)).ok()?;
    if count == 0 || count > (bytes.len() - HEADER_BYTES) / record {
        return None;
    }
    Some((count, HEADER_BYTES + count * record))
}

fn leaf_header(bytes: &[u8]) -> (LeafId, usize) {
    (
        (u32_at(bytes, 0) as usize, u32_at(bytes, 4) as usize),
        u32_at(bytes, 8) as usize,
    )
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directory_accepts_physical_order_and_preserves_sparse_leaf_ids() {
        let flat = Directory::new(vec![((1, 1), 20), ((0, 0), 10), ((1, 0), 30)]).unwrap();
        assert!(matches!(flat, Directory::Flat { .. }));
        assert_eq!(flat.get((1, 1)), Some(&20));
        assert_eq!(flat.get((1, 0)), Some(&30));
        assert_eq!(flat.get((0, 1)), None);
        assert_eq!(flat.get((0, 2)), None);
        assert_eq!(flat.get((usize::MAX, 0)), None);
        assert_eq!(
            flat.iter().map(|(id, _)| id).collect::<Vec<_>>(),
            [(0, 0), (1, 0), (1, 1)]
        );

        let sparse = Directory::new(vec![((0, 0), 10), ((100_000, 800), 50)]).unwrap();
        assert!(matches!(sparse, Directory::Sparse(_)));
        assert_eq!(sparse.get((100_000, 800)), Some(&50));
        assert!(Directory::new(vec![((0, 0), 10), ((0, 0), 30)]).is_none());
    }
}
