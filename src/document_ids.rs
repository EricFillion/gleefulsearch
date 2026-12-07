use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{IndexError, Result};
use crate::packed_arena::PackedArena;

pub(crate) const ID_MAP_FILE: &str = "document_ids.bin";
const MAGIC: &[u8; 8] = b"GID1\0\0\0\0";
const HEADER_BYTES: usize = 32;
const ENTRY_BYTES: usize = 24;
const ID_BYTES: usize = 8;

pub(crate) enum DocumentIds {
    Mapped(MappedIds),
    Legacy(Vec<Vec<u64>>),
}

impl DocumentIds {
    pub(crate) fn open(root: &Path, parents: usize, children: usize) -> Result<Self> {
        let path = root.join(ID_MAP_FILE);
        match File::open(&path) {
            Ok(file) => return MappedIds::open(&path, file, parents, children).map(Self::Mapped),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(with_path(&path, error)),
        }

        let geometry = Geometry::new(parents, children)?;
        let ivf = root.join("ivf");
        let mut leaves = Vec::with_capacity(geometry.leaves);
        for parent in 0..parents {
            let parent = ivf.join(parent.to_string());
            for child in 0..children {
                let path = parent.join(child.to_string()).join("data.jsonl");
                let mut ids = Vec::new();
                visit_ids(&path, |id| {
                    ids.push(id);
                    Ok(())
                })?;
                leaves.push(ids);
            }
        }
        Ok(Self::Legacy(leaves))
    }

    pub(crate) fn validate_arena(&self, arena: &PackedArena) -> Result<()> {
        self.validate_leaf_rows(|leaf| arena.range(leaf).map(|(rows, _)| rows))
    }

    pub(crate) fn validate_leaf_rows(
        &self,
        count: impl Fn((usize, usize)) -> Option<usize>,
    ) -> Result<()> {
        let Self::Mapped(ids) = self else {
            return Ok(());
        };
        for ordinal in 0..ids.geometry.leaves {
            let parent = ordinal / ids.geometry.children;
            let child = ordinal % ids.geometry.children;
            let rows = count((parent, child)).ok_or_else(|| {
                IndexError::invalid(format!("missing packed leaf {parent}/{child}"))
            })?;
            if ids.row_count(ordinal) != rows {
                return Err(IndexError::invalid(format!(
                    "document-ID row count differs from packed leaf {parent}/{child}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Mapped(ids) => ids.geometry.leaves,
            Self::Legacy(ids) => ids.len(),
        }
    }

    pub(crate) fn stored_rows(&self, ordinal: usize) -> usize {
        match self {
            Self::Mapped(ids) => ids.row_count(ordinal),
            Self::Legacy(ids) => ids[ordinal].len(),
        }
    }

    pub(crate) fn get(&self, leaf: usize, row: usize) -> Option<u64> {
        match self {
            Self::Mapped(ids) => ids.get(leaf, row),
            Self::Legacy(ids) => ids.get(leaf)?.get(row).copied(),
        }
    }

    pub(crate) fn mapped_rows(&self) -> Option<u64> {
        match self {
            Self::Mapped(ids) => Some(u64_at(&ids.map, 24)),
            Self::Legacy(_) => None,
        }
    }

    pub(crate) fn row_ordinal(&self, leaf: usize, row: usize) -> Option<usize> {
        match self {
            Self::Mapped(ids) => ids.row_ordinal(leaf, row),
            Self::Legacy(_) => None,
        }
    }

    pub(crate) fn leaf_rows(&self, leaf: usize) -> Option<std::ops::Range<usize>> {
        let Self::Mapped(ids) = self else { return None };
        let count = ids.row_count(leaf);
        match count {
            0 => Some(0..0),
            _ => {
                let first = ids.row_ordinal(leaf, 0)?;
                Some(first..first + count)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Geometry {
    parents: usize,
    children: usize,
    leaves: usize,
    payload_start: usize,
}

impl Geometry {
    fn new(parents: usize, children: usize) -> Result<Self> {
        if parents == 0
            || children == 0
            || u32::try_from(parents - 1).is_err()
            || u32::try_from(children - 1).is_err()
        {
            return Err(IndexError::invalid("invalid document-ID map geometry"));
        }
        let invalid = || IndexError::invalid("document-ID map directory overflows");
        let leaves = parents.checked_mul(children).ok_or_else(invalid)?;
        let payload_start = leaves
            .checked_mul(ENTRY_BYTES)
            .and_then(|bytes| bytes.checked_add(HEADER_BYTES))
            .ok_or_else(invalid)?;
        Ok(Self {
            parents,
            children,
            leaves,
            payload_start,
        })
    }

    fn file_bytes(self, rows: u64) -> Option<usize> {
        usize::try_from(rows)
            .ok()?
            .checked_mul(ID_BYTES)?
            .checked_add(self.payload_start)
    }
}

pub(crate) struct MappedIds {
    map: Mmap,
    geometry: Geometry,
}

impl MappedIds {
    fn open(path: &Path, file: File, parents: usize, children: usize) -> Result<Self> {
        let geometry = Geometry::new(parents, children)?;
        // SearchIndex requires the backing file to remain immutable while open.
        let map = unsafe { Mmap::map(&file) }.map_err(|error| with_path(path, error))?;
        if !valid_file(&map, geometry) {
            return Err(IndexError::invalid(format!(
                "invalid document-ID map at {}",
                path.display()
            )));
        }
        Ok(Self { map, geometry })
    }

    fn row_count(&self, leaf: usize) -> usize {
        u64_at(&self.map, HEADER_BYTES + leaf * ENTRY_BYTES + 16) as usize
    }

    fn row_ordinal(&self, leaf: usize, row: usize) -> Option<usize> {
        if leaf >= self.geometry.leaves {
            return None;
        }
        let start = HEADER_BYTES + leaf * ENTRY_BYTES;
        let first_row = u64_at(&self.map, start + 8) as usize;
        if row >= self.row_count(leaf) {
            return None;
        }
        Some(first_row + row)
    }

    fn get(&self, leaf: usize, row: usize) -> Option<u64> {
        let offset = self.geometry.payload_start + self.row_ordinal(leaf, row)? * ID_BYTES;
        Some(u64_at(&self.map, offset))
    }
}

fn valid_file(data: &[u8], geometry: Geometry) -> bool {
    if data.len() < geometry.payload_start
        || &data[..MAGIC.len()] != MAGIC
        || u64_at(data, 8) != geometry.parents as u64
        || u64_at(data, 16) != geometry.children as u64
        || geometry.file_bytes(u64_at(data, 24)) != Some(data.len())
    {
        return false;
    }
    let total_rows = u64_at(data, 24);
    let mut next_row = 0_u64;
    for (ordinal, entry) in data[HEADER_BYTES..geometry.payload_start]
        .chunks_exact(ENTRY_BYTES)
        .enumerate()
    {
        if u32_at(entry, 0) as usize != ordinal / geometry.children
            || u32_at(entry, 4) as usize != ordinal % geometry.children
            || u64_at(entry, 8) != next_row
        {
            return false;
        }
        let Some(end) = next_row.checked_add(u64_at(entry, 16)) else {
            return false;
        };
        if end > total_rows {
            return false;
        }
        next_row = end;
    }
    next_row == total_rows
}

#[derive(Deserialize)]
struct Record {
    metadata: Metadata,
}

#[derive(Deserialize)]
struct Metadata {
    doc_id: u64,
}

fn visit_ids(path: &Path, mut visit: impl FnMut(u64) -> Result<()>) -> Result<u64> {
    let mut input = BufReader::new(File::open(path).map_err(|error| with_path(path, error))?);
    let mut line = Vec::new();
    let mut rows = 0_u64;
    while input
        .read_until(b'\n', &mut line)
        .map_err(|error| with_path(path, error))?
        != 0
    {
        let record: Record = serde_json::from_slice(&line).map_err(|error| {
            IndexError::invalid(format!("{} row {rows}: {error}", path.display()))
        })?;
        visit(record.metadata.doc_id)?;
        rows += 1;
        line.clear();
    }
    Ok(rows)
}

fn with_path(path: &Path, error: io::Error) -> IndexError {
    io::Error::new(error.kind(), format!("{}: {error}", path.display())).into()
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
    fn validates_explicit_leaf_order_and_u64_row_bounds() {
        let geometry = Geometry::new(1, 2).unwrap();
        let mut bytes = Vec::new();
        bytes.extend(MAGIC);
        for value in [1_u64, 2, 2] {
            bytes.extend(value.to_le_bytes());
        }
        for (child, first, rows) in [(0_u32, 0_u64, 0_u64), (1, 0, 2)] {
            bytes.extend(0_u32.to_le_bytes());
            bytes.extend(child.to_le_bytes());
            bytes.extend(first.to_le_bytes());
            bytes.extend(rows.to_le_bytes());
        }
        bytes.extend(u64::MAX.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes());
        assert!(valid_file(&bytes, geometry));
        assert_eq!(u64_at(&bytes, geometry.payload_start), u64::MAX);
        assert!(!valid_file(&bytes[..bytes.len() - 1], geometry));

        let second = HEADER_BYTES + ENTRY_BYTES;
        bytes[second + 8] = 1;
        assert!(!valid_file(&bytes, geometry));
        bytes[second + 8] = 0;
        bytes[second + 4] = 2;
        assert!(!valid_file(&bytes, geometry));
    }
}
