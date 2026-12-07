use std::{fmt::Write, fs::File, io, path::Path};

use memmap2::Mmap;

use crate::{
    CalendarDate, DateRange,
    document_ids::DocumentIds,
    error::{IndexError, Result},
};

const FILE: &str = "document_dates.bin";
const MAGIC: &[u8; 8] = b"GDAT1\0\0\0";
const HEADER: usize = 34;

#[derive(Clone, Copy)]
struct Bounds {
    first: u32,
    last: u32,
}

impl Bounds {
    const EMPTY: Self = Self {
        first: u32::MAX,
        last: 0,
    };

    fn include(&mut self, other: Self) {
        self.first = self.first.min(other.first);
        self.last = self.last.max(other.last);
    }

    fn overlaps(self, range: DateRange) -> bool {
        self.last >= range.start().packed() && self.first <= range.end().packed()
    }
}

/// Dates in binary document-ID row order. Zero denotes a row without a date.
pub(crate) struct DateIndex {
    map: Mmap,
    payload: usize,
    leaves: Vec<Bounds>,
    parents: Vec<Bounds>,
    base: String,
    version: String,
}

impl DateIndex {
    pub(crate) fn open(root: &Path, ids: &DocumentIds, children: usize) -> Result<Option<Self>> {
        let path = root.join(FILE);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let invalid = || IndexError::invalid(format!("invalid date index at {}", path.display()));
        let rows = ids
            .mapped_rows()
            .ok_or_else(|| IndexError::invalid("document dates require document_ids.bin"))?;
        let map = unsafe { Mmap::map(&file) }?;
        if map.len() < HEADER || &map[..8] != MAGIC {
            return Err(invalid());
        }
        let declared = u64::from_le_bytes(map[8..16].try_into().unwrap());
        let base_len = u16::from_le_bytes(map[16..18].try_into().unwrap()) as usize;
        let payload = HEADER + base_len;
        if rows != declared
            || !(1..=128).contains(&base_len)
            || usize::try_from(rows)
                .ok()
                .and_then(|rows| rows.checked_mul(4))
                .and_then(|bytes| payload.checked_add(bytes))
                != Some(map.len())
        {
            return Err(invalid());
        }
        let base = std::fs::read_to_string(root.join("index-generation"))?
            .trim()
            .to_owned();
        if base.as_bytes() != &map[HEADER..payload] {
            return Err(IndexError::invalid(format!(
                "date index is for a different index generation at {}",
                path.display()
            )));
        }
        let mut version = String::with_capacity(32);
        for byte in &map[18..HEADER] {
            write!(version, "{byte:02x}").expect("write to string");
        }
        let mut leaves = Vec::with_capacity(ids.len());
        let mut parents = vec![Bounds::EMPTY; ids.len() / children];
        for leaf in 0..ids.len() {
            let rows = ids.leaf_rows(leaf).ok_or_else(invalid)?;
            let mut bounds = Bounds::EMPTY;
            for value in map[payload + rows.start * 4..payload + rows.end * 4]
                .as_chunks::<4>()
                .0
            {
                let value = u32::from_le_bytes(*value);
                if value != 0 {
                    if CalendarDate::from_packed(value).is_none() {
                        return Err(invalid());
                    }
                    bounds.include(Bounds {
                        first: value,
                        last: value,
                    });
                }
            }
            parents[leaf / children].include(bounds);
            leaves.push(bounds);
        }
        Ok(Some(Self {
            map,
            payload,
            leaves,
            parents,
            base,
            version,
        }))
    }

    pub(crate) fn parent_matches(&self, parent: usize, range: DateRange) -> bool {
        self.parents[parent].overlaps(range)
    }

    pub(crate) fn leaf_matches(&self, leaf: usize, range: DateRange) -> bool {
        self.leaves[leaf].overlaps(range)
    }

    pub(crate) fn row_matches(&self, row: usize, range: DateRange) -> bool {
        let offset = self.payload + row * 4;
        let value = u32::from_le_bytes(self.map[offset..offset + 4].try_into().unwrap());
        (range.start().packed()..=range.end().packed()).contains(&value)
    }

    pub(crate) fn generation(&self, base: Option<&str>) -> String {
        format!("{}~date-{}", base.unwrap_or(&self.base), self.version)
    }
}
