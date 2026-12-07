//! Immutable deletion bitmap keyed by slot in the prepared document-ID map.

use std::{fmt::Write, fs::File, io, path::Path};

use memmap2::Mmap;

use crate::error::{IndexError, Result};

const FILE: &str = "tombstones.bin";
const MAGIC: &[u8; 8] = b"GTMB1\0\0\0";
const HEADER: usize = 42;

pub(crate) struct Tombstones {
    map: Mmap,
    begin: usize,
    base: String,
    version: String,
    count: u64,
}

impl Tombstones {
    pub(crate) fn open(root: &Path, rows: Option<u64>) -> Result<Option<Self>> {
        let path = root.join(FILE);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let invalid =
            || IndexError::invalid(format!("invalid tombstone bitmap at {}", path.display()));
        let rows =
            rows.ok_or_else(|| IndexError::invalid("tombstones require document_ids.bin"))?;
        // The prepared index's files are immutable for the lifetime of the reader.
        let map = unsafe { Mmap::map(&file) }?;
        if map.len() < HEADER || &map[..8] != MAGIC {
            return Err(invalid());
        }
        let declared = u64::from_le_bytes(map[8..16].try_into().unwrap());
        let count = u64::from_le_bytes(map[16..24].try_into().unwrap());
        let base_len = u16::from_le_bytes(map[24..26].try_into().unwrap()) as usize;
        let begin = HEADER + base_len;
        if declared != rows
            || count > rows
            || base_len == 0
            || base_len > 128
            || usize::try_from(rows.div_ceil(8))
                .ok()
                .and_then(|size| begin.checked_add(size))
                != Some(map.len())
        {
            return Err(invalid());
        }
        let base = std::fs::read_to_string(root.join("index-generation"))?;
        let base = base.trim().to_owned();
        if base.as_bytes() != &map[HEADER..begin] {
            return Err(IndexError::invalid(format!(
                "tombstone bitmap is for a different index generation at {}",
                path.display()
            )));
        }
        let mut version = String::with_capacity(32);
        for byte in &map[26..42] {
            write!(version, "{byte:02x}").expect("write to string");
        }
        let payload = &map[begin..];
        if rows % 8 != 0 && payload.last().is_some_and(|&last| last >> (rows % 8) != 0) {
            return Err(invalid());
        }
        if payload
            .iter()
            .map(|byte| u64::from(byte.count_ones()))
            .sum::<u64>()
            != count
        {
            return Err(invalid());
        }
        Ok(Some(Self {
            map,
            begin,
            base,
            version,
            count,
        }))
    }

    pub(crate) fn deleted(&self, row: usize) -> bool {
        self.map[self.begin + (row >> 3)] & (1 << (row & 7)) != 0
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    pub(crate) fn generation(&self, override_base: Option<&str>) -> String {
        format!(
            "{}~tmb-{}",
            override_base.unwrap_or(&self.base),
            self.version
        )
    }
}
