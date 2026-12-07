//! Bounded parallel reads for file-backed packed leaves with cold pages.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

const MAX_GAP: usize = 16 * 1024;
const MAX_SPAN: usize = 1024 * 1024;
const MIN_BYTES: usize = 256 * 1024;
const RESIDENCY_SAMPLES: usize = 8;
pub(crate) const MAX_WORKERS: usize = 16;

pub(crate) type LeafRange = (usize, usize, Range<usize>);

struct Group {
    range: Range<usize>,
    leaves: Vec<LeafRange>,
}

struct Read {
    range: Range<usize>,
    reply: mpsc::SyncSender<io::Result<Vec<u8>>>,
}

pub(crate) struct ColdReader {
    pool: Mutex<Vec<mpsc::SyncSender<Read>>>,
    page_size: usize,
    completed: AtomicU64,
}

impl ColdReader {
    pub(crate) fn new(file: File, workers: usize) -> io::Result<Self> {
        if !(1..=MAX_WORKERS).contains(&workers) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected 1 to 16 cold read workers",
            ));
        }
        let file = Arc::new(file);
        let mut pool = Vec::with_capacity(workers);
        for worker in 0..workers {
            let file = Arc::clone(&file);
            let (send, receive) = mpsc::sync_channel::<Read>(1);
            thread::Builder::new()
                .name(format!("gleeful-cold-read-{worker}"))
                .spawn(move || {
                    while let Ok(task) = receive.recv() {
                        let mut bytes = vec![0; task.range.len()];
                        let read = file
                            .read_exact_at(&mut bytes, task.range.start as u64)
                            .map(|()| bytes);
                        let _ = task.reply.send(read);
                    }
                })?;
            pool.push(send);
        }
        // A failed residency probe leaves the mmap path in service.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|size| size.is_power_of_two())
            .unwrap_or(0);
        Ok(Self {
            pool: Mutex::new(pool),
            page_size,
            completed: AtomicU64::new(0),
        })
    }

    pub(crate) fn completed(&self) -> u64 {
        self.completed.load(Ordering::Relaxed)
    }

    pub(crate) fn scan(
        &self,
        map: &[u8],
        leaves: Vec<LeafRange>,
        mut visit: impl FnMut(usize, usize, &[u8]) -> crate::EngineResult<()>,
    ) -> crate::EngineResult<bool> {
        if !self.is_cold(map, &leaves) {
            return Ok(false);
        }
        // Read buffers are bounded across concurrent requests; a busy pool leaves
        // the independent mmap path available for other searches.
        let Ok(pool) = self.pool.try_lock() else {
            return Ok(false);
        };
        let groups = coalesce(leaves);
        for batch in groups.chunks(pool.len()) {
            // Multiple ranges are in flight while the caller scans ready batches.
            let mut replies = Vec::with_capacity(batch.len());
            for (worker, group) in pool.iter().zip(batch) {
                let (reply, result) = mpsc::sync_channel(1);
                worker
                    .send(Read {
                        range: group.range.clone(),
                        reply,
                    })
                    .map_err(|_| io::Error::other("cold read worker exited"))?;
                replies.push(result);
            }
            for (group, reply) in batch.iter().zip(replies) {
                let bytes = reply
                    .recv()
                    .map_err(|_| io::Error::other("cold read worker exited"))??;
                for (ordinal, rows, range) in &group.leaves {
                    visit(
                        *ordinal,
                        *rows,
                        &bytes[range.start - group.range.start..range.end - group.range.start],
                    )?;
                }
            }
        }
        self.completed.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn is_cold(&self, map: &[u8], leaves: &[LeafRange]) -> bool {
        if self.page_size == 0
            || leaves.is_empty()
            || leaves.iter().any(|(_, _, range)| range.len() > MAX_SPAN)
        {
            return false;
        }
        let bytes = leaves
            .iter()
            .fold(0usize, |sum, (_, _, range)| sum.saturating_add(range.len()));
        if bytes < MIN_BYTES {
            return false;
        }
        let samples = leaves.len().min(RESIDENCY_SAMPLES);
        let mut off_disk = 0;
        for i in 0..samples {
            let range = &leaves[i * leaves.len() / samples].2;
            let page = (range.start + range.len() / 2) & !(self.page_size - 1);
            if range.is_empty() || page >= map.len() {
                continue;
            }
            let mut residency = 0u8;
            // This page belongs to the OS mapping, even if it is the final partial page.
            let address = unsafe { map.as_ptr().add(page) };
            let result = unsafe {
                libc::mincore(
                    address.cast_mut().cast(),
                    self.page_size,
                    (&mut residency as *mut u8).cast(),
                )
            };
            if result != 0 {
                return false;
            }
            off_disk += usize::from(residency & 1 == 0);
        }
        off_disk * 2 >= samples
    }
}

fn coalesce(mut leaves: Vec<LeafRange>) -> Vec<Group> {
    leaves.retain(|(_, _, range)| !range.is_empty());
    leaves.sort_unstable_by_key(|leaf| leaf.2.start);
    let mut groups: Vec<Group> = Vec::new();
    for leaf in leaves {
        let range = &leaf.2;
        if let Some(group) = groups.last_mut()
            && range.start.saturating_sub(group.range.end) <= MAX_GAP
            && range.end.max(group.range.end) - group.range.start <= MAX_SPAN
        {
            group.range.end = group.range.end.max(range.end);
            group.leaves.push(leaf);
        } else {
            groups.push(Group {
                range: range.clone(),
                leaves: vec![leaf],
            });
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_merge_without_losing_route_order_or_including_large_gaps() {
        let groups = coalesce(vec![
            (0, 1, 30..50),
            (1, 1, 10..20),
            (2, 1, (MAX_GAP * 2)..(MAX_GAP * 2 + 10)),
        ]);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].range, 10..50);
        assert_eq!(
            groups[0]
                .leaves
                .iter()
                .map(|leaf| leaf.0)
                .collect::<Vec<_>>(),
            [1, 0]
        );
    }
}
