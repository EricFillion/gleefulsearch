//! Write an immutable FP32 IVF2 index into a caller-owned staging directory.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::thread;

use safetensors::tensor::{Dtype, Metadata, TensorInfo};

use crate::build_clusters::split;
use crate::document_ids::ID_MAP_FILE;
use crate::error::{IndexError, Result};

/// Write a safetensors header first so large leaves can be gathered directly
/// into the buffered file, without a second in-memory copy of the leaf.
fn fp32_file(path: &Path, tensors: &[(&str, &[usize])]) -> Result<BufWriter<File>> {
    let mut offset = 0usize;
    let mut fields = Vec::with_capacity(tensors.len());
    for &(name, shape) in tensors {
        let bytes = shape.iter().copied().try_fold(4usize, usize::checked_mul);
        let end = bytes
            .and_then(|size| offset.checked_add(size))
            .ok_or_else(|| IndexError::invalid("tensor shape overflows"))?;
        fields.push((
            name.to_owned(),
            TensorInfo {
                dtype: Dtype::F32,
                shape: shape.to_vec(),
                data_offsets: (offset, end),
            },
        ));
        offset = end;
    }
    let metadata = Metadata::new(None, fields).map_err(|e| IndexError::invalid(e.to_string()))?;
    let mut header = serde_json::to_vec(&metadata).map_err(std::io::Error::other)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = BufWriter::with_capacity(64 * 1024, File::create_new(path)?);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;
    Ok(out)
}

fn write_floats(out: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        out.write_all(bytemuck::cast_slice(values))
    }
    #[cfg(target_endian = "big")]
    {
        for value in values {
            out.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }
}

struct Partition {
    centers: Vec<f32>,
    rows: Vec<Vec<usize>>,
}

fn write_parent(
    root: &Path,
    vectors: &[f32],
    dim: usize,
    group: &[usize],
    parent: usize,
    children: usize,
) -> Result<Partition> {
    let (centers, rows) = split(vectors, dim, group, children, 317 ^ (parent as u64 + 1), 1);
    let path = root.join("ivf").join(parent.to_string());
    fs::create_dir(&path)?;
    for (child, selected) in rows.iter().enumerate() {
        let path = path.join(child.to_string());
        fs::create_dir(&path)?;
        let mut out = fp32_file(
            &path.join("embeddings.safetensors"),
            &[("embeddings", &[selected.len(), dim])],
        )?;
        for &row in selected {
            write_floats(&mut out, &vectors[row * dim..(row + 1) * dim])?;
        }
        out.flush()?;
    }
    Ok(Partition { centers, rows })
}

fn write_ids(
    root: &Path,
    ids: Option<&[u64]>,
    partitions: &[Partition],
    rows: usize,
) -> Result<()> {
    let parents = partitions.len();
    let children = partitions[0].rows.len();
    let mut out = BufWriter::new(File::create_new(root.join(ID_MAP_FILE))?);
    out.write_all(b"GID1\0\0\0\0")?;
    for n in [parents, children, rows] {
        out.write_all(&(n as u64).to_le_bytes())?;
    }
    let mut offset = 0u64;
    for (parent, partition) in partitions.iter().enumerate() {
        for (child, rows) in partition.rows.iter().enumerate() {
            out.write_all(&(parent as u32).to_le_bytes())?;
            out.write_all(&(child as u32).to_le_bytes())?;
            out.write_all(&offset.to_le_bytes())?;
            out.write_all(&(rows.len() as u64).to_le_bytes())?;
            offset += rows.len() as u64;
        }
    }
    for partition in partitions {
        for &row in partition.rows.iter().flatten() {
            let id = ids.map_or(row as u64, |ids| ids[row]);
            out.write_all(&id.to_le_bytes())?;
        }
    }
    Ok(out.flush()?)
}

/// Write a CPU IVF2 index for a nonempty, row-major FP32 matrix.
/// `dim` is the number of columns. Optional IDs must be unique; otherwise a
/// row's zero-based position becomes its ID. `leaf_size` defaults to a 256 KiB
/// target. `workers` bounds construction parallelism (zero selects one worker).
///
/// Supply an existing, empty staging directory. On failure its contents may
/// be incomplete. Publish it only after this function returns successfully.
pub fn write_fp32_index(
    root: &Path,
    vectors: &[f32],
    dim: usize,
    ids: Option<&[u64]>,
    leaf_size: Option<usize>,
    workers: usize,
) -> Result<()> {
    if dim == 0 || vectors.is_empty() || !vectors.len().is_multiple_of(dim) {
        return Err(IndexError::invalid("expected a nonempty matrix of vectors"));
    }
    if !vectors.iter().all(|v| v.is_finite()) {
        return Err(IndexError::invalid(
            "vectors must contain finite coordinates",
        ));
    }
    let count = vectors.len() / dim;
    if let Some(ids) = ids {
        if ids.len() != count {
            return Err(IndexError::invalid("expected one unique ID per vector"));
        }
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(IndexError::invalid("expected one unique ID per vector"));
        }
    }
    let target = leaf_size.unwrap_or_else(|| (65536 / dim).max(1));
    if target == 0 {
        return Err(IndexError::invalid("leaf_size must be positive"));
    }
    let leaves = count.div_ceil(target);
    let parents = leaves.isqrt();
    let children = leaves.div_ceil(parents);
    if u32::try_from(parents - 1).is_err() || u32::try_from(children - 1).is_err() {
        return Err(IndexError::invalid("too many IVF partitions"));
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let workers = workers.clamp(1, available);
    let original: Vec<_> = (0..count).collect();
    let (coarse, groups) = split(vectors, dim, &original, parents, 317, workers);
    drop(original);

    fs::create_dir(root.join("ivf"))?;
    let per_worker = parents.div_ceil(workers.min(parents));
    let partitions = thread::scope(|scope| -> Result<Vec<Partition>> {
        let mut jobs = Vec::new();
        for (chunk_id, chunk) in groups.chunks(per_worker).enumerate() {
            jobs.push(scope.spawn(move || {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, group)| {
                        write_parent(
                            root,
                            vectors,
                            dim,
                            group,
                            chunk_id * per_worker + i,
                            children,
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            }));
        }
        let mut parts = Vec::with_capacity(parents);
        for job in jobs {
            parts.extend(
                job.join()
                    .map_err(|_| IndexError::state("IVF build worker panicked"))??,
            );
        }
        Ok(parts)
    })?;
    write_ids(root, ids, &partitions, count)?;
    let mut out = fp32_file(
        &root.join("centroids.safetensors"),
        &[
            ("ivf0", &[parents, dim]),
            ("ivf1", &[parents, children, dim]),
        ],
    )?;
    write_floats(&mut out, &coarse)?;
    for part in partitions {
        write_floats(&mut out, &part.centers)?;
    }
    Ok(out.flush()?)
}

#[cfg(feature = "python")]
mod python {
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;
    use std::path::PathBuf;

    #[pyfunction]
    #[pyo3(signature = (root, source, offset, rows, dim, ids, leaf_size))]
    pub(crate) fn build_fp32_index(
        py: Python<'_>,
        root: PathBuf,
        source: &Bound<'_, PyAny>,
        offset: usize,
        rows: usize,
        dim: usize,
        ids: Option<&Bound<'_, PyBytes>>,
        leaf_size: Option<usize>,
    ) -> PyResult<()> {
        let workers = ["GLEEFUL_BUILD_THREADS", "OMP_NUM_THREADS"]
            .iter()
            .find_map(|key| {
                std::env::var(key)
                    .ok()?
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
            })
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
        // A read-only NumPy view can alias a mutable ndarray. Accept only immutable
        // bytes or an OS-enforced read-only mmap, held exported until all workers join.
        // As with numpy.memmap itself, its backing file must stay unchanged during use.
        if !source.is_instance_of::<PyBytes>()
            && !source.get_type().is(&py.import("mmap")?.getattr("mmap")?)
        {
            return Err(PyValueError::new_err(
                "expected immutable bytes or a read-only mmap",
            ));
        }
        let buffer = PyBuffer::<u8>::get(source)?;
        let size = rows
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| PyValueError::new_err("matrix size overflows"))?;
        if size == 0
            || !buffer.readonly()
            || !buffer.is_c_contiguous()
            || offset
                .checked_add(size)
                .is_none_or(|end| end > buffer.len_bytes())
        {
            return Err(PyValueError::new_err("invalid read-only vector buffer"));
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(buffer.buf_ptr().cast::<u8>().add(offset), size) };
        let vectors = bytemuck::try_cast_slice(bytes)
            .map_err(|_| PyValueError::new_err("expected aligned FP32 vector storage"))?;
        let ids = ids
            .map(|b| bytemuck::try_cast_slice(b.as_bytes()))
            .transpose()
            .map_err(|_| PyValueError::new_err("expected aligned uint64 IDs"))?;
        Ok(py.detach(|| super::write_fp32_index(&root, vectors, dim, ids, leaf_size, workers))?)
    }
}
#[cfg(feature = "python")]
pub(crate) use python::build_fp32_index;
