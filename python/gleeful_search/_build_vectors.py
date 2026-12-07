"""Adapt Python vector and ID buffers to the Rust IVF2 builder."""

from contextlib import contextmanager
from mmap import ACCESS_READ, mmap
from operator import index
from tempfile import TemporaryFile

import numpy as np

from ._native import build_fp32_index

_COPY_BYTES = 8 * 1024 * 1024


@contextmanager
def _input_buffer(matrix):
    """Borrow a contiguous immutable buffer or snapshot mutable data in bounded chunks."""
    base = matrix
    while isinstance(base, np.ndarray):
        base = base.base
    if (matrix.dtype == np.float32 and matrix.flags.c_contiguous and matrix.flags.aligned
            and isinstance(base, (bytes, mmap)) and memoryview(base).readonly):
        origin = np.frombuffer(base, dtype=np.uint8).ctypes.data
        yield base, matrix.ctypes.data - origin
        return

    rows, dim = matrix.shape
    chunk = max(1, _COPY_BYTES // (4 * dim))
    if rows <= chunk:
        yield np.asarray(matrix, dtype=np.float32).tobytes(order="C"), 0
        return
    with TemporaryFile() as snapshot:
        for start in range(0, rows, chunk):
            block = np.asarray(matrix[start:start + chunk], dtype=np.float32)
            snapshot.write(block.tobytes(order="C"))
        snapshot.flush()
        with mmap(snapshot.fileno(), 0, access=ACCESS_READ) as mapping:
            yield mapping, 0


def _ids(values):
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError("expected one unsigned integer ID per vector")
        if values.dtype.kind == "i" and np.any(values < 0):
            raise ValueError("IDs must be unsigned integers")
        return np.asarray(values, dtype=np.uint64).tobytes()

    def checked(value):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("IDs must be unsigned integers")
        number = index(value)
        if not 0 <= number < 2**64:
            raise ValueError("ID outside the unsigned 64-bit range")
        return number

    return np.fromiter((checked(value) for value in values), dtype=np.uint64).tobytes()


def write_index(root, vectors, ids, leaf_size):
    matrix = np.asarray(vectors)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("expected a nonempty matrix of vectors")
    target = None if leaf_size is None else index(leaf_size)
    if target is not None and target < 1:
        raise ValueError("leaf_size must be positive")
    with _input_buffer(matrix) as (buffer, offset):
        build_fp32_index(root, buffer, offset, *matrix.shape, _ids(ids), target)
