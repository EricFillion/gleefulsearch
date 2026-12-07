//! Lossless byte-L2 sidecar decoding and SIMD scoring.

use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use crate::error::{IndexError, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

#[cfg(target_arch = "x86_64")]
#[path = "packed_x86_256.rs"]
mod x86_256;
#[cfg(target_arch = "x86_64")]
#[path = "packed_x86_vnni256.rs"]
mod x86_vnni256;

const SCALES_FILE: &str = "packed_int8_scales.safetensors";
const TILE_ROWS: usize = 16;
const QUERY_BLOCK: usize = 16;
const BYTE_LIFT_SCALE: f32 = 512.0;
const BYTE_SCORE_SCALE: f32 = 0.5 / (BYTE_LIFT_SCALE * BYTE_LIFT_SCALE);
// The recognized 128D byte lift keeps the canonical twice-score in FP32.
const BYTE_DIM: usize = 129;

pub(crate) struct PackedFormat {
    dim: usize,
    padded: usize,
}

pub(crate) struct PackedQuery {
    values: Vec<i8>,
    byte_offset: Option<i32>,
}

impl PackedQuery {
    pub(crate) fn is_exact(&self) -> bool {
        self.byte_offset.is_some()
    }
}

pub(crate) fn byte_l2_score(score: i32, offset: i32) -> f32 {
    score.wrapping_add(offset) as f32 * BYTE_SCORE_SCALE
}

pub(crate) struct PackedLeaf {
    map: PackedMapping,
    codes: Range<usize>,
    norms: Option<Range<usize>>,
    padded: usize,
    rows: usize,
}

enum PackedMapping {
    Leaf(Mmap),
    Arena(Arc<Mmap>),
}

impl PackedMapping {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Leaf(map) => map,
            Self::Arena(map) => map,
        }
    }
}

impl PackedFormat {
    pub(crate) fn open(root: &Path, dim: usize) -> Result<Option<Self>> {
        let path = root.join(SCALES_FILE);
        let data = match std::fs::read(&path) {
            Ok(data) => data,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(IndexError::from(std::io::Error::other(format!(
                    "{}: {error}",
                    path.display()
                ))));
            }
        };
        let invalid = |message: &str| IndexError::invalid(format!("{}: {message}", path.display()));
        let tensors = SafeTensors::deserialize(&data).map_err(|e| invalid(&e.to_string()))?;
        if tensors.tensor("scales").is_ok() && tensors.tensor("byte_l2_scale").is_err() {
            // Legacy scalar sidecars can share a canonical FP32 index. Ignore the sidecars.
            return Ok(None);
        }
        let scale = tensors
            .tensor("byte_l2_scale")
            .map_err(|e| invalid(&e.to_string()))?;
        if dim != BYTE_DIM
            || scale.dtype() != Dtype::F32
            || scale.shape() != [1]
            || float_values(&scale) != [BYTE_LIFT_SCALE]
        {
            return Err(invalid("expected one FP32 byte-L2 scale equal to 512"));
        }
        Ok(Some(Self {
            dim,
            padded: (dim - 1).next_multiple_of(QUERY_BLOCK),
        }))
    }

    /// An unsupported CPU or an off-grid byte-L2 query uses the FP32 path.
    pub(crate) fn encode(&self, query: &[f32]) -> Option<PackedQuery> {
        if !self.supported() {
            return None;
        }
        self.encode_validated(query)
    }

    pub(crate) fn supported(&self) -> bool {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            std::arch::is_aarch64_feature_detected!("dotprod")
        }
        #[cfg(target_arch = "x86_64")]
        {
            X86Kernel::detected().is_some()
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        {
            false
        }
    }

    pub(crate) fn encode_validated(&self, query: &[f32]) -> Option<PackedQuery> {
        if query.len() != self.dim {
            return None;
        }
        let mut values = vec![0; self.padded];
        let (&lift, body) = query.split_last()?;
        if lift != 1.0 {
            return None;
        }
        let mut sum = 0;
        for (code, &value) in values.iter_mut().zip(body) {
            let raw = value * BYTE_LIFT_SCALE;
            if !(0.0..=255.0).contains(&raw) || raw.fract() != 0.0 {
                return None;
            }
            let centered = raw as i32 - 128;
            *code = centered as i8;
            sum += centered;
        }
        Some(PackedQuery {
            values,
            byte_offset: Some(256 * sum + 128 * 128 * body.len() as i32),
        })
    }
}

fn float_values(tensor: &TensorView<'_>) -> Vec<f32> {
    tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

impl PackedLeaf {
    pub(crate) fn open(path: &Path, format: &PackedFormat, rows: usize) -> Result<Self> {
        let io_error = |error| {
            IndexError::from(std::io::Error::other(format!(
                "{}: {error}",
                path.display()
            )))
        };
        let file = File::open(path).map_err(io_error)?;
        // Index files stay immutable for the lifetime of the reader.
        let map = unsafe { Mmap::map(&file) }.map_err(io_error)?;
        let invalid = |message: &str| IndexError::invalid(format!("{}: {message}", path.display()));
        let tensors = SafeTensors::deserialize(&map).map_err(|e| invalid(&e.to_string()))?;
        let tiles = rows.div_ceil(TILE_ROWS);
        let codes = tensors
            .tensor("codes")
            .map_err(|e| invalid(&e.to_string()))?;
        if codes.dtype() != Dtype::I8 || codes.shape() != [tiles, format.padded / 4, TILE_ROWS, 4] {
            return Err(invalid("packed code tensor has the wrong dtype or shape"));
        }
        let range = |tensor: TensorView<'_>| {
            let data = tensor.data();
            let start = data.as_ptr() as usize - map.as_ptr() as usize;
            start..start + data.len()
        };
        let codes = range(codes);
        let norms = tensors
            .tensor("norms")
            .map_err(|e| invalid(&e.to_string()))?;
        if norms.dtype() != Dtype::I32
            || !tiles
                .checked_mul(TILE_ROWS)
                .is_some_and(|n| norms.shape() == [n])
        {
            return Err(invalid("packed norms tensor has the wrong dtype or shape"));
        }
        let norms = Some(range(norms));
        Ok(Self {
            map: PackedMapping::Leaf(map),
            codes,
            norms,
            padded: format.padded,
            rows,
        })
    }

    /// The arena validates the payload range and its exact tile count at load time.
    pub(crate) fn from_byte_arena(map: Arc<Mmap>, payload: Range<usize>, rows: usize) -> Self {
        let padded = BYTE_DIM - 1;
        let codes_end = payload.start + rows.next_multiple_of(TILE_ROWS) * padded;
        Self {
            map: PackedMapping::Arena(map),
            codes: payload.start..codes_end,
            norms: Some(codes_end..payload.end),
            padded,
            rows,
        }
    }

    pub(crate) fn byte_payload(&self) -> (usize, Range<usize>) {
        let norms = self.norms.as_ref().expect("exact packed arena norm range");
        (self.rows, self.codes.start..norms.end)
    }

    pub(crate) fn scan<T>(
        &self,
        query: &PackedQuery,
        top: &mut T,
        cutoff: impl FnMut(&T) -> f32,
        emit: impl FnMut(&mut T, usize, f32),
    ) {
        // A query and leaf must have been prepared from the same format.
        assert_eq!(query.values.len(), self.padded);
        assert_eq!(query.is_exact(), self.norms.is_some());
        let mapping = self.map.bytes();
        let codes = &mapping[self.codes.clone()];
        let norms = self.norms.as_ref().map(|range| &mapping[range.clone()]);
        scan(query, codes, norms, self.rows, top, cutoff, emit);
    }
}

pub(crate) fn scan<T>(
    query: &PackedQuery,
    codes: &[u8],
    norms: Option<&[u8]>,
    rows: usize,
    top: &mut T,
    cutoff: impl FnMut(&T) -> f32,
    emit: impl FnMut(&mut T, usize, f32),
) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // Runtime detection covers SDOT. The validated tensor sizes cover all vector loads.
        unsafe { arm::scan(query, codes, norms, rows, top, cutoff, emit) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some((norms, kernel)) = norms
        .filter(|_| query.is_exact())
        .zip(X86Kernel::detected())
    {
        // Detection covers the required instructions and OS register state.
        unsafe { kernel.scan(query, codes, norms, rows, top, cutoff, emit) };
        return;
    }
    scan_scalar(query, codes, norms, rows, top, cutoff, emit);
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug))]
enum X86Kernel {
    Avx512Vnni,
    AvxVnni,
    Avx2,
}

#[cfg(target_arch = "x86_64")]
impl X86Kernel {
    fn detected() -> Option<Self> {
        static KERNEL: std::sync::OnceLock<Option<X86Kernel>> = std::sync::OnceLock::new();
        *KERNEL.get_or_init(|| {
            if x86::available() {
                Some(Self::Avx512Vnni)
            } else if x86_vnni256::available() {
                Some(Self::AvxVnni)
            } else if std::arch::is_x86_feature_detected!("avx2") {
                Some(Self::Avx2)
            } else {
                None
            }
        })
    }

    unsafe fn scan<T>(
        self,
        query: &PackedQuery,
        codes: &[u8],
        norms: &[u8],
        rows: usize,
        top: &mut T,
        cutoff: impl FnMut(&T) -> f32,
        emit: impl FnMut(&mut T, usize, f32),
    ) {
        unsafe {
            match self {
                Self::Avx512Vnni => x86::scan(query, codes, norms, rows, top, cutoff, emit),
                Self::AvxVnni => {
                    x86_256::scan::<true, T>(query, codes, norms, rows, top, cutoff, emit)
                }
                Self::Avx2 => {
                    x86_256::scan::<false, T>(query, codes, norms, rows, top, cutoff, emit)
                }
            }
        }
    }
}

fn scan_scalar<T>(
    query: &PackedQuery,
    codes: &[u8],
    norms: Option<&[u8]>,
    rows: usize,
    top: &mut T,
    mut cutoff: impl FnMut(&T) -> f32,
    mut emit: impl FnMut(&mut T, usize, f32),
) {
    let tile_size = query.values.len() * TILE_ROWS;
    for (tile, codes) in codes.chunks_exact(tile_size).enumerate() {
        let start = tile * TILE_ROWS;
        let threshold = cutoff(top);
        for row in start..rows.min(start + TILE_ROWS) {
            let lane = row % TILE_ROWS;
            let mut score = 0_i32;
            for (group, values) in query.values.as_chunks::<4>().0.iter().enumerate() {
                let offset = (group * TILE_ROWS + lane) * 4;
                for d in 0..4 {
                    score += i32::from(values[d]) * i32::from(codes[offset + d] as i8);
                }
            }
            let score = if let (Some(offset), Some(norms)) = (query.byte_offset, norms) {
                let norm = i32::from_le_bytes(norms.as_chunks::<4>().0[row]);
                byte_l2_score((2 * score).wrapping_sub(norm), offset)
            } else {
                score as f32
            };
            if score >= threshold {
                emit(top, row, score);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm {
    use super::{BYTE_SCORE_SCALE, PackedQuery, QUERY_BLOCK, TILE_ROWS};
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn dot_lane<const LANE: i32>(
        mut acc: int32x4_t,
        codes: int8x16_t,
        q: int8x16_t,
    ) -> int32x4_t {
        // The equivalent Rust intrinsic is newer than the crate's Rust 1.88 MSRV.
        unsafe {
            asm!(
                "sdot {acc:v}.4s, {codes:v}.16b, {q:v}.4b[{lane}]",
                acc = inout(vreg) acc,
                codes = in(vreg) codes,
                q = in(vreg) q,
                lane = const LANE,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn scan<T>(
        query: &PackedQuery,
        codes: &[u8],
        norms: Option<&[u8]>,
        rows: usize,
        top: &mut T,
        mut cutoff: impl FnMut(&T) -> f32,
        mut emit: impl FnMut(&mut T, usize, f32),
    ) {
        let tile_size = query.values.len() * TILE_ROWS;
        for (tile, codes) in codes.chunks_exact(tile_size).enumerate() {
            let start = tile * TILE_ROWS;
            let mut a = vdupq_n_s32(0);
            let mut b = a;
            let mut c = a;
            let mut d = a;
            // Each step loads sixteen query dimensions and four blocks of
            // sixteen four-coordinate candidate fragments in the packed tile.
            unsafe {
                for (dims, block) in query
                    .values
                    .chunks_exact(QUERY_BLOCK)
                    .zip(codes.chunks_exact(QUERY_BLOCK * TILE_ROWS))
                {
                    let q = vld1q_s8(dims.as_ptr());
                    let ptr = block.as_ptr().cast::<i8>();
                    macro_rules! accumulate {
                        ($lane:literal, $offset:expr) => {{
                            a = dot_lane::<$lane>(a, vld1q_s8(ptr.add($offset)), q);
                            b = dot_lane::<$lane>(b, vld1q_s8(ptr.add($offset + 16)), q);
                            c = dot_lane::<$lane>(c, vld1q_s8(ptr.add($offset + 32)), q);
                            d = dot_lane::<$lane>(d, vld1q_s8(ptr.add($offset + 48)), q);
                        }};
                    }
                    accumulate!(0, 0);
                    accumulate!(1, 64);
                    accumulate!(2, 128);
                    accumulate!(3, 192);
                }
                let [a, b, c, d] = match (query.byte_offset, norms) {
                    (Some(offset), Some(norms)) => {
                        let score = |acc, row| {
                            // Load as bytes to avoid assuming tensor alignment.
                            let norm = vreinterpretq_s32_u8(vld1q_u8(norms.as_ptr().add(row * 4)));
                            let score = vaddq_s32(
                                vsubq_s32(vshlq_n_s32::<1>(acc), norm),
                                vdupq_n_s32(offset),
                            );
                            vmulq_n_f32(vcvtq_f32_s32(score), BYTE_SCORE_SCALE)
                        };
                        [
                            score(a, start),
                            score(b, start + 4),
                            score(c, start + 8),
                            score(d, start + 12),
                        ]
                    }
                    _ => [
                        vcvtq_f32_s32(a),
                        vcvtq_f32_s32(b),
                        vcvtq_f32_s32(c),
                        vcvtq_f32_s32(d),
                    ],
                };
                let threshold = cutoff(top);
                if vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))) < threshold {
                    continue;
                }
                let mut scores = [0.0; TILE_ROWS];
                vst1q_f32(scores.as_mut_ptr(), a);
                vst1q_f32(scores.as_mut_ptr().add(4), b);
                vst1q_f32(scores.as_mut_ptr().add(8), c);
                vst1q_f32(scores.as_mut_ptr().add(12), d);
                for (lane, score) in scores.into_iter().take(rows - start).enumerate() {
                    if score >= threshold {
                        emit(top, start + lane, score);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BYTE_DIM, BYTE_SCORE_SCALE, PackedQuery, TILE_ROWS};
    use std::arch::asm;
    use std::mem::MaybeUninit;

    const BYTE_COORDS: usize = BYTE_DIM - 1;
    const CODE_TILE_BYTES: usize = BYTE_COORDS * TILE_ROWS;
    const NORM_TILE_BYTES: usize = size_of::<i32>() * TILE_ROWS;

    pub(super) fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }

    pub(super) unsafe fn scan<T>(
        query: &PackedQuery,
        codes: &[u8],
        norms: &[u8],
        rows: usize,
        top: &mut T,
        mut cutoff: impl FnMut(&T) -> f32,
        mut emit: impl FnMut(&mut T, usize, f32),
    ) {
        let query: &[i8; BYTE_COORDS] = query.values.as_slice().try_into().unwrap();
        let code_tiles = codes.as_chunks::<CODE_TILE_BYTES>().0;
        let norm_tiles = norms.as_chunks::<NORM_TILE_BYTES>().0;
        for (tile, (codes, norms)) in code_tiles.iter().zip(norm_tiles).enumerate() {
            let start = tile * TILE_ROWS;
            let threshold = cutoff(top);
            let mut scores = MaybeUninit::<[f32; TILE_ROWS]>::uninit();
            let passing: u32;

            // XOR maps each stored signed byte x to the unsigned value x + 128.
            // This adds 128 * sum(query) to the dot product. The doubled term
            // cancels the query-dependent part of the existing byte-L2 offset.
            // Four accumulators cover 16 coordinates per iteration. The arrays
            // bound all loads, including the norms of padded lanes.
            // The equivalent Rust intrinsics require Rust 1.89.
            unsafe {
                asm!(
                    "vpxord zmm16, zmm16, zmm16",
                    "vpxord zmm17, zmm17, zmm17",
                    "vpxord zmm18, zmm18, zmm18",
                    "vpxord zmm19, zmm19, zmm19",
                    "vpbroadcastd zmm20, {sign:e}",
                    "2:",
                    "vpxord zmm21, zmm20, zmmword ptr [{codes}]",
                    "vpdpbusd zmm16, zmm21, dword ptr [{query}]{{1to16}}",
                    "vpxord zmm21, zmm20, zmmword ptr [{codes} + 64]",
                    "vpdpbusd zmm17, zmm21, dword ptr [{query} + 4]{{1to16}}",
                    "vpxord zmm21, zmm20, zmmword ptr [{codes} + 128]",
                    "vpdpbusd zmm18, zmm21, dword ptr [{query} + 8]{{1to16}}",
                    "vpxord zmm21, zmm20, zmmword ptr [{codes} + 192]",
                    "vpdpbusd zmm19, zmm21, dword ptr [{query} + 12]{{1to16}}",
                    "add {query}, 16",
                    "add {codes}, 256",
                    "dec {blocks:e}",
                    "jnz 2b",
                    "vpaddd zmm16, zmm16, zmm17",
                    "vpaddd zmm18, zmm18, zmm19",
                    "vpaddd zmm16, zmm16, zmm18",
                    "vpslld zmm16, zmm16, 1",
                    "vpsubd zmm16, zmm16, zmmword ptr [{norms}]",
                    "vpbroadcastd zmm20, {offset:e}",
                    "vpaddd zmm16, zmm16, zmm20",
                    "vcvtdq2ps zmm16, zmm16",
                    "vpbroadcastd zmm20, {scale:e}",
                    "vmulps zmm16, zmm16, zmm20",
                    "vpbroadcastd zmm20, {threshold:e}",
                    "vcmpps k1, zmm16, zmm20, 29", // Ordered score >= threshold.
                    "kmovw {passing:e}, k1",
                    "test {passing:e}, {passing:e}",
                    "jz 3f",
                    "vmovups zmmword ptr [{scores}], zmm16",
                    "3:",
                    query = inout(reg) query.as_ptr() => _,
                    codes = inout(reg) codes.as_ptr() => _,
                    blocks = inout(reg) (BYTE_COORDS / 16) as u32 => _,
                    norms = in(reg) norms.as_ptr(),
                    threshold = in(reg) threshold.to_bits(),
                    sign = in(reg) 0x8080_8080_u32,
                    offset = in(reg) (128 * 128 * BYTE_COORDS) as i32,
                    scale = in(reg) BYTE_SCORE_SCALE.to_bits(),
                    scores = in(reg) scores.as_mut_ptr(),
                    passing = out(reg) passing,
                    out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                    out("zmm20") _, out("zmm21") _, out("k1") _,
                    options(nostack),
                );
            }
            if passing != 0 {
                // The assembly writes all lanes whenever its comparison mask is nonzero.
                let scores = unsafe { scores.assume_init() };
                let valid = (rows - start).min(TILE_ROWS);
                let mut passing = passing & ((1 << valid) - 1);
                while passing != 0 {
                    let lane = passing.trailing_zeros() as usize;
                    emit(top, start + lane, scores[lane]);
                    passing &= passing - 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(rows: &[Vec<i8>], padded: usize) -> Vec<u8> {
        let mut codes = vec![0; rows.len().div_ceil(TILE_ROWS) * TILE_ROWS * padded];
        for (row, values) in rows.iter().enumerate() {
            let start = row / TILE_ROWS * TILE_ROWS * padded + (row % TILE_ROWS) * 4;
            for (d, &value) in values.iter().enumerate() {
                codes[start + d / 4 * TILE_ROWS * 4 + d % 4] = value as u8;
            }
        }
        codes
    }

    fn assert_scores(query: &PackedQuery, codes: &[u8], norms: Option<&[u8]>, values: &[f32]) {
        // Mapped arena payloads need not begin at vector-aligned addresses.
        let unaligned = |data: &[u8]| {
            let mut buffer = vec![0];
            buffer.extend_from_slice(data);
            buffer
        };
        let codes = unaligned(codes);
        let norms = norms.map(unaligned);
        let norms = norms.as_ref().map(|bytes| &bytes[1..]);
        for cutoff in [f32::NEG_INFINITY, values[0], f32::INFINITY, f32::NAN] {
            let expected: Vec<_> = values
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, score)| score >= cutoff)
                .map(|(row, score)| (row, score.to_bits()))
                .collect();
            let mut scalar = Vec::new();
            let mut dispatched = Vec::new();
            scan_scalar(
                query,
                &codes[1..],
                norms,
                values.len(),
                &mut scalar,
                |_| cutoff,
                |found, row, score| found.push((row, score.to_bits())),
            );
            scan(
                query,
                &codes[1..],
                norms,
                values.len(),
                &mut dispatched,
                |_| cutoff,
                |found, row, score| found.push((row, score.to_bits())),
            );
            assert_eq!(scalar, expected);
            assert_eq!(dispatched, expected);

            #[cfg(target_arch = "x86_64")]
            if let Some(norms) = norms {
                // Test each supported backend even on hosts where it is not preferred.
                let kernels = [
                    (X86Kernel::Avx512Vnni, x86::available()),
                    (X86Kernel::AvxVnni, x86_vnni256::available()),
                    (X86Kernel::Avx2, std::arch::is_x86_feature_detected!("avx2")),
                ];
                for (kernel, supported) in kernels {
                    if supported {
                        let mut found = Vec::new();
                        unsafe {
                            kernel.scan(
                                query,
                                &codes[1..],
                                norms,
                                values.len(),
                                &mut found,
                                |_| cutoff,
                                |found, row, score| found.push((row, score.to_bits())),
                            );
                        }
                        assert_eq!(found, expected, "{kernel:?}, cutoff {cutoff}");
                    }
                }
            }
        }
    }

    #[test]
    fn packed_byte_l2_emits_canonical_similarity_and_rejects_nonbyte_queries() {
        let format = PackedFormat {
            dim: BYTE_DIM,
            padded: 128,
        };
        let raw_query: Vec<_> = (0..128).map(|d| (d * 79 + 159) % 256).collect();
        let lift = |raw: &[i32]| {
            raw.iter()
                .map(|&v| v as f32 / BYTE_LIFT_SCALE)
                .chain([1.0])
                .collect::<Vec<_>>()
        };
        let rows: Vec<Vec<i8>> = (0..17)
            .map(|row| {
                (0..128)
                    .map(|d| (((73 * row + d * 59) % 256) - 128) as i8)
                    .collect()
            })
            .chain([vec![i8::MIN; 128], vec![i8::MAX; 128]])
            .collect();
        let padding = rows.len().next_multiple_of(TILE_ROWS) - rows.len();
        let norms: Vec<_> = rows
            .iter()
            .map(|row| row.iter().map(|&v| i32::from(v).pow(2)).sum())
            .chain(std::iter::repeat_n(0_i32, padding))
            .flat_map(i32::to_le_bytes)
            .collect();
        let codes = pack(&rows, 128);
        // Extremes catch intermediate pair saturation in the AVX2 dot product.
        for raw in [raw_query.as_slice(), &[0; 128], &[255; 128]] {
            let query = format.encode_validated(&lift(raw)).unwrap();
            assert!(query.is_exact());
            let expected: Vec<_> = rows
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(raw)
                        .map(|(&x, &q)| {
                            let x = i32::from(x) + 128;
                            2 * q * x - x * x
                        })
                        .sum::<i32>() as f32
                        * BYTE_SCORE_SCALE
                })
                .collect();
            assert_scores(&query, &codes, Some(&norms), &expected);
        }

        let mut off_grid = lift(&raw_query);
        off_grid[0] += 0.5 / BYTE_LIFT_SCALE;
        assert!(format.encode_validated(&off_grid).is_none());
        off_grid[0] -= 0.5 / BYTE_LIFT_SCALE;
        off_grid[128] = 0.0;
        assert!(format.encode_validated(&off_grid).is_none());
    }
}
