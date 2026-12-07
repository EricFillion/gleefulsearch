//! Runtime detection and VEX-encoded AVX-VNNI for the crate's Rust 1.88 MSRV.

use std::arch::asm;
use std::arch::x86_64::{__cpuid, __cpuid_count, __m256i};

pub(super) fn available() -> bool {
    // AVX2 detection also checks that the OS enables XMM and YMM state.
    if !std::arch::is_x86_feature_detected!("avx2") {
        return false;
    }
    // The AVX-VNNI feature detection macro stabilized after Rust 1.88.
    // Check CPUID.(EAX=7, ECX=1):EAX[4] after checking the leaf bounds.
    #[allow(unused_unsafe)] // CPUID intrinsics required unsafe on Rust 1.88.
    unsafe {
        __cpuid(0).eax >= 7
            && __cpuid_count(7, 0).eax >= 1
            && __cpuid_count(7, 1).eax & (1 << 4) != 0
    }
}

/// The caller must have checked AVX-VNNI support.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot(
    mut acc: __m256i,
    unsigned_codes: __m256i,
    query_values: __m256i,
) -> __m256i {
    // The intrinsic stabilized after Rust 1.88. Choose the VEX encoding
    // explicitly so this instruction works on AVX-VNNI-only CPUs.
    unsafe {
        asm!(
            "{{vex}} vpdpbusd {acc}, {codes}, {query}",
            acc = inout(ymm_reg) acc,
            codes = in(ymm_reg) unsigned_codes,
            query = in(ymm_reg) query_values,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}
