// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CPU execution context, address spaces, and signal handling.
//!
//! This crate corresponds to C# `Ryujinx.Cpu`. It provides:
//! - CPU engine and context traits ([`CpuEngine`], [`CpuContext`])
//! - Per-thread execution context trait ([`ExecutionContext`])
//! - Tracked virtual memory manager trait ([`VirtualMemoryManagerTracked`])
//! - Exception callback types ([`ExceptionCallbacks`])
//! - Timer/counter abstraction ([`TickSource`], [`DefaultTickSource`])
//! - Guest memory access helpers ([`memory_helper`])
//! - A guest-fault signal handler ([`guest_fault`]) that reports guest null /
//!   out-of-bounds dereferences instead of crashing the host opaquely
//! - Disk cache state ([`LoadState`], [`DiskCacheLoadState`])
//!
//! Concrete JIT implementations will be added in later milestones.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Tick/counter arithmetic converts between fixed-width integer and float time
// representations; the resulting truncating/precision casts are intentional.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

mod cpu_context;
mod exception_callbacks;
mod execution_context;
mod flat_address_space;
mod guest_address_space;
mod guest_context;
pub mod guest_fault;
mod host_mapped;
pub mod memory_helper;
mod preemptive;
mod tick_source;
mod virtual_memory_manager_tracked;

pub use cpu_context::{
    CpuContext, CpuEngine, DiskCacheLoadState, DummyDiskCacheLoadState, LoadState,
};
pub use exception_callbacks::{ExceptionCallback, ExceptionCallbackNoArgs, ExceptionCallbacks};
pub use execution_context::ExecutionContext;
pub use flat_address_space::FlatAddressSpace;
pub use guest_address_space::GuestAddressSpace;
pub use guest_context::NativeGuestContext;
pub use host_mapped::{
    GuestMemoryView, HostMappedAddressSpace, HostSharedMemoryView, MappingObserver,
};
pub use preemptive::{GuestThreadSpec, run_guest_threads};
pub use tick_source::{DefaultTickSource, REALITY_TICK_SCALAR, TickSource};
pub use virtual_memory_manager_tracked::VirtualMemoryManagerTracked;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Placeholder: verifies the crate compiles and links.
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fdiv_honors_guest_fpcr_and_inline_msr_fpcr_rounding_modes() {
        use armeilleure::state::{NativeContext, V128};
        use armeilleure::translation::Translator;

        const RET: u32 = 0xd65f_03c0;
        const RMODE_MASK: u32 = 3 << 22;

        // FDIV D0, D1, D2 = 0x1E621820 (1.0 / 3.0).
        let fdiv_d = 0x1e62_1820u32;
        let expected_d: [u64; 4] = [
            0x3fd5_5555_5555_5555, // rmode=0 (RN)
            0x3fd5_5555_5555_5556, // rmode=1 (+inf)
            0x3fd5_5555_5555_5555, // rmode=2 (-inf)
            0x3fd5_5555_5555_5555, // rmode=3 (RZ)
        ];
        for (rmode, &want) in expected_d.iter().enumerate() {
            let fpcr = u32::try_from(rmode).unwrap() << 22;
            let words = [fdiv_d, RET];
            let ctx = NativeContext::new();
            ctx.set_fp_state(fpcr, RMODE_MASK);
            ctx.set_v(1, V128::from_u64(1.0_f64.to_bits(), 0));
            ctx.set_v(2, V128::from_u64(3.0_f64.to_bits(), 0));
            let t = Translator::new();
            let f = t
                .translate_function(0, true, |a| {
                    usize::try_from(a / 4)
                        .ok()
                        .and_then(|i| words.get(i).copied())
                })
                .expect("translate FDIV D");
            // SAFETY: self-contained register-only block ending in RET.
            unsafe { f.execute(ctx.base_ptr()) };
            assert_eq!(
                ctx.get_v(0).extract_u64(0),
                want,
                "FDIV D 1/3 rmode={rmode}"
            );
        }

        // Inline MSR FPCR, X0 (0xD51B4400) + FDIV S0, S1, S2 (0x1E221820).
        let msr_fpcr_x0 = 0xd51b_4400u32;
        let fdiv_s = 0x1e22_1820u32;
        let expected_s: [u32; 4] = [
            0x3eaa_aaab, // rmode=0 (RN)
            0x3eaa_aaab, // rmode=1 (+inf)
            0x3eaa_aaaa, // rmode=2 (-inf)
            0x3eaa_aaaa, // rmode=3 (RZ)
        ];
        for (rmode, &want) in expected_s.iter().enumerate() {
            let fpcr = u32::try_from(rmode).unwrap() << 22;
            let words = [msr_fpcr_x0, fdiv_s, RET];
            let ctx = NativeContext::new();
            ctx.set_x(0, u64::from(fpcr));
            ctx.set_v(1, V128::from_u64(u64::from(1.0_f32.to_bits()), 0));
            ctx.set_v(2, V128::from_u64(u64::from(3.0_f32.to_bits()), 0));
            let t = Translator::new();
            let f = t
                .translate_function(0, true, |a| {
                    usize::try_from(a / 4)
                        .ok()
                        .and_then(|i| words.get(i).copied())
                })
                .expect("translate MSR FPCR + FDIV S");
            // SAFETY: self-contained register-only block ending in RET.
            unsafe { f.execute(ctx.base_ptr()) };
            assert_eq!(
                ctx.get_v(0).extract_u32(0),
                want,
                "inline MSR FPCR FDIV S 1/3 rmode={rmode}"
            );
        }
    }
}
