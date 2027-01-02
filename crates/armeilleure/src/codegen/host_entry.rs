// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The entry point through which host code calls a guest function.
//!
//! On `x86_64`, guest code runs in the guest FP mode and host code in the host default
//! one (see `arm_fp_mode`). The code of a guest function therefore starts with a
//! small stub that has `enter_guest_code` call the actual body, [`HOST_ENTRY_SIZE`]
//! bytes further on, between the two mode changes. The stub is the address that all
//! pointers to guest functions hold, so whoever calls one gets this for free, while
//! generated code adds the offset and calls or chains to the body itself.
//!
//! On other hosts there is no stub, and function and body are the same.

#[cfg(target_arch = "x86_64")]
use crate::instructions::{arm_fp_mode, native_interface};
#[cfg(target_arch = "x86_64")]
use crate::state::NativeContext;
#[cfg(target_arch = "x86_64")]
use crate::translation::GuestFunction;
use crate::translation::cache::CODE_ALIGNMENT;

/// Distance from the address of a guest function to its body.
pub const HOST_ENTRY_SIZE: usize = if cfg!(target_arch = "x86_64") { 32 } else { 0 };

// The body must be as aligned as the function.
const _: () = assert!(HOST_ENTRY_SIZE % CODE_ALIGNMENT == 0);

/// The code of a guest function with the given body.
#[must_use]
pub fn with_host_entry(body: &[u8]) -> Vec<u8> {
    let mut code = Vec::with_capacity(HOST_ENTRY_SIZE + body.len());
    #[cfg(target_arch = "x86_64")]
    emit_host_entry(&mut code);
    code.extend_from_slice(body);
    code
}

/// Emit a jump to [`enter_guest_code`] that adds the body as its second argument. Like
/// all generated code it is position independent, and it finds the host function
/// relative to `NativeContext.host_fn_base`.
#[cfg(target_arch = "x86_64")]
fn emit_host_entry(code: &mut Vec<u8>) {
    /// Length of the `lea`, which its operand is relative to the end of.
    const LEA_SIZE: usize = 7;

    let body_offset = (HOST_ENTRY_SIZE - LEA_SIZE) as u32;
    let target_offset = (enter_guest_code as *const () as usize as u64)
        .wrapping_sub(native_interface::host_fn_anchor());
    let host_fn_base = NativeContext::host_fn_base_offset() as u32;

    // lea rsi, [rip + body_offset]
    code.extend_from_slice(&[0x48, 0x8D, 0x35]);
    code.extend_from_slice(&body_offset.to_le_bytes());
    // mov rax, target_offset
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&target_offset.to_le_bytes());
    // add rax, [rdi + host_fn_base]
    code.extend_from_slice(&[0x48, 0x03, 0x87]);
    code.extend_from_slice(&host_fn_base.to_le_bytes());
    // jmp rax
    code.extend_from_slice(&[0xFF, 0xE0]);
    code.resize(HOST_ENTRY_SIZE, 0xCC);
}

/// Run the guest function `body` in the FP mode of the context at `ctx_base`, and
/// return in the host default one.
///
/// # Safety
///
/// As for calling `body`, and the FP mode must be the host default one.
#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn enter_guest_code(ctx_base: *mut u8, body: GuestFunction) -> u64 {
    // SAFETY: guest functions are called with the base of a live native context.
    unsafe { arm_fp_mode::host_enter_arm_fp_mode(ctx_base) };
    // SAFETY: per the contract above.
    let next_pc = unsafe { body(ctx_base) };
    arm_fp_mode::host_reset_arm_fp_mode();
    next_pc
}
