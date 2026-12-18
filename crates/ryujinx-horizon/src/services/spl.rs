// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `spl` -- the secure platform layer (config + random).
//!
//! Exposes hardware/config items and a random-byte generator. Deterministic
//! constructors (`SecurePlatform::new(seed)`, `Csrng::with_seed(seed)`) support
//! reproducible tests; default / production instances draw bytes directly from
//! the host OS cryptographic PRNG via `rustls` (`ring` `SystemRandom`).
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Spl`.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `spl` command ids (this HLE subset).
pub mod command {
    /// `GetConfig(config_item: u32) -> u64`.
    pub const GET_CONFIG: u32 = 0;
    /// `GenerateRandomBytes() -> buffer<bytes, 6>` (or inline `(size: u32) -> [u8; size]`).
    pub const GENERATE_RANDOM_BYTES: u32 = 7;
}

/// `spl` config items -- exact C# `Ryujinx.HLE.HOS.Services.Spl.Types.ConfigItem`.
pub mod config_item {
    /// Whether program verification is disabled (`0`).
    pub const DISABLE_PROGRAM_VERIFICATION: u32 = 1;
    /// DRAM hardware id (`0` = `IcosaSamsung4GiB`).
    pub const DRAM_ID: u32 = 2;
    /// Security engine interrupt number (`NotImplemented`).
    pub const SECURITY_ENGINE_INTERRUPT_NUMBER: u32 = 3;
    /// Fuse version (`NotImplemented`).
    pub const FUSE_VERSION: u32 = 4;
    /// Hardware type (`0` = `Icosa`).
    pub const HARDWARE_TYPE: u32 = 5;
    /// Hardware state (`0` = `Development`, `1` = `Production` / retail).
    pub const HARDWARE_STATE: u32 = 6;
    /// Whether recovery boot is active (`0`).
    pub const IS_RECOVERY_BOOT: u32 = 7;
    /// Device id (`NotImplemented`).
    pub const DEVICE_ID: u32 = 8;
    /// Boot reason (removed in 4.0.0 -> `InvalidArgument`).
    pub const BOOT_REASON: u32 = 9;
    /// Memory mode configuration (`0` = 4 GiB default).
    pub const MEMORY_MODE: u32 = 10;
    /// Whether development functions are enabled (`0`).
    pub const IS_DEVELOPMENT_FUNCTION_ENABLED: u32 = 11;
    /// Kernel configuration (`NotImplemented`).
    pub const KERNEL_CONFIGURATION: u32 = 12;
    /// Charger Hi-Z mode (`NotImplemented`).
    pub const IS_CHARGER_HIZ_MODE_ENABLED: u32 = 13;
    /// Quest state (`NotImplemented`).
    pub const QUEST_STATE: u32 = 14;
    /// Regulator type (`NotImplemented`).
    pub const REGULATOR_TYPE: u32 = 15;
    /// Device unique key generation (`NotImplemented`).
    pub const DEVICE_UNIQUE_KEY_GENERATION: u32 = 16;
    /// Package2 hash (blacklisted outside safe mode -> `InvalidArguments`).
    pub const PACKAGE2_HASH: u32 = 17;
    /// FW 23.0.0+ platform security config item 18 (`0`).
    pub const FW23_CONFIG_ITEM_18: u32 = 18;
}

mod rc {
    use crate::services::result;
    /// `SmcResult::NotImplemented` encoded as an `spl` result (`(1 << 9) | 26`).
    pub const SMC_NOT_IMPLEMENTED: u32 = result(26, 1);
    /// `SmcResult::InvalidArgument` encoded as an `spl` result (`(2 << 9) | 26`).
    pub const SMC_INVALID_ARGUMENT: u32 = result(26, 2);
    /// `spl` `InvalidArguments` (`Spl/ResultCode.cs`, module 26 desc 101).
    pub const INVALID_ARGUMENTS: u32 = result(26, 101);
}

/// Maximum random bytes per `GenerateRandomBytes` call (the SPL limit).
const MAX_RANDOM: usize = 0x4000;

/// One `SplitMix64` step over `state`, used only for explicitly-seeded
/// deterministic test instances (`SecurePlatform::new` / `Csrng::with_seed`).
const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fill `len` bytes using the host OS CSPRNG when `deterministic_state` is
/// `None`, or deterministic `SplitMix64` when explicitly seeded for unit tests.
fn fill_random(deterministic_state: &mut Option<u64>, len: usize) -> Vec<u8> {
    if let Some(state) = deterministic_state {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let bytes = splitmix64_next(state).to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&bytes[..take]);
        }
        return out;
    }
    let mut out = vec![0u8; len];
    if !out.is_empty() {
        #[allow(deprecated)] // `ring` provider is the crate's selected CSPRNG backend
        let provider = rustls::crypto::ring::default_provider();
        provider
            .secure_random
            .fill(&mut out)
            .expect("host OS CSPRNG failed to generate random bytes");
    }
    out
}

/// The secure-platform service.
#[derive(Debug, Clone)]
pub struct SecurePlatform {
    rng_state: Option<u64>,
    is_development: bool,
}

impl Default for SecurePlatform {
    fn default() -> Self {
        Self::from_os_entropy()
    }
}

impl SecurePlatform {
    /// Create with a fixed RNG `seed` (deterministic, for unit tests).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            rng_state: Some(seed),
            is_development: false,
        }
    }

    /// Create backed directly by the host OS cryptographic RNG.
    #[must_use]
    pub const fn from_os_entropy() -> Self {
        Self {
            rng_state: None,
            is_development: false,
        }
    }

    /// Resolve a `ConfigItem` matching C# `IGeneralInterface.GetConfig` /
    /// `SmcGetConfig`. Returns `Ok(value)` or `Err(spl_result)`.
    const fn config(&self, item: u32) -> Result<u64, u32> {
        match item {
            config_item::DISABLE_PROGRAM_VERIFICATION
            | config_item::DRAM_ID
            | config_item::HARDWARE_TYPE
            | config_item::IS_RECOVERY_BOOT
            | config_item::MEMORY_MODE
            | config_item::FW23_CONFIG_ITEM_18 => Ok(0),
            // Fuse version (FW 23.x retail burn count = 20) and non-zero deterministic device id.
            config_item::FUSE_VERSION => Ok(20),
            config_item::DEVICE_ID => Ok(0x5357_4954_4348_0001),
            // HardwareState: 0 = Development, 1 = Production (retail).
            config_item::HARDWARE_STATE => Ok(if self.is_development { 0 } else { 1 }),
            config_item::IS_DEVELOPMENT_FUNCTION_ENABLED => {
                Ok(if self.is_development { 1 } else { 0 })
            }
            config_item::SECURITY_ENGINE_INTERRUPT_NUMBER
            | config_item::KERNEL_CONFIGURATION
            | config_item::IS_CHARGER_HIZ_MODE_ENABLED
            | config_item::QUEST_STATE
            | config_item::REGULATOR_TYPE
            | config_item::DEVICE_UNIQUE_KEY_GENERATION => Err(rc::SMC_NOT_IMPLEMENTED),
            config_item::PACKAGE2_HASH => Err(rc::INVALID_ARGUMENTS),
            // BootReason (removed in 4.0.0) and unknown items -> SmcResult::InvalidArgument.
            _ => Err(rc::SMC_INVALID_ARGUMENT),
        }
    }
}

impl IpcService for SecurePlatform {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::GET_CONFIG => {
                if ctx.input.len() < 4 {
                    return ServiceReply::err(rc::INVALID_ARGUMENTS);
                }
                let item = u32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
                match self.config(item) {
                    Ok(value) => ServiceReply::ok(value.to_le_bytes().to_vec()),
                    Err(err) => ServiceReply::err(err),
                }
            }
            // GenerateRandomBytes() -> buffer<bytes, 6>: real Switch wire format
            // writes into out_buffer(0); descriptor-less callers fall back to
            // inline `(size: u32) -> [u8; size]`.
            command::GENERATE_RANDOM_BYTES => {
                if let Some((_, buf_size)) = ctx.request.out_buffer(0) {
                    let Ok(size) = usize::try_from(buf_size) else {
                        return ServiceReply::err(rc::INVALID_ARGUMENTS);
                    };
                    if size > MAX_RANDOM {
                        return ServiceReply::err(rc::INVALID_ARGUMENTS);
                    }
                    let out = fill_random(&mut self.rng_state, size);
                    return ServiceReply {
                        recv_data: out,
                        ..ServiceReply::ok(vec![])
                    };
                }
                if ctx.input.len() < 4 {
                    return ServiceReply::err(rc::INVALID_ARGUMENTS);
                }
                let size =
                    u32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes")) as usize;
                if size > MAX_RANDOM {
                    return ServiceReply::err(rc::INVALID_ARGUMENTS);
                }
                ServiceReply::ok(fill_random(&mut self.rng_state, size))
            }
            // IsDevelopment(11) -> bool.
            11 => ServiceReply::ok(vec![u8::from(self.is_development)]),
            // GetBootReason(25) -> u32 (0 = Normal).
            25 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `csrng` (`IRandomInterface`): the cryptographically-secure RNG service. C#
/// registers it separately from `spl:`; its single `GetRandomBytes` fills the
/// caller's receive buffer with OS-CSPRNG random bytes.
#[derive(Debug, Clone, Default)]
pub struct Csrng {
    rng_state: Option<u64>,
}

impl Csrng {
    /// Create a deterministic `csrng` with an explicit seed (for tests).
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            rng_state: Some(seed),
        }
    }
}

impl IpcService for Csrng {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetRandomBytes() -> buffer<bytes, 6>: fill the receive buffer with
            // `size` random bytes (`size` is the buffer descriptor's length).
            0 => {
                let size = ctx
                    .request
                    .out_buffer(0)
                    .map_or(0, |(_, s)| usize::try_from(s).unwrap_or(0));
                let out = fill_random(&mut self.rng_state, size);
                ServiceReply {
                    recv_data: out,
                    ..ServiceReply::ok(vec![])
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Csrng, SecurePlatform, command, config_item, rc};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut SecurePlatform, id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request: &request,
        })
    }

    #[test]
    fn reports_config_and_generates_random() {
        let mut spl = SecurePlatform::new(42);
        // HardwareState (6) = 1 (Production/retail), HardwareType (5) = 0 (Icosa), DramId (2) = 0.
        let r = call(
            &mut spl,
            command::GET_CONFIG,
            &config_item::HARDWARE_STATE.to_le_bytes(),
        );
        assert_eq!(r.result, 0);
        assert_eq!(u64::from_le_bytes(r.output[0..8].try_into().unwrap()), 1);
        let r = call(
            &mut spl,
            command::GET_CONFIG,
            &config_item::HARDWARE_TYPE.to_le_bytes(),
        );
        assert_eq!(r.result, 0);
        assert_eq!(u64::from_le_bytes(r.output[0..8].try_into().unwrap()), 0);
        // Package2Hash is explicitly blacklisted (InvalidArguments); BootReason is InvalidArgument.
        assert_eq!(
            call(
                &mut spl,
                command::GET_CONFIG,
                &config_item::PACKAGE2_HASH.to_le_bytes()
            )
            .result,
            rc::INVALID_ARGUMENTS
        );
        assert_eq!(
            call(
                &mut spl,
                command::GET_CONFIG,
                &config_item::BOOT_REASON.to_le_bytes()
            )
            .result,
            rc::SMC_INVALID_ARGUMENT
        );

        // 20 random bytes via inline fallback, deterministic for a fixed seed.
        let r = call(
            &mut spl,
            command::GENERATE_RANDOM_BYTES,
            &20u32.to_le_bytes(),
        );
        assert_eq!(r.result, 0);
        assert_eq!(r.output.len(), 20);
        let mut spl2 = SecurePlatform::new(42);
        let r2 = call(
            &mut spl2,
            command::GENERATE_RANDOM_BYTES,
            &20u32.to_le_bytes(),
        );
        assert_eq!(r.output, r2.output);
        assert!(r.output.iter().any(|&b| b != 0));

        // Real Switch wire format: GenerateRandomBytes writes to recv_buffer(0).
        let recv_req = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x2000,
                size: 64,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let r_buf = spl.dispatch(&ServiceContext {
            command_id: command::GENERATE_RANDOM_BYTES,
            input: &[],
            request: &recv_req,
        });
        assert_eq!(r_buf.result, 0);
        assert_eq!(r_buf.output, [] as [u8; 0]);
        assert_eq!(r_buf.recv_data.len(), 64);
        assert!(r_buf.recv_data.iter().any(|&b| b != 0));
    }

    #[test]
    fn rejects_oversized_random_request() {
        let mut spl = SecurePlatform::default();
        assert_ne!(
            call(
                &mut spl,
                command::GENERATE_RANDOM_BYTES,
                &0x5000u32.to_le_bytes()
            )
            .result,
            0
        );
        let oversized = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x2000,
                size: 0x5000,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_ne!(
            spl.dispatch(&ServiceContext {
                command_id: command::GENERATE_RANDOM_BYTES,
                input: &[],
                request: &oversized,
            })
            .result,
            0
        );
    }

    #[test]
    fn csrng_fills_the_receive_buffer() {
        let mut csrng = Csrng::default();
        // GetRandomBytes fills a 32-byte receive buffer.
        let request = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x1000,
                size: 32,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let reply = csrng.dispatch(&ServiceContext {
            command_id: 0,
            input: &[],
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(reply.recv_data.len(), 32);
        assert!(
            reply.recv_data.iter().any(|&b| b != 0),
            "the RNG actually ran"
        );
    }
}
