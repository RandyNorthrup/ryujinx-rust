// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `mm:u` multimedia clock/bandwidth request service (`nn::mmnv::IRequest`).
//!
//! 1:1 port of C# `Ryujinx.Horizon.Services.Display.Mmnv.Ipc.Request` and
//! `Ryujinx.Horizon.Sdk.Visrv.Types.{Module,Session}`. Applications (notably
//! video decoders / `nvdec` consumers such as Metroid Prime Remastered) open
//! `mm:u` to request minimum clock rates for multimedia hardware blocks.

use crate::services::{INVALID_REQUEST, UNKNOWN_COMMAND};
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Multimedia hardware block identifier (`nn::mmnv::Module`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MmModule {
    /// Application CPU cluster.
    Cpu = 0,
    /// Maxwell GPU.
    Gpu = 1,
    /// External memory controller.
    Emc = 2,
    /// System bus.
    SysBus = 3,
    /// Memory select block.
    MSelect = 4,
    /// Hardware video decoder (`NVDEC`).
    NvDec = 5,
    /// Hardware video encoder (`NVENC`).
    NvEnc = 6,
    /// Hardware JPEG codec (`NVJPG`).
    NvJpg = 7,
    /// Diagnostic test module.
    Test = 8,
}

impl MmModule {
    /// Converts a raw CMIF `u32` module value to [`Self`].
    const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Cpu),
            1 => Some(Self::Gpu),
            2 => Some(Self::Emc),
            3 => Some(Self::SysBus),
            4 => Some(Self::MSelect),
            5 => Some(Self::NvDec),
            6 => Some(Self::NvEnc),
            7 => Some(Self::NvJpg),
            8 => Some(Self::Test),
            _ => None,
        }
    }
}

/// Active `mm:u` clock-request session (`Ryujinx.Horizon.Sdk.Visrv.Types.Session`).
#[derive(Debug, Clone)]
struct MmSession {
    id: u32,
    module: u32,
    is_auto_clear_event: bool,
    requested_clock_rate: u32,
    last_timeout: u32,
    has_active_request: bool,
}

impl MmSession {
    const fn new(id: u32, module: u32, is_auto_clear_event: bool) -> Self {
        Self {
            id,
            module,
            is_auto_clear_event,
            requested_clock_rate: 0,
            last_timeout: u32::MAX,
            has_active_request: false,
        }
    }

    const fn set_and_wait(&mut self, clock_rate: u32, timeout: u32) {
        self.requested_clock_rate = clock_rate;
        self.last_timeout = timeout;
        self.has_active_request = true;
    }

    const fn clear_request(&mut self, timeout: u32) {
        self.requested_clock_rate = 0;
        self.last_timeout = timeout;
        self.has_active_request = false;
    }
}

/// Sentinel check matching C# `clockRate == 0 || unchecked((int)clockRate) < 0`.
const fn is_clock_rate_sentinel(clock_rate: u32) -> bool {
    clock_rate == 0 || (clock_rate & 0x8000_0000) != 0
}

/// Reads a little-endian `u32` at byte `offset` in `buf`.
fn read_u32(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

/// `mm:u` (`nn::mmnv::IRequest`) multimedia clock-request service.
#[derive(Debug)]
pub struct MmRequestService {
    sessions: Vec<MmSession>,
    next_id: u32,
}

impl Default for MmRequestService {
    fn default() -> Self {
        Self::new()
    }
}

impl MmRequestService {
    /// Creates an empty `mm:u` service starting request IDs at `1` (matching C#).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sessions: Vec::new(),
            next_id: 1,
        }
    }

    fn register_session(&mut self, module: u32, is_auto_clear_event: bool) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.sessions
            .push(MmSession::new(id, module, is_auto_clear_event));
        tracing::debug!(
            module = ?MmModule::from_u32(module),
            raw_module = module,
            request_id = id,
            auto_clear_event = is_auto_clear_event,
            "mm:u initialized session"
        );
        id
    }

    const fn apply_clock_request(session: &mut MmSession, clock_rate: u32, timeout: u32) {
        if is_clock_rate_sentinel(clock_rate) {
            session.clear_request(timeout);
        } else {
            session.set_and_wait(clock_rate, timeout);
        }
        let _ = (session.is_auto_clear_event, session.last_timeout);
    }

    fn effective_clock_rate(&self, module: u32) -> u32 {
        self.sessions
            .iter()
            .filter(|s| s.module == module && s.has_active_request)
            .map(|s| s.requested_clock_rate)
            .max()
            .unwrap_or(0)
    }

    fn initialize_old(&mut self, input: &[u8]) -> ServiceReply {
        let (Some(module), Some(_fgm_priority), Some(auto_clear)) =
            (read_u32(input, 0), read_u32(input, 4), read_u32(input, 8))
        else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let _ = self.register_session(module, auto_clear != 0);
        ServiceReply::ok(Vec::new())
    }

    fn finalize_old(&mut self, input: &[u8]) -> ServiceReply {
        let Some(module) = read_u32(input, 0) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        if let Some(pos) = self.sessions.iter().position(|s| s.module == module) {
            self.sessions.remove(pos);
        }
        ServiceReply::ok(Vec::new())
    }

    fn set_and_wait_old(&mut self, input: &[u8]) -> ServiceReply {
        let (Some(module), Some(clock_rate_min), Some(timeout)) =
            (read_u32(input, 0), read_u32(input, 4), read_u32(input, 8))
        else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let idx = if let Some(pos) = self.sessions.iter().position(|s| s.module == module) {
            pos
        } else {
            let _ = self.register_session(module, false);
            self.sessions.len() - 1
        };
        Self::apply_clock_request(&mut self.sessions[idx], clock_rate_min, timeout);
        ServiceReply::ok(Vec::new())
    }

    fn get_old(&self, input: &[u8]) -> ServiceReply {
        let Some(module) = read_u32(input, 0) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let clock = self.effective_clock_rate(module);
        ServiceReply::ok(clock.to_le_bytes().to_vec())
    }

    fn initialize(&mut self, input: &[u8]) -> ServiceReply {
        let (Some(module), Some(_fgm_priority), Some(auto_clear)) =
            (read_u32(input, 0), read_u32(input, 4), read_u32(input, 8))
        else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let request_id = self.register_session(module, auto_clear != 0);
        ServiceReply::ok(request_id.to_le_bytes().to_vec())
    }

    fn finalize(&mut self, input: &[u8]) -> ServiceReply {
        let Some(request_id) = read_u32(input, 0) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        if let Some(pos) = self.sessions.iter().position(|s| s.id == request_id) {
            self.sessions.remove(pos);
        }
        ServiceReply::ok(Vec::new())
    }

    fn set_and_wait(&mut self, input: &[u8]) -> ServiceReply {
        let (Some(request_id), Some(clock_rate_min), Some(timeout)) =
            (read_u32(input, 0), read_u32(input, 4), read_u32(input, 8))
        else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        if let Some(session) = self.sessions.iter_mut().find(|s| s.id == request_id) {
            Self::apply_clock_request(session, clock_rate_min, timeout);
        }
        ServiceReply::ok(Vec::new())
    }

    fn get(&self, input: &[u8]) -> ServiceReply {
        let Some(request_id) = read_u32(input, 0) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let clock = self
            .sessions
            .iter()
            .find(|s| s.id == request_id)
            .map_or(0, |s| self.effective_clock_rate(s.module));
        ServiceReply::ok(clock.to_le_bytes().to_vec())
    }
}

impl IpcService for MmRequestService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => self.initialize_old(ctx.input),
            1 => self.finalize_old(ctx.input),
            2 => self.set_and_wait_old(ctx.input),
            3 => self.get_old(ctx.input),
            4 => self.initialize(ctx.input),
            5 => self.finalize(ctx.input),
            6 => self.set_and_wait(ctx.input),
            7 => self.get(ctx.input),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MmModule, MmRequestService};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut MmRequestService, cmd: u32, words: &[u32]) -> (u32, Vec<u8>) {
        let mut input = Vec::with_capacity(words.len() * 4);
        for &w in words {
            input.extend_from_slice(&w.to_le_bytes());
        }
        let req = HipcMessage::default();
        let ctx = ServiceContext {
            command_id: cmd,
            input: &input,
            request: &req,
        };
        let reply = svc.dispatch(&ctx);
        (reply.result, reply.output)
    }

    fn u32_out(bytes: &[u8]) -> u32 {
        u32::from_le_bytes(bytes[..4].try_into().unwrap())
    }

    #[test]
    fn initialize_set_get_and_clear_round_trip() {
        let mut svc = MmRequestService::new();

        // Initialize(NvDec, fgm_priority=0, auto_clear=0) -> request_id 1
        let (rc, out) = call(&mut svc, 4, &[MmModule::NvDec as u32, 0, 0]);
        assert_eq!(rc, 0);
        let id1 = u32_out(&out);
        assert_eq!(id1, 1);

        // Second session for same module -> request_id 2
        let (rc, out) = call(&mut svc, 4, &[MmModule::NvDec as u32, 0, 1]);
        assert_eq!(rc, 0);
        let id2 = u32_out(&out);
        assert_eq!(id2, 2);

        // Effective clock rate is the max across active sessions for the module.
        assert_eq!(call(&mut svc, 6, &[id1, 300_000_000, 1000]).0, 0);
        assert_eq!(call(&mut svc, 6, &[id2, 600_000_000, 1000]).0, 0);
        let (rc, out) = call(&mut svc, 7, &[id1]);
        assert_eq!(rc, 0);
        assert_eq!(u32_out(&out), 600_000_000);

        // Sentinel (0 or negative i32) clears the session's active request.
        assert_eq!(call(&mut svc, 6, &[id2, u32::MAX, 0]).0, 0);
        let (rc, out) = call(&mut svc, 7, &[id1]);
        assert_eq!(rc, 0);
        assert_eq!(u32_out(&out), 300_000_000);

        // Finalize removes session; Get on finalized id returns 0.
        assert_eq!(call(&mut svc, 5, &[id1]).0, 0);
        let (rc, out) = call(&mut svc, 7, &[id1]);
        assert_eq!(rc, 0);
        assert_eq!(u32_out(&out), 0);
    }

    #[test]
    fn legacy_old_commands_manage_module_clocks() {
        let mut svc = MmRequestService::new();
        assert_eq!(call(&mut svc, 0, &[MmModule::Gpu as u32, 0, 0]).0, 0);
        assert_eq!(
            call(&mut svc, 2, &[MmModule::Gpu as u32, 768_000_000, 500]).0,
            0
        );
        let (rc, out) = call(&mut svc, 3, &[MmModule::Gpu as u32]);
        assert_eq!(rc, 0);
        assert_eq!(u32_out(&out), 768_000_000);
        assert_eq!(call(&mut svc, 1, &[MmModule::Gpu as u32]).0, 0);
        let (rc, out) = call(&mut svc, 3, &[MmModule::Gpu as u32]);
        assert_eq!(rc, 0);
        assert_eq!(u32_out(&out), 0);
    }
}
