// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IPC buffer-descriptor table. Mirrors C# `KBufferDescriptorTable`.
//!
//! When a client makes an IPC request its send/receive/exchange buffers (the
//! HIPC A/B/W descriptors) are recorded here so the kernel can copy data between
//! the client and server address spaces. This holds the descriptor bookkeeping;
//! the actual cross-process copy is performed during HIPC marshalling (Phase 7).

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

/// Maximum descriptors of each kind, per the kernel's internal limit.
pub const MAX_INTERNAL_BUFFERS: usize = 8;

/// One IPC buffer descriptor: a client address range plus its flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KBufferDescriptor {
    /// Client-side buffer address.
    pub address: u64,
    /// Buffer size in bytes.
    pub size: u64,
    /// Descriptor flags (mapping attributes).
    pub flags: u32,
}

/// The send/receive/exchange buffer descriptors of one IPC request.
#[derive(Debug, Clone, Default)]
pub struct KBufferDescriptorTable {
    send: Vec<KBufferDescriptor>,
    receive: Vec<KBufferDescriptor>,
    exchange: Vec<KBufferDescriptor>,
}

impl KBufferDescriptorTable {
    /// Creates an empty descriptor table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a send (client → server) buffer.
    ///
    /// # Errors
    ///
    /// [`kernel_result::OUT_OF_RESOURCE`] if the send list is full.
    pub fn add_send_buffer(
        &mut self,
        address: u64,
        size: u64,
        flags: u32,
    ) -> Result<(), ResultCode> {
        push_limited(
            &mut self.send,
            KBufferDescriptor {
                address,
                size,
                flags,
            },
        )
    }

    /// Records a receive (server → client) buffer.
    ///
    /// # Errors
    ///
    /// [`kernel_result::OUT_OF_RESOURCE`] if the receive list is full.
    pub fn add_receive_buffer(
        &mut self,
        address: u64,
        size: u64,
        flags: u32,
    ) -> Result<(), ResultCode> {
        push_limited(
            &mut self.receive,
            KBufferDescriptor {
                address,
                size,
                flags,
            },
        )
    }

    /// Records an exchange (bidirectional) buffer.
    ///
    /// # Errors
    ///
    /// [`kernel_result::OUT_OF_RESOURCE`] if the exchange list is full.
    pub fn add_exchange_buffer(
        &mut self,
        address: u64,
        size: u64,
        flags: u32,
    ) -> Result<(), ResultCode> {
        push_limited(
            &mut self.exchange,
            KBufferDescriptor {
                address,
                size,
                flags,
            },
        )
    }

    /// The send buffers.
    #[must_use]
    pub fn send_buffers(&self) -> &[KBufferDescriptor] {
        &self.send
    }

    /// The receive buffers.
    #[must_use]
    pub fn receive_buffers(&self) -> &[KBufferDescriptor] {
        &self.receive
    }

    /// The exchange buffers.
    #[must_use]
    pub fn exchange_buffers(&self) -> &[KBufferDescriptor] {
        &self.exchange
    }
}

fn push_limited(
    list: &mut Vec<KBufferDescriptor>,
    desc: KBufferDescriptor,
) -> Result<(), ResultCode> {
    if list.len() >= MAX_INTERNAL_BUFFERS {
        return Err(kernel_result::OUT_OF_RESOURCE);
    }
    list.push(desc);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{KBufferDescriptorTable, MAX_INTERNAL_BUFFERS};

    #[test]
    fn records_buffers_per_kind() {
        let mut table = KBufferDescriptorTable::new();
        table.add_send_buffer(0x1000, 0x100, 0).unwrap();
        table.add_receive_buffer(0x2000, 0x200, 1).unwrap();
        assert_eq!(table.send_buffers().len(), 1);
        assert_eq!(table.receive_buffers().len(), 1);
        assert_eq!(table.send_buffers()[0].address, 0x1000);
        assert_eq!(table.receive_buffers()[0].size, 0x200);
    }

    #[test]
    fn enforces_per_kind_limit() {
        let mut table = KBufferDescriptorTable::new();
        for _ in 0..MAX_INTERNAL_BUFFERS {
            table.add_send_buffer(0, 0, 0).unwrap();
        }
        assert!(table.add_send_buffer(0, 0, 0).is_err());
    }
}
