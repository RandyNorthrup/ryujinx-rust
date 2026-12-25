// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! HIPC (Horizon IPC) packet marshalling.
//!
//! A HIPC packet is the on-wire form of an IPC message in the thread's IPC
//! buffer: a 2-word header, an optional special header (send-PID + copy/move
//! handles), `X` pointer descriptors, `A`/`B`/`W` send/recv/exchange buffer
//! descriptors, then the *raw data* (which carries the CMIF payload, see
//! [`super::cmif`]). This module decodes and encodes that packet.
//!
//! Standard CMIF messages 16-byte-align the raw data within the packet; **TIPC**
//! (Tiny IPC) messages -- type `0` replies and type `>= 16` commands, used by
//! modern firmware for `sm:` and a few low-level services -- place the raw data
//! directly after the headers, word-aligned only. The alignment is inferred from
//! the message type (see `raw_data_is_16_byte_aligned`) so both sides agree.
//!
//! Mirrors C# `Ryujinx.Horizon.Common` `IpcMessage`/HIPC handling.

use byteorder::{ByteOrder, LittleEndian};

/// Bytes per word.
const WORD: usize = 4;
/// The CMIF raw data section is aligned to 16 bytes within the packet.
const RAW_ALIGN: usize = 16;
/// First HIPC message type used by TIPC (Tiny IPC). TIPC command requests have a
/// type `>= 16` and the TIPC reply uses type 0; both place their raw data
/// directly after the headers (word-aligned only). The standard CMIF
/// request/control types (`1..16`) instead 16-byte-align the raw data.
const TIPC_TYPE_BASE: u16 = 16;

/// Whether a message of the given `kind` 16-byte-aligns its raw data section
/// (standard CMIF) rather than placing it directly after the headers (TIPC).
///
/// The receiver only has the packet bytes, so this must be inferred from the
/// type field alone -- it is the on-wire contract both sides follow.
const fn raw_data_is_16_byte_aligned(kind: u16) -> bool {
    kind >= 1 && kind < TIPC_TYPE_BASE
}

/// Errors decoding a HIPC packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HipcError {
    /// The buffer ended before a required field.
    #[error("HIPC packet truncated")]
    Truncated,
}

/// An `A`/`B`/`W` buffer descriptor (send / receive / exchange) -- 3 words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HipcBufferDescriptor {
    /// Guest address of the buffer.
    pub address: u64,
    /// Buffer size in bytes.
    pub size: u64,
    /// Mapping mode flags (bits 0-1).
    pub mode: u8,
}

impl HipcBufferDescriptor {
    fn decode(w0: u32, w1: u32, w2: u32) -> Self {
        let size = u64::from(w0) | ((u64::from(w2) >> 24) & 0xF) << 32;
        let address = u64::from(w1)
            | (((u64::from(w2) >> 28) & 0xF) << 32)
            | (((u64::from(w2) >> 2) & 0x7) << 36);
        Self {
            address,
            size,
            mode: (w2 & 0x3) as u8,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn encode(self) -> [u32; 3] {
        let w0 = self.size as u32;
        let w1 = self.address as u32;
        let w2 = u32::from(self.mode & 0x3)
            | ((((self.address >> 36) & 0x7) as u32) << 2)
            | ((((self.size >> 32) & 0xF) as u32) << 24)
            | ((((self.address >> 32) & 0xF) as u32) << 28);
        [w0, w1, w2]
    }
}

/// An `X` pointer (send-static) descriptor -- 2 words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HipcStaticDescriptor {
    /// Guest address of the static buffer.
    pub address: u64,
    /// Buffer size in bytes (16-bit).
    pub size: u16,
    /// Receive-list index (6-bit).
    pub index: u8,
}

impl HipcStaticDescriptor {
    fn decode(w0: u32, w1: u32) -> Self {
        let index = (w0 & 0x3F) as u8;
        let size = (w0 >> 16) as u16;
        let address = u64::from(w1)
            | (((u64::from(w0) >> 12) & 0xF) << 32)
            | (((u64::from(w0) >> 6) & 0x7) << 36);
        Self {
            address,
            size,
            index,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn encode(self) -> [u32; 2] {
        let w0 = u32::from(self.index & 0x3F)
            | ((((self.address >> 36) & 0x7) as u32) << 6)
            | ((((self.address >> 32) & 0xF) as u32) << 12)
            | (u32::from(self.size) << 16);
        let w1 = self.address as u32;
        [w0, w1]
    }
}

/// A `C` receive-list (recv-pointer) descriptor -- one packed `u64`.
///
/// Mirrors C# `IpcRecvListBuffDesc`: the low 48 bits are the guest address, the
/// high 16 the size. The receive-side counterpart of the `X` send-static
/// descriptor: when a client uses an auto-select (`0x22`) output buffer that the
/// SDK routes through pointer mode (small payloads), the real output buffer is
/// described here rather than by a `B` map-alias descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HipcRecvListDescriptor {
    /// Guest address of the receive buffer.
    pub address: u64,
    /// Buffer size in bytes (16-bit).
    pub size: u64,
}

impl HipcRecvListDescriptor {
    const fn decode(packed: u64) -> Self {
        Self {
            address: packed & 0xFFFF_FFFF_FFFF,
            size: packed >> 48,
        }
    }
}

/// A decoded HIPC message.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HipcMessage {
    /// Packet type/tag (e.g. 4 = `Request`, 5 = `Control`).
    pub kind: u16,
    /// `X` pointer descriptors.
    pub send_statics: Vec<HipcStaticDescriptor>,
    /// `A` send-buffer descriptors.
    pub send_buffers: Vec<HipcBufferDescriptor>,
    /// `B` receive-buffer descriptors.
    pub recv_buffers: Vec<HipcBufferDescriptor>,
    /// `C` receive-list (recv-pointer) descriptors.
    pub recv_list: Vec<HipcRecvListDescriptor>,
    /// `W` exchange-buffer descriptors.
    pub exch_buffers: Vec<HipcBufferDescriptor>,
    /// Sender process id, if the send-PID flag was set.
    pub send_pid: Option<u64>,
    /// Copied (borrowed) handles.
    pub copy_handles: Vec<u32>,
    /// Moved (transferred) handles.
    pub move_handles: Vec<u32>,
    /// Raw data section (carries the CMIF payload).
    pub raw_data: Vec<u8>,
    /// Resolved contents of the `A` send buffers (one entry per [`send_buffers`]
    /// descriptor, same order). **Not** part of the wire format: a send buffer's
    /// bytes live elsewhere in guest memory, so [`parse`] leaves this empty; the
    /// CPU<->service bridge fills it from guest memory before dispatch so a service
    /// (e.g. the binder `TransactParcel`'s input parcel) can read its input buffer.
    ///
    /// [`send_buffers`]: Self::send_buffers
    /// [`parse`]: Self::parse
    pub send_data: Vec<Vec<u8>>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Result<u32, HipcError> {
        let end = self.pos + WORD;
        let slice = self.data.get(self.pos..end).ok_or(HipcError::Truncated)?;
        self.pos = end;
        Ok(LittleEndian::read_u32(slice))
    }
    fn u64(&mut self) -> Result<u64, HipcError> {
        Ok(u64::from(self.u32()?) | (u64::from(self.u32()?) << 32))
    }
    const fn align_to(&mut self, align: usize) {
        self.pos = self.pos.next_multiple_of(align);
    }
}

impl HipcMessage {
    /// Parse a HIPC packet from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`HipcError::Truncated`] if the packet ends prematurely.
    #[allow(clippy::cast_possible_truncation)]
    pub fn parse(data: &[u8]) -> Result<Self, HipcError> {
        let mut r = Reader { data, pos: 0 };
        let word0 = r.u32()?;
        let word1 = r.u32()?;

        let kind = (word0 & 0xFFFF) as u16;
        let num_x = (word0 >> 16) & 0xF;
        let num_a = (word0 >> 20) & 0xF;
        let num_b = (word0 >> 24) & 0xF;
        let num_w = (word0 >> 28) & 0xF;
        let raw_words = (word1 & 0x3FF) as usize;
        let recv_list_flags = (word1 >> 10) & 0xF;
        let has_special = (word1 >> 31) & 1 == 1;

        let mut msg = Self {
            kind,
            ..Self::default()
        };

        if has_special {
            let special = r.u32()?;
            let send_pid = special & 1 == 1;
            let num_copy = (special >> 1) & 0xF;
            let num_move = (special >> 5) & 0xF;
            if send_pid {
                msg.send_pid = Some(r.u64()?);
            }
            for _ in 0..num_copy {
                msg.copy_handles.push(r.u32()?);
            }
            for _ in 0..num_move {
                msg.move_handles.push(r.u32()?);
            }
        }

        for _ in 0..num_x {
            let w0 = r.u32()?;
            let w1 = r.u32()?;
            msg.send_statics.push(HipcStaticDescriptor::decode(w0, w1));
        }
        for (count, out) in [
            (num_a, &mut msg.send_buffers),
            (num_b, &mut msg.recv_buffers),
            (num_w, &mut msg.exch_buffers),
        ] {
            for _ in 0..count {
                let w0 = r.u32()?;
                let w1 = r.u32()?;
                let w2 = r.u32()?;
                out.push(HipcBufferDescriptor::decode(w0, w1, w2));
            }
        }

        // The `C` receive list sits immediately after the raw-data section (its
        // start is the unaligned end-of-buffers position plus the declared raw
        // size); read it before consuming the raw data so the Reader position is
        // free to advance. Count mirrors C# `IpcMessage`: `flags - 2`, where `0`
        // means one descriptor and anything below zero means none.
        let recv_list_pos = r.pos + raw_words * WORD;
        let recv_list_count = match recv_list_flags {
            0 | 1 => 0,
            2 => 1,
            n => (n - 2) as usize,
        };
        for i in 0..recv_list_count {
            let Some(slice) = data.get(recv_list_pos + i * 8..recv_list_pos + i * 8 + 8) else {
                break;
            };
            msg.recv_list
                .push(HipcRecvListDescriptor::decode(LittleEndian::read_u64(
                    slice,
                )));
        }

        // C# `IpcMessage`: the declared raw size covers the 16-byte alignment
        // padding *before* the raw data (`rawDataSize -= pad0` after seeking
        // past it); reading the full `raw_words * 4` after aligning would
        // overrun into the recv-list area.
        let mut raw_len = raw_words * WORD;
        if raw_data_is_16_byte_aligned(kind) {
            let pad0 = r.pos.next_multiple_of(RAW_ALIGN) - r.pos;
            r.align_to(RAW_ALIGN);
            raw_len = raw_len.saturating_sub(pad0);
        }
        let raw = r
            .data
            .get(r.pos..r.pos + raw_len)
            .ok_or(HipcError::Truncated)?;
        msg.raw_data = raw.to_vec();
        Ok(msg)
    }

    /// Whether an encoded packet carries any copied or moved handle, read from
    /// its headers without decoding the rest.
    #[must_use]
    pub fn packet_has_handles(data: &[u8]) -> bool {
        let word = |index: usize| {
            data.get(index * WORD..(index + 1) * WORD)
                .map_or(0, LittleEndian::read_u32)
        };
        // Special header: bit 0 = send-PID, then the copy and move counts.
        word(1) >> 31 == 1 && (word(2) >> 1) & 0xFF != 0
    }

    /// C# `IpcMessage.GetBufferType0x21`: the effective input buffer at `index` --
    /// the `X` pointer (send-static) descriptor when present and non-null, else
    /// the `A` (send/map-alias) descriptor. Auto-select input buffers small enough
    /// to travel by pointer arrive as `X` descriptors with a zero `A` placeholder.
    /// Returns `(address, size)`.
    #[must_use]
    pub fn in_buffer(&self, index: usize) -> Option<(u64, u64)> {
        if let Some(p) = self.send_statics.get(index) {
            if p.address != 0 {
                return Some((p.address, u64::from(p.size)));
            }
        }
        self.send_buffers.get(index).map(|b| (b.address, b.size))
    }

    /// Number of effective input buffers (the larger of the pointer and map-alias
    /// descriptor counts).
    #[must_use]
    pub fn in_buffer_count(&self) -> usize {
        self.send_statics.len().max(self.send_buffers.len())
    }

    /// C# `IpcMessage.GetBufferType0x22`: the effective output buffer at `index` --
    /// the `C` recv-list (recv-pointer) descriptor when present and non-null, else
    /// the `B` (receive/map-alias) descriptor. Auto-select output buffers small
    /// enough to travel by pointer arrive as `C` descriptors with a zero `B`
    /// placeholder. Returns `(address, size)`.
    #[must_use]
    pub fn out_buffer(&self, index: usize) -> Option<(u64, u64)> {
        if let Some(c) = self.recv_list.get(index) {
            if c.address != 0 {
                return Some((c.address, c.size));
            }
        }
        self.recv_buffers.get(index).map(|b| (b.address, b.size))
    }

    /// Number of effective output buffers (the larger of the recv-list and
    /// map-alias descriptor counts).
    #[must_use]
    pub fn out_buffer_count(&self) -> usize {
        self.recv_list.len().max(self.recv_buffers.len())
    }

    /// Encode this message into a HIPC packet (the inverse of [`parse`]).
    ///
    /// Port of C# `IpcMessage.GetStream`: for CMIF kinds the declared raw size
    /// covers the alignment padding before the raw data (`pad0`) plus 16 bytes
    /// of trailing padding (`pad1 = 16 - pad0`), and the recv-list descriptors
    /// follow it (flags `2` for a single entry -- C# writes one `recvListAddr`
    /// word on every response). TIPC kinds place the raw data directly after
    /// the headers with no recv-list.
    ///
    /// [`parse`]: Self::parse
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn encode(&self) -> Vec<u8> {
        let has_special = self.send_pid.is_some()
            || !self.copy_handles.is_empty()
            || !self.move_handles.is_empty();
        let cmif = raw_data_is_16_byte_aligned(self.kind);

        // Header + special section + descriptor lengths decide the raw-data
        // alignment padding (C# `GetPadSize16(cmdPtr + 8 + handleData + ...)`;
        // the message buffer itself is 16-byte aligned).
        let special_len = if has_special {
            4 + if self.send_pid.is_some() { 8 } else { 0 }
                + WORD * (self.copy_handles.len() + self.move_handles.len())
        } else {
            0
        };
        let descriptors_end = 8
            + special_len
            + 8 * self.send_statics.len()
            + 12 * (self.send_buffers.len() + self.recv_buffers.len() + self.exch_buffers.len());
        let raw_aligned = self.raw_data.len().next_multiple_of(WORD);
        let (pad0, pad1) = if cmif {
            let pad0 = descriptors_end.next_multiple_of(RAW_ALIGN) - descriptors_end;
            (pad0, RAW_ALIGN - pad0)
        } else {
            (0, 0)
        };
        let raw_words = (raw_aligned + pad0 + pad1) / WORD;
        // C# always declares one recv-list entry on CMIF messages (flags 2).
        let recv_list_count = if cmif { self.recv_list.len().max(1) } else { 0 };
        let recv_list_flags = match recv_list_count {
            0 => 0,
            1 => 2,
            n => n as u32 + 2,
        };

        let word0 = u32::from(self.kind)
            | ((self.send_statics.len() as u32 & 0xF) << 16)
            | ((self.send_buffers.len() as u32 & 0xF) << 20)
            | ((self.recv_buffers.len() as u32 & 0xF) << 24)
            | ((self.exch_buffers.len() as u32 & 0xF) << 28);
        let word1 = (raw_words as u32 & 0x3FF)
            | ((recv_list_flags & 0xF) << 10)
            | (u32::from(has_special) << 31);

        let mut out =
            Vec::with_capacity(descriptors_end + raw_words * WORD + recv_list_count * 2 * WORD);
        let push_u32 = |v: u32, out: &mut Vec<u8>| out.extend_from_slice(&v.to_le_bytes());
        push_u32(word0, &mut out);
        push_u32(word1, &mut out);

        if has_special {
            let special = u32::from(self.send_pid.is_some())
                | ((self.copy_handles.len() as u32 & 0xF) << 1)
                | ((self.move_handles.len() as u32 & 0xF) << 5);
            push_u32(special, &mut out);
            if let Some(pid) = self.send_pid {
                push_u32(pid as u32, &mut out);
                push_u32((pid >> 32) as u32, &mut out);
            }
            for &h in &self.copy_handles {
                push_u32(h, &mut out);
            }
            for &h in &self.move_handles {
                push_u32(h, &mut out);
            }
        }

        for d in &self.send_statics {
            for w in d.encode() {
                push_u32(w, &mut out);
            }
        }
        for d in self
            .send_buffers
            .iter()
            .chain(&self.recv_buffers)
            .chain(&self.exch_buffers)
        {
            for w in d.encode() {
                push_u32(w, &mut out);
            }
        }

        out.resize(out.len() + pad0, 0);
        out.extend_from_slice(&self.raw_data);
        out.resize(out.len() + (raw_aligned - self.raw_data.len()) + pad1, 0);
        for i in 0..recv_list_count {
            let packed = self
                .recv_list
                .get(i)
                .map_or(0, |d| d.address | (d.size << 48));
            out.extend_from_slice(&packed.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{HipcBufferDescriptor, HipcMessage, HipcRecvListDescriptor, HipcStaticDescriptor};

    #[test]
    fn buffer_descriptor_round_trips_high_bits() {
        let d = HipcBufferDescriptor {
            address: 0x37_8000_1000,
            size: 0xF_0000_2000,
            mode: 1,
        };
        let [w0, w1, w2] = d.encode();
        assert_eq!(HipcBufferDescriptor::decode(w0, w1, w2), d);
    }

    #[test]
    fn static_descriptor_round_trips() {
        let d = HipcStaticDescriptor {
            address: 0x5_1234_5000,
            size: 0xABCD,
            index: 3,
        };
        let [w0, w1] = d.encode();
        assert_eq!(HipcStaticDescriptor::decode(w0, w1), d);
    }

    #[test]
    fn message_round_trips() {
        let msg = HipcMessage {
            kind: 4,
            send_statics: vec![HipcStaticDescriptor {
                address: 0x8000_0000,
                size: 0x40,
                index: 0,
            }],
            send_buffers: vec![HipcBufferDescriptor {
                address: 0x8001_0000,
                size: 0x100,
                mode: 0,
            }],
            recv_buffers: vec![],
            recv_list: vec![],
            exch_buffers: vec![],
            send_pid: Some(0x1234),
            copy_handles: vec![0xAAAA],
            move_handles: vec![0xBBBB, 0xCCCC],
            raw_data: super::super::cmif::build_request(0x2A, &[1, 2, 3, 4, 5, 6, 7, 8]),
            send_data: vec![],
        };
        let bytes = msg.encode();
        // Raw data must be 16-byte aligned within the packet. The declared raw
        // size covers the trailing padding (C# `GetStream`'s `pad1`), so the
        // parsed raw data is the original plus trailing zeros, and every CMIF
        // message carries at least a placeholder recv-list entry.
        let parsed = HipcMessage::parse(&bytes).expect("parse");
        assert_eq!(&parsed.raw_data[..msg.raw_data.len()], &msg.raw_data[..]);
        assert!(
            parsed.raw_data[msg.raw_data.len()..]
                .iter()
                .all(|&b| b == 0)
        );
        assert_eq!(
            parsed.recv_list,
            vec![HipcRecvListDescriptor {
                address: 0,
                size: 0
            }]
        );
        assert_eq!(
            HipcMessage {
                raw_data: msg.raw_data.clone(),
                recv_list: msg.recv_list.clone(),
                ..parsed
            },
            msg,
            "all other fields round-trip"
        );
    }

    #[test]
    fn packet_has_handles_matches_a_full_parse() {
        let packet = |send_pid, copy_handles: &[u32], move_handles: &[u32]| {
            HipcMessage {
                kind: 4,
                send_pid,
                copy_handles: copy_handles.to_vec(),
                move_handles: move_handles.to_vec(),
                raw_data: super::super::cmif::build_response(0, &[]),
                ..HipcMessage::default()
            }
            .encode()
        };
        assert!(!HipcMessage::packet_has_handles(&packet(None, &[], &[])));
        assert!(!HipcMessage::packet_has_handles(&packet(Some(7), &[], &[])));
        assert!(HipcMessage::packet_has_handles(&packet(None, &[1], &[])));
        assert!(HipcMessage::packet_has_handles(&packet(Some(7), &[], &[2])));
        assert!(!HipcMessage::packet_has_handles(&[]));
    }

    #[test]
    fn minimal_request_round_trips() {
        let msg = HipcMessage {
            kind: 4,
            raw_data: super::super::cmif::build_request(1, &[]),
            ..HipcMessage::default()
        };
        let bytes = msg.encode();
        let parsed = HipcMessage::parse(&bytes).unwrap();
        assert_eq!(&parsed.raw_data[..msg.raw_data.len()], &msg.raw_data[..]);
        assert!(
            parsed.raw_data[msg.raw_data.len()..]
                .iter()
                .all(|&b| b == 0)
        );
    }

    /// A CMIF message (type 4) 16-byte-aligns its raw data within the packet, so
    /// after the 8-byte header the data starts at offset 16 (8 bytes of padding).
    #[test]
    fn cmif_raw_data_is_16_byte_aligned() {
        let msg = HipcMessage {
            kind: 4,
            raw_data: vec![0xDE, 0xAD, 0xBE, 0xEF],
            ..HipcMessage::default()
        };
        let bytes = msg.encode();
        assert_eq!(
            &bytes[16..20],
            &[0xDE, 0xAD, 0xBE, 0xEF],
            "CMIF data at offset 16"
        );
        let parsed = HipcMessage::parse(&bytes).unwrap();
        assert_eq!(&parsed.raw_data[..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(parsed.raw_data[4..].iter().all(|&b| b == 0));
    }

    /// A TIPC message (type >= 16 command, or the type-0 reply) places its raw
    /// data directly after the 8-byte header -- at offset 8, *not* 16-byte aligned.
    /// This is the modern `sm:` transport; mis-aligning it (the CMIF rule) makes a
    /// `GetServiceHandle` read the service name as zero. Regression for M14.3m.
    #[test]
    fn tipc_raw_data_follows_the_header_without_16_byte_alignment() {
        // A TIPC GetServiceHandle (type 17) carrying the 8-byte service name.
        let name = *b"lm\0\0\0\0\0\0";
        let msg = HipcMessage {
            kind: 17,
            raw_data: name.to_vec(),
            ..HipcMessage::default()
        };
        let bytes = msg.encode();
        assert_eq!(
            &bytes[8..16],
            &name,
            "TIPC data immediately follows the header"
        );
        assert_eq!(HipcMessage::parse(&bytes).unwrap(), msg);

        // The type-0 TIPC reply is likewise unaligned.
        let reply = HipcMessage {
            kind: 0,
            raw_data: vec![0, 0, 0, 0],
            ..HipcMessage::default()
        };
        let reply_bytes = reply.encode();
        assert_eq!(
            &reply_bytes[8..12],
            &[0, 0, 0, 0],
            "TIPC reply data at offset 8"
        );
        assert_eq!(HipcMessage::parse(&reply_bytes).unwrap(), reply);
    }

    /// `in_buffer` mirrors C# `GetBufferType0x21`: an auto-select input buffer that
    /// travels by pointer arrives as an `X` (send-static) descriptor with a zero
    /// `A` placeholder, so the pointer descriptor must win. With no pointer it
    /// falls back to the `A` map-alias descriptor.
    #[test]
    fn in_buffer_prefers_pointer_over_map_alias() {
        let msg = HipcMessage {
            send_statics: vec![HipcStaticDescriptor {
                address: 0x9000,
                size: 0x20,
                index: 0,
            }],
            send_buffers: vec![HipcBufferDescriptor {
                address: 0,
                size: 0,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_eq!(msg.in_buffer_count(), 1);
        assert_eq!(
            msg.in_buffer(0),
            Some((0x9000, 0x20)),
            "pointer descriptor wins"
        );

        // No pointer descriptor: fall back to the map-alias `A` buffer.
        let map_only = HipcMessage {
            send_buffers: vec![HipcBufferDescriptor {
                address: 0x1000,
                size: 0x40,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_eq!(map_only.in_buffer(0), Some((0x1000, 0x40)));
    }

    /// `out_buffer` mirrors C# `GetBufferType0x22`: an auto-select output buffer
    /// that travels by pointer arrives as a `C` recv-list descriptor with a zero
    /// `B` placeholder, so the recv-list descriptor must win. With no recv-list it
    /// falls back to the `B` map-alias descriptor.
    #[test]
    fn out_buffer_prefers_recv_list_over_map_alias() {
        let msg = HipcMessage {
            recv_list: vec![HipcRecvListDescriptor {
                address: 0x5000,
                size: 0x18,
            }],
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0,
                size: 0,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_eq!(msg.out_buffer_count(), 1);
        assert_eq!(
            msg.out_buffer(0),
            Some((0x5000, 0x18)),
            "recv-list descriptor wins"
        );

        // No recv-list: fall back to the map-alias `B` buffer.
        let map_only = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x2000,
                size: 0x80,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_eq!(map_only.out_buffer(0), Some((0x2000, 0x80)));
    }

    /// `parse` reads the `C` receive-list descriptors that sit after the raw-data
    /// section. The count comes from `(word1 >> 10) & 0xF` via C#'s `flags - 2`
    /// rule (`3` -> one descriptor), and each descriptor is a packed `u64` (low 48
    /// bits address, high 16 size). This is the path the `nvdrv` auto-select ioctl
    /// output buffer travels.
    #[test]
    fn parse_reads_recv_list_descriptors() {
        let mut packet = vec![0u8; 24];
        // word0: kind 4 (CMIF), no X/A/B/W descriptors.
        packet[0..4].copy_from_slice(&0x0000_0004u32.to_le_bytes());
        // word1: raw_words = 2, recv-list flags = 3 (-> one recv-list descriptor).
        packet[4..8].copy_from_slice(&(2u32 | (3u32 << 10)).to_le_bytes());
        // Recv-list descriptor at end-of-buffers (8) + raw_words*4 (8) = offset 16:
        // address 0x5000, size 0x18.
        let descriptor_word = (0x18u64 << 48) | 0x5000;
        packet[16..24].copy_from_slice(&descriptor_word.to_le_bytes());

        let msg = HipcMessage::parse(&packet).expect("parse");
        assert_eq!(msg.recv_list.len(), 1, "one recv-list descriptor parsed");
        assert_eq!(
            msg.recv_list[0],
            HipcRecvListDescriptor {
                address: 0x5000,
                size: 0x18
            }
        );
        assert_eq!(msg.out_buffer(0), Some((0x5000, 0x18)));
    }
}
