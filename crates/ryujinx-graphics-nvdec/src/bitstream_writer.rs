// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! An MSB-first H.264 RBSP bit writer with Exp-Golomb coding. Port of C#
//! `Ryujinx.Graphics.Nvdec.FFmpeg.H264.H264BitStreamWriter`.
//!
//! Used to reconstruct SPS/PPS NAL units (see [`crate::sps_pps`]) for NVDEC's
//! header-less slices. Bits are accumulated MSB-first into a one-byte buffer and
//! flushed byte-by-byte; [`H264BitStreamWriter::end`] writes the RBSP stop bit
//! and byte-aligns.

/// Bits per buffered byte.
const BUFFER_SIZE: u32 = 8;

/// An MSB-first bit writer producing a byte stream.
pub struct H264BitStreamWriter {
    data: Vec<u8>,
    /// The current partial byte (only the low [`BUFFER_SIZE`] bits are used).
    buffer: u64,
    /// Number of bits filled in [`Self::buffer`] (`0..=BUFFER_SIZE`).
    buffer_pos: u32,
}

impl H264BitStreamWriter {
    /// Creates a writer that replaces the contents of `data`.
    pub fn new(mut data: Vec<u8>) -> Self {
        data.clear();
        Self {
            data,
            buffer: 0,
            buffer_pos: 0,
        }
    }

    /// Writes a single bit.
    pub fn write_bit(&mut self, value: bool) {
        self.write_bits(u64::from(value), 1);
    }

    /// Writes the low `value_size` bits of `value`, MSB-first.
    fn write_bits(&mut self, value: u64, value_size: u32) {
        let mut value_pos = 0;
        let mut remaining = value_size;

        while remaining > 0 {
            let free = self.free_buffer_bits();
            let copy_size = remaining.min(free);

            let mask = (1u64 << copy_size) - 1;
            let src_shift = (value_size - value_pos) - copy_size;
            let dst_shift = (BUFFER_SIZE - self.buffer_pos) - copy_size;

            self.buffer |= ((value >> src_shift) & mask) << dst_shift;

            value_pos += copy_size;
            self.buffer_pos += copy_size;
            remaining -= copy_size;
        }
    }

    /// Writes `value` as an unsigned value in `value_size` bits (`u(n)`).
    pub fn write_u(&mut self, value: u32, value_size: u32) {
        self.write_bits(u64::from(value), value_size);
    }

    /// Writes `value` as an unsigned Exp-Golomb code (`ue(v)`).
    pub fn write_ue(&mut self, value: u32) {
        self.write_exp_golomb(u64::from(value));
    }

    /// Writes `value` as a signed Exp-Golomb code (`se(v)`).
    pub fn write_se(&mut self, value: i32) {
        let sign = u64::from(value > 0);
        self.write_exp_golomb((u64::from(value.unsigned_abs()) << 1) - sign);
    }

    /// Writes the Exp-Golomb code for `code_num`: `code_num + 1` preceded by one
    /// zero per bit after its leading one. 64-bit, because both the `+ 1` and a
    /// signed value's code number can exceed `u32::MAX`.
    fn write_exp_golomb(&mut self, code_num: u64) {
        let code = code_num + 1;
        let size = u64::BITS - code.leading_zeros();
        self.write_bits(0, size - 1);
        self.write_bits(code, size);
    }

    /// Writes the RBSP stop bit (`1`) and byte-aligns.
    pub fn end(&mut self) {
        self.write_bit(true);
        self.flush();
    }

    /// Consumes the writer, returning the written bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    /// Free bits in the current byte, flushing a full byte first.
    fn free_buffer_bits(&mut self) -> u32 {
        if self.buffer_pos == BUFFER_SIZE {
            self.flush();
        }
        BUFFER_SIZE - self.buffer_pos
    }

    /// Flushes the current partial byte (left-aligned) if any bits are pending.
    fn flush(&mut self) {
        if self.buffer_pos != 0 {
            // `buffer` only ever holds the low 8 bits, so this never truncates.
            self.data
                .push(u8::try_from(self.buffer).expect("byte buffer holds <= 8 bits"));
            self.buffer = 0;
            self.buffer_pos = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::H264BitStreamWriter;

    /// Reads `bits` MSB-first from `data` starting at bit `pos`, advancing `pos`.
    fn read_bits(data: &[u8], pos: &mut usize, bits: usize) -> u64 {
        let mut value = 0u64;
        for _ in 0..bits {
            let byte = data[*pos / 8];
            let bit = (byte >> (7 - (*pos % 8))) & 1;
            value = (value << 1) | u64::from(bit);
            *pos += 1;
        }
        value
    }

    /// Reads an unsigned Exp-Golomb code, advancing `pos`.
    fn read_ue(data: &[u8], pos: &mut usize) -> u64 {
        let mut zeros = 0;
        while read_bits(data, pos, 1) == 0 {
            zeros += 1;
        }
        if zeros == 0 {
            return 0;
        }
        (1u64 << zeros) - 1 + read_bits(data, pos, zeros)
    }

    /// Reads a signed Exp-Golomb code, advancing `pos`.
    fn read_se(data: &[u8], pos: &mut usize) -> i64 {
        let code = read_ue(data, pos);
        let magnitude = i64::try_from(code.div_ceil(2)).unwrap();
        if code % 2 == 0 { -magnitude } else { magnitude }
    }

    #[test]
    fn write_bits_is_msb_first_and_byte_aligned() {
        let mut w = H264BitStreamWriter::new(Vec::new());
        // 0b101 then 0b01101 fills exactly one byte: 1010_1101 = 0xAD.
        w.write_bits(0b101, 3);
        w.write_bits(0b01101, 5);
        w.flush();
        assert_eq!(w.into_bytes(), [0xAD]);
    }

    #[test]
    fn writes_a_nal_start_code_and_header() {
        // 00 00 01 then an SPS NAL header byte (0x67: forbidden 0, ref_idc 3, type 7).
        let mut w = H264BitStreamWriter::new(Vec::new());
        w.write_u(1, 24);
        w.write_u(0, 1);
        w.write_u(3, 2);
        w.write_u(7, 5);
        w.write_bit(true); // force the header byte to flush
        w.flush();
        assert_eq!(w.into_bytes()[..4], [0x00, 0x00, 0x01, 0x67]);
    }

    #[test]
    fn exp_golomb_round_trips() {
        let unsigned = [0u32, 1, 2, 3, 16, 255, 1000, u32::MAX - 1, u32::MAX];
        let signed = [0i32, 1, -1, 3, -3, -26, 127, i32::MAX, i32::MIN];

        let mut w = H264BitStreamWriter::new(Vec::new());
        for &v in &unsigned {
            w.write_ue(v);
        }
        for &v in &signed {
            w.write_se(v);
        }
        w.end();
        let data = w.into_bytes();

        let mut pos = 0;
        for &v in &unsigned {
            assert_eq!(read_ue(&data, &mut pos), u64::from(v), "ue({v})");
        }
        for &v in &signed {
            assert_eq!(read_se(&data, &mut pos), i64::from(v), "se({v})");
        }
    }

    #[test]
    fn largest_unsigned_code_is_32_zeros_then_33_bits() {
        let mut w = H264BitStreamWriter::new(Vec::new());
        w.write_ue(u32::MAX);
        w.end();
        // 32 zeros, a one, 32 zeros (`2^32`), then the stop bit.
        assert_eq!(w.into_bytes(), [0, 0, 0, 0, 0x80, 0, 0, 0, 0x40]);
    }
}
