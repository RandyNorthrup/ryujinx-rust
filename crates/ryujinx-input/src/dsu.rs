// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pure-Rust Cemuhook / DSU (`DualShock` UDP) v1001 motion sensor client.
//!
//! Connects over UDP to any standard Cemuhook DSU server (`DS4Windows`,
//! `BetterJoy`, `SteamDeckGyroDSU`, JoyCon-Driver, Android `MotionSource`) and
//! streams 6-axis accelerometer + gyroscope samples into Switch HID six-axis
//! shared memory.

#![deny(unsafe_code)]

use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// Cemuhook client -> server packet magic (`"DSUC"`).
const DSUC_MAGIC: [u8; 4] = *b"DSUC";
/// Cemuhook server -> client packet magic (`"DSUS"`).
const DSUS_MAGIC: [u8; 4] = *b"DSUS";
/// Cemuhook protocol version (`1001`).
const DSU_VERSION: u16 = 1001;
/// Message type: request live pad/motion data.
const MSG_PAD_DATA: u32 = 0x0010_0002;
/// Header size in bytes (magic 4 + version 2 + len 2 + crc32 4 + `client_id` 4).
const HEADER_LEN: usize = 16;
/// Minimum `MSG_PAD_DATA` response packet length containing accel + gyro.
const PAD_DATA_MIN_LEN: usize = 72;
/// How often to re-register with the DSU server so it keeps streaming.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(1);

/// One 6-axis motion sample received from a DSU / Cemuhook server.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DsuMotionSample {
    /// Linear acceleration `(x, y, z)` in standard gravity (`g`).
    pub acceleration: [f32; 3],
    /// Angular velocity `(pitch, yaw, roll)` in degrees/second.
    pub angular_velocity: [f32; 3],
    /// Server microsecond timestamp of this sample.
    pub timestamp_us: u64,
    /// `true` when the remote DSU slot reports a connected controller.
    pub connected: bool,
}

/// Computes standard IEEE 802.3 CRC-32 (polynomial `0xEDB88320`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Builds a 28-byte Cemuhook `MSG_PAD_DATA` subscription packet requesting
/// motion/pad updates for controller `slot` (`0..=3`), or all slots when
/// `all_slots` is `true` (`flags = 0`).
#[must_use]
pub fn build_pad_data_request(client_id: u32, slot: u8) -> [u8; 28] {
    build_pad_data_request_inner(client_id, 1, slot & 0x3)
}

/// Builds a 28-byte Cemuhook `MSG_PAD_DATA` subscription packet requesting
/// motion/pad updates for ALL 4 controller slots (`flags = 0`).
#[must_use]
pub fn build_pad_data_request_all(client_id: u32) -> [u8; 28] {
    build_pad_data_request_inner(client_id, 0, 0)
}

fn build_pad_data_request_inner(client_id: u32, flags: u8, slot: u8) -> [u8; 28] {
    let mut pkt = [0u8; 28];
    pkt[0..4].copy_from_slice(&DSUC_MAGIC);
    pkt[4..6].copy_from_slice(&DSU_VERSION.to_le_bytes());
    // Payload length excludes the 16-byte header: 4 (msg_type) + 1 (flags) + 1 (slot) + 6 (mac) = 12.
    pkt[6..8].copy_from_slice(&12u16.to_le_bytes());
    // CRC32 placeholder at [8..12] stays 0 while hashing.
    pkt[12..16].copy_from_slice(&client_id.to_le_bytes());
    pkt[16..20].copy_from_slice(&MSG_PAD_DATA.to_le_bytes());
    pkt[20] = flags;
    pkt[21] = slot;
    // [22..28] = zero MAC address (unused when flag == 0 or 1).
    let crc = crc32_ieee(&pkt);
    pkt[8..12].copy_from_slice(&crc.to_le_bytes());
    pkt
}

/// Validates and parses a Cemuhook `MSG_PAD_DATA` (`DSUS`) response packet,
/// returning `(slot, DsuMotionSample)` when valid.
#[must_use]
pub fn parse_pad_data_response(packet: &[u8]) -> Option<(u8, DsuMotionSample)> {
    if packet.len() < PAD_DATA_MIN_LEN || packet[0..4] != DSUS_MAGIC {
        return None;
    }
    let version = u16::from_le_bytes([packet[4], packet[5]]);
    if version != DSU_VERSION {
        return None;
    }
    let payload_len = usize::from(u16::from_le_bytes([packet[6], packet[7]]));
    let total_len = HEADER_LEN.checked_add(payload_len)?;
    if total_len > packet.len() || total_len < PAD_DATA_MIN_LEN {
        return None;
    }

    // Verify IEEE CRC-32 with bytes [8..12] zeroed.
    let expected_crc = u32::from_le_bytes([packet[8], packet[9], packet[10], packet[11]]);
    let mut verify_buf = packet[..total_len].to_vec();
    verify_buf[8..12].fill(0);
    if crc32_ieee(&verify_buf) != expected_crc {
        return None;
    }

    let msg_type = u32::from_le_bytes([packet[16], packet[17], packet[18], packet[19]]);
    if msg_type != MSG_PAD_DATA {
        return None;
    }

    let slot = packet[20];
    let slot_state = packet[21]; // 0 = disconnected, 1 = reserved, 2 = connected
    let connected = slot_state == 2;
    let timestamp_us = u64::from_le_bytes(packet[40..48].try_into().ok()?);

    let read_f32 = |off: usize| -> f32 {
        f32::from_le_bytes([
            packet[off],
            packet[off + 1],
            packet[off + 2],
            packet[off + 3],
        ])
    };
    let accel_x = read_f32(48);
    let accel_y = read_f32(52);
    let accel_z = read_f32(56);
    let gyro_pitch = read_f32(60);
    let gyro_yaw = read_f32(64);
    let gyro_roll = read_f32(68);

    // Map Cemuhook right-handed coordinates `(X=right, Y=up, Z=back)` to Switch
    // Pro Controller HID axes `(X=right/pitch, Y=forward/roll = -Z, Z=up/yaw = Y)`.
    let sample = DsuMotionSample {
        acceleration: [accel_x, -accel_z, accel_y],
        angular_velocity: [gyro_pitch, -gyro_roll, gyro_yaw],
        timestamp_us,
        connected,
    };
    Some((slot, sample))
}

/// Live background UDP client streaming motion samples from a Cemuhook / DSU
/// server (`127.0.0.1:26760` by default).
#[derive(Debug)]
pub struct DsuMotionClient {
    samples: Arc<Mutex<[Option<DsuMotionSample>; 4]>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl DsuMotionClient {
    /// Connects a UDP socket to `host:port` and spawns the background DSU
    /// receiver thread for `slot` (`0..=3`).
    ///
    /// # Errors
    ///
    /// Returns an error if `host:port` cannot be resolved or a local UDP socket
    /// cannot be bound.
    pub fn start(host: &str, port: u16, slot: u8) -> std::io::Result<Self> {
        let target: SocketAddr = (host, port).to_socket_addrs()?.next().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::AddrNotAvailable, "no DSU addr")
        })?;
        let bind_addr = if target.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        let socket = UdpSocket::bind(bind_addr)?;
        socket.set_read_timeout(Some(Duration::from_millis(50)))?;
        socket.connect(target)?;

        let samples = Arc::new(Mutex::new([None; 4]));
        let stop = Arc::new(AtomicBool::new(false));
        let bg_samples = Arc::clone(&samples);
        let bg_stop = Arc::clone(&stop);
        let client_id = std::process::id() ^ 0x5259_554A;
        let req_slot = slot & 0x3;

        let thread = std::thread::Builder::new()
            .name("Ryujinx.DsuClient".to_owned())
            .spawn(move || {
                // Subscribe to all 4 slots (flags=0) AND explicitly request `req_slot`
                // so servers that only support single-slot registration still stream.
                let req_all = build_pad_data_request_all(client_id);
                let req = build_pad_data_request(client_id, req_slot);
                let _ = socket.send(&req);
                let _ = socket.send(&req_all);
                let mut last_keepalive = Instant::now();
                let mut buf = [0u8; 256];
                while !bg_stop.load(Ordering::Acquire) {
                    if last_keepalive.elapsed() >= KEEPALIVE_INTERVAL {
                        let _ = socket.send(&req);
                        let _ = socket.send(&req_all);
                        last_keepalive = Instant::now();
                    }
                    match socket.recv(&mut buf) {
                        Ok(n) if n >= PAD_DATA_MIN_LEN => {
                            if let Some((rx_slot, sample)) = parse_pad_data_response(&buf[..n]) {
                                let idx = usize::from(rx_slot);
                                if idx < 4 {
                                    bg_samples.lock()[idx] = Some(sample);
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) => {}
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            })?;

        Ok(Self {
            samples,
            stop,
            thread: Some(thread),
        })
    }

    /// Returns the most recent motion sample received for DSU controller `slot`
    /// (`0..=3`), if connected.
    #[must_use]
    pub fn latest_sample(&self, slot: u8) -> Option<DsuMotionSample> {
        let idx = usize::from(slot & 0x3);
        self.samples.lock()[idx].filter(|s| s.connected)
    }
}

impl Drop for DsuMotionClient {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::UdpSocket;
    use std::time::{Duration, Instant};

    use super::{
        DSU_VERSION, DSUS_MAGIC, DsuMotionClient, MSG_PAD_DATA, build_pad_data_request, crc32_ieee,
        parse_pad_data_response,
    };

    fn make_mock_dsus_packet(slot: u8, accel: [f32; 3], gyro: [f32; 3]) -> Vec<u8> {
        let mut pkt = vec![0u8; 100];
        pkt[0..4].copy_from_slice(&DSUS_MAGIC);
        pkt[4..6].copy_from_slice(&DSU_VERSION.to_le_bytes());
        pkt[6..8].copy_from_slice(&84u16.to_le_bytes()); // 100 - 16
        pkt[12..16].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        pkt[16..20].copy_from_slice(&MSG_PAD_DATA.to_le_bytes());
        pkt[20] = slot;
        pkt[21] = 2; // Connected
        pkt[40..48].copy_from_slice(&123_456u64.to_le_bytes());
        for (i, v) in accel.iter().enumerate() {
            pkt[48 + i * 4..52 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in gyro.iter().enumerate() {
            pkt[60 + i * 4..64 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let crc = crc32_ieee(&pkt);
        pkt[8..12].copy_from_slice(&crc.to_le_bytes());
        pkt
    }

    #[test]
    fn crc32_and_packet_parse_round_trip() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let req = build_pad_data_request(0xAABB_CCDD, 2);
        assert_eq!(&req[0..4], b"DSUC");
        assert_eq!(req[21], 2);

        let mut resp = make_mock_dsus_packet(1, [0.1, 0.2, -1.0], [15.0, -30.0, 5.0]);
        let (slot, sample) = parse_pad_data_response(&resp).expect("valid dsus packet");
        assert_eq!(slot, 1);
        assert!(sample.connected);
        assert_eq!(sample.timestamp_us, 123_456);
        assert!((sample.acceleration[0] - 0.1).abs() < 1e-5);
        assert!((sample.acceleration[1] - 1.0).abs() < 1e-5);
        assert!((sample.acceleration[2] - 0.2).abs() < 1e-5);
        // Pitch -> X, -Roll -> Y, Yaw -> Z (Switch HID axis convention).
        assert!((sample.angular_velocity[0] - 15.0).abs() < 1e-5);
        assert!((sample.angular_velocity[1] - (-5.0)).abs() < 1e-5);
        assert!((sample.angular_velocity[2] - (-30.0)).abs() < 1e-5);

        // Corrupting a byte must fail CRC validation.
        resp[50] ^= 0xFF;
        assert!(parse_pad_data_response(&resp).is_none());
    }

    #[test]
    fn loopback_dsu_client_receives_motion_samples() {
        let server = UdpSocket::bind("127.0.0.1:0").expect("bind mock DSU server");
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let port = server.local_addr().unwrap().port();

        let client = DsuMotionClient::start("127.0.0.1", port, 0).expect("start DSU client");

        // Receive subscription request and reply with a valid DSUS packet.
        let mut rx = [0u8; 64];
        let (len, peer) = server.recv_from(&mut rx).expect("receive DSUC request");
        assert_eq!(len, 28);
        assert_eq!(&rx[0..4], b"DSUC");

        let reply = make_mock_dsus_packet(0, [0.0, 0.0, -1.0], [45.0, -12.5, 3.0]);
        server.send_to(&reply, peer).expect("send DSUS reply");

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut got = None;
        while Instant::now() < deadline {
            if let Some(s) = client.latest_sample(0) {
                got = Some(s);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let sample = got.expect("expected live motion sample from mock DSU server");
        assert!((sample.angular_velocity[0] - 45.0).abs() < 1e-4);
        assert!((sample.angular_velocity[1] - (-3.0)).abs() < 1e-4);
        assert!((sample.angular_velocity[2] - (-12.5)).abs() < 1e-4);
        drop(client);
    }
}
