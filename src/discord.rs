// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Non-blocking pure-Rust Discord Rich Presence IPC client (Discord IPC v1).
//!
//! Connects lazily on a background thread to the local Discord IPC endpoint
//! (`\\.\pipe\discord-ipc-0..9` on Windows, `$XDG_RUNTIME_DIR/discord-ipc-0..9`
//! on Unix), publishes live playing status (`"Playing <Title>"`,
//! `"Vulkan • <ResScale> • <Docked/Handheld>"`, session start timestamp), and
//! clears presence cleanly on [`Drop`]. Silently no-ops if Discord is not running.

#![deny(unsafe_code)]

use std::io::{Read, Write};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

/// Official Ryujinx Discord Rich Presence Application ID.
const DISCORD_APP_ID: &str = "1017987181202849802";
const OP_HANDSHAKE: u32 = 0;
const OP_FRAME: u32 = 1;
const OP_CLOSE: u32 = 2;

/// Encodes one Discord IPC v1 binary frame (`[opcode: u32 LE][len: u32 LE][utf8 json]`).
#[must_use]
pub fn encode_ipc_frame(opcode: u32, payload: &str) -> Vec<u8> {
    let bytes = payload.as_bytes();
    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(8 + bytes.len());
    out.extend_from_slice(&opcode.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

/// Builds the Discord IPC v1 handshake payload.
#[must_use]
pub fn build_handshake_payload(client_id: &str) -> String {
    serde_json::json!({
        "v": 1,
        "client_id": client_id,
    })
    .to_string()
}

/// Builds a `SET_ACTIVITY` JSON payload for an active emulated game.
#[must_use]
pub fn build_activity_payload(
    pid: u32,
    title_name: &str,
    backend: &str,
    res_scale: f32,
    docked: bool,
    start_epoch_secs: u64,
) -> String {
    let scale_str = if res_scale.fract().abs() < 0.01 {
        format!("{res_scale:.0}x")
    } else {
        format!("{res_scale:.2}x")
    };
    let mode = if docked { "Docked" } else { "Handheld" };
    let state = format!("{backend} | {scale_str} | {mode}");
    serde_json::json!({
        "cmd": "SET_ACTIVITY",
        "args": {
            "pid": pid,
            "activity": {
                "details": format!("Playing {title_name}"),
                "state": state,
                "timestamps": {
                    "start": start_epoch_secs,
                },
                "assets": {
                    "large_image": "ryujinx",
                    "large_text": "Ryujinx (Rust Edition)",
                }
            }
        },
        "nonce": format!("ryu-{pid}-{start_epoch_secs}"),
    })
    .to_string()
}

/// Builds a `SET_ACTIVITY` payload with `activity: null` to clear presence on exit.
#[must_use]
pub fn build_clear_payload(pid: u32) -> String {
    serde_json::json!({
        "cmd": "SET_ACTIVITY",
        "args": {
            "pid": pid,
            "activity": serde_json::Value::Null,
        },
        "nonce": format!("ryu-clear-{pid}"),
    })
    .to_string()
}

/// RAII guard maintaining Discord Rich Presence for a live game session.
pub struct DiscordRpcGuard {
    shutdown_tx: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl DiscordRpcGuard {
    /// Starts Discord Rich Presence on a non-blocking background thread when
    /// `enabled == true`. Immediately returns an inert guard when `enabled == false`.
    #[must_use]
    pub fn start(
        enabled: bool,
        title_name: String,
        backend: String,
        res_scale: f32,
        docked: bool,
    ) -> Self {
        if !enabled {
            return Self {
                shutdown_tx: None,
                thread: None,
            };
        }
        let (tx, rx) = mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("Ryujinx.DiscordRpc".to_owned())
            .spawn(move || {
                run_discord_rpc(&rx, &title_name, &backend, res_scale, docked);
            })
            .ok();
        Self {
            shutdown_tx: Some(tx),
            thread,
        }
    }
}

impl Drop for DiscordRpcGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn run_discord_rpc(
    shutdown_rx: &mpsc::Receiver<()>,
    title_name: &str,
    backend: &str,
    res_scale: f32,
    docked: bool,
) {
    let Some(mut pipe) = open_discord_ipc() else {
        tracing::debug!("Discord IPC not running; Rich Presence inactive");
        return;
    };
    let pid = std::process::id();
    let start_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let hs = encode_ipc_frame(OP_HANDSHAKE, &build_handshake_payload(DISCORD_APP_ID));
    if pipe.write_all(&hs).is_err() {
        return;
    }
    let _ = drain_one_response(&mut pipe);

    let act = encode_ipc_frame(
        OP_FRAME,
        &build_activity_payload(pid, title_name, backend, res_scale, docked, start_ts),
    );
    if pipe.write_all(&act).is_err() {
        return;
    }
    let _ = drain_one_response(&mut pipe);
    tracing::info!(title = %title_name, "published Discord Rich Presence");

    // Wait cleanly until the game session drops the guard.
    let _ = shutdown_rx.recv();

    let clear = encode_ipc_frame(OP_FRAME, &build_clear_payload(pid));
    let _ = pipe.write_all(&clear);
    let close = encode_ipc_frame(OP_CLOSE, "{}");
    let _ = pipe.write_all(&close);
}

fn drain_one_response(stream: &mut impl Read) -> std::io::Result<()> {
    let mut header = [0u8; 8];
    stream.read_exact(&mut header)?;
    let len = usize::try_from(u32::from_le_bytes([
        header[4], header[5], header[6], header[7],
    ]))
    .unwrap_or(0)
    .min(65_536);
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body)?;
    Ok(())
}

#[cfg(windows)]
fn open_discord_ipc() -> Option<std::fs::File> {
    for idx in 0..10 {
        let path = format!(r"\\.\pipe\discord-ipc-{idx}");
        if let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        {
            return Some(file);
        }
    }
    None
}

#[cfg(unix)]
fn open_discord_ipc() -> Option<std::os::unix::net::UnixStream> {
    let base = std::env::var("XDG_RUNTIME_DIR")
        .or_else(|_| std::env::var("TMPDIR"))
        .unwrap_or_else(|_| "/tmp".to_owned());
    for idx in 0..10 {
        let path = format!("{base}/discord-ipc-{idx}");
        if let Ok(stream) = std::os::unix::net::UnixStream::connect(&path) {
            return Some(stream);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        OP_FRAME, OP_HANDSHAKE, build_activity_payload, build_clear_payload,
        build_handshake_payload, encode_ipc_frame,
    };

    #[test]
    fn encodes_valid_discord_ipc_v1_frames_and_payloads() {
        let hs = build_handshake_payload("12345");
        let frame = encode_ipc_frame(OP_HANDSHAKE, &hs);
        assert_eq!(
            u32::from_le_bytes(frame[0..4].try_into().unwrap()),
            OP_HANDSHAKE
        );
        assert_eq!(
            u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize,
            hs.len()
        );
        assert_eq!(&frame[8..], hs.as_bytes());

        let act = build_activity_payload(
            42,
            "Super Mario Odyssey",
            "Vulkan",
            2.0,
            true,
            1_700_000_000,
        );
        let parsed: serde_json::Value = serde_json::from_str(&act).expect("valid activity json");
        assert_eq!(parsed["cmd"], "SET_ACTIVITY");
        assert_eq!(
            parsed["args"]["activity"]["details"],
            "Playing Super Mario Odyssey"
        );
        assert_eq!(parsed["args"]["activity"]["state"], "Vulkan | 2x | Docked");

        let act_frame = encode_ipc_frame(OP_FRAME, &act);
        assert_eq!(
            u32::from_le_bytes(act_frame[0..4].try_into().unwrap()),
            OP_FRAME
        );

        let clr: serde_json::Value =
            serde_json::from_str(&build_clear_payload(42)).expect("valid clear json");
        assert!(clr["args"]["activity"].is_null());
    }
}
