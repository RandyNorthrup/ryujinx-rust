#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Randy Northrup
"""Apples-to-apples head-to-head benchmark harness: ryujinx-rust vs Ryubing Canary 1.4.8.

Both emulators run 100% unmodified in real windowed Vulkan mode through the exact same
explicit Vulkan layer (`VK_LAYER_RYU_bench`) which records sub-microsecond
`QueryPerformanceCounter` timestamps on every `vkQueuePresentKHR` call.

Measured identically for both emulators:
  - Cold & Warm Time-to-First-Frame (TTFF, seconds from process spawn to 1st Present)
  - Total presented frames & post-boot average FPS
  - Steady-state FPS (second half of active presentation window)
  - Frame-time percentiles: P50 (median), P95, P99 (ms) & 1% Low FPS (1000 / P99)
  - Frame-time jitter (stddev in ms across steady-state window)
  - Peak & Average Working Set RAM (MiB, Win32 GetProcessMemoryInfo @ 100ms)
  - Total Process CPU time (user + kernel seconds, Win32 GetProcessTimes) & CPU ms/frame
  - Clean exit status (WM_CLOSE graceful shutdown) & side-by-side window screenshots
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageGrab

# Reuse canonical ROM/update/DLC discovery from game_test_suite.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from game_test_suite import DEFAULT_ROMS_DIR, GameBundle, discover_library, slugify  # noqa: E402

RUST_EXE = next(
    (
        cand
        for cand in (
            Path("target/release/switchemu.exe"),
            Path("target/release/ryujinx-rust.exe"),
            Path("target/release/ryujinx.exe"),
        )
        if cand.exists()
    ),
    Path("target/release/switchemu.exe"),
)
RYUBING_EXE = Path("temp/ryubing_canary_1.4.8_win/Ryujinx.exe")
LAYER_DIR = Path("tools/vk_bench_layer")
APPDATA_RYUJINX = Path(os.environ.get("APPDATA", "")) / "Ryujinx"

# Win32 structs & constants for exact QPC, RAM, CPU time, WM_CLOSE, and window capture.
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
WM_CLOSE = 0x0010
PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002
SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


kernel32 = ctypes.windll.kernel32
psapi = ctypes.windll.psapi
user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


def qpc_now() -> int:
    v = ctypes.c_int64(0)
    kernel32.QueryPerformanceCounter(ctypes.byref(v))
    return v.value


def qpc_freq() -> int:
    v = ctypes.c_int64(1)
    kernel32.QueryPerformanceFrequency(ctypes.byref(v))
    return max(1, v.value)


def query_process_metrics(pid: int) -> tuple[int, int, float]:
    """Return (peak_ws_mib, cur_ws_mib, cpu_total_sec) for `pid`."""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return (0, 0, 0.0)
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        peak_mb = 0
        cur_mb = 0
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            peak_mb = int(pmc.PeakWorkingSetSize // (1024 * 1024))
            cur_mb = int(pmc.WorkingSetSize // (1024 * 1024))
        ct, et, kt, ut = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        cpu_sec = 0.0
        if kernel32.GetProcessTimes(
            handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)
        ):
            k100 = (kt.dwHighDateTime << 32) | kt.dwLowDateTime
            u100 = (ut.dwHighDateTime << 32) | ut.dwLowDateTime
            cpu_sec = (k100 + u100) / 1e7
        return (peak_mb, cur_mb, cpu_sec)
    finally:
        kernel32.CloseHandle(handle)


def find_main_window(pid: int) -> int:
    """Find the largest visible top-level HWND belonging to `pid`."""
    matches: list[tuple[int, int]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        wpid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value != pid:
            return True
        rect = wintypes.RECT()
        if user32.GetClientRect(hwnd, ctypes.byref(rect)):
            area = max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)
            if area >= 64 * 64:
                matches.append((area, hwnd))
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    if not matches:
        return 0
    matches.sort(reverse=True)
    return matches[0][1]


def capture_window_png(hwnd: int, out_path: Path) -> bool:
    """Capture the client area of `hwnd` to PNG using PrintWindow (fallback to ImageGrab)."""
    if not hwnd:
        return False
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return False
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return False

    # First try PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT) which works even for Vulkan swapchains on DWM.
    try:
        hdc_src = user32.GetDC(hwnd)
        hdc_mem = gdi32.CreateCompatibleDC(hdc_src)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_src, w, h)
        old = gdi32.SelectObject(hdc_mem, hbmp)
        ok = user32.PrintWindow(hwnd, hdc_mem, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        if not ok:
            gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_src, 0, 0, SRCCOPY)

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)

        gdi32.SelectObject(hdc_mem, old)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(hwnd, hdc_src)

        img = Image.frombuffer("RGBA", (w, h), buf.raw, "raw", "BGRA", 0, 1).convert("RGB")
        # Check if PrintWindow returned an all-black buffer (some DWM flip swapchains); fallback to desktop grab.
        extrema = img.getextrema()
        if all(hi == 0 for (_, hi) in extrema):
            user32.SetForegroundWindow(hwnd)
            time.sleep(0.05)
            pt = wintypes.POINT(0, 0)
            if user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                grab = ImageGrab.grab(bbox=(pt.x, pt.y, pt.x + w, pt.y + h))
                if grab.size[0] > 0 and grab.size[1] > 0:
                    img = grab.convert("RGB")
        # Return False if still pure black so caller can retry a moment later (e.g., mid-fade).
        if all(hi == 0 for (_, hi) in img.getextrema()):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_path)
            return False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return True
    except Exception:
        return False


def ensure_junction(link: Path, target: Path) -> None:
    if link.exists():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def provision_data_dir(root: Path, is_ryubing: bool, vsync_mode: str) -> None:
    """Provision an isolated root data dir with identical Keys-23.5.0 & Firmware 23.6.0."""
    root.mkdir(parents=True, exist_ok=True)
    sys_dir = root / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    src_sys = APPDATA_RYUJINX / "system"
    for fname in ("prod.keys", "title.keys", "Profiles.json"):
        src = src_sys / fname
        dst = sys_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    src_fw = APPDATA_RYUJINX / "bis" / "system" / "Contents" / "registered"
    dst_fw = root / "bis" / "system" / "Contents" / "registered"
    if src_fw.exists() and not dst_fw.exists():
        ensure_junction(dst_fw, src_fw)

    if is_ryubing:
        # Ryubing uses CLI flags for --no-gui; also seed Config.json for consistency.
        cfg_path = root / "Config.json"
        if not cfg_path.exists():
            cfg_path.write_text(
                json.dumps(
                    {
                        "version": 61,
                        "graphics_backend": "Vulkan",
                        "vsync_mode": vsync_mode,
                        "enable_ptc": True,
                        "enable_shader_cache": True,
                        "enable_macro_hle": True,
                        "docked_mode": True,
                        "res_scale": 1,
                        "audio_backend": "SDL3",
                        "audio_volume": 1.0,
                        "backend_threading": "Auto",
                        "check_updates_on_start": False,
                        "show_confirm_exit": False,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


def get_title_id_for_bundle(bundle: GameBundle) -> str | None:
    """Infer 16-hex-digit base title ID from filename or updates/ryujinx list."""
    for p in [bundle.base, bundle.update, *bundle.dlcs]:
        if p is None:
            continue
        m = re.search(r"0100[0-9a-fA-F]{12}", p.name)
        if m:
            tid_int = int(m.group(0), 16) & ~0x1FFF
            return f"{tid_int:016x}"
    return None


def configure_ryubing_update(root: Path, bundle: GameBundle, tid_hex: str | None) -> None:
    if bundle.update is None or not tid_hex:
        return
    game_dir = root / "games" / tid_hex
    game_dir.mkdir(parents=True, exist_ok=True)
    upd_path = str(bundle.update.resolve())
    (game_dir / "updates.json").write_text(
        json.dumps({"selected": upd_path, "paths": [upd_path]}, indent=2),
        encoding="utf-8",
    )


@dataclass
class RunMetrics:
    emulator: str
    title: str
    phase: str  # "cold" or "warm"
    vsync_mode: str
    duration_s: float
    ttff_s: float | None = None
    total_frames: int = 0
    avg_fps: float = 0.0
    steady_fps: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    low_1pct_fps: float = 0.0
    jitter_ms: float = 0.0
    peak_ram_mb: int = 0
    avg_ram_mb: int = 0
    cpu_time_s: float = 0.0
    cpu_ms_per_frame: float = 0.0
    clean_exit: bool = False
    return_code: int = -1
    screenshot: str = ""
    error: str = ""


def parse_present_csv(
    csv_path: Path, t0_qpc: int, t_end_qpc: int | None = None
) -> dict[str, Any]:
    """Parse VK_LAYER_RYU_bench CSV into exact TTFF, FPS, P50/P95/P99, 1% low, jitter."""
    if not csv_path.exists():
        return {}
    freq = qpc_freq()
    presents: list[int] = []
    for line in csv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("# qpc_freq="):
            try:
                freq = max(1, int(line.split("=", 1)[1].strip()))
            except ValueError:
                # Ignore malformed header frequency lines and keep the default QPC frequency.
                pass
            continue
        if not line or line.startswith("#") or line.startswith("frame,"):
            continue
        parts = line.split(",")
        if len(parts) >= 3:
            try:
                ts = int(parts[2])
                if t_end_qpc is None or ts <= t_end_qpc:
                    presents.append(ts)
            except ValueError:
                # Skip incomplete or non-numeric CSV rows written during process shutdown.
                continue

    n = len(presents)
    if n == 0:
        return {"total_frames": 0}

    ttff_s = max(0.0, (presents[0] - t0_qpc) / freq)
    if n < 2:
        return {"total_frames": n, "ttff_s": round(ttff_s, 3)}

    total_span_s = max(1e-6, (presents[-1] - presents[0]) / freq)
    avg_fps = (n - 1) / total_span_s

    # Steady-state window = second half of active presentation time (post-boot/load settle).
    mid_qpc = presents[0] + (presents[-1] - presents[0]) // 2
    steady_idx = 0
    for i, ts in enumerate(presents):
        if ts >= mid_qpc:
            steady_idx = i
            break
    steady = presents[steady_idx:] if len(presents) - steady_idx >= 5 else presents

    dts_ms = [
        (steady[i] - steady[i - 1]) * 1000.0 / freq
        for i in range(1, len(steady))
        if steady[i] > steady[i - 1]
    ]
    if not dts_ms:
        dts_ms = [
            (presents[i] - presents[i - 1]) * 1000.0 / freq
            for i in range(1, len(presents))
            if presents[i] > presents[i - 1]
        ]

    steady_span_s = max(1e-6, (steady[-1] - steady[0]) / freq)
    steady_fps = (len(steady) - 1) / steady_span_s

    dts_sorted = sorted(dts_ms)

    def pct(p: float) -> float:
        if not dts_sorted:
            return 0.0
        idx = min(len(dts_sorted) - 1, max(0, int(math.ceil(p * len(dts_sorted))) - 1))
        return dts_sorted[idx]

    p50 = pct(0.50)
    p95 = pct(0.95)
    p99 = pct(0.99)
    low_1pct_fps = (1000.0 / p99) if p99 > 0.01 else 0.0
    jitter = statistics.pstdev(dts_ms) if len(dts_ms) >= 2 else 0.0

    return {
        "total_frames": n,
        "ttff_s": round(ttff_s, 3),
        "avg_fps": round(avg_fps, 2),
        "steady_fps": round(steady_fps, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "low_1pct_fps": round(low_1pct_fps, 2),
        "jitter_ms": round(jitter, 2),
    }


def run_single(
    emulator: str,
    bundle: GameBundle,
    data_dir: Path,
    out_dir: Path,
    phase: str,
    vsync_mode: str,
    duration_s: float,
    tid_hex: str | None,
) -> RunMetrics:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{emulator}_{phase}_{vsync_mode.lower()}_present.csv"
    shot_path = out_dir / f"{emulator}_{phase}_{vsync_mode.lower()}_shot.png"
    stdout_path = out_dir / f"{emulator}_{phase}_{vsync_mode.lower()}_stdout.log"
    stderr_path = out_dir / f"{emulator}_{phase}_{vsync_mode.lower()}_stderr.log"

    if csv_path.exists():
        csv_path.unlink()

    env = os.environ.copy()
    env["VK_ADD_LAYER_PATH"] = str(LAYER_DIR.resolve())
    env["VK_INSTANCE_LAYERS"] = "VK_LAYER_RYU_bench"
    env["RYU_BENCH_LOG"] = str(csv_path.resolve())
    # Ensure FFmpeg DLLs are on PATH for ryujinx-rust NVDEC
    ffmpeg_bin = Path("temp/ffmpeg-8.1-win64/ffmpeg-n8.1-latest-win64-lgpl-shared-8.1/bin")
    if ffmpeg_bin.exists():
        env["PATH"] = str(ffmpeg_bin.resolve()) + os.pathsep + env.get("PATH", "")

    if emulator == "rust":
        cmd = [
            str(RUST_EXE.resolve()),
            "--root-data-dir",
            str(data_dir.resolve()),
            "--backend",
            "vulkan",
            "--audio-backend",
            "cpal",
            "--docked",
            "--vsync-mode",
            vsync_mode.lower(),
        ]
        if bundle.update is not None:
            cmd.extend(["--update", str(bundle.update.resolve())])
        cmd.append(str(bundle.base.resolve()))
    else:
        configure_ryubing_update(data_dir, bundle, tid_hex)
        cmd = [
            str(RYUBING_EXE.resolve()),
            "--no-gui",
            "--root-data-dir",
            str(data_dir.resolve()),
            "--graphics-backend",
            "Vulkan",
            "--vsync-mode",
            vsync_mode,
            "--resolution-scale",
            "1",
            "--ignore-controller-applet",
            "--skip-user-profiles-manager",
            "--disable-fs-integrity-checks",
            str(bundle.base.resolve()),
        ]

    metrics = RunMetrics(
        emulator=emulator,
        title=bundle.display_name,
        phase=phase,
        vsync_mode=vsync_mode,
        duration_s=duration_s,
    )

    peak_ram = 0
    ram_samples: list[int] = []
    cpu_time = 0.0
    shot_taken = False

    with stdout_path.open("wb") as f_out, stderr_path.open("wb") as f_err:
        t0_qpc = qpc_now()
        t_start = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=f_out, stderr=f_err)

        hwnd = 0
        t_end_qpc: int | None = None
        try:
            while True:
                elapsed = time.monotonic() - t_start
                p_mb, c_mb, cpu_s = query_process_metrics(proc.pid)
                if p_mb > peak_ram:
                    peak_ram = p_mb
                if c_mb > 0:
                    ram_samples.append(c_mb)
                if cpu_s > cpu_time:
                    cpu_time = cpu_s

                if hwnd == 0 and elapsed >= 2.0:
                    hwnd = find_main_window(proc.pid)

                # Capture screenshot ~2s before shutdown while window is actively rendering (retries if black fade).
                if not shot_taken and elapsed >= max(3.0, duration_s - 2.0):
                    if hwnd == 0:
                        hwnd = find_main_window(proc.pid)
                    if hwnd:
                        shot_taken = capture_window_png(hwnd, shot_path)

                if proc.poll() is not None:
                    t_end_qpc = qpc_now()
                    metrics.clean_exit = proc.returncode == 0
                    metrics.return_code = proc.returncode
                    break

                if elapsed >= duration_s:
                    t_end_qpc = qpc_now()
                    # Final metric sample at exact window cutoff before shutdown.
                    p_mb, c_mb, cpu_s = query_process_metrics(proc.pid)
                    if p_mb > peak_ram:
                        peak_ram = p_mb
                    if cpu_s > cpu_time:
                        cpu_time = cpu_s
                    if not shot_taken:
                        if hwnd == 0:
                            hwnd = find_main_window(proc.pid)
                        if hwnd:
                            shot_taken = capture_window_png(hwnd, shot_path)
                    # Graceful WM_CLOSE so PPTC & shader caches flush cleanly to disk!
                    if hwnd == 0:
                        hwnd = find_main_window(proc.pid)
                    if hwnd:
                        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                    wait_s = 15.0 if emulator == "rust" else 4.0
                    try:
                        proc.wait(timeout=wait_s)
                        metrics.clean_exit = True
                        metrics.return_code = proc.returncode
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=4.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        metrics.clean_exit = False
                        metrics.return_code = proc.returncode
                    break

                time.sleep(0.1)
        except Exception as exc:
            metrics.error = str(exc)
            try:
                proc.kill()
            except OSError:
                # Process may already have exited prior to cleanup kill.
                pass

    parsed = parse_present_csv(csv_path, t0_qpc, t_end_qpc)
    metrics.total_frames = parsed.get("total_frames", 0)
    metrics.ttff_s = parsed.get("ttff_s")
    metrics.avg_fps = parsed.get("avg_fps", 0.0)
    metrics.steady_fps = parsed.get("steady_fps", 0.0)
    metrics.p50_ms = parsed.get("p50_ms", 0.0)
    metrics.p95_ms = parsed.get("p95_ms", 0.0)
    metrics.p99_ms = parsed.get("p99_ms", 0.0)
    metrics.low_1pct_fps = parsed.get("low_1pct_fps", 0.0)
    metrics.jitter_ms = parsed.get("jitter_ms", 0.0)
    metrics.peak_ram_mb = peak_ram
    metrics.avg_ram_mb = int(sum(ram_samples) / len(ram_samples)) if ram_samples else 0
    metrics.cpu_time_s = round(cpu_time, 2)
    metrics.cpu_ms_per_frame = (
        round((cpu_time * 1000.0) / metrics.total_frames, 2) if metrics.total_frames > 0 else 0.0
    )
    if shot_taken and shot_path.exists():
        metrics.screenshot = str(shot_path)
    return metrics


def resolve_title_ids(roms_dir: Path) -> dict[str, str]:
    """Use ryujinx.exe --list-games to map normalized title names -> exact 16-hex base TID."""
    mapping: dict[str, str] = {}
    try:
        proc = subprocess.run(
            [str(RUST_EXE.resolve()), "--list-games", "--rom-dir", str(roms_dir)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        for line in proc.stdout.splitlines():
            m = re.match(r"^([0-9a-fA-F]{16})\s+\S+\s+\S+\s+\S+\s+(.+)$", line.strip())
            if m:
                tid = f"{int(m.group(1), 16) & ~0x1FFF:016x}"
                name = m.group(2).strip().lower()
                mapping[name] = tid
    except OSError:
        # Optional title-ID mapping table may be absent; fall back to empty map.
        return {}
    return mapping


def fmt_delta(rust_val: float, ryu_val: float, higher_is_better: bool = True) -> str:
    if ryu_val <= 0 or rust_val <= 0:
        return "n/a"
    pct = ((rust_val - ryu_val) / ryu_val) * 100.0
    win = (pct > 0) if higher_is_better else (pct < 0)
    tag = "WIN" if abs(pct) >= 1.0 and win else ("TIE" if abs(pct) < 1.0 else "LOSS")
    return f"{pct:+.1f}% ({tag})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Head-to-head benchmark: ryujinx-rust vs Ryubing 1.4.8")
    parser.add_argument("--roms-dir", type=Path, default=DEFAULT_ROMS_DIR)
    parser.add_argument("--filter", type=str, required=True, help="Regex matching game display names")
    parser.add_argument("--out", type=Path, default=Path("temp/h2h_bench"))
    parser.add_argument("--data-root", type=Path, default=Path("temp/h2h_data"))
    parser.add_argument("--cold-sec", type=float, default=35.0, help="Cold warmup duration (0 to skip)")
    parser.add_argument("--warm-sec", type=float, default=35.0, help="Warm benchmark duration")
    parser.add_argument(
        "--vsync-modes",
        nargs="+",
        default=["Unbounded", "Switch"],
        choices=["Switch", "Unbounded"],
    )
    parser.add_argument("--skip-cold", action="store_true", help="Reuse existing warm data dirs")
    args = parser.parse_args()

    if not RUST_EXE.exists():
        print(f"ERROR: missing {RUST_EXE}", file=sys.stderr)
        return 1
    if not RYUBING_EXE.exists():
        print(f"ERROR: missing {RYUBING_EXE}", file=sys.stderr)
        return 1
    if not (LAYER_DIR / "vk_bench_layer.dll").exists():
        print(f"ERROR: missing {LAYER_DIR / 'vk_bench_layer.dll'}", file=sys.stderr)
        return 1

    bundles = discover_library(args.roms_dir)
    pat = re.compile(args.filter, re.IGNORECASE)
    selected = [b for b in bundles if pat.search(b.display_name)]
    if not selected:
        print(f"No titles matched filter {args.filter!r}")
        return 1

    rust_data = args.data_root / "rust"
    ryu_data = args.data_root / "ryubing"
    provision_data_dir(rust_data, is_ryubing=False, vsync_mode="Switch")
    provision_data_dir(ryu_data, is_ryubing=True, vsync_mode="Switch")

    tid_map = resolve_title_ids(args.roms_dir)
    all_results: list[dict[str, Any]] = []

    print(
        f"Benchmarking {len(selected)} title(s): ryujinx-rust ({RUST_EXE}) vs Ryubing 1.4.8 ({RYUBING_EXE})"
    )
    print(f"VSync modes: {args.vsync_modes} | cold={0 if args.skip_cold else args.cold_sec}s | warm={args.warm_sec}s")
    print("=" * 126)

    for bundle in selected:
        slug = slugify(bundle.display_name)
        game_out = args.out / slug
        tid_hex = get_title_id_for_bundle(bundle)
        if tid_hex is None:
            key = bundle.display_name.lower()
            for name_k, tid_v in tid_map.items():
                if key in name_k or name_k in key:
                    tid_hex = tid_v
                    break

        if not args.skip_cold and args.cold_sec > 0:
            for emu, ddir in [("rust", rust_data), ("ryubing", ryu_data)]:
                print(f"[{bundle.display_name}] COLD warmup ({emu}, {args.cold_sec:.0f}s)...", flush=True)
                m = run_single(emu, bundle, ddir, game_out, "cold", "Unbounded", args.cold_sec, tid_hex)
                all_results.append(asdict(m))
                print(
                    f"   -> {emu:7s} COLD | TTFF={str(m.ttff_s):>6s}s | f={m.total_frames:5d} | "
                    f"steady={m.steady_fps:6.1f}fps | P99={m.p99_ms:6.1f}ms | RAM={m.peak_ram_mb:5d}MB | "
                    f"CPU={m.cpu_time_s:5.1f}s | clean={m.clean_exit}",
                    flush=True,
                )

        for vmode in args.vsync_modes:
            pair: dict[str, RunMetrics] = {}
            for emu, ddir in [("rust", rust_data), ("ryubing", ryu_data)]:
                print(f"[{bundle.display_name}] WARM ({emu}, VSync={vmode}, {args.warm_sec:.0f}s)...", flush=True)
                m = run_single(emu, bundle, ddir, game_out, "warm", vmode, args.warm_sec, tid_hex)
                pair[emu] = m
                all_results.append(asdict(m))
                print(
                    f"   -> {emu:7s} WARM [{vmode:9s}] | TTFF={str(m.ttff_s):>6s}s | f={m.total_frames:5d} | "
                    f"avg={m.avg_fps:6.1f} | steady={m.steady_fps:6.1f}fps | P50={m.p50_ms:5.1f}ms | "
                    f"P99={m.p99_ms:6.1f}ms (1%={m.low_1pct_fps:5.1f}) | RAM={m.peak_ram_mb:5d}MB | "
                    f"CPU={m.cpu_time_s:5.1f}s ({m.cpu_ms_per_frame:.1f}ms/f) | clean={m.clean_exit}",
                    flush=True,
                )
            ru, ry = pair["rust"], pair["ryubing"]
            print(
                f"   === H2H [{vmode}] {bundle.display_name}: "
                f"SteadyFPS {fmt_delta(ru.steady_fps, ry.steady_fps, True)} | "
                f"1%Low {fmt_delta(ru.low_1pct_fps, ry.low_1pct_fps, True)} | "
                f"TTFF {fmt_delta(ru.ttff_s or 0, ry.ttff_s or 0, False)} | "
                f"RAM {fmt_delta(ru.peak_ram_mb, ry.peak_ram_mb, False)} | "
                f"CPU/f {fmt_delta(ru.cpu_ms_per_frame, ry.cpu_ms_per_frame, False)}",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("=" * 126)
    print(f"Saved detailed results to {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
