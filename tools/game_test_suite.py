#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Randy Northrup
"""Automated Nintendo Switch full-library test & gameplay verification harness for ryujinx-rust.

Discovers base ROMs, updates, and DLCs across the ROM library, runs ryujinx.exe
in headless Vulkan mode with scripted HID inputs, multi-frame screenshot capture,
audio telemetry, RAM/watchdog tracking, and log/visual defect classification.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

DEFAULT_ROMS_DIR = Path(r"D:\Emulation\Handheld Emulation\Nintendo Switch Emulation\Roms")
DEFAULT_EXE = next(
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
DEFAULT_OUT = Path("temp/test_suite")

ROM_EXTS = {".xci", ".nsp", ".nsz"}

# Critical log patterns that signal crashes, panics, Vulkan device errors, or guest traps.
CRITICAL_LOG_RE = re.compile(
    r"(thread '.*' panicked|VK_ERROR_|Guest panic|GuestAbort|FatalError|Unhandled exception|SIGSEGV|STATUS_ACCESS_VIOLATION|0xc0000005)",
    re.IGNORECASE,
)
ERROR_LOG_RE = re.compile(r"\b(ERROR|unimplemented|Unmapped)\b")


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


def get_peak_ram_mb(pid: int) -> int:
    """Query process PeakWorkingSetSize in MiB via Win32 GetProcessMemoryInfo."""
    if os.name != "nt":
        return 0
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return 0
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize // (1024 * 1024))
    finally:
        kernel32.CloseHandle(handle)
    return 0


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return s[:64] or "game"


def is_update_file(path: Path) -> bool:
    s = str(path).lower()
    name = path.name.lower()
    parent_name = path.parent.name.lower()
    if path.suffix.lower() == ".xci":
        return False
    if path.stat().st_size < 512 * 1024:
        return False
    if re.search(r"0100[0-9a-f]{9}800(?![0-9a-f])", name):
        return True
    if re.search(r"(?:^|[_\s\[(\-])v\d{5,}(?:$|[_\s\])\-.])", name):
        return True
    if any(tok in name for tok in ("(update)", "update", "v1.6.0", "upd ")):
        return True
    if any(tok in parent_name for tok in ("(update)", "_update_", " update ")):
        return True
    if "\\updates\\" in s and not is_dlc_file(path):
        return True
    return False


def is_dlc_file(path: Path) -> bool:
    s = str(path).lower()
    name = path.name.lower()
    if "(dlc)" in s or "[dlc" in s or "_dlc" in name or "dlc unlocker" in s:
        return True
    if "\\smash bros all dlcs\\" in s:
        return True
    if path.stat().st_size < 2 * 1024 * 1024 and path.suffix.lower() == ".nsp":
        return True
    if re.search(r"(wave \d|pack|shifty shrine|cindered shadows|happy home paradise|side order|inkopolis|attire|uniform|auxiliary battle|additional quests|additional support|heraldry|music album|challenge mode|rare blade|japanese-voice|great outdoors)", s):
        return True
    return False


def normalize_title_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\.(xci|nsp|nsz)$", "", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\([^\)]*\)", " ", s)
    s = re.sub(r"\bv\d+(?:\.\d+)*\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    s = re.sub(r"\b(nsw|venom|hr|suxxors|romslab|com|v\d+|upd|update|base|app|us|eur|world|rev \d+|switch|nsp|xci|cr)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(v|sxs|hr)\s+", "", s)
    return s


@dataclass
class GameBundle:
    slug: str
    display_name: str
    base: Path
    update: Path | None = None
    dlcs: list[Path] = field(default_factory=list)


def discover_library(roms_dir: Path) -> list[GameBundle]:
    """Discover base games and associate matching updates and DLCs."""
    all_files = sorted(
        p for p in roms_dir.rglob("*") if p.is_file() and p.suffix.lower() in ROM_EXTS
    )
    bases: list[Path] = []
    updates: list[Path] = []
    dlcs: list[Path] = []

    for p in all_files:
        if is_dlc_file(p):
            dlcs.append(p)
        elif is_update_file(p):
            updates.append(p)
        else:
            bases.append(p)

    # Deduplicate identical base games (prefer .xci or subfolder copy over duplicate root).
    by_key: dict[str, Path] = {}
    for b in bases:
        # Use top-level subfolder name if inside a game subfolder, else stem.
        rel = b.relative_to(roms_dir)
        raw_name = rel.parts[0] if len(rel.parts) > 1 else b.stem
        key = normalize_title_key(raw_name)
        if key not in by_key:
            by_key[key] = b
        else:
            # Prefer larger file or deeper organized folder.
            if len(b.relative_to(roms_dir).parts) > len(by_key[key].relative_to(roms_dir).parts):
                by_key[key] = b

    bundles: list[GameBundle] = []
    for key, base_path in sorted(by_key.items()):
        rel = base_path.relative_to(roms_dir)
        folder = rel.parts[0] if len(rel.parts) > 1 else None
        display = folder if folder else base_path.stem
        display = re.sub(r"\s*\[[^\]]*\]", "", display)
        display = re.sub(r"\s*\((World|USA|Europe|En,|Rev \d|eShop)[^\)]*\)", "", display).strip()
        bundle = GameBundle(slug=slugify(display), display_name=display, base=base_path)

        # Match updates: same top folder first, then exact normalized title key match
        # (never steal updates that live inside a different game's dedicated subfolder).
        cand_updates: list[Path] = []
        for u in updates:
            urel = u.relative_to(roms_dir)
            u_folder = urel.parts[0] if len(urel.parts) > 1 else None
            if folder and u_folder == folder:
                cand_updates.append(u)
            elif u_folder in (None, "Updates"):
                ukey = normalize_title_key(u.stem)
                # Strip scene prefixes like "v " / "sxs "
                ukey_clean = re.sub(r"^(v|sxs|hr)\s+", "", ukey)
                if key and (ukey == key or ukey_clean == key):
                    cand_updates.append(u)
        if cand_updates:
            # Prefer highest version number in filename, else largest.
            def upd_rank(p: Path) -> tuple[int, int]:
                m = re.findall(r"v(\d{5,})", p.name.lower())
                ver = max((int(x) for x in m), default=0)
                return (ver, p.stat().st_size)
            bundle.update = max(cand_updates, key=upd_rank)

        # Match DLCs in same top folder, or flat in Updates/ matching our title prefix.
        for d in dlcs:
            drel = d.relative_to(roms_dir)
            d_folder = drel.parts[0] if len(drel.parts) > 1 else None
            if folder and d_folder == folder:
                bundle.dlcs.append(d)
            elif d_folder == "Updates" and len(drel.parts) == 2 and key:
                dkey = normalize_title_key(d.stem)
                if dkey == key or dkey.startswith(key + " "):
                    bundle.dlcs.append(d)
            elif d_folder == "Updates" and len(drel.parts) >= 3 and key:
                sub_tokens = [
                    t
                    for t in normalize_title_key(drel.parts[1]).split()
                    if t not in {"all", "dlc", "dlcs", "pack", "packs"}
                ]
                key_tokens = set(key.split())
                if len(sub_tokens) >= 2 and all(t in key_tokens for t in sub_tokens):
                    bundle.dlcs.append(d)

        bundles.append(bundle)

    return bundles


def analyze_pngs(pngs: list[Path]) -> dict[str, Any]:
    """Compute visual health metrics across a sequence of captured PNG screenshots."""
    metrics: list[dict[str, Any]] = []
    prev_img: Image.Image | None = None
    max_non_black = 0.0
    max_stddev = 0.0
    max_diff = 0.0

    for p in pngs:
        try:
            im = Image.open(p).convert("RGB")
        except Exception as e:
            metrics.append({"path": str(p), "error": str(e)})
            continue
        small = im.resize((160, 90))
        gray = small.convert("L")
        stat = ImageStat.Stat(gray)
        mean_luma = float(stat.mean[0])
        stddev = float(stat.stddev[0])
        raw = small.tobytes()
        n_px = max(len(raw) // 3, 1)
        non_black = sum(
            1 for i in range(0, len(raw), 3) if raw[i] > 8 or raw[i + 1] > 8 or raw[i + 2] > 8
        ) / n_px
        # Heuristic check for heavy solid-green corruption (e.g. broken YUV/NVDEC/descriptor).
        pure_green = sum(
            1 for i in range(0, len(raw), 3) if raw[i + 1] > 140 and raw[i] < 25 and raw[i + 2] < 25
        ) / n_px

        diff_val: float | None = None
        if prev_img is not None:
            diff_im = ImageChops.difference(small, prev_img)
            diff_stat = ImageStat.Stat(diff_im)
            diff_val = float(sum(diff_stat.mean) / 3.0)
            if diff_val > max_diff:
                max_diff = diff_val
        prev_img = small

        if non_black > max_non_black:
            max_non_black = non_black
        if stddev > max_stddev:
            max_stddev = stddev

        metrics.append(
            {
                "path": str(p),
                "size": f"{im.width}x{im.height}",
                "mean_luma": round(mean_luma, 2),
                "stddev": round(stddev, 2),
                "non_black": round(non_black, 4),
                "pure_green": round(pure_green, 4),
                "diff_from_prev": round(diff_val, 2) if diff_val is not None else None,
            }
        )

    return {
        "count": len(pngs),
        "max_non_black": round(max_non_black, 4),
        "max_stddev": round(max_stddev, 2),
        "max_diff": round(max_diff, 2),
        "frames": metrics,
    }


def run_game(
    exe: Path,
    bundle: GameBundle,
    out_root: Path,
    cap_ms: int,
    input_script: str,
    shot_interval_ms: int,
    include_dlcs: bool,
    audio_backend: str | None,
) -> dict[str, Any]:
    game_dir = out_root / bundle.slug
    shots_dir = game_dir / "shots"
    if shots_dir.exists():
        for old in shots_dir.glob("*.png"):
            old.unlink(missing_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    report_path = game_dir / "report.json"
    out_log = game_dir / "stdout.log"
    err_log = game_dir / "stderr.log"
    report_path.unlink(missing_ok=True)

    cmd = [
        str(exe),
        "--headless",
        "--docked",
        "--exec-cap-ms",
        str(cap_ms),
        "--screenshot-dir",
        str(shots_dir),
        "--screenshot-interval-ms",
        str(shot_interval_ms),
        "--report-json",
        str(report_path),
    ]
    if input_script:
        cmd.extend(["--input-script", input_script])
    if audio_backend:
        cmd.extend(["--audio-backend", audio_backend])
    if (
        bundle.update is not None
        and bundle.base.suffix.lower() in {".nsp", ".xci", ".nsz"}
        and bundle.update.suffix.lower() in {".nsp", ".nsz"}
    ):
        cmd.extend(["--update", str(bundle.update)])
    if include_dlcs:
        for d in bundle.dlcs:
            cmd.extend(["--dlc", str(d)])
    cmd.append(str(bundle.base))

    peak_ram_mb = 0
    timed_out = False
    watchdog_sec = (cap_ms / 1000.0) + 45.0
    update_skipped_mismatch = False

    def _run_once(run_cmd: list[str]) -> tuple[int, int, bool, float]:
        t_start = time.monotonic()
        peak = 0
        to = False
        with out_log.open("wb") as fout, err_log.open("wb") as ferr:
            proc = subprocess.Popen(run_cmd, stdout=fout, stderr=ferr)
            while proc.poll() is None:
                ram = get_peak_ram_mb(proc.pid)
                if ram > peak:
                    peak = ram
                if (time.monotonic() - t_start) > watchdog_sec:
                    to = True
                    proc.kill()
                    proc.wait(timeout=10)
                    break
                time.sleep(0.4)
            rc = proc.returncode
        return rc, peak, to, round(time.monotonic() - t_start, 2)

    exit_code, peak_ram_mb, timed_out, elapsed_sec = _run_once(cmd)
    err_text = err_log.read_text(encoding="utf-8", errors="replace") if err_log.exists() else ""

    if (
        exit_code != 0
        and "--update" in cmd
        and "update title ID" in err_text
        and "does not match base title ID" in err_text
    ):
        update_skipped_mismatch = True
        idx = cmd.index("--update")
        retry_cmd = cmd[:idx] + cmd[idx + 2 :]
        report_path.unlink(missing_ok=True)
        exit_code, peak_ram_mb, timed_out, elapsed_sec = _run_once(retry_cmd)
        err_text = err_log.read_text(encoding="utf-8", errors="replace") if err_log.exists() else ""

    out_text = out_log.read_text(encoding="utf-8", errors="replace") if out_log.exists() else ""

    critical_hits = [ln.strip() for ln in err_text.splitlines() if CRITICAL_LOG_RE.search(ln)]
    error_hits = [ln.strip() for ln in err_text.splitlines() if ERROR_LOG_RE.search(ln)]

    report_data: dict[str, Any] = {}
    if report_path.exists():
        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report_data = {}

    pngs = sorted(shots_dir.glob("*.png"))
    visual = analyze_pngs(pngs)

    presented = int(report_data.get("presented_frames", 0))
    if presented == 0:
        m = re.search(r"presented_frames=(\d+)", out_text)
        if m:
            presented = int(m.group(1))
    audio = report_data.get("audio", {})
    non_silent_audio = int(audio.get("non_silent_buffers", 0))
    buffers_queued = int(audio.get("buffers_queued", 0))
    exit_reason = str(report_data.get("exit_reason", ""))

    # Classify result strictly.
    if timed_out:
        status = "FAIL_HANG"
    elif exit_code != 0 or critical_hits or "GuestAbort" in exit_reason or "Error" in exit_reason:
        status = "FAIL_CRASH"
    elif presented == 0:
        status = "FAIL_ZERO_FRAMES"
    elif visual["count"] == 0 or visual["max_non_black"] < 0.01 or visual["max_stddev"] < 1.0:
        status = "FAIL_BLACK_SCREEN"
    elif any(f.get("pure_green", 0) > 0.35 for f in visual["frames"]):
        status = "FAIL_GREEN_CORRUPTION"
    elif buffers_queued == 0:
        status = "WARN_NO_AUDIO"
    elif visual["count"] >= 2 and visual["max_diff"] >= 2.5:
        status = "PASS_ACTIVE"
    else:
        status = "PASS_STATIC_CHECK"

    return {
        "slug": bundle.slug,
        "name": bundle.display_name,
        "base": str(bundle.base),
        "update": str(bundle.update) if bundle.update and not update_skipped_mismatch else None,
        "update_skipped_mismatch": update_skipped_mismatch,
        "dlc_count": len(bundle.dlcs) if include_dlcs else 0,
        "status": status,
        "exit_code": exit_code,
        "exit_reason": exit_reason,
        "timed_out": timed_out,
        "elapsed_sec": elapsed_sec,
        "peak_ram_mb": peak_ram_mb,
        "presented_frames": presented,
        "avg_fps": round(float(report_data.get("avg_fps", 0.0)), 1),
        "audio_sessions": int(audio.get("sessions_opened", 0)),
        "audio_buffers": buffers_queued,
        "audio_non_silent": non_silent_audio,
        "input_ticks": int(report_data.get("input_active_ticks", 0)),
        "visual": visual,
        "critical_log_count": len(critical_hits),
        "critical_log_tail": critical_hits[-5:],
        "error_log_count": len(error_hits),
        "error_log_tail": error_hits[-5:],
        "shots_dir": str(shots_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ryujinx-rust full-library automated game test suite")
    ap.add_argument("--roms-dir", type=Path, default=DEFAULT_ROMS_DIR)
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--filter", type=str, default="", help="Regex filter on game name/slug")
    ap.add_argument("--list", action="store_true", help="List discovered games and exit")
    ap.add_argument("--cap-ms", type=int, default=65000, help="Execution time cap per game (ms)")
    ap.add_argument("--shot-interval-ms", type=int, default=12000, help="Screenshot interval (ms)")
    ap.add_argument("--input-script", type=str, default="@preset:auto_advance")
    ap.add_argument("--no-dlc", action="store_true", help="Do not auto-mount DLC packages")
    ap.add_argument("--audio-backend", type=str, default="dummy", help="Audio backend (dummy/cpal)")
    args = ap.parse_args()

    bundles = discover_library(args.roms_dir)
    if args.filter:
        pat = re.compile(args.filter, re.IGNORECASE)
        bundles = [b for b in bundles if pat.search(b.display_name) or pat.search(b.slug)]

    if args.list:
        print(f"Discovered {len(bundles)} unique Switch title(s):")
        for i, b in enumerate(bundles, 1):
            upd = b.update.name if b.update else "-"
            print(f"{i:3d}. {b.display_name} [{b.base.suffix}] | upd={upd} | dlcs={len(b.dlcs)}")
        return 0

    if not args.exe.is_file():
        print(f"ERROR: executable not found: {args.exe}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    print(f"Running {len(bundles)} game(s) via {args.exe} (cap={args.cap_ms}ms, input={args.input_script})", flush=True)
    print("-" * 110, flush=True)
    for idx, b in enumerate(bundles, 1):
        res = run_game(
            exe=args.exe,
            bundle=b,
            out_root=args.out,
            cap_ms=args.cap_ms,
            input_script=args.input_script,
            shot_interval_ms=args.shot_interval_ms,
            include_dlcs=not args.no_dlc,
            audio_backend=args.audio_backend,
        )
        results.append(res)
        v = res["visual"]
        print(
            f"[{idx:2d}/{len(bundles):2d}] {res['status']:19s} | {res['name'][:36]:36s} | "
            f"f={res['presented_frames']:5d} ({res['avg_fps']:5.1f}fps) | "
            f"ram={res['peak_ram_mb']:5d}MB | aud={res['audio_non_silent']:4d}/{res['audio_buffers']:4d} | "
            f"shots={v['count']} nb={v['max_non_black']*100:5.1f}% diff={v['max_diff']:5.1f} | "
            f"crit={res['critical_log_count']}",
            flush=True,
        )
        if res["critical_log_tail"]:
            for ln in res["critical_log_tail"][-2:]:
                print(f"       CRIT: {ln[:140]}", flush=True)
        # Persist incremental summary after every single game so nothing is ever lost.
        (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary breakdown.
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("-" * 110)
    print("SUMMARY:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
