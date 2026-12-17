#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Randy Northrup
"""Unified 6-emulator head-to-head benchmark harness.

Benchmarks 6 unmodified Nintendo Switch emulators on the exact same hardware,
ROMs + Title Updates, Firmware 23.6.0, Keys 23.5.0, Vulkan 1x Docked config,
and explicit Vulkan timing layer (`VK_LAYER_RYU_bench`):

  1. rust    - ryujinx-rust (target/release/ryujinx.exe)
  2. ryubing - Ryubing Canary 1.4.8 (temp/ryubing_canary_1.4.8_win/Ryujinx.exe)
  3. eden    - Eden v0.2.1 Clang-PGO (temp/emulators/eden_v0.2.1/eden-cli.exe)
  4. citron  - Citron Stable x64 (temp/emulators/citron_stable/citron-cmd.exe)
  5. sudachi - Sudachi 2026-11-26 Qt6 (temp/emulators/sudachi/sudachi-cmd.exe)
  6. yuzu    - Yuzu EA-4176 (temp/emulators/yuzu_ea4176/yuzu-cmd.exe)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_vs_ryubing import (  # noqa: E402
    LAYER_DIR,
    RUST_EXE,
    RYUBING_EXE,
    WM_CLOSE,
    RunMetrics,
    capture_window_png,
    configure_ryubing_update,
    ensure_junction,
    find_main_window,
    get_title_id_for_bundle,
    parse_present_csv,
    provision_data_dir,
    qpc_now,
    query_process_metrics,
    resolve_title_ids,
    user32,
)
from game_test_suite import DEFAULT_ROMS_DIR, GameBundle, discover_library, slugify  # noqa: E402

KEYS_DIR = Path("temp/Keys-23.5.0")
FW_DIR = Path("temp/Firmware.23.6.0")

YUZU_FAMILY: dict[str, tuple[Path, str]] = {
    "eden": (Path("temp/emulators/eden_v0.2.1/eden-cli.exe"), "sdl2-config.ini"),
    "citron": (Path("temp/emulators/citron_stable/citron-cmd.exe"), "sdl2-config.ini"),
    "sudachi": (Path("temp/emulators/sudachi/sudachi-cmd.exe"), "sdl-config.ini"),
    "yuzu": (Path("temp/emulators/yuzu_ea4176/yuzu-cmd.exe"), "sdl2-config.ini"),
}

ALL_EMULATORS = ["rust", "ryubing", "eden", "citron", "sudachi", "yuzu"]


def set_ini_key(txt: str, section: str, key: str, value: str) -> str:
    """Update or insert `key` and `key\\default=false` inside `[section]`."""
    def_key = f"{key}\\default"
    if re.search(rf"^{re.escape(key)}=", txt, flags=re.M):
        txt = re.sub(
            rf"^{re.escape(def_key)}=.*$",
            lambda _: f"{def_key}=false",
            txt,
            flags=re.M,
        )
        txt = re.sub(
            rf"^{re.escape(key)}=.*$",
            lambda _: f"{key}={value}",
            txt,
            flags=re.M,
        )
        if not re.search(rf"^{re.escape(def_key)}=", txt, flags=re.M):
            txt = re.sub(
                rf"(^{re.escape(key)}=.*$)",
                lambda m: f"{def_key}=false\n{m.group(1)}",
                txt,
                count=1,
                flags=re.M,
            )
        return txt
    sec_pat = rf"(^\[{re.escape(section)}\]\r?\n)"
    return re.sub(
        sec_pat,
        lambda m: f"{m.group(1)}{def_key}=false\n{key}={value}\n",
        txt,
        count=1,
        flags=re.M,
    )


def extract_nsp_update_to_registered(
    nsp_path: Path, registered_dir: Path, extra_title_keys: dict[str, str]
) -> None:
    """Extract .nca/.cnmt.nca from an update NSP into a shared NAND registered dir."""
    registered_dir.mkdir(parents=True, exist_ok=True)
    marker = registered_dir / f".installed_{slugify(nsp_path.name)}"
    if marker.exists():
        # Still parse any .tik keys quickly in case a fresh emulator needs title.keys.
        with nsp_path.open("rb") as f:
            hdr = f.read(16)
            if len(hdr) == 16 and hdr[:4] == b"PFS0":
                _, nfiles, str_sz, _ = struct.unpack("<4sIII", hdr)
                entries = [struct.unpack("<QQII", f.read(24)) for _ in range(nfiles)]
                strtab = f.read(str_sz)
                data_off = 16 + nfiles * 24 + str_sz
                for off, sz, name_off, _ in entries:
                    end = strtab.index(b"\x00", name_off)
                    name = strtab[name_off:end].decode("utf-8", "replace")
                    if name.lower().endswith(".tik") and sz >= 0x2B0:
                        f.seek(data_off + off)
                        tik = f.read(0x2B0)
                        tkey = tik[0x180:0x190].hex()
                        rid = tik[0x2A0:0x2B0].hex()
                        if any(b != 0 for b in tik[0x180:0x190]):
                            extra_title_keys[rid] = tkey
        return

    with nsp_path.open("rb") as f:
        hdr = f.read(16)
        if len(hdr) < 16 or hdr[:4] != b"PFS0":
            return
        _, nfiles, str_sz, _ = struct.unpack("<4sIII", hdr)
        entries = [struct.unpack("<QQII", f.read(24)) for _ in range(nfiles)]
        strtab = f.read(str_sz)
        data_off = 16 + nfiles * 24 + str_sz
        for off, sz, name_off, _ in entries:
            end = strtab.index(b"\x00", name_off)
            name = strtab[name_off:end].decode("utf-8", "replace")
            low = name.lower()
            if low.endswith(".tik") and sz >= 0x2B0:
                f.seek(data_off + off)
                tik = f.read(0x2B0)
                tkey = tik[0x180:0x190].hex()
                rid = tik[0x2A0:0x2B0].hex()
                if any(b != 0 for b in tik[0x180:0x190]):
                    extra_title_keys[rid] = tkey
            elif low.endswith(".nca"):
                dst = registered_dir / name
                if not dst.exists() or dst.stat().st_size != sz:
                    f.seek(data_off + off)
                    remaining = sz
                    with dst.open("wb") as out:
                        while remaining > 0:
                            chunk = f.read(min(4 * 1024 * 1024, remaining))
                            if not chunk:
                                break
                            out.write(chunk)
                            remaining -= len(chunk)
    marker.write_text(str(nsp_path), encoding="utf-8")


def merge_title_keys(keys_dst: Path, extra_title_keys: dict[str, str]) -> None:
    if not extra_title_keys:
        return
    tk_path = keys_dst / "title.keys"
    existing = tk_path.read_text(encoding="utf-8", errors="ignore") if tk_path.exists() else ""
    existing_low = existing.lower()
    additions = [
        f"{rid} = {tkey}"
        for rid, tkey in extra_title_keys.items()
        if rid.lower() not in existing_low
    ]
    if additions:
        sep = "" if (not existing or existing.endswith("\n")) else "\n"
        tk_path.write_text(existing + sep + "\n".join(additions) + "\n", encoding="utf-8")


def provision_yuzu_family(
    name: str,
    vsync_mode: str,
    updates_registered_dir: Path,
    extra_title_keys: dict[str, str],
    bootstrap_rom: Path,
) -> Path:
    exe, cfg_name = YUZU_FAMILY[name]
    user_dir = exe.parent / "user"
    keys_dst = user_dir / "keys"
    keys_dst.mkdir(parents=True, exist_ok=True)
    for k in ("prod.keys", "title.keys"):
        src = KEYS_DIR / k
        dst = keys_dst / k
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    merge_title_keys(keys_dst, extra_title_keys)

    fw_dst = user_dir / "nand" / "system" / "Contents" / "registered"
    if not fw_dst.exists():
        ensure_junction(fw_dst, FW_DIR.resolve())

    updates_registered_dir.mkdir(parents=True, exist_ok=True)
    upd_dst = user_dir / "nand" / "user" / "Contents" / "registered"
    if not upd_dst.exists():
        ensure_junction(upd_dst, updates_registered_dir.resolve())

    cfg_dir = user_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    sdl_cfg = cfg_dir / cfg_name
    if not sdl_cfg.exists() or sdl_cfg.stat().st_size < 2000:
        env0 = os.environ.copy()
        env0["SDL_AUDIODRIVER"] = "dummy"
        env0["SDL_AUDIO_DRIVER"] = "dummy"
        p0 = subprocess.Popen(
            [str(exe.resolve()), "-g", str(bootstrap_rom.resolve())],
            cwd=str(exe.parent.resolve()),
            env=env0,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2.5)
        p0.terminate()
        try:
            p0.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            p0.kill()
            p0.wait()

    is_unbounded = vsync_mode.lower() == "unbounded"
    if sdl_cfg.exists():
        txt = sdl_cfg.read_text(encoding="utf-8", errors="ignore")
        txt = set_ini_key(txt, "Core", "use_multi_core", "true")
        txt = set_ini_key(txt, "Core", "use_speed_limit", "false" if is_unbounded else "true")
        txt = set_ini_key(txt, "Core", "speed_limit", "9999" if is_unbounded else "100")
        txt = set_ini_key(txt, "Renderer", "backend", "1")
        txt = set_ini_key(txt, "Renderer", "use_vsync", "0" if is_unbounded else "2")
        txt = set_ini_key(txt, "Renderer", "use_disk_shader_cache", "true")
        txt = set_ini_key(txt, "Renderer", "use_vulkan_driver_pipeline_cache", "true")
        txt = set_ini_key(txt, "Renderer", "use_asynchronous_gpu_emulation", "true")
        txt = set_ini_key(txt, "Renderer", "use_asynchronous_shaders", "false")
        sdl_cfg.write_text(txt, encoding="utf-8")
    return exe


def run_emulator(
    emulator: str,
    bundle: GameBundle,
    data_root: Path,
    updates_registered_dir: Path,
    extra_title_keys: dict[str, str],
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
    ffmpeg_bin = Path("temp/ffmpeg-8.1-win64/ffmpeg-n8.1-latest-win64-lgpl-shared-8.1/bin")
    if ffmpeg_bin.exists():
        env["PATH"] = str(ffmpeg_bin.resolve()) + os.pathsep + env.get("PATH", "")

    cwd: str | None = None
    if emulator == "rust":
        data_dir = data_root / "rust"
        provision_data_dir(data_dir, is_ryubing=False, vsync_mode=vsync_mode)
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
    elif emulator == "ryubing":
        data_dir = data_root / "ryubing"
        provision_data_dir(data_dir, is_ryubing=True, vsync_mode=vsync_mode)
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
    else:
        exe = provision_yuzu_family(
            emulator, vsync_mode, updates_registered_dir, extra_title_keys, bundle.base
        )
        cwd = str(exe.parent.resolve())
        env["SDL_AUDIODRIVER"] = "dummy"
        env["SDL_AUDIO_DRIVER"] = "dummy"
        cmd = [str(exe.resolve()), "-g", str(bundle.base.resolve())]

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
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f_out, stderr=f_err)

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

                if hwnd == 0 and elapsed >= 1.5:
                    hwnd = find_main_window(proc.pid)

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
                    if hwnd == 0:
                        hwnd = find_main_window(proc.pid)
                    if hwnd:
                        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                    wait_s = 15.0 if emulator == "rust" else 6.0
                    try:
                        proc.wait(timeout=wait_s)
                        metrics.clean_exit = proc.returncode == 0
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
                # Process already terminated prior to cleanup kill.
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


def summarize_vs_field(title: str, vmode: str, runs: dict[str, RunMetrics]) -> None:
    """Print an honest gap/lead table for `rust` vs the best of all competitors."""
    ru = runs.get("rust")
    if ru is None:
        return
    comps = {k: v for k, v in runs.items() if k != "rust" and v.total_frames > 0}
    if not comps:
        print(f"   === [{vmode}] {title}: ALL competitors failed (0 frames) — Rust wins by default!")
        return

    best_fps_emu, best_fps_m = max(comps.items(), key=lambda kv: kv[1].steady_fps)
    best_p99_emu, best_p99_m = min(
        ((k, v) for k, v in comps.items() if v.p99_ms > 0),
        key=lambda kv: kv[1].p99_ms,
        default=("n/a", best_fps_m),
    )
    best_ttff_emu, best_ttff_m = min(
        ((k, v) for k, v in comps.items() if v.ttff_s is not None),
        key=lambda kv: kv[1].ttff_s or 999.0,
        default=("n/a", best_fps_m),
    )
    best_ram_emu, best_ram_m = min(comps.items(), key=lambda kv: kv[1].peak_ram_mb)
    best_cpu_emu, best_cpu_m = min(
        ((k, v) for k, v in comps.items() if v.cpu_ms_per_frame > 0),
        key=lambda kv: kv[1].cpu_ms_per_frame,
        default=("n/a", best_fps_m),
    )
    print(
        f"   === FIELD SUMMARY [{vmode}] {title}:\n"
        f"       SteadyFPS: rust={ru.steady_fps:6.1f} vs best={best_fps_emu}({best_fps_m.steady_fps:6.1f}) "
        f"[{'WIN' if ru.steady_fps >= best_fps_m.steady_fps * 0.99 else 'LOSS'}]\n"
        f"       P99 ms   : rust={ru.p99_ms:6.1f} vs best={best_p99_emu}({best_p99_m.p99_ms:6.1f}) "
        f"[{'WIN' if ru.p99_ms <= best_p99_m.p99_ms * 1.01 else 'LOSS'}]\n"
        f"       Warm TTFF: rust={str(ru.ttff_s):>6s} vs best={best_ttff_emu}({str(best_ttff_m.ttff_s):>6s}) "
        f"[{'WIN' if (ru.ttff_s or 999) <= (best_ttff_m.ttff_s or 999) * 1.01 else 'LOSS'}]\n"
        f"       Peak RAM : rust={ru.peak_ram_mb:5d}M vs best={best_ram_emu}({best_ram_m.peak_ram_mb:5d}M) "
        f"[{'WIN' if ru.peak_ram_mb <= best_ram_m.peak_ram_mb * 1.01 else 'LOSS'}]\n"
        f"       CPU ms/f : rust={ru.cpu_ms_per_frame:6.2f} vs best={best_cpu_emu}({best_cpu_m.cpu_ms_per_frame:6.2f}) "
        f"[{'WIN' if ru.cpu_ms_per_frame <= best_cpu_m.cpu_ms_per_frame * 1.01 else 'LOSS'}]",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified 6-emulator Switch H2H benchmark harness")
    parser.add_argument("--roms-dir", type=Path, default=DEFAULT_ROMS_DIR)
    parser.add_argument("--filter", type=str, required=True, help="Regex matching game display names")
    parser.add_argument("--emulators", nargs="+", default=ALL_EMULATORS, choices=ALL_EMULATORS)
    parser.add_argument("--out", type=Path, default=Path("temp/h2h_all"))
    parser.add_argument("--data-root", type=Path, default=Path("temp/h2h_all_data"))
    parser.add_argument("--cold-sec", type=float, default=30.0)
    parser.add_argument("--warm-sec", type=float, default=30.0)
    parser.add_argument(
        "--vsync-modes",
        nargs="+",
        default=["Unbounded", "Switch"],
        choices=["Switch", "Unbounded"],
    )
    parser.add_argument("--skip-cold", action="store_true")
    args = parser.parse_args()

    bundles = discover_library(args.roms_dir)
    pat = re.compile(args.filter, re.IGNORECASE)
    selected = [b for b in bundles if pat.search(b.display_name)]
    if not selected:
        print(f"No titles matched filter {args.filter!r}")
        return 1

    updates_registered_dir = args.data_root / "yuzu_updates_registered"
    extra_title_keys: dict[str, str] = {}
    need_yuzu_updates = any(e in YUZU_FAMILY for e in args.emulators)
    if need_yuzu_updates:
        for b in selected:
            if b.update is not None:
                print(f"Staging update NSP for Yuzu-family NAND: {b.update.name}", flush=True)
                extract_nsp_update_to_registered(b.update, updates_registered_dir, extra_title_keys)

    tid_map = resolve_title_ids(args.roms_dir)
    all_results: list[dict[str, Any]] = []

    print(f"Benchmarking {len(selected)} title(s) across: {', '.join(args.emulators)}")
    print(
        f"VSync modes: {args.vsync_modes} | cold={0 if args.skip_cold else args.cold_sec}s | warm={args.warm_sec}s"
    )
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
            for emu in args.emulators:
                print(
                    f"[{bundle.display_name}] COLD warmup ({emu}, {args.cold_sec:.0f}s)...",
                    flush=True,
                )
                m = run_emulator(
                    emu,
                    bundle,
                    args.data_root,
                    updates_registered_dir,
                    extra_title_keys,
                    game_out,
                    "cold",
                    "Unbounded",
                    args.cold_sec,
                    tid_hex,
                )
                all_results.append(asdict(m))
                print(
                    f"   -> {emu:8s} COLD | TTFF={str(m.ttff_s):>6s}s | f={m.total_frames:6d} | "
                    f"steady={m.steady_fps:6.1f}fps | P99={m.p99_ms:5.1f}ms | RAM={m.peak_ram_mb:5d}MB | "
                    f"CPU={m.cpu_time_s:5.1f}s ({m.cpu_ms_per_frame:5.2f}ms/f) | clean={m.clean_exit} rc={m.return_code}",
                    flush=True,
                )

        for vmode in args.vsync_modes:
            runs: dict[str, RunMetrics] = {}
            for emu in args.emulators:
                print(
                    f"[{bundle.display_name}] WARM ({emu}, VSync={vmode}, {args.warm_sec:.0f}s)...",
                    flush=True,
                )
                m = run_emulator(
                    emu,
                    bundle,
                    args.data_root,
                    updates_registered_dir,
                    extra_title_keys,
                    game_out,
                    "warm",
                    vmode,
                    args.warm_sec,
                    tid_hex,
                )
                runs[emu] = m
                all_results.append(asdict(m))
                print(
                    f"   -> {emu:8s} WARM [{vmode:9s}] | TTFF={str(m.ttff_s):>6s}s | f={m.total_frames:6d} | "
                    f"avg={m.avg_fps:6.1f} | steady={m.steady_fps:6.1f}fps | P50={m.p50_ms:5.1f}ms | "
                    f"P99={m.p99_ms:5.1f}ms (1%={m.low_1pct_fps:6.1f}) | jit={m.jitter_ms:4.1f} | "
                    f"RAM={m.peak_ram_mb:5d}MB | CPU={m.cpu_time_s:5.1f}s ({m.cpu_ms_per_frame:5.2f}ms/f) | "
                    f"clean={m.clean_exit} rc={m.return_code}",
                    flush=True,
                )
            summarize_vs_field(bundle.display_name, vmode, runs)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("=" * 126)
    print(f"Saved detailed 6-emulator results to {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
