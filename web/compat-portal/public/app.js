// SPDX-License-Identifier: MIT
// SwitchEmu Compatibility Database & Community Report Portal SPA

(() => {
    "use strict";

    const STATUS_META = {
        perfect: { label: "Perfect", color: "#10b981" },
        playable: { label: "Playable", color: "#00c3e3" },
        ingame: { label: "In-Game", color: "#f59e0b" },
        menus: { label: "Menus", color: "#a855f7" },
        boots: { label: "Boots", color: "#f97316" },
        nothing: { label: "Nothing", color: "#ef4444" },
    };

    const state = {
        console: "all",
        status: "all",
        gpu: "all",
        sort: "featured",
        q: "",
        tableView: false,
        games: [],
    };

    const $ = (id) => document.getElementById(id);

    function esc(str) {
        return String(str ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    /** Client-side privacy sanitizer matching SwitchEmu Rust + Worker guard. */
    function sanitizeLogLocally(raw) {
        if (!raw) return "";
        return raw
            .replace(/\r\n/g, "\n")
            .split("\n")
            .map((line) => {
                const lower = line.toLowerCase();
                if (
                    (lower.includes("_key") || lower.includes("master_key") || lower.includes("titlekek")) &&
                    line.includes("=")
                ) {
                    return "[REDACTED_KEY_LINE]";
                }
                return line
                    .replace(/[A-Za-z]:\\Users\\[^\\\s"'<>|]+/g, "<HOME>")
                    .replace(/[A-Za-z]:\/Users\/[^\/\s"'<>|]+/g, "<HOME>")
                    .replace(/\/(home|Users)\/[^\/\s"'<>|]+/g, "/<HOME>")
                    .replace(/([=:]\s*)[0-9a-fA-F]{32,}/g, "$1[REDACTED_HEX]");
            })
            .join("\n")
            .slice(0, 32768);
    }

    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("switchemu_compat_theme", theme);
        $("themeToggle").textContent = theme === "dark" ? "Light Theme" : "Dark Theme";
    }

    async function fetchStats() {
        const res = await fetch("/api/stats");
        if (!res.ok) return;
        const data = await res.json();
        $("statTotal").textContent = String(data.total_games);
        $("statSwitch2").textContent = String(data.consoles.switch2 ?? 0);
        $("statSwitch1").textContent = String(data.consoles.switch1 ?? 0);
        $("statReports").textContent = String(data.total_reports ?? 0);

        const total = Math.max(1, data.total_games);
        const playableOrBetter = (data.statuses.perfect ?? 0) + (data.statuses.playable ?? 0);
        const pct = ((playableOrBetter / total) * 100).toFixed(1);
        $("distSummary").textContent = `${playableOrBetter} / ${data.total_games} (${pct}%) Perfect or Playable`;

        const bar = $("distBar");
        const legend = $("distLegend");
        bar.innerHTML = "";
        legend.innerHTML = "";

        for (const [key, meta] of Object.entries(STATUS_META)) {
            const count = data.statuses[key] ?? 0;
            if (count > 0) {
                const seg = document.createElement("button");
                seg.type = "button";
                seg.className = "dist-seg";
                seg.style.width = `${(count / total) * 100}%`;
                seg.style.background = meta.color;
                seg.title = `${meta.label}: ${count} titles`;
                seg.addEventListener("click", () => selectStatus(key));
                bar.appendChild(seg);
            }
            const item = document.createElement("span");
            item.className = "dist-legend-item";
            item.innerHTML = `<span class="dot" style="background:${meta.color}"></span><strong>${meta.label}</strong> ${count}`;
            item.addEventListener("click", () => selectStatus(key));
            legend.appendChild(item);
        }
    }

    async function fetchGames() {
        const params = new URLSearchParams();
        if (state.q) params.set("q", state.q);
        if (state.console !== "all") params.set("console", state.console);
        if (state.status !== "all") params.set("status", state.status);
        if (state.gpu !== "all") params.set("gpu", state.gpu);
        params.set("sort", state.sort);

        const res = await fetch(`/api/games?${params.toString()}`);
        if (!res.ok) {
            $("resultsCount").textContent = "Failed to load games.";
            return;
        }
        const data = await res.json();
        state.games = data.games ?? [];
        $("resultsCount").textContent = `Showing ${state.games.length} title${state.games.length === 1 ? "" : "s"}`;
        renderGames();
    }

    function consoleBadgeHtml(consoleKey) {
        return consoleKey === "switch2"
            ? `<span class="badge badge-switch2">Switch 2</span>`
            : `<span class="badge badge-switch1">Switch 1</span>`;
    }

    function statusBadgeHtml(status) {
        const meta = STATUS_META[status] ?? { label: status };
        return `<span class="badge badge-${esc(status)}">${esc(meta.label)}</span>`;
    }

    function renderGames() {
        const container = $("gamesContainer");
        if (state.games.length === 0) {
            container.className = "";
            container.innerHTML = `<div class="controls-card" style="text-align:center;padding:36px;">
                <strong>No titles match your current filters.</strong>
                <p class="muted">Try clearing the search query or submit a new community report for your game!</p>
            </div>`;
            return;
        }

        if (state.tableView) {
            container.className = "games-table-wrap";
            const rows = state.games
                .map((g) => {
                    const fpsText =
                        g.verified_fps_unbounded != null
                            ? `${g.verified_fps_unbounded.toFixed(1)} FPS Unb`
                            : g.verified_fps_switch != null
                              ? `${g.verified_fps_switch.toFixed(1)} FPS Sw`
                              : "Verified";
                    return `<tr data-tid="${esc(g.title_id)}">
                        <td><strong>${esc(g.name)}</strong><div class="card-meta">${esc(g.title_id)}</div></td>
                        <td>${consoleBadgeHtml(g.console)}</td>
                        <td>${statusBadgeHtml(g.status)}</td>
                        <td>${esc(g.verified_resolution || "1920x1080")}</td>
                        <td>${esc(fpsText)}</td>
                        <td>${esc(g.report_count ?? 0)}</td>
                    </tr>`;
                })
                .join("");
            container.innerHTML = `<table class="games-table">
                <thead>
                    <tr><th>Title</th><th>Console</th><th>Status</th><th>Resolution</th><th>Live 3D FPS</th><th>Reports</th></tr>
                </thead>
                <tbody>${rows}</tbody>
            </table>`;
            container.querySelectorAll("tbody tr").forEach((tr) => {
                tr.addEventListener("click", () => openGameDetail(tr.dataset.tid));
            });
            return;
        }

        container.className = "games-grid";
        container.innerHTML = state.games
            .map((g) => {
                const thumb = g.screenshot_url
                    ? `<img src="${esc(g.screenshot_url)}" alt="${esc(g.name)} live 3D capture" loading="lazy" />`
                    : `<div class="card-placeholder"><img src="/branding/logo-icon.png" alt="" /><span>${esc(g.verified_resolution || "1920x1080")} Live 3D</span></div>`;

                const metrics = [];
                if (g.verified_fps_unbounded != null) {
                    const mult = g.switch_hw_target_hz > 0 ? (g.verified_fps_unbounded / g.switch_hw_target_hz).toFixed(2) : null;
                    metrics.push(`<span class="badge badge-metric">${g.verified_fps_unbounded.toFixed(1)} FPS${mult ? ` (${mult}× HW)` : ""}</span>`);
                } else if (g.verified_fps_switch != null) {
                    metrics.push(`<span class="badge badge-metric">${g.verified_fps_switch.toFixed(1)} FPS</span>`);
                }
                if (g.verified_resolution) {
                    metrics.push(`<span class="badge badge-metric">${esc(g.verified_resolution)}</span>`);
                }
                if ((g.report_count ?? 0) > 0) {
                    metrics.push(`<span class="badge badge-metric">${g.report_count} report${g.report_count === 1 ? "" : "s"}</span>`);
                }

                return `<article class="game-card console-${esc(g.console)}" data-tid="${esc(g.title_id)}">
                    <div class="card-thumb">
                        ${thumb}
                        <div class="thumb-badges">
                            ${consoleBadgeHtml(g.console)}
                            ${statusBadgeHtml(g.status)}
                        </div>
                    </div>
                    <div class="card-body">
                        <div class="card-title">${esc(g.name)}</div>
                        <div class="card-meta">${esc(g.title_id)} • ${esc(g.format)} • v${esc(g.display_version || "1.0.0")}</div>
                        <div class="muted">${esc(g.verified_scene || g.notes || "Visually verified in live 3D gameplay.")}</div>
                        <div class="card-fps-row">${metrics.join("")}</div>
                    </div>
                </article>`;
            })
            .join("");

        container.querySelectorAll(".game-card").forEach((card) => {
            card.addEventListener("click", () => openGameDetail(card.dataset.tid));
        });
    }

    async function fetchRecentReports() {
        const res = await fetch("/api/reports/recent");
        if (!res.ok) return;
        const data = await res.json();
        const list = $("recentReports");
        const reports = data.reports ?? [];
        if (reports.length === 0) {
            list.innerHTML = `<div class="muted">No community reports yet — click "Submit Report" to add the first one!</div>`;
            return;
        }
        list.innerHTML = reports
            .map(
                (r) => `<div class="report-item">
                    <div class="report-item-top">
                        <span class="report-item-title">${esc(r.title_name)}</span>
                        ${statusBadgeHtml(r.status)}
                    </div>
                    <div class="report-item-hw">
                        ${consoleBadgeHtml(r.console)}
                        &nbsp;${esc(r.gpu_model)} • ${esc(r.os)} • v${esc(r.emulator_version)}${r.avg_fps != null ? ` • ${r.avg_fps} FPS` : ""}
                    </div>
                    <div class="report-item-notes">${esc(r.notes || "Verified gameplay report.")}</div>
                </div>`
            )
            .join("");
    }

    async function openGameDetail(titleId) {
        const res = await fetch(`/api/games/${encodeURIComponent(titleId)}`);
        if (!res.ok) return;
        const { game, reports } = await res.json();

        $("detailBadges").innerHTML = `${consoleBadgeHtml(game.console)} ${statusBadgeHtml(game.status)} <span class="badge badge-metric">${esc(game.format)}</span> <span class="badge badge-metric">v${esc(game.verified_version)}</span>`;
        $("detailTitle").textContent = game.name;
        $("detailSub").textContent = `Title ID: ${game.title_id} • ${game.publisher || "Nintendo Switch Software"} • Game v${game.display_version}`;

        const shotHtml = game.screenshot_url
            ? `<img class="detail-shot" src="${esc(game.screenshot_url)}" alt="${esc(game.name)} verified live 3D screenshot" />`
            : "";

        const tele = [
            ["Resolution", game.verified_resolution || "1920x1080"],
            ["Switch HW Target", `${game.switch_hw_target_hz} Hz`],
            ["Switch VSync FPS", game.verified_fps_switch != null ? `${game.verified_fps_switch.toFixed(2)} FPS` : "Verified"],
            ["Unbounded FPS", game.verified_fps_unbounded != null ? `${game.verified_fps_unbounded.toFixed(2)} FPS` : "—"],
            ["Frame P50 / P99", game.verified_p50_ms != null ? `${game.verified_p50_ms} / ${game.verified_p99_ms} ms` : "—"],
            ["1% Low / Jitter", game.verified_low1_fps != null ? `${game.verified_low1_fps} FPS / ${game.verified_jitter_ms} ms` : "—"],
            ["Peak RAM", game.verified_peak_ram_mb != null ? `${game.verified_peak_ram_mb} MB` : "—"],
        ]
            .map(([k, v]) => `<div class="tele-cell"><div class="tele-k">${esc(k)}</div><div class="tele-v">${esc(v)}</div></div>`)
            .join("");

        const reportsHtml =
            reports.length === 0
                ? `<p class="muted">No community reports yet for this title. Be the first to share your GPU/OS benchmark!</p>`
                : reports
                      .map(
                          (r) => `<div class="report-item" style="margin-bottom:10px;">
                              <div class="report-item-top">
                                  <strong>${esc(r.gpu_model)} (${esc(r.os)})</strong>
                                  ${statusBadgeHtml(r.status)}
                              </div>
                              <div class="report-item-hw">
                                  SwitchEmu v${esc(r.emulator_version)} • ${esc(r.graphics_backend)} • ${r.docked ? "Docked" : "Handheld"} ${r.resolution_scale}x • ${esc(r.vsync_mode)}${r.avg_fps != null ? ` • ${r.avg_fps} FPS` : ""} • ${esc(r.created_at)}
                              </div>
                              <div class="report-item-notes">${esc(r.notes || "")}</div>
                              ${r.sanitized_log ? `<details style="margin-top:8px;"><summary class="muted">Sanitized Log Excerpt (expires ${esc(r.log_expires_at || "90d")})</summary><pre class="log-preview">${esc(r.sanitized_log)}</pre></details>` : ""}
                          </div>`
                      )
                      .join("");

        $("detailBody").innerHTML = `
            ${shotHtml}
            <div class="telemetry-grid">${tele}</div>
            <p><strong>Verified Live 3D Scene:</strong> ${esc(game.verified_scene || game.notes)}</p>
            ${game.notes && game.notes !== game.verified_scene ? `<p class="muted">${esc(game.notes)}</p>` : ""}
            <div style="display:flex;justify-content:space-between;align-items:center;margin:18px 0 12px;gap:10px;flex-wrap:wrap;">
                <h3 style="margin:0;">Community Reports (${reports.length})</h3>
                <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    <button id="copyTidBtn" type="button" class="btn btn-ghost">Copy Title ID</button>
                    <button id="detailReportBtn" type="button" class="btn btn-primary">+ Submit Report for This Game</button>
                </div>
            </div>
            <div>${reportsHtml}</div>
        `;

        $("copyTidBtn").addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(game.title_id);
                $("copyTidBtn").textContent = "Copied!";
                setTimeout(() => {
                    $("copyTidBtn").textContent = "Copy Title ID";
                }, 1500);
            } catch {
                $("copyTidBtn").textContent = game.title_id;
            }
        });
        $("detailReportBtn").addEventListener("click", () => {
            closeModal("detailModal");
            openSubmitModal({
                title_id: game.title_id,
                title_name: game.name,
                console: game.console,
                game_version: game.display_version,
                status: game.status,
            });
        });
        openModal("detailModal");
    }

    function openModal(id) {
        $(id).classList.remove("hidden");
    }

    function closeModal(id) {
        $(id).classList.add("hidden");
    }

    function openSubmitModal(prefill = {}) {
        $("submitFeedback").className = "feedback hidden";
        if (prefill.title_id) $("fTitleId").value = prefill.title_id;
        if (prefill.title_name) $("fTitleName").value = prefill.title_name;
        if (prefill.console) $("fConsole").value = prefill.console;
        if (prefill.status) $("fStatus").value = prefill.status;
        if (prefill.emu_version) $("fEmuVer").value = prefill.emu_version;
        if (prefill.game_version) $("fGameVer").value = prefill.game_version;
        if (prefill.os) $("fOs").value = prefill.os;
        if (prefill.gpu) $("fGpu").value = prefill.gpu;
        if (prefill.backend) $("fBackend").value = prefill.backend;
        if (prefill.vsync) $("fVsync").value = prefill.vsync;
        if (prefill.docked !== undefined) $("fDocked").value = String(prefill.docked);
        if (prefill.res_scale) $("fResScale").value = String(prefill.res_scale);
        if (prefill.fps) $("fAvgFps").value = String(prefill.fps);
        openModal("submitModal");
    }

    function selectStatus(status) {
        state.status = state.status === status ? "all" : status;
        document.querySelectorAll("#statusPills .pill").forEach((p) => {
            p.classList.toggle("active", p.dataset.status === state.status);
        });
        fetchGames();
    }

    function selectConsole(consoleKey) {
        state.console = consoleKey;
        document.querySelectorAll("#consoleTabs .seg-btn").forEach((b) => {
            b.classList.toggle("active", b.dataset.console === consoleKey);
        });
        fetchGames();
    }

    function wireEvents() {
        const savedTheme = localStorage.getItem("switchemu_compat_theme") || "dark";
        applyTheme(savedTheme);

        $("themeToggle").addEventListener("click", () => {
            const cur = document.documentElement.getAttribute("data-theme") || "dark";
            applyTheme(cur === "dark" ? "light" : "dark");
        });

        $("openSubmitBtn").addEventListener("click", () => openSubmitModal());
        $("heroSubmitBtn").addEventListener("click", () => openSubmitModal());
        $("heroSwitch2Btn").addEventListener("click", () => {
            selectConsole("switch2");
            $("gamesContainer").scrollIntoView({ behavior: "smooth" });
        });

        let searchTimer = null;
        $("searchInput").addEventListener("input", (ev) => {
            state.q = ev.target.value.trim();
            clearTimeout(searchTimer);
            searchTimer = setTimeout(fetchGames, 140);
        });

        document.querySelectorAll("#consoleTabs .seg-btn").forEach((btn) => {
            btn.addEventListener("click", () => selectConsole(btn.dataset.console));
        });

        document.querySelectorAll("#statusPills .pill").forEach((pill) => {
            pill.addEventListener("click", () => {
                state.status = pill.dataset.status;
                document.querySelectorAll("#statusPills .pill").forEach((p) => {
                    p.classList.toggle("active", p.dataset.status === state.status);
                });
                fetchGames();
            });
        });

        $("gpuFilter").addEventListener("change", (ev) => {
            state.gpu = ev.target.value;
            fetchGames();
        });

        $("sortSelect").addEventListener("change", (ev) => {
            state.sort = ev.target.value;
            fetchGames();
        });

        $("viewToggle").addEventListener("click", () => {
            state.tableView = !state.tableView;
            $("viewToggle").textContent = state.tableView ? "Card View" : "Table View";
            renderGames();
        });

        document.querySelectorAll("[data-close]").forEach((el) => {
            el.addEventListener("click", () => closeModal(el.dataset.close));
        });

        document.addEventListener("keydown", (ev) => {
            if (ev.key === "Escape") {
                closeModal("detailModal");
                closeModal("submitModal");
                closeModal("dumpModal");
            }
        });

        $("fLogFile").addEventListener("change", async (ev) => {
            const file = ev.target.files?.[0];
            if (!file) return;
            const text = await file.text();
            const clean = sanitizeLogLocally(text);
            $("fLog").value = clean;
            $("logPrivacyBadge").textContent = `Loaded & sanitized ${file.name} (${clean.length} chars) locally in browser.`;
        });

        $("fLog").addEventListener("blur", () => {
            const raw = $("fLog").value;
            if (raw.trim().length > 0) {
                $("fLog").value = sanitizeLogLocally(raw);
            }
        });

        $("reportForm").addEventListener("submit", async (ev) => {
            ev.preventDefault();
            const btn = $("submitBtn");
            const fb = $("submitFeedback");
            btn.disabled = true;
            fb.className = "feedback hidden";

            const sanitizedLog = sanitizeLogLocally($("fLog").value);
            const avgFpsVal = $("fAvgFps").value.trim();

            const payload = {
                title_id: $("fTitleId").value.trim().toLowerCase(),
                title_name: $("fTitleName").value.trim(),
                console: $("fConsole").value,
                status: $("fStatus").value,
                emulator_version: $("fEmuVer").value.trim(),
                game_version: $("fGameVer").value.trim(),
                os: $("fOs").value,
                gpu_model: $("fGpu").value.trim(),
                graphics_backend: $("fBackend").value,
                docked: $("fDocked").value === "1",
                resolution_scale: Number($("fResScale").value) || 1.0,
                vsync_mode: $("fVsync").value,
                avg_fps: avgFpsVal ? Number(avgFpsVal) : null,
                notes: sanitizeLogLocally($("fNotes").value),
                sanitized_log: sanitizedLog || null,
            };

            try {
                const res = await fetch("/api/reports", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
                const body = await res.json();
                if (!res.ok) {
                    fb.textContent = body.error || "Submission failed.";
                    fb.className = "feedback err";
                } else {
                    fb.textContent = `Report published! ID: ${body.id.slice(0, 8)}… Thank you for contributing to SwitchEmu.`;
                    fb.className = "feedback ok";
                    $("fNotes").value = "";
                    $("fLog").value = "";
                    await Promise.all([fetchStats(), fetchGames(), fetchRecentReports()]);
                }
            } catch (err) {
                fb.textContent = `Network error: ${err}`;
                fb.className = "feedback err";
            } finally {
                btn.disabled = false;
            }
        });

        // Support deep-linked pre-fill from SwitchEmu GUI & Big Picture Mode (?submit=1&...)
        const qs = new URLSearchParams(window.location.search);
        if (qs.get("submit") === "1") {
            openSubmitModal({
                title_id: qs.get("title_id") || "",
                title_name: qs.get("title_name") || "",
                console: qs.get("console") || "switch2",
                status: qs.get("status") || "playable",
                emu_version: qs.get("emu_version") || "0.3.0",
                game_version: qs.get("game_version") || "1.0.0",
                os: qs.get("os") || "Windows",
                gpu: qs.get("gpu") || "",
                backend: qs.get("backend") || "Vulkan",
                vsync: qs.get("vsync") || "Switch",
                docked: qs.get("docked") || "1",
                res_scale: qs.get("res_scale") || "1.0",
                fps: qs.get("fps") || "",
            });
        }

        // Support deep-linked Diagnostic / Crash Dump viewer (?dump=DUMP-YYYYMMDD-XXXXXX)
        const dumpParam = qs.get("dump");
        if (dumpParam) {
            openDumpViewer(dumpParam);
        }
    }

    async function openDumpViewer(dumpId) {
        $("dumpModalTitle").textContent = `Diagnostic Dump ${dumpId}`;
        $("dumpModalSub").textContent = "Loading sanitized dump bundle…";
        $("dumpModalBody").innerHTML = `<p class="muted">Fetching dump metadata…</p>`;
        openModal("dumpModal");

        try {
            const res = await fetch(`/api/dumps/${encodeURIComponent(dumpId)}`);
            const data = await res.json();
            if (!res.ok || !data.dump) {
                $("dumpModalSub").textContent = "Not found or expired";
                $("dumpModalBody").innerHTML = `<p class="muted">${esc(data.error || "This diagnostic dump has expired or does not exist.")}</p>`;
                return;
            }
            const d = data.dump;
            $("dumpModalTitle").textContent = `${d.id} — ${d.kind.replace(/_/g, " ").toUpperCase()}`;
            $("dumpModalSub").textContent = `SwitchEmu v${d.emulator_version} • ${d.os} (${d.cpu_arch || "x86_64"}) • ${d.gpu_model} • Created ${d.created_at} • Expires ${d.expires_at}`;

            const issueUrl = `https://github.com/RandyNorthrup/ryujinx-rust/issues/new?template=${encodeURIComponent(d.kind === "crash_dump" ? "crash_dump.yml" : "bug_report.yml")}&dump_id=${encodeURIComponent(`${d.id} (${window.location.origin}/?dump=${d.id})`)}&title_info=${encodeURIComponent(d.title_name ? `${d.title_name} (${d.title_id})` : "SwitchEmu Application")}`;

            $("dumpModalBody").innerHTML = `
                <div class="telemetry-grid">
                    <div class="tele-cell"><div class="tele-k">Console</div><div class="tele-v">${esc(d.console)}</div></div>
                    <div class="tele-cell"><div class="tele-k">Title</div><div class="tele-v">${esc(d.title_name || "Application / Launcher")}</div></div>
                    <div class="tele-cell"><div class="tele-k">Title ID</div><div class="tele-v">${esc(d.title_id || "—")}</div></div>
                    <div class="tele-cell"><div class="tele-k">Backend</div><div class="tele-v">${esc(d.graphics_backend || "Vulkan")}</div></div>
                </div>
                ${d.summary ? `<p><strong>Summary:</strong> ${esc(d.summary)}</p>` : ""}
                <div style="display:flex;gap:8px;flex-wrap:wrap;margin:12px 0;">
                    <a class="btn btn-primary" href="${esc(issueUrl)}" target="_blank" rel="noopener">File GitHub Issue with This Dump</a>
                    <a class="btn btn-ghost" href="https://discord.gg/UJwzDaa5aY" target="_blank" rel="noopener">Discuss in Discord (#crash-dumps)</a>
                </div>
                ${d.panic_info ? `<details open style="margin-top:10px;"><summary><strong>Captured Panic / Backtrace</strong></summary><pre class="log-preview">${esc(d.panic_info)}</pre></details>` : ""}
                ${d.sanitized_config ? `<details style="margin-top:10px;"><summary><strong>Sanitized Config.json</strong></summary><pre class="log-preview">${esc(d.sanitized_config)}</pre></details>` : ""}
                ${d.sanitized_log ? `<details style="margin-top:10px;"><summary><strong>Sanitized Session Log Tail</strong></summary><pre class="log-preview">${esc(d.sanitized_log)}</pre></details>` : ""}
            `;
        } catch (err) {
            $("dumpModalSub").textContent = "Error loading dump";
            $("dumpModalBody").innerHTML = `<p class="muted">Failed to fetch dump: ${esc(err)}</p>`;
        }
    }

    document.addEventListener("DOMContentLoaded", () => {
        wireEvents();
        fetchStats();
        fetchGames();
        fetchRecentReports();
    });
})();
