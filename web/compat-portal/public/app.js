// SPDX-License-Identifier: MIT
// SwitchEmu Compatibility Database & Community Report Portal SPA

(() => {
    "use strict";

    const STATUS_META = {
        playable: {
            label: "Playable",
            desc: "Playable in live gameplay; may have minor glitches, performance dips, or untested late-game sections.",
        },
        ingame: {
            label: "In-Game",
            desc: "Enters live gameplay, but exhibits notable visual, audio, performance, or progression bugs.",
        },
        menus: {
            label: "Menus",
            desc: "Boots to title screen, menus, or loading screens without reaching playable gameplay yet.",
        },
        boots: {
            label: "Boots",
            desc: "Displays boot logos or crashes/hangs shortly after launch.",
        },
        nothing: {
            label: "Nothing",
            desc: "Black screen, immediate crash, or fails to boot.",
        },
        perfect: {
            label: "Perfect",
            desc: "Strictly reserved for titles proven 100% start-to-finish with zero visual, audio, save, or stability issues.",
        },
        untested: {
            label: "Untested",
            desc: "Listed in the official Switch 1 & Switch 2 library — not yet tested on SwitchEmu.",
        },
    };

    /** Community submissions have a random UUID; project lab runs have readable ids. */
    const isCommunityReport = (r) => /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(r.id ?? "");
    const reportSource = (r) => (isCommunityReport(r) ? "Community report" : "SwitchEmu lab run");

    const TESTED_ORDER = ["perfect", "playable", "ingame", "menus", "boots", "nothing"];

    const state = {
        console: "all",
        status: "all",
        testedOnly: false,
        gpu: "all",
        sort: "featured",
        q: "",
        page: 1,
        limit: 48,
        total: 0,
        totalPages: 1,
        tableView: false,
        games: [],
    };

    // Public API responses are cached for a few minutes. After a submission, skip the cache so the
    // person who just reported sees the new numbers.
    let fetchCache = "default";

    const $ = (id) => document.getElementById(id);

    function esc(str) {
        return String(str ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function fmtNum(n) {
        return Number(n ?? 0).toLocaleString("en-US");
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

    async function fetchStats() {
        const res = await fetch("/api/stats", { cache: fetchCache });
        if (!res.ok) return;
        const data = await res.json();
        $("statTotal").textContent = fmtNum(data.total_games);
        $("statTested").textContent = fmtNum(data.tested_games);
        $("statSwitch2").textContent = fmtNum(data.consoles?.switch2 ?? 0);
        $("statReports").textContent = fmtNum(data.total_reports ?? 0);

        const testedTotal = Math.max(1, data.tested_games ?? 0);
        const playableOrBetter = (data.statuses?.perfect ?? 0) + (data.statuses?.playable ?? 0);
        const untestedCount = data.statuses?.untested ?? 0;
        // A browser may still hold a cached response from before these two counts existed. Leave them out then.
        const evidence =
            data.measured_games == null
                ? ""
                : `${fmtNum(data.measured_games)} with measured FPS • ${fmtNum(data.initial_check_games)} initial check only • `;
        $("distSummary").textContent =
            `${fmtNum(playableOrBetter)} of ${fmtNum(data.tested_games)} tested rated Playable • ${evidence}${fmtNum(untestedCount)} untested`;

        const bar = $("distBar");
        const legend = $("distLegend");
        bar.innerHTML = "";
        legend.innerHTML = "";

        // Break down tested games only, because untested ones would fill the whole bar
        for (const key of TESTED_ORDER) {
            const meta = STATUS_META[key];
            const count = data.statuses?.[key] ?? 0;
            if (count > 0) {
                const seg = document.createElement("button");
                seg.type = "button";
                seg.className = "dist-seg";
                seg.style.width = `${(count / testedTotal) * 100}%`;
                seg.style.background = `var(--dot-${key})`;
                seg.title = `${meta.label}: ${fmtNum(count)} tested titles`;
                seg.addEventListener("click", () => selectStatus(key));
                bar.appendChild(seg);
            }
        }

        for (const key of [...TESTED_ORDER, "untested"]) {
            const meta = STATUS_META[key];
            const count = data.statuses?.[key] ?? 0;
            const item = document.createElement("span");
            item.className = "dist-legend-item";
            item.innerHTML = `<span class="dot" style="background:var(--dot-${key})"></span><strong>${meta.label}</strong> ${fmtNum(count)}`;
            item.addEventListener("click", () => selectStatus(key));
            legend.appendChild(item);
        }
    }

    /** Filters that differ from the defaults. Used for both the API call and the page URL. */
    function filterParams() {
        const params = new URLSearchParams();
        if (state.q) params.set("q", state.q);
        if (state.console !== "all") params.set("console", state.console);
        if (state.status !== "all") params.set("status", state.status);
        if (state.testedOnly && state.status === "all") params.set("tested", "only");
        if (state.gpu !== "all") params.set("gpu", state.gpu);
        if (state.sort !== "featured") params.set("sort", state.sort);
        if (state.page > 1) params.set("page", String(state.page));
        return params;
    }

    function listUrl() {
        const qs = filterParams().toString();
        return qs ? `/?${qs}` : "/";
    }

    /** Keep the address bar shareable without adding a history entry for every keystroke. */
    function syncUrl() {
        if (!openGameId) history.replaceState({}, "", listUrl());
    }

    /** Apply filters from a link such as /?q=zelda&console=switch2 (also used by SearchAction). */
    function readFiltersFromUrl() {
        const qs = new URLSearchParams(window.location.search);
        const pick = (name, allowed, fallback) => {
            const value = (qs.get(name) ?? "").toLowerCase();
            return allowed.includes(value) ? value : fallback;
        };
        // These two links open a dialog, and reuse "console"/"status" for its form fields.
        if (qs.has("submit") || qs.has("dump")) return;
        state.q = (qs.get("q") ?? "").trim().slice(0, 200);
        state.console = pick("console", ["switch1", "switch2"], "all");
        state.status = pick("status", Object.keys(STATUS_META), "all");
        state.testedOnly = qs.get("tested") === "only" || qs.get("status") === "tested";
        state.gpu = [...$("gpuFilter").options].find((o) => o.value.toLowerCase() === pick("gpu", ["intel", "nvidia", "amd", "apple"], "all"))?.value ?? "all";
        state.sort = pick("sort", [...$("sortSelect").options].map((o) => o.value), "featured");
        const page = Number(qs.get("page"));
        state.page = Number.isInteger(page) && page > 0 ? page : 1;

        $("searchInput").value = state.q;
        $("gpuFilter").value = state.gpu;
        $("sortSelect").value = state.sort;
        markActive("#scopeTabs .seg-btn", "scope", state.testedOnly ? "only" : "all");
        markActive("#consoleTabs .seg-btn", "console", state.console);
        markActive("#statusPills .pill", "status", state.status);
    }

    function markActive(selector, key, value) {
        document.querySelectorAll(selector).forEach((el) => {
            const active = el.dataset[key] === value;
            el.classList.toggle("active", active);
            el.setAttribute("aria-pressed", String(active));
        });
    }

    let gamesRequest = 0;

    async function fetchGames() {
        const params = filterParams();
        params.set("limit", String(state.limit));
        const ticket = ++gamesRequest;

        const res = await fetch(`/api/games?${params.toString()}`, { cache: fetchCache });
        if (ticket !== gamesRequest) return; // A newer search has started; drop this answer.
        if (!res.ok) {
            $("resultsCount").textContent = "Failed to load games.";
            return;
        }
        const data = await res.json();
        state.games = data.games ?? [];
        state.total = data.total ?? state.games.length;
        state.page = data.page ?? 1;
        state.totalPages = data.total_pages ?? 1;

        const startIdx = state.total === 0 ? 0 : (state.page - 1) * state.limit + 1;
        const endIdx = (state.page - 1) * state.limit + state.games.length;
        const summary = `Showing ${fmtNum(startIdx)}–${fmtNum(endIdx)} of ${fmtNum(state.total)} title${state.total === 1 ? "" : "s"}`;
        $("resultsCount").textContent = summary;
        $("resultsSummaryBottom").textContent = summary;

        renderPager($("pagerTop"));
        renderPager($("pagerBottom"));
        // The first default view is already in the HTML. Leave it alone to avoid a repaint.
        const container = $("gamesContainer");
        if (container.dataset.ssr === "1" && listUrl() === "/") {
            delete container.dataset.ssr;
            return;
        }
        delete container.dataset.ssr;
        renderGames();
    }

    function refreshGames() {
        syncUrl();
        return fetchGames();
    }

    function renderPager(el) {
        if (!el) return;
        if (state.totalPages <= 1) {
            el.innerHTML = "";
            return;
        }
        el.innerHTML = `
            <button type="button" class="btn btn-ghost btn-sm" data-page="1" ${state.page <= 1 ? "disabled" : ""}>« First</button>
            <button type="button" class="btn btn-ghost btn-sm" data-page="${state.page - 1}" ${state.page <= 1 ? "disabled" : ""}>‹ Prev</button>
            <span class="pager-info">Page ${fmtNum(state.page)} / ${fmtNum(state.totalPages)}</span>
            <button type="button" class="btn btn-ghost btn-sm" data-page="${state.page + 1}" ${state.page >= state.totalPages ? "disabled" : ""}>Next ›</button>
            <button type="button" class="btn btn-ghost btn-sm" data-page="${state.totalPages}" ${state.page >= state.totalPages ? "disabled" : ""}>Last »</button>
        `;
        el.querySelectorAll("button[data-page]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const next = Number(btn.dataset.page);
                if (next >= 1 && next <= state.totalPages && next !== state.page) {
                    state.page = next;
                    refreshGames();
                    $("gamesContainer").scrollIntoView({ behavior: "smooth", block: "start" });
                }
            });
        });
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

    // Keep in sync with isInitialCheck() in src/data.ts.
    const isInitialCheck = (g) =>
        g.status !== "untested" &&
        Boolean(g.verified_scene) &&
        g.verified_fps_unbounded == null &&
        g.verified_fps_switch == null &&
        !g.screenshot_url;

    function renderGames() {
        const container = $("gamesContainer");
        if (state.games.length === 0) {
            container.className = "";
            container.innerHTML = `<div class="controls-card" style="text-align:center;padding:36px;">
                <strong>No titles match your current filters.</strong>
                <p class="muted">Try clearing the search query, switching to All Catalog, or submitting a new community report.</p>
            </div>`;
            return;
        }

        if (state.tableView) {
            container.className = "games-table-wrap";
            const rows = state.games
                .map((g) => {
                    const artUrl = g.box_art_url || g.banner_url || g.screenshot_url || "/branding/logo-icon.png";
                    const fallback = g.banner_url || "/branding/logo-icon.png";
                    const fpsText =
                        g.verified_fps_unbounded != null
                            ? `${g.verified_fps_unbounded.toFixed(1)} FPS`
                            : g.verified_fps_switch != null
                              ? `${g.verified_fps_switch.toFixed(1)} FPS`
                              : g.status === "untested"
                                ? "—"
                                : "Not measured";
                    return `<tr data-tid="${esc(g.title_id)}">
                        <td>
                            <div class="table-title-cell">
                                <img class="table-thumb" src="${esc(artUrl)}" data-fallback="${esc(fallback)}" alt="" width="44" height="44" loading="lazy" referrerpolicy="no-referrer" />
                                <div>
                                    <a href="/game/${esc(g.title_id)}" data-tid="${esc(g.title_id)}"><strong>${esc(g.name)}</strong></a>
                                    <div class="card-meta">${esc(g.title_id)}${g.publisher ? ` • ${esc(g.publisher)}` : ""}</div>
                                </div>
                            </div>
                        </td>
                        <td>${consoleBadgeHtml(g.console)}</td>
                        <td>${statusBadgeHtml(g.status)}</td>
                        <td>${esc(g.release_date || "—")}</td>
                        <td>${esc(fpsText)}</td>
                        <td>${esc(g.report_count ?? 0)}</td>
                    </tr>`;
                })
                .join("");
            container.innerHTML = `<table class="games-table">
                <thead>
                    <tr><th>Title</th><th>Console</th><th>Status</th><th>Release</th><th>Live FPS</th><th>Reports</th></tr>
                </thead>
                <tbody>${rows}</tbody>
            </table>`;
            return;
        }

        container.className = "games-grid";
        container.innerHTML = state.games
            .map((g) => {
                const artUrl = g.box_art_url || g.banner_url || g.screenshot_url || "";
                const fallback = g.banner_url || g.screenshot_url || "/branding/logo-icon.png";
                const thumb = artUrl
                    ? `<img class="boxart-img" src="${esc(artUrl)}" data-fallback="${esc(fallback)}" alt="" width="300" height="300" loading="lazy" referrerpolicy="no-referrer" />`
                    : `<div class="card-placeholder"><img src="/branding/logo-icon.png" alt="" width="52" height="52" /><span>${esc(g.name)}</span></div>`;

                const metrics = [];
                if (g.verified_fps_unbounded != null) {
                    metrics.push(`<span class="badge badge-metric">${g.verified_fps_unbounded.toFixed(1)} FPS</span>`);
                } else if (g.verified_fps_switch != null) {
                    metrics.push(`<span class="badge badge-metric">${g.verified_fps_switch.toFixed(1)} FPS</span>`);
                }
                if (isInitialCheck(g)) {
                    metrics.push(`<span class="badge badge-metric">Initial check only</span>`);
                }
                if (g.release_date) {
                    metrics.push(`<span class="badge badge-metric">${esc(g.release_date.slice(0, 4))}</span>`);
                }
                if ((g.report_count ?? 0) > 0) {
                    metrics.push(`<span class="badge badge-metric">${g.report_count} report${g.report_count === 1 ? "" : "s"}</span>`);
                }

                const bottomBadges = g.screenshot_url
                    ? `<div class="thumb-badges-bottom"><span class="badge badge-live-shot">Live Capture</span></div>`
                    : "";

                const subtitle =
                    g.status === "untested"
                        ? g.genres || "Awaiting community test report"
                        : g.verified_scene || g.notes || STATUS_META[g.status]?.desc || "";

                // Keep in sync with renderCard() in src/pages.ts, which renders the first view.
                return `<a class="game-card console-${esc(g.console)}" href="/game/${esc(g.title_id)}" data-tid="${esc(g.title_id)}">
                    <div class="card-boxart">
                        ${thumb}
                        <div class="thumb-badges">
                            ${consoleBadgeHtml(g.console)}
                            ${statusBadgeHtml(g.status)}
                        </div>
                        ${bottomBadges}
                    </div>
                    <div class="card-body">
                        <h3 class="card-title">${esc(g.name)}</h3>
                        <div class="card-pub">${esc(g.publisher || (g.console === "switch2" ? "Nintendo Switch 2 Software" : "Nintendo Switch Software"))}</div>
                        <div class="card-meta">${esc(g.title_id)}</div>
                        ${subtitle ? `<div class="card-note-clip">${esc(subtitle)}</div>` : ""}
                        <div class="card-fps-row">${metrics.join("")}</div>
                    </div>
                </a>`;
            })
            .join("");
    }

    async function fetchRecentReports() {
        const res = await fetch("/api/reports/recent");
        if (!res.ok) return;
        const data = await res.json();
        const list = $("recentReports");
        const reports = data.reports ?? [];
        if (reports.length === 0) {
            list.innerHTML = `<div class="muted">No test reports yet — click "Submit Report" to add the first one!</div>`;
            return;
        }
        list.innerHTML = reports
            .map(
                (r) => `<div class="report-item">
                    <div class="report-item-top">
                        <a class="report-item-title" href="/game/${esc(r.title_id)}" data-tid="${esc(r.title_id)}">${esc(r.title_name)}</a>
                        ${statusBadgeHtml(r.status)}
                    </div>
                    <div class="report-item-hw">
                        ${consoleBadgeHtml(r.console)}
                        &nbsp;${esc(reportSource(r))} • ${esc(r.gpu_model)} • ${esc(r.os)} • v${esc(r.emulator_version)}${r.avg_fps != null ? ` • ${r.avg_fps} FPS` : ""}
                    </div>
                    <div class="report-item-notes">${esc(r.notes || "No notes.")}</div>
                </div>`
            )
            .join("");
    }

    const baseTitle = document.title;
    let openGameId = null;

    /**
     * Show a title in the dialog. The address becomes /game/<id>, the title's own server-rendered
     * page, so copying the link or reloading always works.
     */
    async function openGameDetail(titleId, { push = true } = {}) {
        let payload;
        try {
            const res = await fetch(`/api/games/${encodeURIComponent(titleId)}`, { cache: fetchCache });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            payload = await res.json();
        } catch {
            // Fall back to the full page rather than leaving the click with no effect.
            window.location.assign(`/game/${encodeURIComponent(titleId)}`);
            return;
        }
        const { game, benchmarks = [], reports } = payload;
        openGameId = game.title_id;
        if (push) history.pushState({ game: game.title_id }, "", `/game/${game.title_id}`);
        document.title = `${game.name} | SwitchEmu Compatibility`;

        const tierInfo = STATUS_META[game.status] ?? { label: game.status, desc: "" };
        const verBadge = game.verified_version
            ? `<span class="badge badge-metric">Tested on v${esc(game.verified_version)}</span>`
            : "";

        $("detailBadges").innerHTML = `${consoleBadgeHtml(game.console)} ${statusBadgeHtml(game.status)} <span class="badge badge-metric">${esc(game.format)}</span> ${verBadge}`;
        $("detailTitle").textContent = game.name;
        const subParts = [
            `ID: ${game.title_id}`,
            game.publisher || "Nintendo Switch Software",
            game.release_date ? `Released ${game.release_date}` : "",
            game.genres || "",
        ].filter(Boolean);
        $("detailSub").textContent = subParts.join(" • ");

        const artUrl = game.box_art_url || game.banner_url || "/branding/logo-icon.png";
        const artFallback = game.banner_url || "/branding/logo-icon.png";

        const heroHtml = `
            <div class="detail-hero">
                <img class="detail-boxart" src="${esc(artUrl)}" data-fallback="${esc(artFallback)}" alt="${esc(game.name)} box art" width="180" height="180" referrerpolicy="no-referrer" />
                <div class="detail-meta-list">
                    <div><strong>Compatibility Tier (${esc(tierInfo.label)}):</strong> <span class="muted">${esc(tierInfo.desc)}</span></div>
                    ${isInitialCheck(game) ? `<div>One short gameplay check only. No frame rate, screenshot, or longer session has been recorded, so treat this rating as provisional.</div>` : ""}
                    ${game.verified_scene ? `<div><strong>Tested Gameplay Scene:</strong> ${esc(game.verified_scene)}</div>` : ""}
                    ${game.notes && game.notes !== game.verified_scene ? `<div class="muted">${esc(game.notes)}</div>` : ""}
                    ${game.known_issues ? `<div class="known-issues-box"><strong>Known Issues / Caveats:</strong> ${esc(game.known_issues)}</div>` : ""}
                    ${game.status === "untested" ? `<div class="muted">This title is in the official catalog and has not yet been tested on SwitchEmu. Own it? Click <strong>Submit Report</strong> below to publish your test result!</div>` : ""}
                </div>
            </div>
        `;

        const shotHtml = game.screenshot_url
            ? `<div class="detail-shot-wrap">
                <div class="detail-shot-label">SwitchEmu Live 3D Gameplay Capture</div>
                <img class="detail-shot" src="${esc(game.screenshot_url)}" alt="${esc(game.name)} gameplay captured in SwitchEmu" width="1280" height="720" />
               </div>`
            : "";

        const hasTelemetry =
            game.verified_fps_unbounded != null ||
            game.verified_fps_switch != null ||
            game.verified_p50_ms != null ||
            game.verified_resolution;
        const teleHtml = hasTelemetry
            ? `<div class="telemetry-grid">${[
                  ["Resolution", game.verified_resolution || "—"],
                  ["HW Target", `${game.switch_hw_target_hz} Hz`],
                  ["Switch VSync FPS", game.verified_fps_switch != null ? `${game.verified_fps_switch.toFixed(2)} FPS` : "—"],
                  ["Unbounded / Steady FPS", game.verified_fps_unbounded != null ? `${game.verified_fps_unbounded.toFixed(2)} FPS` : "—"],
                  ["Frame P50 / P99", game.verified_p50_ms != null ? `${game.verified_p50_ms}${game.verified_p99_ms != null ? ` / ${game.verified_p99_ms}` : ""} ms` : "—"],
                  ["1% Low / Jitter", game.verified_low1_fps != null ? `${game.verified_low1_fps} FPS${game.verified_jitter_ms != null ? ` / ${game.verified_jitter_ms} ms` : ""}` : "—"],
                  ["Peak RAM", game.verified_peak_ram_mb != null ? `${game.verified_peak_ram_mb} MB` : "—"],
              ]
                  .map(([k, v]) => `<div class="tele-cell"><div class="tele-k">${esc(k)}</div><div class="tele-v">${esc(v)}</div></div>`)
                  .join("")}</div>`
            : "";

        const reportsHtml =
            reports.length === 0
                ? `<p class="muted">No test reports yet for this title. Be the first to share your GPU/OS test result!</p>`
                : reports
                      .map(
                          (r) => `<div class="report-item" style="margin-bottom:10px;">
                              <div class="report-item-top">
                                  <strong>${esc(r.gpu_model)} (${esc(r.os)})</strong>
                                  ${statusBadgeHtml(r.status)}
                              </div>
                              <div class="report-item-hw">
                                  ${esc(reportSource(r))} • SwitchEmu v${esc(r.emulator_version)} • ${esc(r.graphics_backend)} • ${r.docked ? "Docked" : "Handheld"} ${r.resolution_scale}x • ${esc(r.vsync_mode)}${r.avg_fps != null ? ` • ${r.avg_fps} FPS` : ""} • ${esc(r.created_at)}
                              </div>
                              <div class="report-item-notes">${esc(r.notes || "")}</div>
                              ${r.sanitized_log ? `<details style="margin-top:8px;"><summary class="muted">Sanitized Log Excerpt (expires ${esc(r.log_expires_at || "90d")})</summary><pre class="log-preview">${esc(r.sanitized_log)}</pre></details>` : ""}
                          </div>`
                      )
                      .join("");

        const HZ_TARGETS = [30, 60, 120, 144];
        const PRESET_RANK = { "720p": 1, "900p": 2, "1080p": 3, "1440p": 4, "1620p": 5, "4K": 6, "Auto-Tune": 3.5 };
        const defaultHz = game.switch_hw_target_hz >= 120 ? 120 : game.switch_hw_target_hz >= 60 ? 60 : 30;

        function renderBenchMatrix(targetHz) {
            if (!benchmarks.length) return "";
            const byGpu = new Map();
            for (const b of benchmarks) {
                const arr = byGpu.get(b.gpu_tier) || [];
                arr.push(b);
                byGpu.set(b.gpu_tier, arr);
            }
            const recCards = [...byGpu.entries()]
                .map(([gpu, rows]) => {
                    const passing = rows.filter((r) => r.avg_fps >= targetHz * 0.95);
                    let chosen;
                    let met = false;
                    if (passing.length > 0) {
                        chosen = passing.sort(
                            (a, b) =>
                                ((PRESET_RANK[b.quality_preset] ?? b.resolution_scale * 2) * 1000 + b.avg_fps) -
                                ((PRESET_RANK[a.quality_preset] ?? a.resolution_scale * 2) * 1000 + a.avg_fps)
                        )[0];
                        met = true;
                    } else {
                        chosen = [...rows].sort((a, b) => b.avg_fps - a.avg_fps)[0];
                    }
                    return `<div class="hz-rec-card ${met ? "hz-rec-pass" : "hz-rec-warn"}">
                        <div class="hz-rec-gpu">${esc(gpu)} <span class="muted">(${esc(chosen.os)})</span></div>
                        <div class="hz-rec-pick">
                            <span class="hz-pill ${met ? "hz-pass" : "hz-warn"}">${met ? `Best for ${targetHz} Hz: ${esc(chosen.quality_preset)}` : `Fastest tested: ${esc(chosen.quality_preset)}`}</span>
                            <strong>${Number(chosen.avg_fps).toFixed(2)} FPS</strong>
                            <span class="muted">(${esc(chosen.resolution)})</span>
                        </div>
                        <div class="hz-rec-tip muted">CLI / Auto-Adjust: <code>--auto-tune --auto-target-fps ${targetHz}</code></div>
                    </div>`;
                })
                .join("");

            const rowsHtml = benchmarks
                .map((b) => {
                    const ratio = b.avg_fps / targetHz;
                    const badge =
                        ratio >= 0.95
                            ? `<span class="hz-pill hz-pass">✓ ${targetHz} Hz</span>`
                            : ratio >= 0.65
                              ? `<span class="hz-pill hz-warn">~ ${Math.round(ratio * 100)}%</span>`
                              : `<span class="hz-pill hz-miss">${Math.round(ratio * 100)}%</span>`;
                    return `<tr>
                        <td><strong>${esc(b.gpu_tier)}</strong><div class="muted" style="font-size:0.75rem;">${esc(b.os)}</div></td>
                        <td>${esc(b.quality_preset)}${b.texture_recompression ? ' <span class="muted">(BC7)</span>' : ""}</td>
                        <td>${esc(b.resolution)}</td>
                        <td><strong>${Number(b.avg_fps).toFixed(2)}</strong></td>
                        <td>${b.p50_ms != null ? `${Number(b.p50_ms).toFixed(1)} ms` : "—"}</td>
                        <td>${b.low1_fps != null ? Number(b.low1_fps).toFixed(1) : "—"}</td>
                        <td>${badge}</td>
                    </tr>`;
                })
                .join("");

            return `<div class="bench-section">
                <div class="bench-head">
                    <div>
                        <h3 style="margin:0;">Quality &amp; Refresh-Rate Benchmarks</h3>
                        <div class="muted" style="font-size:0.82rem;">Pick your display refresh target to see the best verified quality preset per GPU, or turn on Auto-Adjust Performance in Settings.</div>
                    </div>
                    <div class="seg-group hz-selector" role="group" aria-label="Target refresh rate">
                        ${HZ_TARGETS.map((hz) => `<button type="button" class="seg-btn${hz === targetHz ? " active" : ""}" data-hz="${hz}">${hz} Hz</button>`).join("")}
                    </div>
                </div>
                <div class="hz-rec-grid">${recCards}</div>
                <div class="games-table-wrap"><table class="games-table">
                    <thead><tr><th>GPU Tier</th><th>Preset</th><th>Resolution</th><th>Steady FPS</th><th>P50</th><th>1% Low</th><th>${targetHz} Hz Target</th></tr></thead>
                    <tbody>${rowsHtml}</tbody>
                </table></div>
            </div>`;
        }

        const benchWrapHtml = benchmarks.length ? `<div id="detailBenchWrap">${renderBenchMatrix(defaultHz)}</div>` : "";

        $("detailBody").innerHTML = `
            ${heroHtml}
            ${shotHtml}
            ${benchWrapHtml}
            ${teleHtml}
            <div style="display:flex;justify-content:space-between;align-items:center;margin:18px 0 12px;gap:10px;flex-wrap:wrap;">
                <h3 style="margin:0;">Test Reports (${reports.length})</h3>
                <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    <a class="btn btn-ghost" href="/game/${esc(game.title_id)}">Full Page</a>
                    <button id="copyTidBtn" type="button" class="btn btn-ghost">Copy ID</button>
                    <button id="detailReportBtn" type="button" class="btn btn-primary">+ Submit Report for This Game</button>
                </div>
            </div>
            <div>${reportsHtml}</div>
        `;

        if (benchmarks.length) {
            const benchWrap = $("detailBenchWrap");
            const bindHzButtons = () => {
                benchWrap.querySelectorAll("[data-hz]").forEach((btn) => {
                    btn.addEventListener("click", () => {
                        benchWrap.innerHTML = renderBenchMatrix(Number(btn.dataset.hz));
                        bindHzButtons();
                    });
                });
            };
            bindHzButtons();
        }

        $("copyTidBtn").addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(game.title_id);
                $("copyTidBtn").textContent = "Copied!";
                setTimeout(() => {
                    $("copyTidBtn").textContent = "Copy ID";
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
                status: game.status === "untested" ? "playable" : game.status,
            });
        });
        openModal("detailModal");
    }

    function openModal(id) {
        $(id).classList.remove("hidden");
    }

    function closeModal(id, { fromHistory = false } = {}) {
        const wasOpen = !$(id).classList.contains("hidden");
        $(id).classList.add("hidden");
        if (id !== "detailModal" || !wasOpen || !openGameId) return;
        openGameId = null;
        document.title = baseTitle;
        if (fromHistory) return;
        // Undo the entry this dialog added, or clean up a /?game=<id> link that opened it directly.
        if (history.state?.game) history.back();
        else history.replaceState({}, "", listUrl());
    }

    function openSubmitModal(prefill = {}) {
        $("submitFeedback").className = "feedback hidden";
        if (prefill.title_id) $("fTitleId").value = prefill.title_id;
        if (prefill.title_name) $("fTitleName").value = prefill.title_name;
        if (prefill.console) $("fConsole").value = prefill.console;
        if (prefill.status && prefill.status !== "untested") $("fStatus").value = prefill.status;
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
        state.page = 1;
        markActive("#statusPills .pill", "status", state.status);
        refreshGames();
    }

    function selectConsole(consoleKey) {
        state.console = consoleKey;
        state.page = 1;
        markActive("#consoleTabs .seg-btn", "console", consoleKey);
        refreshGames();
    }

    function selectScope(scopeKey) {
        state.testedOnly = scopeKey === "only";
        state.page = 1;
        markActive("#scopeTabs .seg-btn", "scope", scopeKey);
        refreshGames();
    }

    function wireEvents() {
        // One listener covers server-rendered cards, client-rendered cards, table rows and report
        // links. Modified clicks (new tab, copy link) keep their normal browser behavior.
        document.addEventListener("click", (ev) => {
            if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
            const target = ev.target instanceof Element ? ev.target.closest("[data-tid]") : null;
            if (!target) return;
            ev.preventDefault();
            openGameDetail(target.dataset.tid);
        });

        window.addEventListener("popstate", (ev) => {
            if (ev.state?.game) openGameDetail(ev.state.game, { push: false });
            else closeModal("detailModal", { fromHistory: true });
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
            state.page = 1;
            clearTimeout(searchTimer);
            searchTimer = setTimeout(refreshGames, 180);
        });

        document.querySelectorAll("#scopeTabs .seg-btn").forEach((btn) => {
            btn.addEventListener("click", () => selectScope(btn.dataset.scope));
        });

        document.querySelectorAll("#consoleTabs .seg-btn").forEach((btn) => {
            btn.addEventListener("click", () => selectConsole(btn.dataset.console));
        });

        document.querySelectorAll("#statusPills .pill").forEach((pill) => {
            pill.addEventListener("click", () => {
                state.status = pill.dataset.status;
                state.page = 1;
                markActive("#statusPills .pill", "status", state.status);
                refreshGames();
            });
        });

        $("gpuFilter").addEventListener("change", (ev) => {
            state.gpu = ev.target.value;
            state.page = 1;
            refreshGames();
        });

        $("sortSelect").addEventListener("change", (ev) => {
            state.sort = ev.target.value;
            state.page = 1;
            refreshGames();
        });

        $("viewToggle").addEventListener("click", () => {
            state.tableView = !state.tableView;
            $("viewToggle").textContent = state.tableView ? "Box Art Grid" : "Table View";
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
                    fb.textContent = `Report published! ID: ${body.id.slice(0, 8)}… Thank you for contributing to SwitchEmu. Untested games get a community rating once 3 separate reporters have tried them.`;
                    const star = document.createElement("a");
                    star.href = "https://github.com/RandyNorthrup/ryujinx-rust";
                    star.target = "_blank";
                    star.rel = "noopener";
                    star.textContent = "Star it on GitHub";
                    fb.append(" Like the project? ", star, ".");
                    fb.className = "feedback ok";
                    $("fNotes").value = "";
                    $("fLog").value = "";
                    fetchCache = "reload";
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
                emu_version: qs.get("emu_version") || "0.4.0",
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

        // Support /?game=<Title ID>, the "interactive portal" link on every game page.
        const gameParam = (qs.get("game") ?? "").toLowerCase();
        if (/^([0-9a-f]{16}|nsuid-[0-9]{10,16})$/.test(gameParam)) {
            openGameDetail(gameParam, { push: false });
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
        readFiltersFromUrl();
        wireEvents();
        fetchStats();
        fetchGames();
        fetchRecentReports();
    });
})();
