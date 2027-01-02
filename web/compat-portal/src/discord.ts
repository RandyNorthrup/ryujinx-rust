// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Best-effort Discord webhook notifications for newly submitted compatibility
// reports (#compatibility) and privacy-sanitized diagnostic dumps (#crash-dumps).

import type { AppEnv } from "./index.ts";
import { clip } from "./lib/text.ts";
import { consoleShort, gameUrl, LINKS, ORIGIN, tierOf } from "./site.ts";

const WEBHOOK_PREFIXES = [
    "https://discord.com/api/webhooks/",
    "https://discordapp.com/api/webhooks/",
] as const;

const STATUS_COLORS: Record<string, number> = {
    perfect: 0x38bdf8,
    playable: 0x10b981,
    ingame: 0xf59e0b,
    menus: 0xfb923c,
    boots: 0xf43f5e,
    nothing: 0x94a3b8,
};

const DUMP_COLORS: Record<string, number> = {
    crash_dump: 0xe60012,
    bug_report: 0xf97316,
    performance_glitch: 0xf59e0b,
    feature_request: 0x8b5cf6,
};

const DUMP_LABELS: Record<string, string> = {
    crash_dump: "Crash Dump",
    bug_report: "Bug Report",
    performance_glitch: "Performance Glitch",
    feature_request: "Feature Request",
};

export interface DiscordReportNotification {
    id: string;
    titleId: string;
    titleName: string;
    console: string;
    status: string;
    emulatorVersion: string;
    gameVersion: string;
    os: string;
    gpuModel: string;
    graphicsBackend: string;
    docked: boolean;
    resolutionScale: number;
    vsyncMode: string;
    avgFps: number | null;
    notes: string;
    hasLog: boolean;
}

export interface DiscordDumpNotification {
    dumpId: string;
    kind: string;
    emulatorVersion: string;
    console: string;
    titleId: string;
    titleName: string;
    os: string;
    cpuArch: string;
    gpuModel: string;
    graphicsBackend: string;
    summary: string;
    hasPanic: boolean;
    hasLog: boolean;
    viewUrl: string;
    expiresAt: string;
}

export function isValidDiscordWebhook(url: string | undefined): url is string {
    if (!url) {
        return false;
    }
    const trimmed = url.trim();
    return WEBHOOK_PREFIXES.some((prefix) => trimmed.startsWith(prefix)) && trimmed.length > 48;
}

export function buildReportWebhookPayload(report: DiscordReportNotification): Record<string, unknown> {
    const tier = tierOf(report.status);
    const url = gameUrl(report.titleId);
    const mode = `${report.docked ? "Docked" : "Handheld"} ${report.resolutionScale}x · ${report.graphicsBackend} · VSync: ${report.vsyncMode}`;
    const fields = [
        { name: "Console", value: consoleShort(report.console), inline: true },
        { name: "Tier", value: tier.label, inline: true },
        { name: "Version", value: `SwitchEmu v${report.emulatorVersion}`, inline: true },
        { name: "Hardware", value: clip(`${report.gpuModel} (${report.os})`, 140), inline: true },
        { name: "Avg FPS", value: report.avgFps != null ? `${report.avgFps} FPS` : "Not recorded", inline: true },
        { name: "Mode", value: clip(mode, 140), inline: true },
    ];
    if (report.notes) {
        fields.push({ name: "Notes", value: clip(report.notes, 700), inline: false });
    }
    return {
        username: "SwitchEmu Compatibility",
        avatar_url: `${LINKS.site}logo.png`,
        allowed_mentions: { parse: [] },
        embeds: [
            {
                title: clip(`New Report: ${report.titleName} — ${tier.label}`, 240),
                url,
                color: STATUS_COLORS[report.status] ?? 0x00c3e3,
                fields,
                footer: {
                    text: `Title ID ${report.titleId}${report.hasLog ? " • sanitized log attached" : ""} • compat.switchemu.dev`,
                },
                timestamp: new Date().toISOString(),
            },
        ],
    };
}

const MAX_DISCORD_FIELD_CHARS = 1024;

function buildActionsFieldValue(dump: DiscordDumpNotification): string {
    const template = dump.kind === "crash_dump" ? "crash_dump.yml" : "bug_report.yml";
    const baseIssueUrl =
        `${LINKS.github}/issues/new?template=${encodeURIComponent(template)}` +
        `&dump_id=${encodeURIComponent(`${dump.dumpId} (${dump.viewUrl})`)}`;
    const wrap = (issueUrl: string): string =>
        `[Inspect Dump](${dump.viewUrl}) · [File GitHub Issue](${issueUrl}) · [Compat DB](${ORIGIN}/)`;

    const titleInfo = dump.titleName
        ? dump.titleId
            ? `${dump.titleName} (${dump.titleId})`
            : dump.titleName
        : "SwitchEmu Application";

    const fullCandidate = wrap(`${baseIssueUrl}&title_info=${encodeURIComponent(titleInfo)}`);
    if (fullCandidate.length <= MAX_DISCORD_FIELD_CHARS) {
        return fullCandidate;
    }

    // Binary-search / shrink by Unicode code points so encoded multi-byte titles never exceed 1,024 chars.
    const chars = Array.from(titleInfo);
    let lo = 0;
    let hi = chars.length;
    while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        const candidate = wrap(`${baseIssueUrl}&title_info=${encodeURIComponent(`${chars.slice(0, mid).join("")}…`)}`);
        if (candidate.length <= MAX_DISCORD_FIELD_CHARS) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if (lo > 0) {
        return wrap(`${baseIssueUrl}&title_info=${encodeURIComponent(`${chars.slice(0, lo).join("")}…`)}`);
    }
    const withoutTitle = wrap(baseIssueUrl);
    if (withoutTitle.length <= MAX_DISCORD_FIELD_CHARS) {
        return withoutTitle;
    }
    return `[Inspect Dump](${dump.viewUrl}) · [File GitHub Issue](${LINKS.issues}) · [Compat DB](${ORIGIN}/)`;
}

export function buildDumpWebhookPayload(dump: DiscordDumpNotification): Record<string, unknown> {
    const kindLabel = DUMP_LABELS[dump.kind] ?? dump.kind;
    const actionsValue = buildActionsFieldValue(dump);

    const fields = [
        { name: "Dump ID", value: `\`${dump.dumpId}\``, inline: true },
        { name: "Category", value: kindLabel, inline: true },
        { name: "SwitchEmu", value: `v${dump.emulatorVersion}`, inline: true },
        {
            name: "Title",
            value: clip(
                dump.titleName
                    ? dump.titleId
                        ? `[${dump.titleName}](${gameUrl(dump.titleId)})`
                        : dump.titleName
                    : "Application / Launcher",
                160
            ),
            inline: true,
        },
        {
            name: "Hardware",
            value: clip(`${dump.gpuModel} · ${dump.os}${dump.cpuArch ? ` (${dump.cpuArch})` : ""}`, 160),
            inline: true,
        },
        {
            name: "Contents",
            value: [
                dump.graphicsBackend,
                dump.hasPanic ? "Panic trace" : null,
                dump.hasLog ? "Sanitized log" : null,
            ]
                .filter(Boolean)
                .join(" · "),
            inline: true,
        },
        {
            name: "Actions",
            value: actionsValue,
            inline: false,
        },
    ];

    const embed: Record<string, unknown> = {
        title: clip(`[${kindLabel}] ${dump.dumpId} — ${dump.titleName || "SwitchEmu"}`, 240),
        url: dump.viewUrl,
        color: DUMP_COLORS[dump.kind] ?? 0xe60012,
        fields,
        footer: { text: `Privacy-sanitized • Auto-expires ${dump.expiresAt} UTC • compat.switchemu.dev` },
        timestamp: new Date().toISOString(),
    };
    if (dump.summary) {
        embed.description = clip(dump.summary, 600);
    }

    return {
        username: "SwitchEmu Diagnostics",
        avatar_url: `${LINKS.site}logo.png`,
        allowed_mentions: { parse: [] },
        embeds: [embed],
    };
}

async function postDiscordWebhook(
    webhookUrl: string | undefined,
    eventName: string,
    payload: Record<string, unknown>,
    fetchImpl: typeof fetch = fetch
): Promise<void> {
    if (!isValidDiscordWebhook(webhookUrl)) {
        return;
    }
    try {
        const res = await fetchImpl(webhookUrl.trim(), {
            method: "POST",
            headers: {
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": "SwitchEmu-Compat-Portal/1.0",
            },
            body: JSON.stringify(payload),
            signal: AbortSignal.timeout(5000),
        });
        console.log(JSON.stringify({ event: eventName, status: res.status }));
    } catch (err) {
        console.error(
            JSON.stringify({
                event: `${eventName}_error`,
                message: err instanceof Error ? err.message : String(err),
            })
        );
    }
}

export async function notifyDiscordReport(
    env: Pick<AppEnv, "DISCORD_COMPAT_WEBHOOK_URL">,
    report: DiscordReportNotification,
    fetchImpl: typeof fetch = fetch
): Promise<void> {
    await postDiscordWebhook(
        env.DISCORD_COMPAT_WEBHOOK_URL,
        "discord_compat_report_notified",
        buildReportWebhookPayload(report),
        fetchImpl
    );
}

export async function notifyDiscordDump(
    env: Pick<AppEnv, "DISCORD_CRASH_DUMPS_WEBHOOK_URL">,
    dump: DiscordDumpNotification,
    fetchImpl: typeof fetch = fetch
): Promise<void> {
    await postDiscordWebhook(
        env.DISCORD_CRASH_DUMPS_WEBHOOK_URL,
        "discord_crash_dump_notified",
        buildDumpWebhookPayload(dump),
        fetchImpl
    );
}
