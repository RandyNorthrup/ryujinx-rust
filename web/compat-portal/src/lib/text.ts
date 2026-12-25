// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Output-context escaping helpers. Game names and report notes can be user-submitted, so every
// value is escaped for the exact context (HTML, XML, JSON-LD, Markdown) it is written into.

const HTML_ESCAPES: Record<string, string> = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
};

export function escapeHtml(value: unknown): string {
    return String(value ?? "").replace(/[&<>"']/g, (c) => HTML_ESCAPES[c] ?? c);
}

/** XML 1.0 forbids most control characters even when escaped, so drop them first. */
export function escapeXml(value: unknown): string {
    // eslint-disable-next-line no-control-regex
    return escapeHtml(String(value ?? "").replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffe\uffff]/g, ""));
}

/**
 * Serialize JSON-LD for an inline data block. `<`, `>` and `&` become \uXXXX escapes so a value
 * such as `</script>` can never close the element; U+2028/2029 are escaped for old parsers.
 */
export function jsonLdScript(data: unknown): string {
    const json = JSON.stringify(data)
        .replace(/</g, "\\u003c")
        .replace(/>/g, "\\u003e")
        .replace(/&/g, "\\u0026")
        .replace(/\u2028/g, "\\u2028")
        .replace(/\u2029/g, "\\u2029");
    return `<script type="application/ld+json">${json}</script>`;
}

export function oneLine(value: unknown): string {
    return String(value ?? "")
        .replace(/\s+/g, " ")
        .trim();
}

/** Escape a value for inline Markdown (and table cells): one line, no active syntax, no raw HTML. */
export function escapeMd(value: unknown): string {
    return oneLine(value)
        .replace(/\\/g, "\\\\")
        .replace(/([`*_[\]|#~])/g, "\\$1")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}

/** Clip at a word boundary, counting by code point so surrogate pairs are never split. */
export function clip(value: unknown, max: number): string {
    const text = oneLine(value);
    const chars = Array.from(text);
    if (chars.length <= max) {
        return text;
    }
    const cut = chars.slice(0, max - 1).join("");
    const lastSpace = cut.lastIndexOf(" ");
    const base = lastSpace > max * 0.6 ? cut.slice(0, lastSpace) : cut;
    return `${base.replace(/[\s,;:.\u2013\u2014-]+$/, "")}…`;
}

export function fmtInt(value: number): string {
    return Math.trunc(value).toLocaleString("en-US");
}

export function plural(count: number, singular: string, pluralForm = `${singular}s`): string {
    return `${fmtInt(count)} ${count === 1 ? singular : pluralForm}`;
}

/** D1 stores UTC as "YYYY-MM-DD HH:MM:SS"; convert to W3C datetime, or null when unusable. */
export function toIso(value: string | null | undefined): string | null {
    const m = /^(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}:\d{2}))?/.exec(value ?? "");
    if (!m) {
        return null;
    }
    const iso = `${m[1]}T${m[2] ?? "00:00:00"}Z`;
    return Number.isNaN(Date.parse(iso)) ? null : iso;
}
