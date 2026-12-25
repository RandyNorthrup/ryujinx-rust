// SPDX-License-Identifier: MIT
// Shared by every page. Loaded without "defer" so the saved theme applies before first paint.

(() => {
    "use strict";

    const KEY = "switchemu_compat_theme";
    const root = document.documentElement;
    try {
        const saved = localStorage.getItem(KEY);
        if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);
    } catch {
        // Storage can be blocked; the default theme still works.
    }

    /** Swap in the fallback image once, then the logo, so a dead CDN link never shows as broken. */
    function useFallback(img) {
        const next = img.dataset.fallback || "/branding/logo-icon.png";
        if (img.getAttribute("src") === next) {
            if (next === "/branding/logo-icon.png") return;
            img.dataset.fallback = "/branding/logo-icon.png";
            useFallback(img);
            return;
        }
        img.dataset.fallback = "/branding/logo-icon.png";
        img.src = next;
    }

    // "error" does not bubble, but it can be captured. This also covers cards added later.
    document.addEventListener(
        "error",
        (ev) => {
            if (ev.target instanceof HTMLImageElement && ev.target.dataset.fallback) useFallback(ev.target);
        },
        true
    );

    document.addEventListener("DOMContentLoaded", () => {
        const btn = document.getElementById("themeToggle");
        if (!btn) return;
        const label = () => {
            btn.textContent = root.getAttribute("data-theme") === "light" ? "Dark Theme" : "Light Theme";
        };
        label();
        btn.addEventListener("click", () => {
            const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
            root.setAttribute("data-theme", next);
            label();
            try {
                localStorage.setItem(KEY, next);
            } catch {
                // Not saved; the choice still applies to this page.
            }
        });
    });
})();
