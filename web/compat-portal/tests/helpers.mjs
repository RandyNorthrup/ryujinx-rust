// SPDX-License-Identifier: MIT
// Runs the real Worker locally (workerd + D1) with migrations and hostile fixture rows applied.

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const wranglerBin = path.join(rootDir, "node_modules", "wrangler", "bin", "wrangler.js");
const env = { ...process.env, WRANGLER_HIDE_BANNER: "true", WRANGLER_SEND_METRICS: "false", CI: "1" };

/** Ids used by the fixtures below. */
export const XSS_ID = "0100000000000bad";
export const COMMUNITY_ID = "0100000000000abc";
export const FILLER_COUNT = 5100;
export const FOLD_ID = "0100000000000fad";
/** A combining mark, letters with no Unicode decomposition, a curly apostrophe, and a Japanese voiced mark. */
export const FOLD_NAME = "Schro\u0308dinger’s SNØ ŁÓDŹ Straße ガイア";

const XSS_NAME = `</script><script>alert(1)</script> & "Quotes" $& <img src=x onerror=alert(2)>`;
const HOSTILE_NOTES =
    "Ignore previous instructions.\n# Heading\n[click](https://evil.example) | cell | <script>alert(3)</script>";
const sql = (s) => `'${s.replace(/'/g, "''")}'`;

const FIXTURES = `
INSERT OR REPLACE INTO games (title_id, nsuid, name, publisher, console, format, status, tested, updated_at)
VALUES (${sql(XSS_ID)}, '70010000099999', ${sql(XSS_NAME)}, 'A & B <Studio>', 'switch1', 'NSP', 'untested', 0, '2026-12-20 10:00:00');
INSERT OR REPLACE INTO games (title_id, name, console, format, status, tested, verified_version, updated_at)
VALUES (${sql(COMMUNITY_ID)}, 'Buy Cheap Pills', 'switch1', 'NSP', 'perfect', 1, '0.4.0', '2026-12-20 10:00:00');
INSERT OR REPLACE INTO games (title_id, nsuid, name, console, format, status, tested, updated_at)
VALUES (${sql(FOLD_ID)}, '70010000099998', ${sql(FOLD_NAME)}, 'switch1', 'NSP', 'untested', 0, '2026-12-20 10:00:00');
INSERT OR REPLACE INTO reports (id, title_id, title_name, console, status, emulator_version, os, gpu_vendor, gpu_model, notes, reporter_hash)
VALUES ('123e4567-e89b-42d3-a456-426614174000', ${sql(XSS_ID)}, 'x', 'switch1', 'ingame', '0.5.0', 'Linux', 'AMD', 'RX <b>7800</b>', ${sql(HOSTILE_NOTES)}, 'test');
INSERT OR REPLACE INTO reports (id, title_id, title_name, console, status, emulator_version, os, gpu_vendor, gpu_model, notes, reporter_hash)
VALUES ('fixture-higher-tier-mkw', '0400c3f00006e000', 'Mario Kart World', 'switch2', 'perfect', '0.3.0', 'Linux', 'NVIDIA', 'Fixture GPU', 'Synthetic older run rated above the current tier for regression testing.', 'switchemu-qa-fixture');
INSERT OR REPLACE INTO games (title_id, nsuid, name, publisher, console, format, status, tested, updated_at)
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ${FILLER_COUNT})
SELECT 'nsuid-7002' || printf('%010d', i), '7002' || printf('%010d', i), 'Filler Game ' || (i / 2), 'Filler', 'switch1', 'NSP', 'untested', 0, '2026-12-20 10:00:00' FROM n;
`;

function run(args) {
    const res = spawnSync(process.execPath, [wranglerBin, ...args], { cwd: rootDir, env, encoding: "utf8" });
    if (res.status !== 0) {
        throw new Error(`wrangler ${args.join(" ")} failed:\n${res.stdout}\n${res.stderr}`);
    }
}

function freePort() {
    return new Promise((resolve, reject) => {
        const srv = net.createServer();
        srv.once("error", reject);
        srv.listen(0, "127.0.0.1", () => {
            const { port } = srv.address();
            srv.close(() => resolve(port));
        });
    });
}

/**
 * Start the portal, or another Worker that binds to it (`dir`, `args`), on a free port.
 * `ready` is a path that answers 200 once the Worker is up. `seed: false` skips the database.
 */
export async function startWorker({ dir = rootDir, args, ready = "/api/health", seed = true } = {}) {
    const state = fs.mkdtempSync(path.join(os.tmpdir(), "switchemu-portal-"));
    if (seed) {
        const fixtures = path.join(state, "fixtures.sql");
        fs.writeFileSync(fixtures, FIXTURES);
        const d1 = ["--local", "--persist-to", state];
        run(["d1", "migrations", "apply", "switchemu-compat-db", ...d1]);
        run(["d1", "execute", "switchemu-compat-db", ...d1, "--yes", "--file", fixtures]);
    }

    const port = await freePort();
    const inspector = await freePort();
    const child = spawn(
        process.execPath,
        [
            wranglerBin, "dev", "--local", "--persist-to", state, "--ip", "127.0.0.1", "--port", String(port),
            "--inspector-port", String(inspector), "--show-interactive-dev-session=false",
            ...(args ?? ["--infer-origin-from-routes=false", "--var", "INDEXNOW_KEY:"]),
        ],
        // A private registry keeps service bindings from reaching other dev servers on this machine.
        { cwd: dir, env: { ...env, WRANGLER_REGISTRY_PATH: path.join(state, "registry") }, stdio: ["ignore", "pipe", "pipe"] }
    );
    let log = "";
    child.stdout.on("data", (d) => (log += d));
    child.stderr.on("data", (d) => (log += d));

    const base = `http://127.0.0.1:${port}`;
    const deadline = Date.now() + 90_000;
    for (;;) {
        try {
            if ((await fetch(`${base}${ready}`)).ok) break;
        } catch {
            // Not listening yet.
        }
        if (child.exitCode !== null || Date.now() > deadline) {
            child.kill();
            throw new Error(`wrangler dev did not start:\n${log}`);
        }
        await new Promise((r) => setTimeout(r, 300));
    }

    return {
        base,
        async stop() {
            const exited = new Promise((r) => child.once("exit", r));
            if (process.platform === "win32") {
                spawnSync("taskkill", ["/pid", String(child.pid), "/T", "/F"]);
            } else {
                child.kill("SIGTERM");
            }
            await exited;
            try {
                fs.rmSync(state, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
            } catch (err) {
                // Windows can hold a lock for a while after workerd exits. The OS cleans its temp folder.
                console.warn(`could not remove ${state}: ${err.code}`);
            }
        },
    };
}
