import { afterAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  CLI_ARGS_FN,
  cliErrorHints,
  createPlugin,
  createPrereqsRoutes,
  plandexAuthPath,
  plandexAuthState,
  providerReadiness,
} from "../index.js";
import { cliFailureMessage, type VendorCliEnv } from "../vendor-cli.js";

const BIN = "/usr/bin/plandex";

const SIGNED_IN = JSON.stringify({
  email: "dev@example.com",
  token: "t",
  host: "https://plandex.internal.example",
  isCloud: false,
});

function host(
  version: string | null,
  present = true,
  auth: string | null = SIGNED_IN,
  env: Record<string, string> = {},
): VendorCliEnv {
  return {
    platform: "linux",
    env: { PATH: "/usr/bin", ...env },
    home: "/home/u",
    execPath: "/usr/bin/bun",
    exists: (p) => present && p === BIN,
    readText: (p) =>
      p === join("/home/u", ".plandex-home-v2", "auth.json") ? auth : null,
    run: () =>
      version === null
        ? { exitCode: 1, stdout: "", stderr: "boom" }
        : { exitCode: 0, stdout: `${version}\n`, stderr: "" },
  };
}

const binDir = mkdtempSync(join(tmpdir(), "plandex-cli-"));
afterAll(() => rmSync(binDir, { recursive: true, force: true }));

function fakeCli(script: string): void {
  const file = join(binDir, "plandex");
  writeFileSync(file, `#!/bin/sh\n${script}\n`);
  chmodSync(file, 0o755);
}

async function sendWithFakeCli(script: string) {
  fakeCli(script);
  const savedPath = process.env.PATH;
  process.env.PATH = `${binDir}:${savedPath ?? ""}`;
  try {
    const plugin = createPlugin({ name: "t", dataDir: binDir }) as unknown as {
      providers: {
        ai: {
          createSession: (
            c: Record<string, unknown>,
          ) => Promise<{ id: string }>;
          sendPrompt: (id: string, p: string) => Promise<{ content: string }>;
        };
      };
    };
    const ai = plugin.providers.ai;
    const s = await ai.createSession({
      name: "t",
      agentType: "plandex",
      workingDirectory: binDir,
    });
    return await ai.sendPrompt(s.id, "hello");
  } finally {
    process.env.PATH = savedPath;
  }
}

describe("plandex CLI arguments (BOFF-33913)", () => {
  it("runs tell without the menu, gated by the permission mode", () => {
    const base = { name: "t", agentType: "plandex" };
    const file = "/tmp/p/prompt.txt";
    expect(CLI_ARGS_FN(base, file)).toEqual([
      "tell",
      "--skip-menu",
      "--apply",
      "--skip-commit",
      "--no-exec",
      "--file",
      file,
    ]);
    expect(CLI_ARGS_FN({ ...base, permissionMode: "plan" }, file)).toEqual([
      "tell",
      "--skip-menu",
      "--stop",
      "--no-build",
      "--no-exec",
      "--file",
      file,
    ]);
    expect(
      CLI_ARGS_FN({ ...base, permissionMode: "fullAuto" }, file),
    ).toContain("--auto-exec");
  });

  it("downloads the GitHub release and explains Windows", async () => {
    const { installCli, PLANDEX_DOWNLOADS } = await import("../index.js");
    expect(PLANDEX_DOWNLOADS["linux-x64"]?.url).toContain(
      "github.com/plandex-ai/plandex/releases/download/cli%2Fv",
    );
    expect(JSON.stringify(PLANDEX_DOWNLOADS)).not.toContain("plandex.ai/");
    const ok = await installCli(async (spec) => {
      expect(spec.versionArgs).toEqual(["version"]);
      return "/x/plandex";
    }, "darwin-arm64");
    expect(ok.ok).toBe(true);
    const win = await installCli(async () => "x", "win32-x64");
    expect(win.message).toContain("WSL");
    const other = await installCli(async () => "x", "win32-arm64");
    expect(other.ok).toBe(false);
    const failed = await installCli(async () => {
      throw new Error("download failed (404)");
    }, "linux-arm64");
    expect(failed.message).toContain("404");
  });
});

describe("plandex readiness", () => {
  it("is ready when the CLI runs", async () => {
    expect(await providerReadiness(host("2.2.1"))).toMatchObject({
      installed: true,
      ready: true,
    });
  });

  it("names the install step when the CLI is missing or broken", async () => {
    const missing = await providerReadiness(host(null, false));
    expect(missing.installed).toBe(false);
    expect(missing.nextStep).toContain("vibe ai install plandex");
    const broken = await providerReadiness(host(null));
    expect(broken).toMatchObject({ installed: true, ready: false });
    expect(broken.nextStep).toBeTruthy();
  });

  it("points Windows users to WSL instead of an install that cannot work", async () => {
    const win = await providerReadiness({
      ...host(null, false),
      platform: "win32",
    });
    expect(win).toMatchObject({ installed: false, ready: false });
    expect(win.message).toBe("Plandex is not available on Windows.");
    expect(win.nextStep).toContain("WSL");
    const notFound = {
      exitCode: null,
      stdout: "",
      stderr:
        'plandex.exe could not be started (Executable not found in $PATH: "plandex.exe")',
      timedOut: false,
    };
    expect(
      cliFailureMessage("Plandex", notFound, cliErrorHints("win32")),
    ).toContain("Next step: Plandex has no Windows build");
    expect(
      cliFailureMessage("Plandex", notFound, cliErrorHints("linux")),
    ).toContain("Next step: Install it with `vibe ai install plandex`");
  });

  it("is not ready until signed in to a server other than Plandex Cloud", async () => {
    const out = await providerReadiness(host("2.2.1", true, null));
    expect(out).toMatchObject({ installed: true, ready: false });
    expect(out.message).toContain("not signed in");
    expect(out.nextStep).toContain("plandex sign-in");
    const cloud = await providerReadiness(
      host(
        "2.2.1",
        true,
        JSON.stringify({ token: "t", host: "https://api-v2.plandex.ai" }),
      ),
    );
    expect(cloud.ready).toBe(false);
    expect(cloud.message).toContain("Plandex Cloud");
  });

  it("reads the auth file defensively", () => {
    expect(plandexAuthState(host("1", true, "not json"))).toBe("signed-out");
    expect(plandexAuthState(host("1", true, "null"))).toBe("signed-out");
    expect(plandexAuthState(host("1", true, '{"token":""}'))).toBe(
      "signed-out",
    );
    expect(
      plandexAuthState(host("1", true, '{"token":"x","isCloud":true}')),
    ).toBe("cloud");
    expect(plandexAuthState(host("1", true, '{"token":"x"}'))).toBe(
      "signed-in",
    );
    expect(
      plandexAuthPath(host("1", true, null, { PLANDEX_ENV: "development" })),
    ).toBe(join("/home/u", ".plandex-home-dev-v2", "auth.json"));
  });
});

describe("plandex prereq routes", () => {
  it("installs, reports a CLI still not on PATH, and explains failures", async () => {
    let installed = false;
    const ok = createPrereqsRoutes(
      () => {
        installed = true;
        return { ok: true, message: "installed", manual: "" };
      },
      () => (installed ? "1.0.0" : null),
    );
    const status = (await (
      await ok.handle(new Request("http://localhost/prereqs/status"))
    ).json()) as { satisfied: boolean; missing: unknown[] };
    expect(status.satisfied).toBe(false);
    expect(status.missing).toHaveLength(1);
    const res = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(res.ok).toBe(true);
    const again = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(again.ok).toBe(true);

    const lost = createPrereqsRoutes(
      () => ({ ok: true, message: "installed", manual: "" }),
      () => null,
    );
    const lostBody = (await (
      await lost.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean; errors: Array<{ message: string }> };
    expect(lostBody.ok).toBe(false);
    expect(lostBody.errors[0]?.message).toContain("still not found");

    const failing = createPrereqsRoutes(
      () => ({
        ok: false,
        message: "No installer here.",
        manual: "do it by hand",
      }),
      () => null,
    );
    const failBody = (await (
      await failing.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { errors: Array<{ message: string }> };
    expect(failBody.errors[0]?.message).toContain("No installer here.");
    expect(failBody.errors[0]?.message).toContain("do it by hand");
  });
});

describe("plandex prompt errors", () => {
  it("returns the answer of a successful run", async () => {
    const r = await sendWithFakeCli("echo answer");
    expect(r.content).toBe("answer");
  });

  it("raises a failed run as an error with the next step, even with output", async () => {
    await expect(
      sendWithFakeCli(
        "echo '  Sign in, accept an invite, or create an account'; echo 'Error resolving auth'; exit 1",
      ),
    ).rejects.toThrow("plandex sign-in");
  });
});
