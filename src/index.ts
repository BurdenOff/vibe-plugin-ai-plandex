/**
 * vibe-plugin-plandex
 *
 * Plandex AI agent provider for VibeControls Agent.
 * CLI-only provider — spawns the CLI binary for prompt execution.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Elysia } from "elysia";
import {
  currentPlatform,
  installBinary,
  type BinaryDownload,
  type ToolPlatform,
} from "@vibecontrols/plugin-sdk/install";
import {
  cliFailureMessage,
  cliVersion,
  hostEnv,
  prereqInstallResult,
  resolveCli,
  runCliPrompt,
  withPrivatePromptFile,
  type CliErrorHint,
  type InstallOutcome,
  type VendorCliEnv,
} from "./vendor-cli.js";
import type {
  HostServices,
  VibePlugin,
  ProfileContext,
} from "@vibecontrols/plugin-sdk";
import {
  BoundLogger,
  ProviderRegistry,
  TelemetryEmitter,
  createLifecycleHooks,
} from "@vibecontrols/plugin-sdk";

// ── AI Provider Contract Types ──────────────────────────────────────────
// (provider-specific contract — kept inline; not part of the SDK surface)

type ProviderMode = "sdk" | "cli";

type AISessionStatus =
  "active" | "idle" | "processing" | "error" | "terminated";
type AILogType =
  "input" | "output" | "thinking" | "event" | "error" | "metadata";

interface AISessionConfig {
  name: string;
  agentType: string;
  model?: string;
  maxTokens?: number;
  temperature?: number;
  systemPrompt?: string;
  workingDirectory?: string;
  providerConfig?: Record<string, unknown>;
  /** Autonomy level chosen in the app (plan, acceptEdits, fullAuto). */
  permissionMode?: "plan" | "acceptEdits" | "fullAuto";
}

interface AISession {
  id: string;
  name: string;
  status: AISessionStatus;
  agentType: string;
  provider: string;
  config: AISessionConfig;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

interface AIContext {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, unknown>;
}
interface AIResponse {
  content: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  durationMs: number;
  metadata?: Record<string, unknown>;
}
interface AIStreamChunk {
  type: "text" | "thinking" | "error" | "done";
  content: string;
  tokensUsed?: number;
}
interface AILog {
  id: string;
  sessionId: string;
  type: AILogType;
  content: string;
  tokenCount?: number;
  model?: string;
  durationMs?: number;
  createdAt: string;
}
interface AILogFilter {
  types?: AILogType[];
  startDate?: string;
  endDate?: string;
  search?: string;
  limit?: number;
  offset?: number;
}
interface AIUsageStats {
  inputTokens: number;
  outputTokens: number;
  requestCount: number;
  estimatedCostUsd: number;
}

interface AIAgentProvider {
  readonly name: string;
  createSession(config: AISessionConfig): Promise<AISession>;
  sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse>;
  streamPrompt?(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse>;
  getSessionLogs(sessionId: string, filter?: AILogFilter): Promise<AILog[]>;
  getUsageStats(sessionId: string): Promise<AIUsageStats>;
  configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void>;
  destroySession(sessionId: string): Promise<void>;
  listSessions(): Promise<AISession[]>;
  getSessionStatus(sessionId: string): Promise<AISessionStatus>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  getCapabilities?(): Record<string, boolean>;
  getMode?(): ProviderMode;
  setMode?(_mode: ProviderMode): void;
}

interface LogIngester {
  append(input: {
    sessionId: string;
    type: AILogType;
    content: string;
    tokenCount?: number;
    model?: string;
    durationMs?: number;
  }): unknown;
}

// ── Provider Implementation ──────────────────────────────────────────────

const PROVIDER_NAME = "plandex";
const CLI_COMMAND = "plandex";
/**
 * Resolve CLI binary path with platform-correct extension.
 * On Windows, Bun.spawn calls CreateProcess directly (no PATHEXT), so a bare
 * name won't find `name.exe`/`name.cmd`. Bun.which searches PATH like the shell.
 */
function platformExeName(base: string): string {
  return process.platform === "win32" ? `${base}.exe` : base;
}

/**
 * Resolved on every use, not once at load: a CLI installed by
 * `/prereqs/install` (often into `~/.bun/bin`, which may not be on the
 * agent's PATH) is found without a restart (BOFF-33913).
 */
function cliBin(): string {
  return resolveCli(CLI_COMMAND) ?? platformExeName(CLI_COMMAND);
}

const DISPLAY = "Plandex";
const API_PREFIX = `/api/ai-${PROVIDER_NAME}`;
const SUPPORTED_MODES: ProviderMode[] = ["cli"];
// The Plandex CLI is a release binary (see PLANDEX_DOWNLOADS).
const CLI_INSTALL_KIND = "binary" as const;

interface ManagedSession {
  id: string;
  config: AISessionConfig;
  status: AISessionStatus;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

class ProviderImpl implements AIAgentProvider {
  readonly name = PROVIDER_NAME;
  private sessions = new Map<string, ManagedSession>();
  private logIngester: LogIngester | null = null;
  private logger: BoundLogger | null = null;

  setHostServices(hs: HostServices) {
    this.logger = new BoundLogger(hs.logger, `${PROVIDER_NAME}-provider`);
    const registry = new ProviderRegistry(hs);
    this.logIngester =
      registry.getProvider<LogIngester>("ai", "log-ingester") ?? null;
  }

  dispose(): void {
    this.sessions.clear();
    this.logIngester = null;
    this.logger = null;
  }

  async createSession(config: AISessionConfig): Promise<AISession> {
    const id =
      (config.providerConfig?.["sessionId"] as string) || crypto.randomUUID();
    const now = new Date().toISOString();
    const existing = this.sessions.get(id);
    if (existing) {
      existing.status = "active";
      existing.updatedAt = now;
      return {
        id,
        name: existing.config.name,
        status: "active",
        agentType: existing.config.agentType,
        provider: PROVIDER_NAME,
        config: existing.config,
        stats: existing.stats,
        createdAt: existing.createdAt,
        updatedAt: now,
      };
    }
    const session: ManagedSession = {
      id,
      config,
      status: "active",
      stats: {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      },
      createdAt: now,
      updatedAt: now,
    };
    this.sessions.set(id, session);
    return {
      id,
      name: config.name,
      status: "active",
      agentType: config.agentType,
      provider: PROVIDER_NAME,
      config,
      stats: session.stats,
      createdAt: now,
      updatedAt: now,
    };
  }

  async sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");
    session.status = "processing";
    session.updatedAt = new Date().toISOString();
    const startTime = Date.now();

    let fullPrompt = prompt;
    if (context?.length) {
      fullPrompt =
        prompt +
        "\n\n" +
        context
          .map((c) => `--- Context (${c.type}): ---\n${c.content}`)
          .join("\n\n");
    }

    this.logIngester?.append({ sessionId, type: "input", content: prompt });

    try {
      const result = await withPrivatePromptFile(fullPrompt, (promptFile) =>
        runCliPrompt([cliBin(), ...CLI_ARGS_FN(session.config, promptFile)], {
          cwd: session.config.workingDirectory || process.cwd(),
          timeoutMs: PROMPT_TIMEOUT_MS,
        }),
      );
      const { stdout, stderr, exitCode } = result;
      const durationMs = Date.now() - startTime;

      // A non-zero exit is an error even when the CLI printed something:
      // sign-in and setup failures used to come back as the model's answer.
      if (exitCode !== 0 || result.timedOut)
        throw new Error(
          cliFailureMessage(
            DISPLAY,
            result,
            cliErrorHints(process.platform),
            PROMPT_TIMEOUT_MS,
          ),
        );
      const content = stdout.trim() || stderr.trim();
      const inputTokens = Math.ceil(fullPrompt.length / 4);
      const outputTokens = Math.ceil(content.length / 4);
      session.stats.inputTokens += inputTokens;
      session.stats.outputTokens += outputTokens;
      session.stats.requestCount += 1;
      session.status = "active";
      session.updatedAt = new Date().toISOString();
      this.logIngester?.append({
        sessionId,
        type: "output",
        content,
        tokenCount: outputTokens,
        model: "default",
        durationMs,
      });
      return {
        content,
        model: "default",
        inputTokens,
        outputTokens,
        durationMs,
        metadata: { exitCode, provider: PROVIDER_NAME, mode: "cli" },
      };
    } catch (err) {
      session.status = "error";
      session.updatedAt = new Date().toISOString();
      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.log("error", `Session ${sessionId} failed: ${errorMsg}`);
      this.logIngester?.append({ sessionId, type: "error", content: errorMsg });
      throw err;
    }
  }

  async getSessionLogs(
    _sessionId: string,
    _filter?: AILogFilter,
  ): Promise<AILog[]> {
    return [];
  }
  async getUsageStats(sessionId: string): Promise<AIUsageStats> {
    return (
      this.sessions.get(sessionId)?.stats ?? {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      }
    );
  }
  async configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void> {
    const s = this.sessions.get(sessionId);
    if (s) {
      Object.assign(s.config, config);
      s.updatedAt = new Date().toISOString();
    }
  }
  async destroySession(sessionId: string): Promise<void> {
    const s = this.sessions.get(sessionId);
    if (s) {
      s.status = "terminated";
      s.updatedAt = new Date().toISOString();
    }
  }
  async listSessions(): Promise<AISession[]> {
    return Array.from(this.sessions.values()).map((s) => ({
      id: s.id,
      name: s.config.name,
      status: s.status,
      agentType: s.config.agentType,
      provider: PROVIDER_NAME,
      config: s.config,
      stats: s.stats,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
    }));
  }
  async getSessionStatus(sessionId: string): Promise<AISessionStatus> {
    return this.sessions.get(sessionId)?.status ?? "terminated";
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    const r = await providerReadiness();
    return { ok: r.ready, message: r.message };
  }

  getCapabilities() {
    return {
      streaming: false,
      vision: false,
      fileAttachments: false,
      toolUse: false,
      mcpSupport: false,
      voiceMode: false,
      cancelSupport: true,
      modelListing: false,
    };
  }
  getSupportedModes(): ProviderMode[] {
    return [...SUPPORTED_MODES];
  }
  getDisplayName(): string {
    return DISPLAY;
  }
  getPrereqApiPrefix(): string {
    return API_PREFIX;
  }
  async getReadiness() {
    return providerReadiness();
  }
  getMode(): ProviderMode {
    return "cli";
  }
  setMode(mode: ProviderMode) {
    if (mode !== "cli") throw new Error(`${DISPLAY} only supports CLI mode`);
  }

  private log(level: "info" | "error" | "debug", msg: string) {
    this.logger?.[level](msg);
  }
}

// ── CLI Args Builder ─────────────────────────────────────────────────────

/**
 * `plandex tell` without its interactive menu. Plan mode stops after one
 * reply and neither builds files nor runs commands; the default mode applies
 * file changes without committing and runs no commands; full auto also runs
 * commands.
 *
 * The prompt is read from `promptFile` (see withPrivatePromptFile), never
 * given on the command line, where every local user could read it in the
 * process list (BOFF-36880). Plandex takes piped stdin as extra context,
 * not as the prompt, so a private file is the only safe way.
 */
export function CLI_ARGS_FN(
  config: AISessionConfig,
  promptFile: string,
): string[] {
  const mode = config.permissionMode ?? "acceptEdits";
  const flags =
    mode === "plan"
      ? ["--stop", "--no-build", "--no-exec"]
      : mode === "fullAuto"
        ? ["--apply", "--skip-commit", "--auto-exec"]
        : ["--apply", "--skip-commit", "--no-exec"];
  return ["tell", "--skip-menu", ...flags, "--file", promptFile];
}

/** Longest a one-shot prompt may run before it is stopped. */
const PROMPT_TIMEOUT_MS = 300_000;

/** What to do on Windows, where Plandex ships no build. */
const WINDOWS_STEP =
  "Plandex has no Windows build: run the VibeControls agent inside WSL to use Plandex, or pick another provider.";

const NOT_FOUND_HINT: CliErrorHint = {
  match: /could not be started|not found in \$PATH|ENOENT/i,
  nextStep: `Install it with \`vibe ai install ${PROVIDER_NAME}\` (or Plugins > ${DISPLAY} > Prerequisites).`,
};

const CLI_ERROR_HINTS: CliErrorHint[] = [
  {
    match: /resolving auth|sign in|not signed in|create an account/i,
    nextStep:
      "Plandex needs an account on a Plandex server: run `plandex sign-in` in a terminal on this machine. Plandex Cloud has closed, so point it at a self-hosted Plandex server (https://github.com/plandex-ai/plandex).",
  },
  {
    match: /no (current )?plan|plandex new/i,
    nextStep:
      "Create a plan in the project first: run `plandex new` in the session's working directory.",
  },
  NOT_FOUND_HINT,
];

/** Known failure causes and what the user should do (BOFF-33913). */
export function cliErrorHints(platform: NodeJS.Platform): CliErrorHint[] {
  return platform === "win32"
    ? CLI_ERROR_HINTS.map((h) =>
        h === NOT_FOUND_HINT ? { ...h, nextStep: WINDOWS_STEP } : h,
      )
    : CLI_ERROR_HINTS;
}

/** How to install the CLI by hand. */
const INSTALL_HINT =
  "download the CLI from https://github.com/plandex-ai/plandex/releases (tag cli/v2.2.1) and put plandex on PATH; there is no Windows build, use WSL";

// ── Plugin Export ────────────────────────────────────────────────────────

function getCliVersion(): Promise<string | null> {
  // Plandex prints its version with `plandex version`.
  return cliVersion(CLI_COMMAND, hostEnv(), ["version"]);
}

/** Where the Plandex CLI keeps its sign-in (`plandex sign-in`). */
export function plandexAuthPath(host: VendorCliEnv): string {
  const dir =
    host.env.PLANDEX_ENV === "development"
      ? ".plandex-home-dev-v2"
      : ".plandex-home-v2";
  return join(host.home, dir, "auth.json");
}

/**
 * Sign-in state of the Plandex CLI, read from its auth file. "cloud" means
 * the account is on Plandex Cloud, which has closed, so prompts fail.
 */
export function plandexAuthState(
  host: VendorCliEnv,
): "signed-in" | "signed-out" | "cloud" {
  const text = host.readText?.(plandexAuthPath(host)) ?? null;
  if (!text) return "signed-out";
  let auth: unknown;
  try {
    auth = JSON.parse(text);
  } catch {
    return "signed-out";
  }
  if (typeof auth !== "object" || auth === null) return "signed-out";
  const record = auth as Record<string, unknown>;
  if (typeof record.token !== "string" || !record.token) return "signed-out";
  const hostUrl = typeof record.host === "string" ? record.host : "";
  if (record.isCloud === true || /(^|\/\/)api-v2\.plandex\.ai/.test(hostUrl))
    return "cloud";
  return "signed-in";
}

const SIGN_IN_STEP =
  "Run `plandex sign-in` in a terminal on this machine and choose a self-hosted Plandex server (https://github.com/plandex-ai/plandex); Plandex Cloud has closed. Then press Check again.";

/**
 * Install/readiness state for the provider picker and `vibe ai list`
 * (BOFF-33913): the CLI must run and be signed in to a Plandex server other
 * than the closed Plandex Cloud.
 */
export async function providerReadiness(
  host: VendorCliEnv = hostEnv(),
): Promise<{
  installed: boolean;
  ready: boolean;
  version?: string;
  message: string;
  nextStep?: string;
}> {
  const bin = resolveCli(CLI_COMMAND, host);
  if (!bin && host.platform === "win32") {
    return {
      installed: false,
      ready: false,
      message: `${DISPLAY} is not available on Windows.`,
      nextStep: WINDOWS_STEP,
    };
  }
  if (!bin) {
    return {
      installed: false,
      ready: false,
      message: `${DISPLAY} CLI (${CLI_COMMAND}) not found on PATH or in ~/.bun/bin.`,
      nextStep: `Run \`vibe ai install ${PROVIDER_NAME}\` (or Plugins > ${DISPLAY} > Prerequisites). By hand: ${INSTALL_HINT}`,
    };
  }
  const version = await cliVersion(CLI_COMMAND, host, ["version"]);
  if (!version) {
    return {
      installed: true,
      ready: false,
      message: `${DISPLAY} is installed at ${bin} but \`${CLI_COMMAND} version\` failed.`,
      nextStep: "Reinstall it with `vibe ai install plandex`.",
    };
  }
  const auth = plandexAuthState(host);
  if (auth !== "signed-in") {
    return {
      installed: true,
      ready: false,
      version,
      message:
        auth === "cloud"
          ? `${DISPLAY} ${version} is signed in to Plandex Cloud, which has closed.`
          : `${DISPLAY} ${version} is installed but not signed in to a Plandex server.`,
      nextStep: SIGN_IN_STEP,
    };
  }
  return {
    installed: true,
    ready: true,
    version,
    message: `${DISPLAY} ${version}`,
  };
}

const PLANDEX_VERSION = "2.2.1";
const RELEASE = `https://github.com/plandex-ai/plandex/releases/download/cli%2Fv${PLANDEX_VERSION}`;

/**
 * Release archives of the Plandex CLI. The official install script reads
 * its version from plandex.ai, which no longer resolves, so the plugin
 * downloads the GitHub release itself into ~/.boff/vibecontrols/tools
 * (no sudo). Plandex ships no Windows build (BOFF-33913).
 */
export const PLANDEX_DOWNLOADS: Partial<Record<ToolPlatform, BinaryDownload>> =
  {
    "linux-x64": {
      url: `${RELEASE}/plandex_${PLANDEX_VERSION}_linux_amd64.tar.gz`,
      binaryWithinArchive: "plandex",
    },
    "linux-arm64": {
      url: `${RELEASE}/plandex_${PLANDEX_VERSION}_linux_arm64.tar.gz`,
      binaryWithinArchive: "plandex",
    },
    "darwin-x64": {
      url: `${RELEASE}/plandex_${PLANDEX_VERSION}_darwin_amd64.tar.gz`,
      binaryWithinArchive: "plandex",
    },
    "darwin-arm64": {
      url: `${RELEASE}/plandex_${PLANDEX_VERSION}_darwin_arm64.tar.gz`,
      binaryWithinArchive: "plandex",
    },
  };

export async function installCli(
  install: typeof installBinary = installBinary,
  platform: ToolPlatform = currentPlatform(),
): Promise<InstallOutcome> {
  if (!PLANDEX_DOWNLOADS[platform]) {
    return {
      ok: false,
      message: platform.startsWith("win32")
        ? "Plandex has no Windows build. Run the agent inside WSL to use Plandex, or pick another provider."
        : `There is no Plandex CLI build for ${platform}.`,
      manual: INSTALL_HINT,
    };
  }
  try {
    const path = await install({
      name: CLI_COMMAND,
      downloads: PLANDEX_DOWNLOADS,
      platform,
      versionArgs: ["version"],
    });
    return { ok: true, message: `installed ${path}`, manual: INSTALL_HINT };
  } catch (err) {
    return {
      ok: false,
      message: `Downloading the Plandex CLI failed: ${err instanceof Error ? err.message : String(err)}.`,
      manual: INSTALL_HINT,
    };
  }
}

export function createPrereqsRoutes(
  install: () => InstallOutcome | Promise<InstallOutcome> = installCli,
  version: () => string | null | Promise<string | null> = getCliVersion,
) {
  return new Elysia({ prefix: "/prereqs" })
    .get("/status", async () => {
      const found = await version();
      return {
        satisfied: Boolean(found),
        missing: found
          ? []
          : [
              {
                name: CLI_COMMAND,
                kind: CLI_INSTALL_KIND,
                requiresSudo: false,
                description: `${DISPLAY} CLI. By hand: ${INSTALL_HINT}`,
              },
            ],
      };
    })
    .post("/install", async () => {
      if (await version())
        return prereqInstallResult(CLI_COMMAND, { ok: true, message: "" });
      const outcome = await install();
      if (outcome.ok && !(await version())) {
        return prereqInstallResult(CLI_COMMAND, {
          ok: false,
          message: `${outcome.message} finished, but the ${CLI_COMMAND} command is still not found.`,
          manual:
            "add the folder it was installed to (for Bun: ~/.bun/bin) to PATH, then restart the agent with `vibe restart`",
        });
      }
      return prereqInstallResult(CLI_COMMAND, outcome);
    });
}

const PLUGIN_NAME = PROVIDER_NAME;
function readPackageVersion(): string {
  try {
    const pkgPath = new URL("../package.json", import.meta.url);
    const parsed = JSON.parse(readFileSync(pkgPath, "utf-8")) as {
      version?: unknown;
    };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    /* fallback below if package.json is unavailable */
  }
  return "0.0.0";
}

const PLUGIN_VERSION = readPackageVersion();

type PlandexVibePlugin = VibePlugin & {
  providers?: { ai?: AIAgentProvider };
};

export const createPlugin = (_ctx: ProfileContext): PlandexVibePlugin => {
  const provider = new ProviderImpl();

  const lifecycle = createLifecycleHooks({
    name: PLUGIN_NAME,
    telemetryEventName: "ai.provider.ready",
    onInit: (hostServices: HostServices) => {
      provider.setHostServices(hostServices);
      new TelemetryEmitter(PLUGIN_NAME, PLUGIN_VERSION, hostServices).emit(
        "ai.provider.ready",
        { provider: PLUGIN_NAME },
      );
    },
    onShutdown: async () => {
      await Promise.all(
        Array.from(provider["sessions"].keys()).map((id) =>
          provider.destroySession(id).catch(() => {}),
        ),
      );
      provider.dispose();
    },
  });

  return {
    capabilities: {
      secrets: "read",
      subprocess: true,
      gateway: false,
      telemetry: true,
    },
    name: PLUGIN_NAME,
    version: PLUGIN_VERSION,
    description: `${DISPLAY} AI agent provider for VibeControls`,
    tags: ["provider", "integration"],
    apiPrefix: API_PREFIX,
    prerequisites: [
      {
        name: CLI_COMMAND,
        kind: CLI_INSTALL_KIND,
        requiresSudo: false,
      },
    ],
    providers: { ai: provider },
    createRoutes: () => createPrereqsRoutes(),
    onServerStart: lifecycle.onServerStart,
    onServerStop: lifecycle.onServerStop,
  };
};
