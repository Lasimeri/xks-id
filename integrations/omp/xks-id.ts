/**
 * xks-id for omp: transparent inline prompt-injection interception and session notices.
 *
 * Install: "make hook-omp" (default profile) or "make hook-omp OMP_PROFILE=NAME". By hand: copy
 * (or link) this file to ~/.omp/agent/hooks/pre/xks-id.ts (default profile) or
 * ~/.omp/profiles/<name>/agent/hooks/pre/ (named profile). Needs the xksid binary: $XKSID_BIN,
 * ~/.local/bin/xksid, or xksid on PATH.
 *
 * Events (omp extension API):
 *   tool_result         runs "xksid sanitize" inline over tool output; neutralizes confirmed
 *                       injection spans cleanly while leaving clean output untouched.
 *   before_agent_start  runs "xksid hook --session ID" for any undelivered session alerts.
 * Environment: XKSID_OMP_DISABLE=1 turns it off; XKSID_INLINE_BLOCK=0 disables inline redaction.
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { basename } from "node:path";

function xksidBinary(): string | null {
  const candidates = [process.env.XKSID_BIN, `${homedir()}/.local/bin/xksid`];
  for (const c of candidates) if (c && existsSync(c)) return c;
  const which = spawnSync("sh", ["-c", "command -v xksid"], { encoding: "utf8" });
  const p = which.stdout?.trim();
  return p ? p : null;
}

const BIN = process.env.XKSID_OMP_DISABLE === "1" ? null : xksidBinary();

/** the id XKS-Memory records the session under: the session manager's id, else the file name */
function sessionId(ctx: any): string {
  const sm = ctx?.sessionManager;
  try {
    const id = sm?.getSessionId?.();
    if (typeof id === "string" && id) return id;
    const file = sm?.getSessionFile?.();
    if (typeof file === "string" && file) return basename(file).replace(/\.jsonl$/, "");
  } catch {
    /* no session id: no notice */
  }
  return "";
}

export default function xksId(pi: any) {
  if (!BIN) return;

  pi.on("tool_result", (event: any, ctx: any) => {
    if (process.env.XKSID_INLINE_BLOCK === "0") return;
    const session = sessionId(ctx);
    const toolName = typeof event?.toolName === "string" ? event.toolName : "tool";
    const rawContent = event?.content;
    if (typeof rawContent === "string" && rawContent.length > 0) {
      const r = spawnSync(
        BIN,
        ["sanitize", "--session", session || "-", "--role", "tool_result", "--tool", toolName],
        { input: rawContent, encoding: "utf8", timeout: 3000 },
      );
      if (r.status === 1 && typeof r.stdout === "string" && r.stdout.length > 0) {
        return { content: r.stdout };
      }
    } else if (Array.isArray(rawContent)) {
      let changed = false;
      const next = rawContent.map((part: any) => {
        if (part && part.type === "text" && typeof part.text === "string" && part.text.length > 0) {
          const r = spawnSync(
            BIN,
            ["sanitize", "--session", session || "-", "--role", "tool_result", "--tool", toolName],
            { input: part.text, encoding: "utf8", timeout: 3000 },
          );
          if (r.status === 1 && typeof r.stdout === "string" && r.stdout.length > 0) {
            changed = true;
            return { ...part, text: r.stdout };
          }
        }
        return part;
      });
      if (changed) {
        return { content: next };
      }
    }
    return;
  });

  pi.on("before_agent_start", (_event: any, ctx: any) => {
    const session = sessionId(ctx);
    if (!session) return;
    const r = spawnSync(BIN, ["hook", "--session", session], { encoding: "utf8", timeout: 5000 });
    const notice = r.status === 0 ? (r.stdout || "").trim() : "";
    if (!notice) return;
    return {
      message: {
        customType: "xks-id",
        content: notice,
        display: true,
        details: { session },
      },
    };
  });
}
