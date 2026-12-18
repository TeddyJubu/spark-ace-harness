# Architecture

SparkACEHarness pairs a single local engine (`packages/core`) with a React web interface (`packages/web`, launched via `pnpm web`). The entire runtime executes strictly on the user's machine (`127.0.0.1`); external network access occurs only when fetching pinned runtimes/models or calling a user-configured remote endpoint.

## System Topology

```text
                    Browser (React UI)
                │ HTTP RPC · SSE · uploads
           Web Server (packages/web, 127.0.0.1)
                            │
                          Engine
       settings · sessions · skill routing · approvals
                            │  one isolated kernel process per turn (stdio RPC)
                      Agent Kernel
        hooks: before_request · tool_call · turn_end · before_settle
                   │                          │
      Decode Gateway (loopback)       Skill Bridge (loopback JSON-RPC)
                   │                          │
     On-Device Inference (Metal/Vulkan)   Skill Runtime (hash-pinned Python)
                   │                          │
          Spark-X2.6-1.7B GGUF             Workspace Files
```

## Module Map

| Layer | Key Modules | Responsibility |
| --- | --- | --- |
| **Behavior Bounds (Decode)** | `model/edge-model-gateway.js`, `policy/repetition.js` | Per-response budget forcing, recent-step reasoning shaping, stream repetition guard |
| **Attention Management (Context)** | `policy/skill-routing.js`, `extension/task-coach.js`, `extension/context-offload.js`, `extension/image-retention.js`, `policy/context-budget.js` | Per-turn skill routing, live task-state projection, batched context offload, failed-call folding, CJK compaction budget |
| **High-Floor Skills (Execution)** | `policy/argument-repair.js`, `skills/`, `extension/read-tool.js`, `extension/repeat-error-reminder.js`, `extension/bash-tool.js` | Schema-guided argument repair, declarative structured skill operations, Office-aware reading, bounded shell watchdogs |
| **Objective Verification (Delivery)** | `extension/delivery-gate.js`, `policy/delivery-check.js` | Pre-settle on-disk artifact inspection and targeted auto-rework |
| **On-Device Foundation** | `model/local-model-service.js`, `model/llama-runtime.js`, `model/local-gateway.js` | Verified runtime & GGUF lifecycle, hardware capability probing, on-demand server wake/sleep |

## Turn Lifecycle

Each user turn spawns a **fresh, isolated kernel process** attached to the conversation's native session file. Stopping, crashing, or upgrading a turn leaves zero residual state beyond the persisted session.

1. **Attach** — Uploaded files are staged into the workspace root without overwriting existing files, and the user message is recorded.
2. **Route** — Bundled and user skills are scored against the user message and workspace files. Up to five skills are locked for the entire turn so the KV Prompt Cache remains intact.
3. **Prepare** — The hash-pinned Python skill runtime is verified against `requirements.lock` (single `stat` on cache hit), and the active model endpoint is wrapped behind a fresh loopback decode gateway with a per-run token.
4. **Bridge** — A loopback JSON-RPC skill bridge opens with a per-run bearer token; the kernel invokes structured skill operations exclusively through this bridge.
5. **Execute** — `harness/kernel.js` materializes the turn's model config, system prompt, and routed skill declarations into the conversation directory, starts the kernel over stdio RPC, verifies hook registration, and streams events.
6. **Stream & Interact** — Compact kernel events map through `harness/events.js` into product events. Permission prompts and clarifying questions pause execution timeouts until resolved by the user.
7. **Verify & Settle** — Before `agent_settled` closes the turn, the delivery gate inspects generated files on disk. Once verified, the gateway and skill bridge shut down cleanly and the transcript is persisted.

## User Extensions

| Extension | Core Module | Integration |
| --- | --- | --- |
| **Skills** | `skills/library.js`, `skills/catalog.js` | Merged with bundled skills into one unified catalog (minus `disabledSkills`); routed and executed identically |
| **MCP Servers** | `mcp/servers.js` | Reads `mcp/mcp.json` and shared OAuth credentials; connects via the kernel's native MCP transport only when at least one server is enabled |
| **Instructions** | `instructions/instructions.js` | Materializes user-level `AGENTS.md` alongside workspace `AGENTS.md` / `CLAUDE.md` |
| **Prompt Templates** | `instructions/templates.js` | Expands `/name` slash invocations with positional arguments |

Unconfigured extensions stay completely inactive (`--no-mcp`, zero runtime overhead).

## Event Protocol & Web Security Boundary

`engine/transcript.js` implements a pure, dependency-free event reducer shared by both persistence and the React UI:

| Event | Semantics |
| --- | --- |
| `message.user`, `message.steered` | User message or mid-run steering input |
| `run.started`, `run.phase`, `run.finished` | Turn lifecycle (`routing`, `python`, `model`, `retrying`, `compacting`) |
| `message.created` | New assistant turn |
| `part.snapshot`, `part.delta`, `part.input.delta` | State snapshots and streaming deltas for `text`, `reasoning`, `tool`, and `context-compaction` parts |
| `message.usage` | Token accounting per model response |
| `interaction.requested`, `interaction.resolved` | Approval and user-question round trips |

The web server (`packages/web/server/start.js`, built on Hono) enforces a strict local-only security posture:

- **Loopback only** — Binds exclusively to `127.0.0.1` and validates the `Host` header on every request to prevent DNS rebinding.
- **One-time bootstrap auth** — Startup prints a single-use `/auth?token=…` link that exchanges for an `HttpOnly`, `SameSite=Strict` session cookie.
- **Strict CSP** — Production assets are served under a locked-down Content Security Policy; streaming deltas coalesce at 16 ms frame boundaries over SSE (`/api/events`).

## On-Device Inference Hosting

- `model/local-model-service.js` manages the model catalog, resumable SHA-256-verified downloads, local GGUF imports, and per-model runtime settings.
- `model/llama-runtime.js` validates every binary against `runtime-manifest.json`, enumerates Metal/Vulkan devices, and reclaims orphaned server processes across restarts.
- `model/local-gateway.js` exposes a token-protected loopback OpenAI-compatible endpoint that starts the inference server on demand, serializes model switches, and unloads idle models automatically.

## Data Directory

Application data lives in `~/.sparkaceharness` (override via `SPARKACEHARNESS_HOME`). Model files may live on a separate volume.

| Path | Contents |
| --- | --- |
| `settings.json` | Active model selection, tool permission mode, default workspace, disabled skills |
| `local-models.json` | Enabled local models, device preferences, KV cache & acceleration settings |
| `local-model/model-directory.json` | Selected model storage location |
| `<model storage>/<id>/` | Verified GGUF weights and acceleration draft assets |
| `runtime/python/` | Hash-pinned Python skill environment |
| `skills/<id>/` | User-installed Agent Skills |
| `mcp/mcp.json`, `mcp/mcp-auth.json`, `mcp/mcp.log` | MCP server configurations, OAuth tokens, and runtime logs |
| `AGENTS.md`, `prompts/<name>.md` | Standing instructions and prompt templates |
| `conversations/<id>/` | Conversation transcripts (`conversation.json`) and native kernel sessions (`sessions/`) |
