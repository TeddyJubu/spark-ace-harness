# Configuration

## Application Settings

Stored in `settings.json` under the data directory (`~/.sparkaceharness` by default) and managed through the web UI **Settings** dialog. Invalid configurations are rejected on both write and load.

| Key | Description |
| --- | --- |
| `model` | `{ "source": "local", "id": "<catalog id>" }` or a custom OpenAI-compatible endpoint object |
| `toolMode` | Permission policy: `confirm`, `auto` (default), or `full` — see [Security](../SECURITY.md) |
| `workspace` | Absolute path of the default working directory for new conversations |
| `disabledSkills` | Array of bundled or user skill IDs excluded from routing (default `[]`) |

---

## Custom Model Endpoints

SparkACEHarness works with any OpenAI-compatible Chat Completions endpoint supporting streaming and tool calls (configurable under **Settings → Models**):

```json
{
  "source": "custom",
  "baseUrl": "http://127.0.0.1:8080/v1",
  "modelId": "my-model",
  "contextWindow": 131072,
  "outputTokenLimit": 32768,
  "apiKey": "optional",
  "sampling": {
    "temperature": 0.6,
    "topP": 0.95,
    "topK": 20,
    "presencePenalty": 1.5
  }
}
```

- `outputTokenLimit` must be strictly less than `contextWindow`.
- `sampling` accepts `temperature`, `topP`, `topK`, and `presencePenalty`; the decode gateway applies these values deterministically to every upstream request.

---

## Local Model & Acceleration Settings

On the first download or import, Windows prefers a writable non-system drive. macOS prefers writable mounted volumes with storage separate from the startup APFS container. If none is available, the models are stored in the configured data directory. Existing models and partial downloads retain their location. Use **Settings → Models → Model storage location** to choose any writable folder. Changing the location moves existing model files and partial downloads.

Stored in `local-models.json` and edited via **Settings → Models → Parameters**. Enabling a local model initializes with hardware-recommended defaults (including automatic idle unload after 600 s):

| Key | Description |
| --- | --- |
| `device` | Inference accelerator passed to `llama-server --device` (`MTL0`, `Vulkan0`, …, or `none` for CPU) |
| `gpuLayers` | `auto` (`--fit on`) or an explicit layer count |
| `threads` | `auto` or an explicit CPU thread count |
| `contextWindow`, `outputTokenLimit` | Context window size and per-response token ceiling |
| `idleSeconds` | Idle unload timeout passed to `llama-server --sleep-idle-seconds` |
| `kvCache` | Optional Windows Vulkan KV-cache layout preference: `auto` (default), `token32`, `q8`, or `f16` |
| `generationAcceleration` | Boolean (default `true`); enables **DSpark D3** generation acceleration on supported GPUs when the runtime, KV layout, and verified draft assets are ready |

On Windows, `kvCache: "auto"` probes the selected Vulkan adapter and attempts `token32 V8` → `q8` → runtime default (`f16`), caching any verified fallback for the active hardware/driver tuple. See [On-Device Inference & Hardware Acceleration](LOCAL-INFERENCE-VULKAN.md) for details.

---

## Environment Variables

| Variable | Effect |
| --- | --- |
| `SPARKACEHARNESS_HOME` | Override the data directory (default `~/.sparkaceharness`) |
| `SPARKACEHARNESS_RESOURCES` | Override the bundled resource root (default `<repo>/resources/`) |
| `SPARKACEHARNESS_RUNTIME_BASE_URL` | Mirror base URL for `pnpm runtime:fetch:model` (expects `<base>/<asset>`) |
| `SPARKACEHARNESS_SKIP_RUNTIME_FETCH=1` | Skip automatic prebuilt runtime fetching during `pnpm web` / `pnpm dev` |
| `NODE_USE_ENV_PROXY=1` | Route Node `fetch` requests (model and runtime downloads) through `HTTPS_PROXY` |

---

## MCP Servers

Configured in `mcp/mcp.json` using the standard `{ "mcpServers": { "<name>": { … } } }` schema compatible with Claude Desktop, Claude Code, and Cursor (managed via **Extensions → MCP servers**):

| Key | Description |
| --- | --- |
| `command`, `args`, `env`, `cwd` | Local stdio server executable and argument vector (not a shell string) |
| `url`, `headers`, `oauth` | Streamable HTTP server; leave `headers` empty to authenticate via OAuth in the UI (legacy SSE is not supported) |
| `enabled` | Set `false` to retain the entry without connecting |
| `exposure` | Tool visibility mode: `direct` (UI default, declared to the model), `deferred` (`tool_search`), `codemode` (invoked from codemode scripts), or `hidden` |
| `toolExposure` | Per-tool `exposure` overrides by exact name or `*` wildcard |
| `description`, `timeout` | Concise server description; per-request timeout in seconds (default `60`) |

Server names allow `[A-Za-z0-9_-]`; exposed tools appear as `mcp__<server>__<tool>` and obey the same `toolMode` permission rules as native tools. OAuth tokens are stored in `mcp/mcp-auth.json` and logs in `mcp/mcp.log`.

---

## Instructions & Prompt Templates

- **Standing instructions**: `AGENTS.md` in the data directory (**Extensions → Instructions & templates**) applies globally and composes with workspace-level `AGENTS.md` and `CLAUDE.md`.
- **Prompt templates**: `prompts/<name>.md` registers a `/name` slash command. Optional YAML frontmatter supports `description` and `argument-hint`; bodies support `$1`, `$2`, `$@`, and `${1:-default}`.

---

## Custom Skills

Bundled skills reside in `resources/skills/<id>/` and user skills in `<dataDir>/skills/<id>/` (**Extensions → Skills**). Both share a single catalog—user skill IDs must be unique and match their directory `name`. Prefix a message with `/skill:<id>` to force-load a skill for a turn.

`SKILL.md` follows the [Agent Skills](https://agentskills.io) specification with four optional SparkACEHarness routing and execution keys:

| Metadata Key | Description |
| --- | --- |
| `sparkaceharness-executor` | Declarative operation contract file (typically `operations.json`) |
| `sparkaceharness-route-inputs` | Space-separated input file extensions read by the skill |
| `sparkaceharness-route-outputs` | Space-separated deliverable extensions produced by the skill |
| `sparkaceharness-route-words` | Space-separated domain keywords used during per-turn routing |

Skills without an executor act as declarative guidance loaded via `skills_load`. Shared Python skill dependencies live in `resources/python/requirements.in` and are compiled with hashes into `requirements.lock`:

```sh
uv pip compile resources/python/requirements.in --generate-hashes --python-version 3.13 -o resources/python/requirements.lock
```
