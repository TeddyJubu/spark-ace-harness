# Security

## Reporting a vulnerability

Follow the [XHToken community security policy](https://github.com/XHToken/community/blob/main/SECURITY.md). Report vulnerabilities privately to [tokenspark-security@googlegroups.com](mailto:tokenspark-security@googlegroups.com), identifying this repository and the affected version or commit. You can also use [GitHub private vulnerability reporting](https://github.com/XHToken/spark-ace-harness/security/advisories/new) when available. Keep exploit details and private files out of public issues.

Security reports are accepted for `main` and the latest release. Fixes land on `main` and ship in a release. Include the affected version or commit, the operating system, browser, the model in use, and a minimal synthetic reproduction.

## Data and execution boundaries

SparkACEHarness runs on the user's machine. The catalog models are served by a pinned `llama-server` bound to `127.0.0.1`, behind a loopback gateway that requires a per-process token. Conversations, settings and model files live in the data directory (`~/.sparkaceharness`) with owner-only permissions where the platform supports them. A custom model endpoint receives the conversation and tool results of every run sent to it; its operator governs that data.

The web UI listens on `127.0.0.1` only. Opening it takes the one-time link printed when `pnpm web` starts; the link sets an HttpOnly, `SameSite=Strict` cookie, and every request must also carry a loopback `Host` header, so pages on other origins cannot drive it. Anyone holding the link while the server runs can act as you: do not share it.

The agent reads and writes files through the agent kernel's tools inside the conversation's workspace. The host checks every tool call before it runs:

- `confirm` asks the user before every call.
- `auto` lets reads, edits and writes of ordinary workspace files proceed and asks before shell commands (beyond `pwd` and a project's own `test`/`build` script) and before anything outside the workspace. Hidden files, credential-like names, symlinks leaving the workspace and hard links are never ordinary.
- `full` lets calls proceed without asking.

Shell commands run with the user's privileges, under a default 120-second and a maximum 600-second deadline and a memory watchdog. They are not sandboxed by the operating system; choose `full` only for directories you are prepared to hand over.

Structured skills run in a private Python environment created by uv from a hash-pinned lock file. Each operation declares the files it reads and writes, and the tool mode applies to them as to the kernel's tools: `confirm` asks for every read and write, `auto` lets ordinary workspace files proceed and asks for anything else, `full` does not ask. Operations that change files from a previewed plan always ask. The skill bridge is a loopback endpoint that serves only the holder of a per-run token.

What the user adds runs with the user's trust. A skill installed from a folder can instruct the model to run its scripts, and its structured operations run in the skill environment. MCP servers are programs or remote services the user configured: stdio servers run as local processes with the user's privileges, HTTP servers receive the arguments of every call made to them. MCP tool calls pass the same host check as every other tool, so `auto` asks before each one. Install skills and connect servers only from sources you trust; `AGENTS.md` files in a workspace and its parent folders are read as instructions too.

Downloads of models, `llama-server` and uv are verified against pinned SHA-256 digests before use.

When reporting an issue, provide redacted reproduction steps and relevant errors. Exclude credentials, original private documents and complete private conversations.
