# Contributing

SparkACEHarness is a harness for small on-device models. Changes should serve a concrete office workflow and hold up on a 1.7B model running on a laptop.

## Community and contribution agreement

This project participates in the [XHToken community](https://github.com/XHToken/community). Contributions follow the [Code of Conduct](CODE_OF_CONDUCT.md). XHToken requires each contributor to sign its [Contributor License Agreement](https://github.com/XHToken/community/blob/main/CLA.md). Contact the [community maintainers](https://github.com/XHToken/community#contact) to complete that process before your contribution is merged.

## Community cases and challenges

Share a reproducible local workflow through the [case guide](cases/README.md). The guide also covers how to propose a HER Hack-Astron bounty and how maintainers review an entry for the case gallery.

## Development

Use Node.js 24.11+ and pnpm 11.5.2. `pnpm-lock.yaml` is the lockfile used by development and CI; `pnpm-workspace.yaml` applies the kernel patch in `patches/`.

```sh
pnpm install --frozen-lockfile
pnpm test                 # core unit tests
pnpm runtime:build        # pinned inference runtime for this platform (CMake; Vulkan SDK on Windows)
pnpm runtime:fetch        # pinned uv for the skill runtime
pnpm web                  # build and launch the local web UI
pnpm dev                  # web UI from source with hot reload
```

`SPARKACEHARNESS_HOME` moves the data directory, which keeps experiments apart from your own conversations.

## Layout

| Path | Contents |
| --- | --- |
| `packages/core/src/harness` | Agent kernel process, RPC protocol, event mapping, tool approval |
| `packages/core/src/extension` | Kernel hooks: tools, delivery gate, task coach, context offload, stream guard |
| `packages/core/src/model` | Edge model gateway, local model service, `llama-server` runtime |
| `packages/core/src/policy` | Prompts, skill routing, context budget, argument repair, delivery checks |
| `packages/core/src/skills` | Skill catalog (bundled and user skills), user skill library, skill bridge, structured executor, uv environment |
| `packages/core/src/mcp` | MCP server configuration, status and OAuth through the kernel |
| `packages/core/src/instructions` | Standing instructions (AGENTS.md) and prompt templates |
| `packages/core/src/engine` | Settings, conversations, the turn loop |
| `packages/web` | `pnpm web`: Hono server (RPC, SSE events, uploads, one-time-link auth) and the React UI built by Vite: `src/components/{chat,composer,extensions,settings}` by area, `src/ui` the styles, tokens and icons taken from deepseek-harness (MIT) |
| `resources` | Skills, Python skill runtime, model catalog, runtime pins |

## Expectations

- Fail visibly. A missing model, runtime or dependency is an error with its cause, not a quiet fallback.
- Pins are deliberate: model revisions and digests, the llama.cpp commit, uv, the kernel version and the Python lock change only with evidence from a local-model run.
- Skills keep `SKILL.md` metadata (`sparkaceharness-executor`, `sparkaceharness-route-*`) and `operations.json` contracts in step with their scripts.
- Pull requests describe the user-visible behavior and how it was validated.
