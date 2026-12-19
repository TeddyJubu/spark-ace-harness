# SparkACEHarness

On-device agent harness for 1.7B-class local models: a local web UI, a pinned agent kernel, structured edge skills (Excel / Word / evidence / workbook / files), and an on-device llama.cpp runtime with Apple Metal acceleration.

## Quick start

Requirements: Node.js >= 24.11, pnpm 11, macOS on Apple Silicon (Metal) or Linux; Windows is no longer a supported target.

```sh
pnpm install
pnpm runtime:fetch            # pinned uv for the skill Python runtime
pnpm runtime:fetch:model      # pinned model archive (or reuse a local copy)
pnpm web                      # build the web UI and start it on 127.0.0.1
```

`pnpm web` prints a one-time local URL; the token trades for an HttpOnly cookie. Settings live under `~/.sparkaceharness/` (`settings.json`, `local-models.json`, `local-model/models/`, `runtime/`).

## Tests

```sh
pnpm test        # core harness tests (packages/core/test/*.test.js)
pnpm test:m5     # M5 regression suite T01-T29 (needs the skill Python env and LibreOffice)
pnpm check       # package checks + core tests
```

The M5 suite resolves its Python interpreter from `SPARKACEHARNESS_TEST_PYTHON`, then `~/.sparkaceharness/runtime/python/bin/python`, then `python3`. Its dependencies are hash-pinned in `resources/python/requirements.lock`.

## Layout

| Path | Purpose |
| --- | --- |
| `packages/core/` | Engine, agent kernel bridge, local model service/gateway, structured skills runtime, delivery checks |
| `packages/web/` | Slim local web UI (React + Hono server) with the on-device redaction page |
| `packages/privacy-gateway/` | On-device redaction gateway and ModelScope model-package download flow |
| `resources/skills/` | Structured edge skills: `edge-tables`, `edge-word`, `edge-evidence`, `edge-workbook`, `edge-files` |
| `resources/python/` | Skill executor (`execute.py`), shared table layer (`tabular.py`), pinned requirements |
| `resources/local-model/` | Model catalog, runtime pins, local runtime directory (gitignored) |
| `benchmarks/officebench/` | OfficeBench V1.1 core-20 archive and workspace preparation helper |
| `patches/` | Pinned kernel patch (compact RPC events) |

## Local inference

The local model service runs one pinned `llama-server` per machine, recommended defaults are 32K context / 16K output, Apple Metal uses `--flash-attn on` with Q8 KV cache, and the edge gateway strips earlier reasoning before caching and applies Spark-X2.6 sampling defaults (`temperature 0.6`, `top_p 0.95`, `top_k 20`, `presence_penalty 1.5`).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Security reports follow [SECURITY.md](SECURITY.md).
