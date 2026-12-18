# Changelog

All notable changes are recorded here. Versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-18

### Added

- **Edge–Cloud Asymmetry Agent Harness**:
  - Per-turn isolated agent kernel with a compact RPC event stream.
  - Decode gateway implementing budget forcing, recent-step reasoning shaping, and a streaming repetition guard.
  - Attention & context governance: per-turn skill routing (idle on casual chat), factual live task-state projection with folder folding, batched context offload, failed-call argument folding, image retention, and CJK-calibrated compaction budgets.
  - High-floor, low-burden declarative skills (`edge-evidence` with native `.docx`/`.xlsx`/`.pptx`/`.pdf` reading, `edge-files`, `edge-tables`, `edge-word`, `edge-workbook`) backed by schema-guided argument repair, repeated-error steering, bounded shell watchdogs, and an on-disk delivery gate (structure, spreadsheet summary arithmetic, source-grounded dates, and rename verification).
- **On-Device Inference & Zero-Compile Launch**:
  - Automatic SHA-256-verified download of prebuilt `llama-server` runtimes and `uv` on first launch (`pnpm web`).
  - macOS Apple Silicon (Metal) and Windows x64 integrated GPU (Vulkan `token32` / V8 + DSpark generation acceleration) support for `Spark-X2.6-1.7B` (`Q4_K_M`), plus any custom local GGUF or OpenAI-compatible endpoint.
- **Local Web Workspace & Extensions**:
  - Loopback-only web UI (`127.0.0.1`) gated by a one-time session link, with streaming runs, file uploads, tool approvals, interactive questions, MCP servers (stdio / HTTP + OAuth), custom Agent Skills, standing instructions, and prompt templates.
- **Same-Base On-Device Text Redaction (`packages/privacy-gateway`)**:
  - Built-in Text Redaction workspace supporting local offline dual-channel detection (rules + 1.7B base with joint LoRA and span head) and OpenAI-compatible API mode, with Markdown structure checks and standalone CLI restore.
- **Cloud-to-Edge Skill Kit (`packages/skill-cloud-edge-v0.1`)**:
  - `skill-from-success` meta-skill, edge delivery acceptance standard, technical framework, and multi-month reconciliation reference case.
- **Spark-ACE OfficeBench V1.1 (`benchmarks/officebench`)**:
  - Open-sourced 20-task multi-format office benchmark archive with `SHA256SUMS.txt` and zero-dependency isolated workspace helper (`scripts/prepare.py`).
