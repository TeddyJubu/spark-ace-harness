# Engineering Mechanisms

SparkACEHarness is built on **Edge–Cloud Asymmetry**: a 1.7B-class local model does not lack single-step judgment—public tool-use benchmarks (BFCL V4) place it around **83%** on single calls, yet **11%** on multi-turn workflows. Long-horizon tasks collapse not because the model cannot decide what to do next, but because small models cannot simultaneously absorb decoding drift, unbounded context dilution, ad-hoc script authoring, and self-verification.

The harness absorbs that systemic complexity (**High Floor, Low Burden**) so the model only makes short, bounded semantic decisions. Every mechanism below is derived from measured on-device failure traces, operates narrowly on a single request, response, or action, and leaves task judgment to the model.

## Overview

| Pillar | Primary Modules | Core Mechanisms |
| --- | --- | --- |
| **1. Behavior Bounds** | `model/edge-model-gateway.js`, `policy/repetition.js` | Budget forcing, recent-step reasoning shaping, stream repetition guard |
| **2. Attention Management** | `policy/skill-routing.js`, `extension/task-coach.js`, `extension/context-offload.js`, `extension/image-retention.js`, `policy/context-budget.js` | Per-turn skill routing, live task-state card, batch context offload, failed-call folding, image retention, CJK-calibrated compaction budget |
| **3. High-Floor, Low-Burden Skills** | `policy/argument-repair.js`, `skills/`, `extension/read-tool.js`, `extension/repeat-error-reminder.js`, `extension/bash-tool.js` | Schema-guided argument repair, declarative structured skill operations, Office-aware read, repeated-error steering, bounded shell watchdogs |
| **4. Objective Verification** | `extension/delivery-gate.js`, `policy/delivery-check.js` | Pre-settle on-disk artifact verification and targeted automatic rework |

---

## 1. Behavior Bounds (Decoding Layer)

The decode gateway (`model/edge-model-gateway.js`) sits as a loopback OpenAI-compatible relay between the agent kernel and the inference backend. Rather than aborting or restarting a full turn on decode drift, it reshapes individual responses in-step.

- **Budget forcing.** Across evaluation runs, reasoning length measured p50 = 468, p90 = 3,863, and p99 = 16,395 characters; extreme outliers were manually computing spreadsheets or drafting full documents inside chain-of-thought instead of invoking tools. When a thought exceeds 16K characters, enters a loop, or terminates without a reply or tool call, the gateway closes reasoning with a single transition marker (`"thinking ends here — act now"`), disables thinking for a continuation call, and streams the resulting action into the same assistant message. Continuing from the truncated thought reliably produces an action, whereas discarding and re-prompting repeatedly regenerates runaway reasoning.
- **Recent-step request shaping.** Only the latest assistant step retains its reasoning upstream. Retaining three steps caused peak prompts to carry three to four 8K–16K reasoning blocks—~30% of an 89K-token request—precisely on deliverable-writing turns. Per-response output is capped at 32K tokens (across 1,680 measured steps, p99 was 9.3K and the largest valid tool calls reached 17.6K and 21.5K). Configured sampling parameters are injected deterministically on every request.
- **Stream repetition guard.** Every 200 characters of stream growth, the gateway checks for exact contiguous tail loops up to 200 characters (replayed against 934 real assistant messages / 990K characters, the detector achieved zero false positives and caught real 27K-character degenerate loops). Looping responses are terminated cleanly with `finish_reason: "stop"`, and looped bytes are stripped before persistence so subsequent turns cannot re-seed the degenerate pattern. Only responses with neither text nor tool call trigger a corrective retry (at most twice per user turn).

---

## 2. Attention Management (Context Layer)

Small-model effective attention degrades rapidly under raw history accumulation. Context is managed as a finite budget rather than an append-only log.

- **Per-turn skill routing** (`policy/skill-routing.js`). Before a turn begins, skills are scored against the user message and workspace filenames (deliverable extension +20, input extension +10, domain vocabulary up to +9; up to five skills routed). The active tool surface stays fixed for the entire turn: mutating tool declarations mid-run invalidates the KV Prompt Cache and strands earlier tool calls against vanished definitions, which frequently causes small models to stall.
- **Live task-state projection** (`extension/task-coach.js`). Prior to each model call, the harness computes a factual snapshot from the transcript and workspace disk state—current goal, existing and published deliverables, read inputs (automatically folding bulky leaf directories to keep the card compact), and the latest error—and appends it to the end of the request payload. Crucially, the card is **request-local** (leaving stored sessions and caches untouched), appended to an existing message rather than injected as a synthetic user turn (which small models misinterpret as a new instruction), and **strictly factual without prescribing next calls** (empirical traces showed prescriptive hints were followed in only 109 of 405 steps and argued against in the remainder).
- **Batched context offload** (`extension/context-offload.js`, `policy/offload-rules.js`). At `turn_end`, superseded tool results are replaced in subsequent model requests via native `context_edit` entries while preserving full originals in transcripts and the UI. The three most recent tool outputs stay verbatim. Offloads commit only when reclaiming at least 5K tokens—sweeping 2K, 5K, 10K, and 20K thresholds against measured edge hardware latency (~100 µs/token re-prefill vs. ~26 µs/token per-request cached attention) confirmed 5K minimizes total wall-clock time.
- **Failed-call argument folding.** Small models tend to copy their own malformed arguments into retries: echoing invalid arguments raises repeat-failure rate from **0.06 to 0.54**, whereas folding them eliminates **76%** of repeats. Oversized arguments on schema-validation failures are folded down to the offending fields while preserving valid fields; runtime failures (such as SQL errors or missing paths) remain intact for accurate debugging.
- **Image retention** (`extension/image-retention.js`). Resending accumulated screenshots on every turn added ~0.86 s per attached image (R² = 0.94) on edge hardware—growing a 44-token step to one minute with 56 images attached. Only the latest before/after image pair stays attached; older tool images are retired with retrieval pointers. User-uploaded attachments are never pruned.
- **CJK-calibrated compaction budget** (`policy/context-budget.js`, `harness/budget.js`). Each model's context budget maps to native compaction thresholds while reserving full output headroom. Because CJK text tokenizes close to one token per character, token estimators rescale dynamically for Chinese workloads.

---

## 3. High-Floor, Low-Burden Skills (Execution Layer)

Freehand code generation is the sharpest failure cliff for 1.7B models: in empirical traces, 7 of 15 failed tasks abandoned a skill after a single error to hand-write brittle Python with invented APIs, unbalanced syntax, and placeholder outputs. SparkACEHarness separates **business intent** (model) from **deterministic execution** (runtime).

- **Declarative structured skill operations** (`skills/`, `resources/skills/*/operations.json`). Each skill operation declares its JSON Schema contract along with its input and output file boundaries. The model supplies only business parameters; the runtime validates contracts, resolves workspace-scoped paths, enforces approval rules on out-of-scope access, and executes deterministic scripts (`execute.py`) inside a hash-pinned Python environment (`requirements.lock`). Correcting a parameter and re-calling the operation regenerates the artifact cleanly in place.
- **Schema-guided argument repair** (`policy/argument-repair.js`). Applied prior to schema validation and driven exclusively by the tool's declared JSON Schema; a repair is accepted only if the result validates cleanly. Across 122 replayed tool calls, validation failures dropped from **38 to 12**:
  1. Parses stringified JSON objects/arrays while tolerating non-semantic syntax noise (trailing commas, extra closing brackets, Markdown code fences).
  2. Moves misplaced fields one level inward into the unique nested object declaring them.
  3. Maps a single unknown field onto the single missing required field when types match.
  4. Lifts fields nested one level too deep back to their declared parent.
  5. Wraps bare strings into single-item arrays when `string[]` is declared.
  Truncated JSON is never guessed or auto-completed; unfixable errors point to the exact break, omit the invalid payload to avoid echo loops, and attach a minimal schema-derived example.
- **Office-aware read** (`extension/read-tool.js`). Reading `.docx`, `.xlsx`, `.pptx`, or `.pdf` through the base `read` tool routes transparently through structured evidence extraction with source locators, preventing failed discovery turns and blocking raw binary garbage from entering context.
- **Repeated-error steering** (`extension/repeat-error-reminder.js`). When an identical error signature recurs on the third or sixth attempt—or ad-hoc shell scripts repeatedly fail—the harness injects a concise factual note pointing directly to the structured skill operation that accomplishes the task in one call, without blocking calls or altering active tools.
- **Bounded shell watchdogs** (`extension/bash-tool.js`). Every command carries a hard timeout (120 s default, 600 s maximum) and a 4 GB memory watchdog that terminates runaway child processes and reports the exact cause (preventing infinite-append scripts from exhausting laptop RAM). On Windows, commands execute in Git Bash when available and fall back seamlessly to PowerShell under the same tool interface.

---

## 4. Objective Verification (Delivery Layer)

The most subtle failure mode in small-model agents is confident self-reported completion backed by broken or missing artifacts.

- **On-disk delivery gate** (`extension/delivery-gate.js`, `policy/delivery-check.js`). Before a run settles, the harness inspects actual files on disk rather than trusting the model's summary. Checks catch:
  - Deliverables generated in the workspace but never published, or requested in-place file renames that were only tabulated without modifying disk files.
  - Published files that fail to open, are empty, or contain header-only spreadsheet sheets.
  - Unfilled template placeholders (e.g., `{total_comp}`), duplicated document sections, dates absent from read source inputs, and spreadsheet summary rows whose hand-entered totals disagree with the additive rows above.
- **Targeted automatic rework.** Any failed check injects a concise factual directive naming the exact file and defect, capped at two rework turns per user input so verification remains bounded. Replayed across the evaluation corpus, the gate flagged all genuinely empty deliverables with zero false positives across valid files.

---

## End-to-End On-Device Benchmark

Evaluated end to end on the open-sourced **[Spark-ACE OfficeBench V1.1](../benchmarks/officebench/README.md)** 20-task multi-format office benchmark (covering document synthesis, spreadsheet calculation, slide review, cross-format policy Q&A, and local file operations) running local **Spark-X2.6-1.7B (`Q4_K_M`)** on Apple M4 Pro (48 GB unified memory, Metal, default 256K context, fully offline):

| Natural Delivery | Office-Usable | Strict Pass | Latency (Median / Mean) | Avg Tokens / Task (In / Out) | Avg Tool Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **100%** (20/20) | **90%** (18/20) | **70%** (14/20) | **77.3 s** / 147.3 s | **116.6K** / **7.8K** | **14.9** |

Input tokens reflect cumulative multi-step logical prompt volume (prefixes are reused locally via KV Prompt Cache; median total 99.3K tokens/task).
