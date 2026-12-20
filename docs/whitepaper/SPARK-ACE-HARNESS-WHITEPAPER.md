<div align="center">

<p><img src="../assets/logo.svg" alt="SparkACEHarness Logo" width="52" /></p>

<h1>Edge Models Need Edge-Native Agent Harnesses: The Spark-ACE Whitepaper</h1>

<p><strong>Engineering Standards and Reference Architecture for On-Device Agent Harnesses on Resource-Constrained Hardware</strong></p>

<p>
  <kbd>Technical Whitepaper</kbd> &nbsp;
  <kbd>2026-12-18</kbd> &nbsp;
  <kbd>Apache-2.0</kbd> &nbsp;
  <kbd>XHToken / Spark-ACE</kbd>
</p>

<p>
  <b>English</b> &nbsp;·&nbsp;
  <a href="SPARK-ACE-HARNESS-WHITEPAPER.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="../../README.md">Repository Home</a> &nbsp;·&nbsp;
  <a href="../../benchmarks/officebench/README.md">OfficeBench V1.1</a> &nbsp;·&nbsp;
  <a href="../../packages/privacy-gateway/README.md">On-Device Redaction</a> &nbsp;·&nbsp;
  <a href="../../packages/skill-cloud-edge-v0.1/README.md">Cloud-to-Edge Skills</a>
</p>

</div>

---

> **Thesis**: `Edge Models Need Edge-Native Agent Harnesses`  
> **Core Principle**: Edge–Cloud Asymmetry · High-Floor, Low-Burden Deterministic On-Device Execution · Trusted Edge–Cloud Collaboration  
> **Open-Source Base Models**: [`XHToken/Spark-X2.6-1.7B`](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B-GGUF) / `XHToken/Spark-X2.6-4B` (Apache-2.0 · aligned with official Hugging Face model cards)  
> **Reference Implementation**: [`XHToken/spark-ace-harness`](https://github.com/XHToken/spark-ace-harness)

### Table of Contents

1. [Executive Summary: From Ubiquitous Edge Models to Reliable Local Delivery](#1-executive-summary-from-ubiquitous-edge-models-to-reliable-local-delivery)
2. [Engineering Bottlenecks of On-Device Agents and the Harness Imperative](#2-engineering-bottlenecks-of-on-device-agents-and-the-harness-imperative)
3. [Design Principles, Benchmark Standard, and Cognitive Core Selection](#3-design-principles-benchmark-standard-and-cognitive-core-selection)
   - [3.1 Task Boundaries and On-Device Office Benchmark (Spark-ACE OfficeBench V1.1)](#31-task-boundaries-and-on-device-office-benchmark-spark-ace-officebench-v11)
   - [3.2 Base Model Paradigm and Public Open-Source Comparisons](#32-base-model-paradigm-and-public-open-source-comparisons)
   - [3.3 Runtime Engineering Standards and L1–L4 Maturity Model](#33-runtime-engineering-standards-and-l1l4-maturity-model)
4. [SparkACEHarness Reference Architecture and Open-Source Ecosystem](#4-sparkaceharness-reference-architecture-and-open-source-ecosystem)
   - [4.1 System Architecture, Four-Layer Guardrails, and Hardware Acceleration](#41-system-architecture-four-layer-guardrails-and-hardware-acceleration)
   - [4.2 Open-Source Repository Layout and Boundaries](#42-open-source-repository-layout-and-boundaries)
5. [Deep Dives: Breaking the Capability Ceiling with Trusted Edge–Cloud Collaboration](#5-deep-dives-breaking-the-capability-ceiling-with-trusted-edgecloud-collaboration)
   - [5.1 Cloud-Compiled, Edge-Compounded Skills Standard](#51-cloud-compiled-edge-compounded-skills-standard)
   - [5.2 Same-Base On-Device Privacy Redaction Gateway](#52-same-base-on-device-privacy-redaction-gateway)
6. [Conclusion, Reproduction, and Citation](#6-conclusion-reproduction-and-citation)

---

## 1. Executive Summary: From Ubiquitous Edge Models to Reliable Local Delivery

By late 2026, the open-source community has published more than **100,000 edge language models**. The Spark open-source edge model family alone has surpassed **10.01 million cumulative downloads** on Hugging Face with **411 community derivative repositories**—proving that small-model quality and distribution ecosystems have crossed the industrial threshold. Yet on real laptops and office PCs, a stark paradox persists: **despite an explosion of capable small models, almost no personal computer runs a reliable, closed-loop local agent.**

Sustained engineering practice points to a single root cause: **the bottleneck is not that small models are too weak, but that the industry keeps forcing cloud agent harnesses onto resource-constrained edge hardware.** Cloud harnesses assume abundant server VRAM and trillion-parameter self-recovery, relying on long trial-and-error chains, open-ended planning, and unguarded high-frequency tool calls. Porting that exact architecture onto a **4B** local PC model causes complex task success to collapse **below 5%**—context bloat exhausts memory, mental arithmetic introduces silent calculation errors, and runs terminate without verifying actual files on disk.

**Edge–Cloud Asymmetry is the first principle of on-device agent harnesses.** Solving local agency requires moving past single-turn leaderboard hype and establishing **High-Floor, Low-Burden** runtime standards engineered for laptop hardware. With the open-source **SparkACEHarness**, developers can clone and launch their first local agent in **5 minutes** via three commands—an agent that **does not miscalculate, does not freeze the laptop, and never ships empty air**. Backed by decode guardrails, curated context, deterministic skill execution, and on-disk delivery verification, this stack demonstrates for the first time a **1.7B fully local open-source model + edge harness completing 40% of real daily office workflows**.

Equally important, enterprises and developers no longer face a false binary between **"cloud is expensive and risks data leakage"** and **"edge is too weak to finish complex work."** By compiling complex workflows once in the cloud into validated **Skills** backed by deterministic scripts, executing recurring batches on device **offline at zero marginal cost**, and guarding any out-of-scope cloud collaboration with a shared-base **on-device redaction model**, organizations turn frontier reasoning into permanent, sovereign local productivity.

**Table 1 | Summary of Measured Results Across the SparkACEHarness Stack**

| Pillar | Benchmark & Hardware Conditions | Measured Results | Section |
| :--- | :--- | :--- | :---: |
| **Long-Horizon Office Execution** | `Spark-ACE OfficeBench V1.1` (20 multi-format office tasks; local 1.7B `Q4_K_M`, Apple M4 Pro 48 GB Metal, 100% offline) | **100%** natural delivery (20/20) · **90%** office-usable (18/20) · **70%** strict pass (14/20) · **77.3 s** median latency | §3.1.1 |
| **On-Device Hardware Acceleration** | Windows thin-and-light laptop, Intel Arc iGPU UMA (1.7B `Q4_K_M`, full `Vulkan0` offload) | **+35.1%** 32K decode speedup (`token32 V8`, **−24.7%** wall time); **−33%** 1K-token generation wall time with `DSpark D3` | §4.1.3 |
| **Same-Base Privacy Redaction** | 9,000-doc corpus (5K formal PII + 3K chat + 1K long-form docs; frozen 1.7B + LoRA + character span head) | Full pipeline: **97.23%** entity precision · **95.37%** entity F1 · **92.83%** strict-span F1 · **100%** execution success; **1.35 s** median on Windows iGPU | §5.2 |
| **Cloud-to-Edge Skill Compounding** | Cross-month three-source reconciliation (Aug 35 rows compiled in cloud → Sep 116 rows + new region run offline on edge) | Zero hardcoded ranges; 100% exact reconciliation across 16 units & 10 anomaly categories with dynamically updated executive brief | §5.1 |

<p align="center">
  <img src="../assets/readme/hero.webp" alt="SparkACEHarness: Edge-Cloud Asymmetry Comparison" width="96%" />
</p>

---

## 2. Engineering Bottlenecks of On-Device Agents and the Harness Imperative

Porting an agent shell built for cloud frontier models straight onto 1.7B/4B local hardware triggers four systemic failure modes rather than graceful degradation.

### 2.1 Architectural Mismatch: Four Failure Modes of Cloud Harnesses on Edge

1. **Context Bloat and Shared-Memory Exhaustion from Trial-and-Error Loops**  
   Cloud harnesses routinely replay verbose system prompts, dozens of tool JSON schemas, and raw stack traces on every step, relying on frontier models to self-correct across many rounds. On 8–16 GB thin-and-light laptops with unified memory, linear KV-cache growth degrades time-to-first-token, starves foreground productivity apps and video calls, and dilutes a small model's finite effective attention window until it drifts from the original objective.
2. **Mismatch Between Open-Ended "Unhobbling" and Small-Model Capacity**  
   Anthropic's Claude Code team (*Unhobbling agent harnesses*, Dec 2026) showed that removing over **80%** of procedural guardrails for frontier models cuts cost by ~**23%** while slightly raising accuracy; Vercel similarly observed strong-model success rise from **80%** to **100%** after shrinking tools from 15 to 2. Yet "unhobbling" depends on deep internalized planning—porting rule-free shells onto 4B-class edge models leaves them drifting off target or trapped in retry loops within three turns.
3. **Unguarded Tool Calls and Mental Arithmetic Fragility**  
   On public tool-use benchmarks (BFCL V4), 1.7B models achieve ~**83%** on single calls but drop to ~**11%** on multi-turn chains. Minor JSON formatting slips or nested field shifts routinely break execution, pushing small models to abandon tools and write brittle ad-hoc scripts (accounting for 7 of 15 failures in measured traces). Thinking Machines Lab (*Inkling 2 Mini*, Nov 2026) also reported a ~**10.2%** potentially destructive local-tool error rate without isolation fences. Leaving multi-row aggregation or document formatting to raw token generation invites numerical hallucinations, empty replies from exhausted reasoning budgets, and degenerate repetition loops.
4. **Silent "Fake Completion" Without Objective Disk Verification**  
   Without programmatic pre-settle checks, small models frequently declare *"report completed"* in chat while leaving missing files, unpublished drafts, header-only spreadsheets, broken formulas, or unfilled template placeholders on disk.

### 2.2 Five Engineering Imperatives for Production On-Device Harnesses

**Table 2 | Failure Causes in Cloud Harnesses vs. Deterministic On-Device Solutions**

| Engineering Imperative | Why Cloud Harnesses Fail on Edge | Deterministic On-Device Solution |
| :--- | :--- | :--- |
| **1. Desktop Resource & Memory Governance** | Assumes dedicated server VRAM; resident weights starve desktop apps | **Wake–Run–Release lifecycle**: on-demand wake, bounded concurrency, automatic idle unload of weights & KV cache, plus iGPU KV compression & DSpark acceleration |
| **2. Attention Preservation Under Finite Windows** | Appends full history and static tool menus indefinitely | **Per-turn skill routing & frozen system prefixes**, paired with **factual task-state cards, batched offload, failed-call folding, and CJK-calibrated compaction** |
| **3. Deterministic Execution & Safety Isolation** | Permits freehand scripting and mental calculation | **Declarative structured skills (Script-First), schema-guided argument repair, Office-aware reading, and bounded shell watchdogs** |
| **4. Zero-Model-Cost Artifact Verification** | Relies on a second LLM judge (infeasible on laptop memory) | **Millisecond three-stage on-disk delivery gate**: verifies file existence/publication, parseability, and zero placeholder/sum defects, triggering bounded rework |
| **5. Capability Extension & Data Sovereignty** | Uploads raw sensitive documents to cloud endpoints | **Cloud-compiled deterministic Skills** lift the local floor; **same-base local redaction gateway** protects plaintext before any cloud escalation |

---

## 3. Design Principles, Benchmark Standard, and Cognitive Core Selection

The core philosophy of SparkACEHarness is concise: **in the cloud, the system steps back to give the model freedom; on device, the system steps forward to deliver certainty to the user.** The harness pairs a **lightweight cognitive core** with a **strict deterministic execution shell**: the model handles bounded semantic intent, while deterministic code owns decoding bounds, context hygiene, parameter repair, numerical computation, formatting, and artifact verification.

### 3.1 Task Boundaries and On-Device Office Benchmark (Spark-ACE OfficeBench V1.1)

Production deployment starts by separating **local closed-loop workloads** from **cloud-assisted workloads**:

- **Local Closed-Loop Domain (high-frequency, procedural, privacy-sensitive)**
  1. **Lightweight Q&A & private knowledge retrieval**: zero-marginal-cost summarization, meeting notes, and offline retrieval over internal policies and templates;
  2. **Standardized document production (`DOCX / PPTX / PDF`)**: deterministic parsing and layout rendering for reports, policy responses, and review outlines;
  3. **Structured spreadsheet calculation & local file operations (`XLSX / CSV`)**: multi-criteria filtering, grouped aggregation, weighted budgeting, and confirmed batch file renaming/cleanup.
- **Cloud-Compiled & Escalation Domain (low-frequency, open-ended, cross-source deep synthesis)**
  1. **First-time workflow discovery & Skill compilation (compile time)**: frontier cloud models explore novel business processes on sanitized/synthetic samples and compile validated Skills via `skill-from-success`;
  2. **Out-of-scope deep analysis (runtime)**: when local skills cannot cover a novel multi-document judgment task, the shared-base local redaction gateway sanitizes text before cloud collaboration and restores mappings locally.

#### 3.1.1 On-Device Office Agent Benchmark: Spark-ACE OfficeBench V1.1

Chat leaderboards and single-turn prompts do not measure whether a local agent can ship usable files. Alongside the runtime, we open-source **[Spark-ACE OfficeBench V1.1](../../benchmarks/officebench/README.md)** (`EDGE-TIERED-20-MULTIFORMAT-V1.1-20261215`), an end-to-end evaluation suite grounded in verifiable on-disk deliverables.

- **Six integrated capabilities**: document comprehension, policy retrieval, rule-based logical reasoning, spreadsheet math, constraint adherence, and programmatic file execution.
- **Tiered multi-format suite**: **20 tasks** (**12 Level 1 Foundational**, **6 Level 2 Applied Cross-Format**, **2 Level 3 Four-Source Comprehensive Challenges**) spanning **32** synthetic attachments across `DOCX`, `XLSX`, `PDF`, `PPTX`, `TXT`, and `MD`, **23** required file deliverables, plus real filesystem operation samples (6 images for in-place renaming, 10 cleanup targets, and 1 protected out-of-scope file).
- **Reproducible, contamination-resistant packaging**: scored on **4 dimensions / 14 criteria (100 points)** with per-task core-correctness gates; distributed as a SHA-256-verified archive (`data/OfficeBench_core20_V1.1.zip`) with zero-dependency workspace preparation via [`prepare.py`](../../benchmarks/officebench/scripts/prepare.py).

**Table 3 | Spark-ACE OfficeBench V1.1 Task Structure**

| Tier | Tasks | Input Formats | Representative Tasks & Verification Focus |
| :--- | :---: | :--- | :--- |
| **Level 1 · Foundational** | 12 | Single primary format (`DOCX / XLSX / PDF / PPTX / TXT / MD`) | `DOC-01` (number/unit fidelity summary), `QA-01` (compound threshold filtering separating valid zero vs. missing), `PS-02` (grouped totals), `KB-01` (cited policy answer), `PC-02` (in-place image rename preserving bytes) |
| **Level 2 · Applied** | 6 | Two complementary formats | `QA-02` (Excel + PDF weighted rates), `MT-02` (Word + PPT status reconciliation), `OF-02` (cutoff-time shift handoff), `PC-01` (preview → human confirmation → real cleanup without touching protected file) |
| **Level 3 · Comprehensive** | 2 | Four-source (`DOCX + XLSX + PDF + PPTX`), dual deliverables | Cross-source policy & spreadsheet calculation producing coordinated report + workbook with zero placeholders |

**Table 4 | End-to-End Offline Reference Baseline on Spark-ACE OfficeBench V1.1 (All 20 Tasks)**

| System & Model | Natural Delivery | Office-Usable | Strict Pass | Latency (Median / Mean) | Avg Tokens / Task (In / Out) | Avg Tool Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SparkACEHarness + Spark-X2.6-1.7B (`Q4_K_M`)** | **100%** *(20/20)* | **90%** *(18/20)* | **70%** *(14/20)* | **77.3 s** / 147.3 s | **116.6K** / **7.8K** | **14.9** |

> *Environment & Metric Definitions*: Apple M4 Pro (48 GB unified memory, Metal), `Spark-X2.6-1.7B Q4_K_M`, default 256K context, 100% offline with zero external APIs (latency varies by hardware and context window). **Natural Delivery** = completed with zero timeouts/crashes and valid on-disk deliverables; **Office-Usable** = directly usable or requiring only minor edits; **Strict Pass** = all business rules, calculations, and output formats verified exact on first pass. Input tokens reflect cumulative multi-step logical prompt volume (prefixes reused via local KV Prompt Cache; median 99.3K tokens/task). Note that **40%** reflects broad coverage across general daily office tasks, while **90% / 70%** measures delivery quality on the 20-task `OfficeBench V1.1` suite.

---

### 3.2 Base Model Paradigm and Public Open-Source Comparisons

#### 3.2.1 From "Shrunken Encyclopedia" to "Protocol-Driven Cognitive Core"

A recurring mistake in edge model design is trying to compress encyclopedic world knowledge into a few gigabytes. As Thinking Machines Lab observed with *Inkling 2 Mini* (Nov 2026), **"Cognitive Cores" are replacing "Shrunken Encyclopedias."** Spark-ACE defines the edge base model as a **Protocol-Driven Cognitive Core** optimized for: (1) low-latency interaction, (2) high-reliability SOP following and schema-conformant tool calling, and (3) explicit boundary awareness—refusing to hallucinate when a task exceeds local scope.

#### 3.2.2 Spark-X2.6 Open-Source Edge Family

Both **`XHToken/Spark-X2.6-4B`** and **`XHToken/Spark-X2.6-1.7B`** are released under **Apache-2.0** with three harness-aligned capabilities:
- **Native 1M-context hybrid attention**: 3 sliding-window layers per 1 full-attention layer supporting **200+ languages** and up to **1,048,576 tokens** natively, strengthened via large-scale agentic and coding RL;
- **Three-tier dynamic reasoning effort (`none / low / high`)**: controlled via `chat_template_kwargs` so the harness balances accuracy against latency per step;
- **Broad local deployment & DSpark generation acceleration**: paired with **`Spark-X2.6-1.7B-DSpark`** / **`Spark-X2.6-4B-DSpark`** acceleration components and optimized `XHToken/llama.cpp` & `Spark-MLX-LLM` backends, plus compatibility with Transformers (`4.57.1`), vLLM, SGLang, Ollama, and LM Studio.

#### 3.2.3 Public Hugging Face Benchmark Comparisons

All scores below are taken directly from the official Hugging Face model cards for **`XHToken/Spark-X2.6-4B`** and **`XHToken/Spark-X2.6-1.7B`** (thinking enabled, Spark-X2.6 at `high` effort; `*` denotes reported model-card/paper scores, `—` denotes unreported).

**Table 5 | 4B-Class Open-Source Edge Model Benchmarks vs. 9B/12B Peers (Official HF Model Cards)**

| Domain | Benchmark | Spark-X2.6-4B | Spark-X2.5-4B | Qwen3.5-9B | Qwen3.5-4B | Gemma4-12B | Gemma4-E4B |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | **Average** | **63.3** | 52.1 | 49.1 | 43.2 | 47.0 | 29.7 |
| **Agent** | BFCL-V4 | **71.8** | 65.1 | 66.1* | 50.3* | 37.4 | 47.0* |
| **Agent** | τ²-bench | **86.9** | 75.1 | 79.1* | 79.9* | 69.0* | 42.2* |
| **Agent** | τ³-bench | **34.7** | 30.4 | 9.3 | 6.7 | 13.3 | 10.1 |
| **Agent** | MCP-Atlas | **62.4** | 54.6 | 47.4* | 40.8* | 30.5* | 15.0* |
| **Agent** | EnterpriseOps-Gym | **33.6** | 27.3 | 24.7 | 22.9 | 24.5 | 8.6 |
| **Agent** | PAgentBench | **74.1** | 59.4 | 53.8 | 51.4 | 51.8 | 37.0 |
| **Agent** | ClawEval-EN | **69.9** | 66.2 | 66.5* | 62.3* | 58.3 | 58.0* |
| **Agent** | SWebBench | **71.7** | 46.3 | 33.2 | 36.3 | 32.0 | 19.3 |
| **Agent** | BrowseComp | **53.1** | 40.9 | 8.3 | 14.3 | 10.0 | 8.3 |
| **Code** | SWE Pro | **54.3** | 44.4 | 33.8* | 29.4* | 21.9* | 4.0* |
| **Code** | SWE Verified | **62.8** | 41.6 | 53.1* | 38.8* | 44.2* | 14.0* |
| **Code** | SWE Multilingual | **64.7** | 53.3 | 43.3 | 27.7 | 32.5* | — |
| **Code** | SciCode | **36.8** | 34.7 | 32.7* | 24.0 | 39.8 | 27.5 |
| **Long Context** | AA-LCR v1.1 | 67.3 | 64.7 | **70.0*** | 63.0* | 63.7* | 32.0* |
| **Long Context** | LongBench v2 | 53.3 | 48.7 | **55.2*** | 50.0* | 45.3 | 27.8 |
| **Long Context** | Graphwalks BFS 256k F1 | **92.2** | 47.1 | 88.4 | 79.0 | 68.6 | 54.8 |
| **Long Context** | Graphwalks BFS 1M F1 | **34.2** | 2.5 | 25.3 | 15.8 | — | — |
| **Long Context** | OpenAI MRCR v2 (256k–512k) | **65.6** | 9.7 | 58.6 | 48.3 | — | — |
| **Instruction** | IFEval | 93.6 | 93.0 | 91.5* | 89.8* | **94.8** | 45.3 |
| **Instruction** | IFBench | **75.8** | 75.0 | 64.5 | 59.2 | 73.5* | 44.0* |
| **Instruction** | HLE (w/ tools) | **36.9** | 21.8 | 17.9 | 20.2 | 19.0 | 10.1 |
| **Knowledge** | GPQA Diamond | 77.1 | 73.7 | **81.7*** | 76.2* | 78.8* | 58.6* |

**Table 6 | 1.7B–2.7B Lightweight Edge Model Benchmarks (Official HF Model Cards)**

| Domain | Benchmark | Spark-X2.6-1.7B (1.7B) | Spark-X2.5-1.7B (1.7B) | Qwen3.5-2B (2.3B) | Gemma4-E2B (5.1B/2.3B) | MiniCPM5-2B (2.5B) | LFM2.5-2.6B (2.7B) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | **Average** | **49.6** | 35.8 | 22.0 | 22.5 | 46.9 | 30.4 |
| **Agent** | BFCL-V4 | 55.2 | 46.9 | 43.6* | 36.6* | **66.6*** | 61.1* |
| **Agent** | τ²-bench | **85.3** | 65.3 | 48.8* | 24.5* | 82.2 | 69.7 |
| **Agent** | τ³-bench Banking | **21.3** | 20.1 | 4.1 | 8.8 | 20.8* | 7.1 |
| **Agent** | VitaBench 2.0 | **22.6** | 8.3 | 5.2 | 4.4 | 3.4 | 3.7 |
| **Agent** | MCP-Atlas | **41.8** | 23.4 | 14.8 | 12.6 | 32.2 | 3.0 |
| **Agent** | EnterpriseOps-Gym | **26.1** | 10.5 | 6.8 | 8.6 | 14.8 | — |
| **Agent** | PAgentBench | 58.8 | 51.1 | 34.9 | 32.8 | **59.5** | — |
| **Agent** | ClawEval-EN | **66.9** | 57.9 | 47.7 | 53.1* | 58.4 | 62.9* |
| **Agent** | SWebBench | **53.9** | 31.6 | 22.8 | 15.6 | 45.7 | — |
| **Agent** | BrowseComp | **41.7** | 29.7 | 3.1 | 3.7 | 23.4 | 16.6 |
| **Code** | SWE Pro | **26.7** | 10.4 | 1.9 | — | 14.4* | 0.6* |
| **Code** | SWE Verified | **59.8** | 28.3 | 6.8 | — | 46.4* | 6.0* |
| **Code** | SWE Multilingual | **57.3** | 23.3 | 5.0 | — | 23.7 | 5.3 |
| **Long Context** | AA-LCR v1.1 | 48.0 | 42.3 | 21.0* | 16.3* | **59.3*** | 5.7* |
| **Long Context** | Graphwalks BFS 256k F1 | **85.1** | 28.6 | 60.2 | 42.5 | 71.1 | 27.0 |
| **Long Context** | Graphwalks BFS 1M F1 | **25.7** | 3.0 | 7.7 | — | — | — |
| **Long Context** | OpenAI MRCR v2 (256k–512k) | **56.1** | 4.8 | 16.9 | — | — | — |
| **Instruction** | IFEval | 89.4 | 89.5 | 78.6* | 34.8 | 86.7* | **93.4*** |
| **Instruction** | IFBench | 65.5 | 66.3 | 41.3* | 22.7 | **66.3*** | 59.2* |
| **Instruction** | HLE (w/ tools) | **19.9** | 6.9 | 5.7 | 6.6 | 15.1 | 5.9 |

**Table 7 | Spark-X2.6 Dynamic Reasoning Effort Trade-Off (High vs. Low, Official HF Model Cards)**

| Category | Spark-X2.6-1.7B (High) Score / Length | Spark-X2.6-1.7B (Low) Score / Length | Spark-X2.6-4B (High) Score / Length | Spark-X2.6-4B (Low) Score / Length |
| :--- | :---: | :---: | :---: | :---: |
| **Agent** | 47.4 / 38,057 | 45.7 / 35,422 | 58.9 / 35,273 | 56.1 / 34,079 |
| **Code** | 41.0 / 91,030 | 41.4 / 74,453 | 54.7 / 58,708 | **58.1** / 42,740 |
| **Math** | 71.2 / 103,515 | 52.6 / 34,537 | 95.7 / 47,700 | 89.8 / 36,130 |
| **Long Context** | 45.9 / 11,154 | 44.0 / 6,380 | 56.4 / 13,121 | 56.2 / 9,547 |
| **General & Knowledge** | 48.5 / 41,089 | 45.1 / 15,666 | 61.9 / 36,818 | 59.6 / 21,294 |
| **Average** | **49.6 / 49,074** | **45.6 (−4.0) / 30,748 (−37.3%)** | **63.3 / 35,933** | **61.6 (−1.7) / 28,044 (−22.0%)** |

Switching from `high` to `low` reasoning reduces output tokens by **37.3%** on 1.7B and **22.0%** on 4B (with 4B code score actually rising to **58.1**), directly informing step-level decode budget scheduling.

---

### 3.3 Runtime Engineering Standards and L1–L4 Maturity Model

To eliminate stochastic drift in ≤4B local models, a production on-device runtime must enforce six standards:

1. **Wake–Run–Release Lifecycle**: on-demand model wake, hardware-tuned threads/layers/KV layout, and full weight + KV cache eviction after idle timeout (default 600 s).
2. **Per-Turn Skill Routing & Prefix Freeze**: lock the active tool surface (≤5 routed skills) before each turn and keep system prefixes immutable to preserve local KV Prompt Cache.
3. **Schema-Guided Argument Repair & Sandboxing**: deterministic pre-validation repair (accepted only when strictly schema-valid), workspace path isolation, bounded shell watchdogs, and interactive permissions.
4. **High-Floor Declarative Skills (Script-First)**: models supply business intent parameters while hash-pinned Python scripts (`requirements.lock`) own 100% of math and document rendering.
5. **Factual Task-State Projection, Selective Offload & Decode Guardrails**: request-local factual state cards (zero prescriptive nudges), ≥5K-token batched offload, failed-argument folding, 16K budget forcing, and stream repetition guard.
6. **Zero-Model-Cost Three-Stage On-Disk Delivery Gate**: pre-settle verification of (a) existence & publication, (b) parseability & non-empty structure, and (c) zero placeholders, duplicate sections, ungrounded dates, or mismatched totals—with bounded targeted rework (max 2 turns).

**Table 8 | On-Device Agent Harness L1–L4 Maturity Model**

| Level | Classification | Architectural Capabilities | Observed Capability Tier |
| :---: | :--- | :--- | :--- |
| **L1** | **Raw / Unbounded** | Cloud loop ported verbatim or unguarded local model | Cloud harness on 4B drops **< 5%**; frequent timeouts and empty deliverables |
| **L2** | **Basic Loop** | Basic function calling + retries without script delegation or artifact gate | Handles 2–3 steps; degrades sharply on multi-step calculation and formatting |
| **L3** | **Standard On-Device Delivery** | Full decode guardrails, attention hygiene, declarative skills, wake-sleep lifecycle, and 3-stage disk delivery gate | **Open-source `SparkACEHarness` standard**: **1.7B handles 40% of daily office workflows**; `OfficeBench V1.1` **90% usable / 70% strict pass / 100% delivery** |
| **L4** | **Trusted Edge–Cloud Collaborative** | L3 + cloud-compiled Skills distribution & same-base local privacy redaction gateway | Zero-marginal-cost offline execution for recurring work + privacy-guarded cloud escalation for out-of-scope tasks |

---

## 4. SparkACEHarness Reference Architecture and Open-Source Ecosystem

### 4.1 System Architecture, Four-Layer Guardrails, and Hardware Acceleration

#### 4.1.1 Layered System Topology and Per-Turn Process Isolation

```mermaid
flowchart TD
  UI["Local Browser · React Workspace (Chat / Approvals / Redaction / Settings)"]
  SRV["Local Web Server (Hono · 127.0.0.1 · One-Time Auth Token + Strict CSP)"]
  ENG["Core Engine (Sessions · Skill Routing · Permissions · Lifecycle)"]
  KRN["Isolated Per-Turn Agent Kernel Process (stdio RPC · Zero Residual State)"]
  GW["Decode Control Gateway (Loopback · Budget Forcing · Shaping · Repetition Guard)"]
  BRG["Declarative Skill Bridge (Loopback JSON-RPC · Schema Repair · Path Sandbox)"]
  INF["Local Inference Host (macOS Metal / Windows Vulkan token32 V8 + DSpark D3)"]
  PY["Hash-Pinned Python Skill Runtime (uv + requirements.lock)"]
  PRV["Same-Base Privacy Gateway (Frozen 1.7B + LoRA + Span Head + Rules)"]

  UI <-->|"HTTP RPC / 16ms SSE"| SRV
  SRV <--> ENG
  SRV <-->|"Offline / API Redaction"| PRV
  ENG -->|"Fresh Process Per Turn"| KRN
  KRN -->|"Inference"| GW --> INF
  KRN -->|"Skill Ops"| BRG --> PY
  INF -.->|"Shared 1.7B GGUF Base"| PRV
```

**Figure 1 | SparkACEHarness Layered Architecture and Per-Turn Process Isolation**

Every user turn launches a **fresh isolated kernel process** wired through four lifecycle hooks (`before_request`, `tool_call`, `turn_end`, `before_settle`). Stopping, crashing, or upgrading leaves zero orphan state. The web host binds exclusively to `127.0.0.1`, validates `Host` headers against DNS rebinding, issues a one-time startup `/auth?token=…` bootstrap link exchanged for an `HttpOnly, SameSite=Strict` cookie, and enforces three permission tiers (`ask`, `auto`, `allow`).

#### 4.1.2 Four-Layer Deterministic Guardrails and Empirical Thresholds

**Table 9 | SparkACEHarness Four-Layer Guardrails and Measured Engineering Thresholds**

| Layer | Mechanisms | Measured Thresholds & Empirical Basis |
| :--- | :--- | :--- |
| **1. Behavior Bounds (Decode)** | Budget forcing · Recent-step shaping · Stream repetition guard | Thoughts exceeding **16K chars** or looping close with one transition marker into action; only the latest step retains reasoning (avoids ~30% peak prompt bloat); **32K-token** per-step output cap; contiguous tail-loop check every 200 chars (**zero false positives** across 934 messages / 990K chars, catching 27K-char loops and stripping them before persistence) |
| **2. Attention Management (Context)** | Per-turn routing · Factual state card · Batched offload · Failed-call fold · Image retention · CJK budget | Lock ≤**5 skills** per turn to protect KV Cache; request-local **strictly factual** state card (prescriptive nudges were followed in only 109/405 traces); keep 3 latest tool outputs, offload only when reclaiming **≥5K tokens**; folding invalid args eliminates **76%** of repeat failures (0.54 → 0.06); retain only latest image pair (avoids +0.86 s/image growth) |
| **3. High-Floor Skills (Execution)** | Declarative skill ops · 5-stage schema repair · Office-aware read · Repeat-error steering · Bounded shell | 5-stage schema-driven repair cuts validation errors from **38 to 12** across 122 replayed calls (never guesses truncated JSON); transparent Office/PDF evidence extraction on `read`; shell watchdogs enforce **120 s** default timeout (600 s max) and **4 GB** RAM limit |
| **4. Objective Verification (Delivery)** | Pre-settle on-disk artifact inspection · Targeted auto-rework | Inspects real disk files for unpublished outputs, unexecuted renames, corrupt/header-only workbooks, unfilled placeholders, duplicated sections, ungrounded dates, and mismatched totals; caps auto-rework at **2 turns**, catching all empty deliverables with **zero false positives** |

#### 4.1.3 On-Device Hardware Acceleration (Metal & Windows Vulkan + DSpark)

On thin-and-light laptops without discrete GPUs, unified memory (UMA) bandwidth during long-context decode is the primary bottleneck. SparkACEHarness distributes SHA-256-verified prebuilt runtimes for **macOS ARM64 (Metal)** and **Windows x64 (Vulkan + DSpark)**:

- **`token32 V8` Quantized KV Layout**: global `Q8_0` K/V with `FP16` sliding-window attention and 32-token packed V-planes (`VPLANE_PACK_V8` / `flash_attn_vplane_q8`), validated against FP64 CPU reference up to 131K KV (max NRMSE ≤ `0.0068` decode, ≤ `0.0021` prefill).
- **DSpark D3 Generation Acceleration**: ~404 MB `Q8_0` SHA-256-verified companion draft accelerating multi-token generation with seamless same-process fallback on greedy decoding or unsupported devices.
- **Automatic Capability Probing & Fallback**: probes adapter FP16, integer dot product, subgroup ops, and shared memory, falling back cleanly along `token32 V8 → Q8_0 → FP16 default`.

**Table 10 | Windows Office Laptop Intel Arc iGPU Long-Context KV Acceleration (`Q8_0` vs. `token32 V8`, 1.7B `Q4_K_M`)**

| Context Length | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode Speedup | Total Time (s) | Wall-Time Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Short QA | 474 → 481 | 53.30 → 52.51 | 29.07 → 31.55 | **+8.5%** | 2.64 → 2.60 | **−1.5%** |
| 8K | 2,427 → 2,151 | 211.40 → 238.64 | 24.98 → 24.03 | −3.8% | 7.53 → 7.17 | **−4.7%** |
| 16K | 3,732 → 3,367 | 137.61 → 152.52 | 21.33 → 24.52 | **+15.0%** | 9.69 → 8.56 | **−11.8%** |
| **32K** | **5,092 → 4,544** | **100.72 → 113.03** | **16.08 → 21.72** | **+35.1%** | **13.43 → 10.12** | **−24.7%** |

**Table 11 | Intel Arc iGPU with DSpark D3 Generation Acceleration (Fixed 1,024-Token Output)**

| Workload | `Q8_0` Total | `token32 V8` Total | `V8 + DSpark D3` Total | D3 Speedup vs. V8 | Draft Acceptance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Long QA (`QA-02`) | 41.49 s | 41.08 s | **27.37 s** | **−33.4%** | 71.3% |
| Document Analysis (`EX-02`) | 43.28 s | 48.73 s | **32.83 s** | **−32.6%** | 63.0% |

> *Test Hardware*: Windows office laptop, Intel Arc integrated GPU (`8086:7d55`, driver `32.0.101.6078`, UMA), `Spark-X2.6-1.7B Q4_K_M` (1.65 GB), 29/29 layers on `Vulkan0`.

---

### 4.2 Open-Source Repository Layout and Boundaries

**Table 12 | SparkACEHarness Monorepo Modules and Open Ecosystem**

| Path / Repository | Role | Key Deliverables |
| :--- | :--- | :--- |
| [`packages/core`](../../packages/core/) | **On-Device Harness Engine** | Decode guardrails, attention management, declarative skill runtime, delivery gate, model lifecycle, MCP & Agent Skills |
| [`packages/web`](../../packages/web/) | **Local Web Workspace** | `127.0.0.1` React UI for chat, interactive approvals, model setup, and integrated text-redaction workbench |
| [`packages/skill-cloud-edge-v0.1`](../../packages/skill-cloud-edge-v0.1/) | **Cloud-to-Edge Skill Kit** | `skill-from-success` meta-skill (v1.4.0), edge acceptance standard, framework guide, and cross-month reconciliation case |
| [`packages/privacy-gateway`](../../packages/privacy-gateway/) | **Same-Base Redaction Gateway** | Dual-channel rule + model + policy redaction engine, PyTorch & native C++/GGUF span-head inference, CLI & Web worker |
| [`benchmarks/officebench`](../../benchmarks/officebench/) | **Spark-ACE OfficeBench V1.1** | 20-task multi-format archive, SHA-256 verification, zero-dep `prepare.py` runner, and offline reference baseline |
| `XHToken/Spark-X2.6-*` (HF / ModelScope) | **Base Models & Paired Assets** | `Spark-X2.6-1.7B` / `4B` weights, `DSpark` draft packages, and the paired [`Spark-X2.6-1.7B-deidentification`](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B-deidentification) LoRA + span-head package |
| Community Roadmap | **Local Personal KB & Vertical Skills** | High-SNR local personal knowledge base tuned for small context windows and domain-specific declarative skills |

---

## 5. Deep Dives: Breaking the Capability Ceiling with Trusted Edge–Cloud Collaboration

### 5.1 Cloud-Compiled, Edge-Compounded Skills Standard

Rather than forcing a 1.7B model to rediscover complex workflows from scratch, [`packages/skill-cloud-edge-v0.1`](../../packages/skill-cloud-edge-v0.1/README.md) establishes an asymmetric **compile-in-cloud, compound-on-edge** lifecycle:

```mermaid
flowchart LR
  A["1. Solve Once in Cloud<br/>(Sanitized or Synthetic Data)"] --> B["2. Package via skill-from-success<br/>(SOP / Deterministic Scripts / Templates)"]
  B --> C["3. Mount Candidate in Target Edge Agent<br/>(Local 1.7B + Clean Workspace)"]
  C --> D{"4. Tiered Edge Acceptance<br/>(Baseline + Regression + Held-Out Data)"}
  D -->|"Pass"| E["5. Freeze & Ship to Edge<br/>(Offline, Zero-Cost Recurring Delivery)"]
  D -->|"First Deviation Node"| F["Targeted Fix<br/>(Skill Guide / Script Range / Rule)"]
  F --> C
```

**Figure 2 | Cloud-Compiled, Edge-Validated Skill Lifecycle**

1. **Meta-Skill Packaging (`skill-from-success` v1.4.0)**: inside the successful cloud session, the meta-skill distills five reusable artifacts—input role identification, step sequence, verified deterministic scripts/templates, delivery & missing-input contracts, and scope boundaries—enforcing dynamic data-range handling with zero hardcoded months, filenames, or row counts.
2. **Tiered Edge Acceptance & Four Release Verdicts**: before freezing a Skill for production, it is exercised live on the target edge model across **three data tiers** (cloud baseline, failure-regression edge cases, and blind held-out new periods with altered row counts/groups) and checked on four dimensions (input scope, calculation parity, evidence-grounded conclusions, usable files), resulting in one of four dispositions: **Ship**, **Continue Trial**, **Return for Fix**, or **Rollback**.
3. **Cross-Month Verification ([Monthly Reconciliation Case](../../packages/skill-cloud-edge-v0.1/examples/monthly-reconciliation/案例.md))**:

**Table 13 | Cross-Month Cloud-to-Edge Reconciliation Verification**

| Dimension | Cloud Compilation (Aug 2026) | Offline Edge Generalization (Sep 2026) | What It Proves |
| :--- | :--- | :--- | :--- |
| **Input Scale** | 8 planned units, 35 rows, 3 regions (N/E/S) | **16 planned units, 116 rows, new West region** (all West rows appear after row 12) | Dynamic range & group expansion with zero hardcoding |
| **Rule & Anomaly Parity** | 29 valid, 6 excluded (1 per anomaly category) | **106 valid, 10 excluded** (exact CSV line citations, multi-code merges, −7 reversals, zero-plan isolation) | Deterministic script reproduces complex accounting rules 100% |
| **Totals & Narrative Brief** | 534 ÷ 670 = **79.70%**; top gap **North (84)** | 1,181 ÷ 1,500 = **78.73%** (net gap **319**); brief dynamically shifts top gap to **South (215)** & **E11 (100)** | Edge 1.7B updates narrative insights strictly from current evidence |

---

### 5.2 Same-Base On-Device Privacy Redaction Gateway

When an out-of-scope task requires cloud escalation, [`packages/privacy-gateway`](../../packages/privacy-gateway/README.md) prevents sensitive plaintext from leaving the laptop **without deploying a second heavyweight security LLM**.

#### 5.2.1 Same-Base Character Span-Head Architecture

<p align="center">
  <img src="../assets/whitepaper/redaction-architecture.en.png" alt="Spark-X2.6-1.7B Character Span-Head Redaction Architecture" width="92%" />
</p>

**Figure 3 | Frozen Spark-X2.6-1.7B Backbone + LoRA + Character Span Head**

- **Zero-Redundancy Backbone Sharing**: reuses the frozen local **`Spark-X2.6-1.7B`** weights with lightweight **LoRA (`r=16`, `α=32`)** injected into attention and MLP projections.
- **Direct Character-Span Localization over JSON Generation**: aligns 2,048-dim final-layer hidden states to Unicode code points via tokenizer offsets, concatenates 4-dim intra-token position features (2,052-dim), projects to 256-dim through a BiGRU (128/direction) and RoPE **EfficientGlobalPointer** (inner dim 64) to score exact `[start, end)` spans across **10 entity classes** (`person`, `organization`, `contact`, `address`, `identifier`, `account`, `secret`, `amount`, `ratio`, `date`; up to 315 code points/entity). Long documents slide across **2,000-code-point windows with 200-code-point overlap** along sentence/line boundaries.
- **Dual-Channel Pipeline & Fail-Closed Guarantee**: combines model spans, deterministic format rules, optional dictionaries, policy actions, consistent request-scoped placeholders (reversible locally), and **Fail-Closed** enforcement—never forwarding plaintext on model/validation failure—while preserving Markdown structure on 10K-character documents. Runs on both PyTorch and native **`llama.cpp` GGUF + C++ span head** (with prefix caching) as well as remote API mode.

#### 5.2.2 9,000-Document Multi-Model and Open-Source Framework Benchmarks

Evaluated across **9,000** Chinese documents (5,000 formal PII + 3,000 PII chat + 1,000 comprehensive legal/financial/contract docs; 9,785 windows, 34,626 deduplicated entities, 44,661 annotated spans; micro-averaged with failed documents counted in denominator):

**Table 14 | 9,000-Document Comparison Against Cloud Frontier Models (Micro-Averaged)**

| Model & Path | Entity Precision | Entity Recall | Entity F1 | Strict-Span F1 | Covered Spans | Execution Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spark-X2.6-1.7B Full Pipeline (Rules + Model + Policy)** | **97.23%** | 93.59% | **95.37%** | **92.83%** | 40,239 / 44,661 | **100.0%** *(9,000/9,000)* |
| **Spark-X2.6-1.7B + LoRA + Span Head (Model-Only)** | 97.22% | 93.38% | 95.26% | **92.76%** | 40,165 / 44,661 | **100.0%** *(9,000/9,000)* |
| GPT 6.1 Terra (non-thinking, JSON) | 97.19% | **96.95%** | **97.07%** | 80.56% | 43,061 / 44,661 | 99.97% *(8,997/9,000)* |
| Gemini 3.8 Flash (low-thinking, JSON) | 96.10% | 95.79% | 95.94% | 83.68% | 42,271 / 44,661 | 99.81% *(8,983/9,000)* |
| DeepSeek V4 Flash 0731 (non-thinking, JSON) | 89.50% | 92.51% | 90.98% | 82.80% | 39,805 / 44,661 | 99.46% *(8,951/9,000)* |
| GPT 6 Luna (non-thinking, JSON) | 90.55% | 90.62% | 90.59% | 79.45% | 38,509 / 44,661 | 99.01% *(8,911/9,000)* |
| DeepSeek V4.1 Flash 1017 (non-thinking, JSON) | 88.55% | 92.10% | 90.29% | 82.58% | 39,619 / 44,661 | 99.22% *(8,930/9,000)* |
| Unfine-tuned Spark-X2.6-1.7B Base (JSON) | 48.08% | 31.24% | 37.87% | — | — | 97.81% |

**Table 15 | Open-Source Redaction Suite Comparison (9,000 Docs) & Long-Document Span-Head Ablation**

| Comparison Scope | System / Path | Entity Precision | Entity Recall | Entity F1 | Strict-Span F1 | Execution Success |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Open-Source Suites (9,000 docs)** | **Spark-X2.6-1.7B (Frozen Base + LoRA + Span Head)** | **97.22%** | **93.38%** | **95.26%** | **92.76%** | **9,000 / 9,000** |
| **Open-Source Suites (9,000 docs)** | Argus-Redact (HanLP + Qwen3-8B) | 69.84% | 68.47% | 69.14% | — | 8,833 / 9,000 |
| **Open-Source Suites (9,000 docs)** | Presidio (spaCy zh NER + Rules) | 53.74% | 59.35% | 56.40% | — | 9,000 / 9,000 |
| **Open-Source Suites (9,000 docs)** | pii-guard (CKIP + Ornith-1.5-9B) | 40.14% | 32.76% | 36.07% | — | 8,503 / 9,000 |
| **Long Docs (>2,000 chars, 173 docs)** | **Span Head** vs. Same-LoRA JSON Generation | — | — | **83.77%** vs. 55.19% *(+28.58 pts)* | **83.35%** vs. 64.54% *(+18.81 pts)* | — |
| **Complex Long Docs (59 docs)** | **Span Head** vs. Same-LoRA JSON Generation | — | — | **83.96%** vs. 50.91% *(+33.05 pts)* | **83.53%** vs. 62.81% *(+20.72 pts)* | — |

#### 5.2.3 Windows Integrated-GPU Latency and Server Parity

On a standard Windows 11 Pro laptop (Intel Core i5-1340P, Iris Xe iGPU, 32 GiB RAM, BF16 GGUF, `Vulkan0`, 6 CPU threads, fixed prefix cache) evaluated serially over 5,000 stratified documents:
- **Reliability & Speed**: **5,000 / 5,000** completed; **P50 latency 1.35 s**, mean **3.12 s**, P95 **7.66 s**—roughly **8.5× faster** than Q4 `llama.cpp` token-by-token JSON generation on the same machine (26.64 s/doc reference across 15 docs).
- **On-Device Parity**: local strict-span F1 reached **91.86%** vs. **91.84%** on server with identical weights, with **99.34%** exact full-document prediction-set agreement (4,967 / 5,000).
- **Known Boundaries**: cross-window entities, dense >10K-char attachments, and informal chat still exhibit occasional misses; production deployments should combine automated redaction with policy rules and human review.

---

## 6. Conclusion, Reproduction, and Citation

Small on-device models have crossed the intelligence threshold; turning them into reliable daily productivity on office laptops depends on a deterministic **Agent Harness** engineered around **Edge–Cloud Asymmetry**. **SparkACEHarness** provides a 3-command local implementation, reference architecture, and reproducible evaluation baseline under Apache-2.0.

### Quick Start (macOS ARM64 / Windows x64, Zero-Compile)

```sh
git clone https://github.com/XHToken/spark-ace-harness.git && cd spark-ace-harness
pnpm install --frozen-lockfile
pnpm web
```

### Further Reading

| Document | Contents |
| :--- | :--- |
| [Engineering Mechanisms](../MECHANISMS.md) | Source modules, empirical thresholds, and replay measurements for all four guardrail layers |
| [On-Device Inference & Vulkan](../LOCAL-INFERENCE-VULKAN.md) | macOS Metal, Windows iGPU `token32 V8` KV layout, and `DSpark D3` acceleration benchmarks |
| [Architecture](../ARCHITECTURE.md) | Per-turn process isolation, event protocol, data layout, and local security boundaries |
| [Spark-ACE OfficeBench V1.1](../../benchmarks/officebench/README.md) | 20-task multi-format office benchmark, 14-criterion rubric, and `prepare.py` runner |
| [Cloud-to-Edge Skill Kit](../../packages/skill-cloud-edge-v0.1/README.md) | `skill-from-success` meta-skill, acceptance standard, and cross-month reconciliation case |
| [On-Device Text Redaction](../../packages/privacy-gateway/README.md) | Offline & API redaction setup, paired model-package layout, CLI, and evaluation |

### Citation (BibTeX)

```bibtex
@misc{sparkaceharness2026,
  title        = {Edge Models Need Edge-Native Agent Harnesses: The Spark-ACE Whitepaper},
  author       = {XHToken Authors},
  year         = {2026},
  month        = {December},
  howpublished = {\url{https://github.com/XHToken/spark-ace-harness}},
  license      = {Apache-2.0}
}
```
