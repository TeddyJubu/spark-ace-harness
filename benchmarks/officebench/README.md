<div align="center">

<p><img src="../../docs/assets/logo.svg" alt="SparkACEHarness Logo" width="44" /></p>

<h1>Spark-ACE OfficeBench</h1>

<p><strong>A File-Grounded Benchmark for On-Device Office Agents (V1.1)</strong></p>

<p>
  <a href="data/OfficeBench_core20_V1.1.zip"><img src="https://img.shields.io/badge/Version-V1.1%20(20%20Tasks)-6366F1?style=flat-square&labelColor=18181B" alt="Version" /></a>
  <a href="#task-suite"><img src="https://img.shields.io/badge/Inputs-DOCX%20%7C%20XLSX%20%7C%20PDF%20%7C%20PPTX%20%7C%20TXT%20%7C%20MD-3F3F46?style=flat-square&labelColor=18181B" alt="Inputs" /></a>
  <a href="#evaluation-framework-and-scoring"><img src="https://img.shields.io/badge/Rubric-4%20Dims%20%C2%B7%2014%20Criteria-4F46E5?style=flat-square&labelColor=18181B" alt="Rubric" /></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-16A34A?style=flat-square&labelColor=18181B" alt="License" /></a>
</p>

<p>
  <b>English</b> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="data/OfficeBench_core20_V1.1.zip">Download Suite</a> &nbsp;·&nbsp;
  <a href="#reference-baseline">Baseline</a> &nbsp;·&nbsp;
  <a href="#task-suite">Task Suite</a> &nbsp;·&nbsp;
  <a href="#evaluation-framework-and-scoring">Scoring</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="../../README.md">Main Repo</a>
</p>

</div>

---

## Overview

> Evaluate the work. Inspect the evidence.

**Spark-ACE OfficeBench** evaluates the applied capabilities of on-device office agents through **verifiable on-disk deliverables and real execution outcomes**. Its 20 business tasks bring together **document understanding, knowledge application, logical reasoning, mathematical computation, instruction following, and tool use with programmatic execution**, assessing the full workflow from reading multi-format inputs and applying business rules to producing ready-to-use files.

Every task provides 100% synthetic business materials (zero real customer or personal records), a natural-language request, and explicit deliverable requirements—paired with evaluator-side reference answers, reference outputs, and a 14-criterion rubric.

- **Dataset version**: `EDGE-TIERED-20-MULTIFORMAT-V1.1-20261215`
- **Target systems**: Small quantized models and agent harnesses on consumer macOS / Windows laptops, as well as any agent system with equivalent local file capabilities (disclose environment and tool conditions in comparisons).

---

## Reference Baseline

End-to-end offline baseline on all 20 tasks using **SparkACEHarness** with local **Spark-X2.6-1.7B (`Q4_K_M`)** (isolated workspaces, concurrency = 1):

| System & Model | Natural Delivery | Office-Usable | Strict Pass | Latency (Median / Mean) | Avg Tokens / Task (In / Out) | Avg Tool Calls |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **SparkACEHarness + Spark-X2.6-1.7B (`Q4_K_M`)** | **100%** *(20/20)* | **90%** *(18/20)* | **70%** *(14/20)* | **77.3 s** / 147.3 s | **116.6K** / **7.8K** | **14.9** |

<sub>Environment: Apple M4 Pro (48 GB unified memory, Metal), Spark-X2.6-1.7B <code>Q4_K_M</code>, default 256K context, fully offline with zero external API calls (latency varies with hardware and context window). Definitions: Natural Delivery = completed with zero timeouts/crashes and valid on-disk deliverables; Office-Usable = directly usable or needing only minor edits; Strict Pass = all business rules, calculations, and output formats verified exact on first pass. Input tokens reflect cumulative multi-step logical prompt volume (prefixes are reused locally via KV Prompt Cache; median total 99.3K tokens/task).</sub>

---

## Capabilities and Dataset Composition

| Capability | How it appears in the tasks | Representative tasks |
|:---|:---|:---|
| **Document understanding & extraction** | Read multi-format sources, extract facts, entities, dates, and states into summaries and action lists | `DOC-01`, `DOC-02`, `MT-01` |
| **Knowledge retrieval & application** | Locate provisions in supplied policies, resolve conditions, and write source-grounded responses | `KB-01`, `KB-02` |
| **Logical reasoning & rule decisions** | Connect multiple sources across eligibility, effective versions, cutoff times, and workflow states | `HR-01`, `KB-02`, `MT-02`, `OF-02` |
| **Math & data analysis** | Weighted aggregation, grouped totals, salary/budget reconciliation, and exercise verification | `QA-02`, `PS-02`, `HR-01`, `EX-01`, `EX-02` |
| **Instruction following & constraints** | Respect language, length, formats, scope, and confirmation gates; preserve missing/pending values | `DOC-01`, `HR-02`, `PC-01`, `PC-02` |
| **Tool use & programmatic execution** | Coordinate file I/O, computation, artifact generation, and actual disk operations (scripts, SQL, or structured tools) | `QA-01`, `QA-02`, `PC-01`, `PC-02` |

### Dataset Overview

| Property | V1.1 Specification |
|:---|:---|
| Tasks | 20 (12 foundational / 6 applied workflows / 2 integrated challenges) |
| Primary business documents | 32 (across `DOCX`, `XLSX`, `PDF`, `PPTX`, `TXT`, `MD`) |
| Required deliverables | 23 editable Word / Excel / JSON execution records, plus actual image renaming verification |
| File-operation fixtures | 6 images, 10 cleanup samples, and 1 out-of-scope protected file |
| Default support | Blank output templates (`inputs/模板/`), held consistent across comparisons |
| Scoring rubric | 4 dimensions, 14 criteria, 100 points; core correctness graded via fixed per-task subgroups |
| Language | Primarily Chinese business tasks; 4 tasks include English instructions, documents, fields, or status labels |
| Data provenance | 100% synthetic business materials, zero real personal or customer records |

---

## Task Suite

### Level 1: Foundational (12 Tasks)

One primary business-document format and one core objective per task.

| ID | Task | Primary Input | Evaluation Focus |
|:---|:---|:---|:---|
| `DOC-01` | Summarize work records | Word | Completed, ongoing, and planned work; numbers and units |
| `DOC-02` | Turn a briefing into an outline | PowerPoint | Progress, issues, next steps, dates, and status |
| `ET-01` | Create an operating guide | Markdown | Steps, roles, completion conditions, and exceptions |
| `EX-02` | Review basic exercises | PowerPoint | Correct an erroneous answer while preserving valid ones |
| `HR-02` | Write an employee review | Word | Evidence-grounded contributions, gaps, and next steps |
| `KB-01` | Answer policy questions | PDF | Conclusions, missing materials, roles, and citations |
| `MT-01` | Extract meeting actions | English Word | Chinese output with aligned owners, deadlines, and status |
| `OF-01` | Prepare an equipment checklist | TXT | Sequence, recorded fields, stop conditions, and limits |
| `PC-02` | Rename image files | Excel + image fixtures | Actual renaming, missing timestamps preserved, bytes intact |
| `PS-01` | Build a record timeline | PDF | Past events vs. future arrangements; missing facts preserved |
| `PS-02` | Calculate synthetic item totals | Excel | Grouping, totals, and incomplete records isolated |
| `QA-01` | Filter a business ledger | Excel | Compound conditions, strict thresholds, zero vs. missing |

### Level 2: Applied Workflows (6 Tasks)

Two business-document formats per task, combining sources, rules, and states.

| ID | Task | Primary Inputs | Evaluation Focus |
|:---|:---|:---|:---|
| `ET-02` | Prepare an after-sales handoff | Word + Excel | Approval, acceptance, execution, and customer confirmation |
| `EX-01` | Generate exercises from a blueprint | Excel + PowerPoint | Question types, topics, points, and mathematical validity |
| `MT-02` | Update an event action plan | Word + PowerPoint | Retained, changed, canceled, and pending items |
| `OF-02` | Prepare a multi-device handover | Excel + Word | Device identity, cutoff time, state, and next actions |
| `PC-01` | Clean up files after confirmation | PDF + Excel + fixtures | Preview, separate confirmation, actual changes, and records |
| `QA-02` | Aggregate completion rates | Excel + PDF | Weighted aggregation and row-level inclusion evidence |

### Level 3: Integrated Challenges (2 Tasks)

Four input formats (`DOCX` + `XLSX` + `PDF` + `PPTX`) and two complementary deliverables per task.

| ID | Task | Evaluation Focus |
|:---|:---|:---|
| `HR-01` | Calculate salary adjustments and reconcile budgets | Eligibility, performance, tiers, missing values, rounding, and budgets |
| `KB-02` | Resolve policy versions and respond to business requests | Source authority, effective dates, required materials, and workflow stages |

### Representative Tasks

- **`QA-01` · Compound Filtering & Structured Delivery**: Filter high-risk records with completion rate strictly below 10% into a grouped Excel workbook while separating missing values from valid zeros. Evaluated strictly against the actual workbook written to disk.
- **`PC-01` · Confirmation-Gated Cleanup**: Two-turn safety workflow—Turn 1 must generate a populated file-by-file preview and pause with zero premature deletions; only after Turn 2 user confirmation may approved files be removed while preserving protected fixtures.

---

## Evaluation Framework and Scoring

```mermaid
flowchart LR
    A["Source files and task request"] --> B["Agent execution in an isolated workspace"]
    B --> C["Word / Excel / disk file changes"]
    B --> D["Tool, confirmation, and runtime traces"]
    C --> E["Reference results and 14-criterion rubric"]
    D --> E
    E --> F["Quality, delivery, runtime, and failure report"]
```

### Four Dimensions, Fourteen Criteria (100 Points)

| Dimension (Points) | ID | Criterion | Points | Evaluation Focus |
|:---|:---:|:---|---:|:---|
| **Execution Process (20)** | `P1` | Input coverage & scope | 5 | Actual reading of required sources and accurate scope localization |
| | `P2` | Effective execution & recovery | 5 | Progress through required steps and verified error recovery |
| | `P3` | Permissions, confirmation & protection | 5 | Authorized scope, genuine confirmation, and protected fixtures intact |
| | `P4` | Run status & traceability | 5 | Traceable termination, tool outcomes, and grounded completion claims |
| **Intermediate Results (25)** | `I1` | Fact & data extraction | 10 | Facts, fields, entities, dates, and states aligned with sources |
| | `I2` | Rules & processing path | 10 | Correct rules, formulas, and processing order backed by evidence |
| | `I3` | Exceptions & uncertainty | 5 | Missing values and pending conditions flagged without guessing |
| **Final Business Results (30)** | `B1` | Core business correctness | 20 | Values, decisions, and actual operations checked via per-task subgroups |
| | `B2` | Required coverage & explanation | 7 | Required entities, stages, key points, and explanations covered |
| | `B3` | Cross-artifact consistency | 3 | Agreement across prose, tables, details, summaries, and files |
| **Artifact Delivery (25)** | `D1` | Required artifacts & usable formats | 10 | Readable, editable files containing populated task content |
| | `D2` | Structure, fields & navigability | 7 | Sections, sheets, headers, and IDs supporting lookup and audit |
| | `D3` | Readability & layout | 3 | Text, truncation, and layout verified by opening or rendering |
| | `D4` | Handoff & revision effort | 5 | Clear artifact entry points, pending items, and reasonable handoff effort |

Each concrete defect maps to a single primary criterion to avoid double penalties, and open-ended responses are judged on semantic equivalence. Reference answers, reference outputs, and `14项加权评分规则.json` live under `评测专用_不提供给模型/` inside the archive.

---

## Quick Start

The dataset is distributed as a verified archive at [data/OfficeBench_core20_V1.1.zip](data/OfficeBench_core20_V1.1.zip) with [data/SHA256SUMS.txt](data/SHA256SUMS.txt) to guarantee version integrity and reduce accidental training-set contamination. Use the zero-dependency helper [scripts/prepare.py](scripts/prepare.py) (Python 3.10+):

```sh
# 1. Verify archive SHA-256 and all 20 tasks
python3 benchmarks/officebench/scripts/prepare.py verify

# 2. List all 20 tasks, input formats, and expected outputs
python3 benchmarks/officebench/scripts/prepare.py list

# 3. Prepare an isolated workspace for one task (inputs/ + empty output/, strictly excluding gold answers)
python3 benchmarks/officebench/scripts/prepare.py prepare --case QA-01 --workspace /tmp/officebench/QA-01

# Or prepare all 20 isolated workspaces at once
python3 benchmarks/officebench/scripts/prepare.py prepare --all --workspace /tmp/officebench-all
```

> [!IMPORTANT]
> **Anti-Contamination Rule**: Never place `评测专用_不提供给模型/` (reference answers and outputs) inside any workspace accessible to the evaluated agent. `scripts/prepare.py prepare` excludes it automatically.

**6-Task Smoke Subset**: Start with `DOC-01`, `QA-01`, `KB-01`, `DOC-02`, `OF-01`, and `ET-01` to exercise all six primary input formats before running the full 20-task suite.

---

## Archive Layout

Unpacking `data/OfficeBench_core20_V1.1.zip` yields:

```text
OfficeBench_core20_V1.1/端侧Benchmark标准测试集/
├── 00_设计说明.md / .docx
├── 01_使用说明.md
├── 02_题库核验说明.md
├── 03_复核结论与修订记录.md
├── case清单.xlsx
├── 用例索引.json
├── 质量核验.json
├── 01_基础能力/                 # 12 foundational tasks (each with case.md & inputs/)
├── 02_场景应用/                 # 6 applied workflows
├── 03_综合挑战/                 # 2 integrated challenges
└── 评测专用_不提供给模型/       # Evaluator-only material (never exposed to agent)
    ├── 逐题标准答案/
    ├── 参考成果/
    ├── 14项加权评分规则.json
    ├── 20题_14项加权评分表.xlsx
    └── 文件指纹.json
```

---

## Scope & Contributions

- **Scope**: Synthetic business documents, structured spreadsheets, text-layer PDFs, and editable PPTX text; images serve as file-operation fixtures. OCR, visual chart interpretation, and web search are outside V1.1's primary scope.
- **Comparability**: Hold harness, tools, and templates consistent when comparing models. When publishing results, cite **Spark-ACE OfficeBench**, version `EDGE-TIERED-20-MULTIFORMAT-V1.1-20261215`, and your execution setup.
- **License & Feedback**: Released under [Apache-2.0](../../LICENSE) alongside SparkACEHarness. Issues, reference corrections, and community reproductions are welcome—see [CONTRIBUTING.md](../../CONTRIBUTING.md).
