<div align="center">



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
- **Target systems**: Small quantized models and agent harnesses on consumer macOS laptops, as well as any agent system with equivalent local file capabilities (disclose environment and tool conditions in comparisons).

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

## Scope & Contributions

- **Scope**: Synthetic business documents, structured spreadsheets, text-layer PDFs, and editable PPTX text; images serve as file-operation fixtures. OCR, visual chart interpretation, and web search are outside V1.1's primary scope.
- **Comparability**: Hold harness, tools, and templates consistent when comparing models. When publishing results, cite **Spark-ACE OfficeBench**, version `EDGE-TIERED-20-MULTIFORMAT-V1.1-20261215`, and your execution setup.
- **License & Feedback**: Released under [Apache-2.0](../../LICENSE) alongside SparkACEHarness. Issues, reference corrections, and community reproductions are welcome—see [CONTRIBUTING.md](../../CONTRIBUTING.md).
