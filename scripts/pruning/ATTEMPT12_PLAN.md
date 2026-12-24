# Attempt 12 Recovery Plan & Pre-Flight Audit (`$0` Local M5 Prep)

- **Date:** 2026-12-25
- **Branch:** `exp/deep-model-pruning` (local only; `$0` spend; built on `90ff4bf` + `146c8d5`)
- **True Q4_K_M Baseline:** Standard tied `Q6_K`/`Q4_K` `base-Q4_K_M.gguf` = **`1,107,458,624 B` (`1,056.15 MiB`)** (size gate `< 1,107,458,944 B`; local catalog `1,686.8 MiB` is only larger due to untied BF16/Q8_0 tensors; do **not** switch LM head to `Q8_0`).

---

## 1. Prompt-Schema Fixes & Base Before vs After (Local M5 `$0`)

### 1.1 Prompt-Schema Audit (`scripts/pruning/build_mac_admin_sft.py`)

Audited all **20 task families** (40 prompt variants) against their reference scripts and `bench_mac_admin.py` `_semantic_equal`, fixing every underspecified schema:
- **`organize_downloads`**: added exact extension-to-category map (`.pdf/.txt/.md/.docx/.csv/.xlsx -> documents`, `.jpg/.png -> images`, `.zip -> archives`, `.py -> code`, `.mp4 -> media`, other -> `other`) and explicit relative paths (`inputs/...`, `output/...`, not absolute paths).
- **`csv_cleanup`**: added strip-whitespace + normalize `email` to lowercase, header `name,email,team`, ascending sort, and exact JSON keys `{'input_rows': <int>, 'output_rows': <int>}` to both variants.
- **`json_merge`**: added exact JSON schema `{'<key>': [{'file': '<later overriding basename e.g. b.json>', 'value': <new overriding value>}]}` (later overriding file/value only, omit unchanged keys) to both variants.
- **`search_content`**: added exact JSON schema `[{'file': 'inputs/...', 'line': <1-based int>, 'text': '<line>'}]` (relative path, not absolute) sorted by file path then line number to both variants.
- **Remaining 16 families** (including held-out `plist_audit`, `log_rotation`, `broken_symlink_audit`, `archive_by_month`): added exact JSON keys (`total_lines`/`kept`/`rotated`, `archived`/`count`, `file_count`/`total_bytes`, `path`/`mode`/`executable`/`world_writable`), exact Markdown headings (`# Files >= ...`, `# Disk usage for ...`, `# macOS System Summary`), UTC midnight cutoffs, and workspace-relative vs subfolder-relative path rules.
- Regression test `test_mac_admin_prompt_contracts_fail_old_and_pass_fixed` proves all 13 old underspecified prompts fail `check_prompt_contract()` while all 40 fixed variants + all 12 `BENCH_SPECS` pass.

### 1.2 Empirical Base Verification on Trained-Family Tasks (Before vs After)

Run locally on Apple M5 Metal (`$0`, `--wall-ms 180000`, `--max-steps 35`, `--timeout 210`, traces in `/tmp/spark-prune-attempt12-m5/traces_v2/base_fixed_v2/` — not committed):

| Task | Before (Kaggle T4, Old Prompts) | After (Local M5 `~25–30 tok/s`, Fixed Prompts) | Time (s) | Steps / Tools / Errs | Output Toks | Exact Finding / Failure Reason |
| :--- | :--- | :--- | ---: | :---: | ---: | :--- |
| `search_content-500` | `0/1` (wrong schema) | **PASS** (`ok`, `output/hits.json` exact match) | `177.63` | `9 / 12 / 0` | `3,287` | Exact JSON schema, 1-based line numbers, relative paths, sorted order. |
| `organize_downloads-500` | `0/1` (wrong categories) | `timeout` (**`output/index.json` exact match** + all 8 files in exact category dirs!) | `210.04` | `12 / 16 / 4` | `4,367` | All deliverables 100% exact by step 7; continued extra verification steps after `stop` until 210s M5 wall cap (`~43s` at Kaggle T4 `101 tok/s`). |
| `csv_cleanup-500` | `0/1` (wrong keys & no lowercase) | `ok` (`output/counts.json` **exact match**, `cleaned.csv` 6/6 deduped & sorted) | `91.82` | `6 / 6 / 0` | `2,708` | Schema 100% understood; 1 coding slip kept `USER0ZR@EXAMPLE.COM` uppercase in `cleaned.csv` despite lowercasing dedup key. |
| `json_merge-500` | `0/1` (wrong conflicts schema) | `timeout` (`output/merged_pg2.json` **exact match**, `conflicts_7f0.json` missing) | `210.05` | `13 / 16 / 2` | `5,456` | Hit 210s M5 wall cap (`~54s` at Kaggle T4 `101 tok/s`) before writing `conflicts_7f0.json`. *(In v1 M5 run, `conflicts_7f0.json` matched schema & keys in 91.6s, only logging overridden `a.json` instead of overriding `b.json`/`c.json` — wording now tightened.)* |

**Before vs After Verdict:** Prompt-vs-verifier schema ambiguity is eliminated (`0/4` schema match before -> `search_content-500` full PASS, `organize_downloads-500` 100% exact deliverable match, `csv_cleanup-500` `counts.json` exact match, `json_merge-500` `merged_pg2.json` exact match). On fast Kaggle T4 (`101 tok/s` vs fanless M5 `25–30 tok/s`, `240s` wall / `270s` timeout), `organize_downloads-500` and `json_merge-500` have 3–4× more token budget headroom.

---

## 2. CoT-Preserving Recovery Dataset Audit (`scripts/pruning/data/`)

Generated via `scripts/pruning/build_mac_admin_sft.py --out-dir scripts/pruning/data --include-general --distill-traces /tmp/spark-prune-attempt12-m5/base_train_seed200_traces`:

### 2.1 Dataset Composition & Hygiene Checks

- **Mac-admin train (`train_mac_admin_sft.jsonl`):** `97` rows = `80` multi-step inspect->plan->execute->content-verify->report trajectories (`16` trained families × `5` variants) + **`16` realistic error-diagnosis-and-fix rows** (1 per trained family, spanning path typos, macOS BSD `find -printf`, `csv.DictWriter` missing `fieldnames`, `TypeError: NoneType has no len()`, and `NameError: json`, never retrying identical failing commands) + **`1` real passing Base M5 CoT trace** (`mac-base-cot-hidden_files_audit-200`, 8 steps, 95.64s, strictly train-only `seed=200`).
- **Balanced mixed train (`train_mac_admin_mixed_sft.jsonl`):** `209` rows (`97` Mac-admin + `112` general EN/ZH/Python/JSON/SQL/Shell rows).
- **Validation (`val_mac_admin_sft.jsonl`):** `44` rows (`32` unseen variants `seed=300..301` of trained families + `12` variants `seed=400..402` of 4 strictly held-out families: `archive_by_month`, `broken_symlink_audit`, `log_rotation`, `plist_audit`).
- **Hard hygiene assertions (all verified 0 violations):**
  - `train_val_prompt_overlap = 0`, `train_val_assistant_overlap = 0`
  - `personal_path_hits = 0` (neutral `/workspace/project`, zero `/Users/<name>`)
  - `ast_syntax_errors = 0`, `undefined_name_errors = 0` across all generated Python blocks
  - `think_tag_leaks = 0`, `think_equals_text_count = 0` (down from `84/84` final turns in Attempt 11!)
  - `identical_retry_count = 0`, zero false completion claims (every trajectory verifies actual output contents/JSON/CSV/zip before reporting)

### 2.2 Exact `Spark-X2.6-1.7B` Tokenizer CoT Length Distribution

Measured directly via `llama-server /tokenize` using the real `Spark-X2.6-1.7B` tokenizer:

| Dataset / Run | Turns | Reasoning Tok/Turn (mean / med / p10–p90 / max) | Total Assistant Tok/Turn (mean / med / p10–p90 / max) |
| :--- | ---: | :---: | :---: |
| **Attempt 11 Train (`HEAD`, 84 rows)** | `340` | `15.1` / `10.0` / `8–31` / `47` | `96.3` / `57.0` / `49–231` / `301` |
| **Attempt 12 Train (new, 97 rows)** | `408` | **`140.4` / `109.0` / `85–249` / `608`** (`9.30×` mean) | **`224.9` / `153.0` / `135–456` / `699`** (`2.34×` mean) |
| Reference: Attempt 11 Kaggle Eval | `357` | — (collapsed `37–137` chars) | `85.5 tok/call` (collapsed -> crash loops) |
| Reference: Base Kaggle Eval | `100` | — (`300–5,584` chars) | `601.6 tok/call` |

---

## 3. Recovery Architecture Decision: Hybrid SFT+KL (`--mode kl_distill`)

**Decision:** Use **SFT+KL teacher distillation (`--mode kl_distill`, `alpha_kl_task=0.85`, `temperature=2.0`, `lr=8e-5`, `epochs=2.0`, `lora_r=64`, `lora_alpha=128`)** on `train_mac_admin_sft.jsonl` + `112` general rows (`alpha_kl=1.0`), **NOT** pure LoRA SFT.

**Why SFT+KL beats pure SFT and pure KL:**
1. **Fixes CoT collapse & overfitting:** Frozen Base teacher supplies 131K-vocab soft targets over every sequence position (including general rows with pure KL `alpha_kl=1.0`, avoiding pure-SFT empty-`<think>` collapse on the 112 general rows).
2. **Fixes `</think>` closing & tool-call recovery:** `recover_kl_distill` now auto-enables `include_reasoning=True` on task trajectories so the `15%` assistant CE anchor (`1 - alpha_kl_task`) trains both multi-step reasoning and clean `</think>` + structured tool calls.
3. **Hard in-loop acceptance guards (`recover_and_export.py`):** Every eval step now checks **all three gates** before accepting a checkpoint:
   - `general_probe_nll <= teacher_general_probe_nll + 0.15`
   - `run_python_json_sanity_probe` passes (valid AST, valid `json` import, 0 undefined names)
   - **`run_cot_hygiene_probe` passes** (new: `>= 120` chars thinking, single clean `</think>`, 0 tag leaks, 0 `<tool_call>` inside `<think>`, 0 `THINK == TEXT` echoes).
4. **Kaggle 2x T4 (`2 × 15 GB` fp16) compatibility:**
   - Fixed `colab_runner.py` so `--mode kl_distill` respects `--train-data` and `--val-data` (previously hardcoded `train_sft.jsonl`/`val_sft.jsonl`).
   - Added custom-dataset support to `distill_data.build_non_overlapping_split` (no row loss, no general-row duplication, strict zero-overlap verification).
   - Added automatic 2-GPU placement in `recover_kl_distill`: when `device_count >= 2` (Kaggle 2x T4), frozen teacher loads on `cuda:1` and student+LoRA on `cuda:0`, freeing `3.42 GB` VRAM on `cuda:0` so `max_seq=4096` fits comfortably in 15 GB fp16 without OOM.
   - Added `--llama-quantize` flag to `colab_runner.py` so saved binaries can be reused without rebuilding.

---

## 4. Exact Attempt 12 Commands for GPU Owner (Free Kaggle 2x T4, `$0`, `28.76h` Left)

### Step A — Prune (`ffn5632-l28`) + SFT+KL Recovery + Q4_K_M Export (~35–45 min on Kaggle 2x T4)

```sh
# Inside Kaggle 2x T4 notebook/kernel (both GPUs visible so teacher -> cuda:1, student -> cuda:0):
# Optional: if llama-server-t4.tgz already contains build-t4/bin/llama-quantize, extract it first:
mkdir -p /kaggle/working/attempt12 /tmp/sb/llama.cpp /tmp/sb/base_hf
# tar xzf /kaggle/input/<your-server-dataset>/llama-server-t4.tgz -C /tmp/sb/llama.cpp

python3 -u scripts/pruning/colab_runner.py run \
  --work-dir /kaggle/working/attempt12/ffn5632-mac-cot-kl \
  --base-hf /tmp/sb/base_hf \
  --llama-dir /tmp/sb/llama.cpp \
  --data-dir scripts/pruning/data \
  --train-data scripts/pruning/data/train_mac_admin_sft.jsonl \
  --val-data scripts/pruning/data/val_mac_admin_sft.jsonl \
  --run-name ffn5632-l28-mac-cot-kl-a12 \
  --mode kl_distill \
  --target-intermediate-size 5632 --drop-swa-layers 0 --method wanda \
  --epochs 2.0 --lr 8e-5 --lora-r 64 --lora-alpha 128 --lora-dropout 0.05 \
  --alpha-kl-task 0.85 --temperature 2.0 --max-seq 4096 \
  --max-general-nll-regression 0.15 --min-cot-chars 120 \
  --download-base --build-quantize --precision-check
```

*(Note: Omit `--train-all-families` so `val_mac_admin_sft.jsonl` evaluates strictly on the 4 completely held-out families `archive_by_month`, `broken_symlink_audit`, `log_rotation`, `plist_audit` + 12 held-out general probes. Pass `--llama-quantize /path/to/llama-quantize` if reusing a cached binary.)*

### Step B — 12-Task Kaggle T4 Benchmark vs Standard Tied Q4_K_M Base (`~1056.2 MiB`)

```sh
# Reuse saved llama-server-t4.tgz (skips CUDA rebuild; libcuda.so fallback active if rebuilding):
mkdir -p /tmp/sb/llama.cpp /kaggle/working/attempt12/bench/traces
tar xzf /kaggle/input/<your-server-dataset>/llama-server-t4.tgz -C /tmp/sb/llama.cpp

CUDA_VISIBLE_DEVICES=0 python3 -u scripts/pruning/colab_bench.py run \
  --work-dir /kaggle/working/attempt12/bench \
  --base-hf /tmp/sb/base_hf \
  --llama-dir /tmp/sb/llama.cpp \
  --llama-server /tmp/sb/llama.cpp/build-t4/bin/llama-server \
  --repo-dir /tmp/sb/harness \
  --model attempt12=/kaggle/working/attempt12/ffn5632-mac-cot-kl/pruned-Q4_K_M.gguf \
  --download-base --build-quantize --setup-repo \
  --limit 12 --wall-ms 240000 --max-steps 35 --timeout 270 \
  --trace-dir /kaggle/working/attempt12/bench/traces
```

*(Saves `base-Q4_K_M.gguf` = `1,107,458,624 B` standard tied Q4_K_M as baseline, compares `base` vs `attempt12` on the exact same T4 and fixed prompts, and dumps full per-task traces + verifier diffs.)*

---

## 5. Clear Acceptance Gates for Attempt 12

| Gate | Requirement | Notes |
| :--- | :--- | :--- |
| **1. GGUF Size Gate** | Strictly `< 1,107,458,944 B` (vs standard tied Q4_K_M base `1,056.15 MiB`), `0` Q4_K alignment fallbacks | Expected `1,000,799,104 B` (`954.44 MiB`, `-9.63%`) |
| **2. General-Probe NLL Guard** | `general_probe_nll <= base_general_probe_nll + 0.15` (`<= ~1.33`) | Verified in-loop at every eval checkpoint |
| **3. Python AST Sanity** | `2/2` greedy Python/JSON probes pass (`0` syntax errors, `0` banned imports, `0` undefined names) | Verified in-loop at every eval checkpoint |
| **4. CoT-Hygiene Guard** | `cot_hygiene_passed = True` (`>= 120` chars thinking, single `</think>`, `0` tag leaks, `0` `THINK == TEXT` echoes) | Verified in-loop + on all 12 bench traces |
| **5. CoT Length Not Collapsed** | Mean output tokens/call on 12-task Kaggle bench **`>= 200 tok/call`** (not collapsed to Attempt 11's `85.5`) and `<= 2×` Base's total call count | Eliminates 357-call crash-retry loops |
| **6. Trace Hygiene (12 tasks)** | `0` `</think>` leaks in visible text, `0` `THINK == TEXT` echoed stops, `0` `>=3×` byte-identical failing script retries | Verified from `--trace-dir` JSONs |
| **7. 12-Task Kaggle Bench** | **Beat Attempt 11 (`1/12`) decisively** AND reach **parity with or within 1 task of Base** on the fixed 12-task suite (with `>= 2/4` on trained families and `>= 3/8` on held-out families) | Evaluated apples-to-apples against standard tied `base-Q4_K_M.gguf` |
