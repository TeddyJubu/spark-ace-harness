# Attempt 13 Plan & Attempt 12 Empirical Post-Mortem (`$0` Kaggle 2x T4)

- **Date:** 2026-12-25
- **Branch:** `exp/deep-model-pruning` (local commit only; `$0` spend; built on `6448f3b`)
- **Status:** **READY (DO NOT LAUNCH YET)** — scheduled for free Kaggle 2x T4 after **`2026-12-26 00:00 UTC`** weekly quota reset (`$0.00` spend, reusing cached `llama-server-t4.tgz`).
- **Apples-to-Apples Baseline:** Standard tied `Q4_K_M` `base-Q4_K_M.gguf` = **`1,107,458,624 B` (`1,056.15 MiB`)**, **`8/12`** (`7/8` held-out, `1/4` trained: `json_merge-500`) on the fixed 12-task Mac-admin benchmark (`BENCH_SPECS` unchanged so Attempt 13 compares directly to Attempt 12's `8/12` base).

---

## 1. Empirical Root Cause of Attempt 12's Step 17 -> Step 34 Divergence

### 1.1 Exact Mechanism Proven from `stepA.log`, `PRUNING_REPORT.json`, and Cross-Run Comparison

Attempt 12 (`ffn5632-l28-mac-cot-kl-a12` at `6448f3b`) converged cleanly during warmup (`steps 1–12`), hit a strong checkpoint at step 17 (`unseen_nll` `2.109 -> 1.504`, `general_nll` `1.277 -> 1.270`), then diverged sharply across steps 16–34 (`avg_kl`: `1.01 -> 1.25 -> 1.42 -> 2.61 -> 14.15`; `unseen_nll` `1.504 -> 6.315 -> 7.737 -> 4.820`; `general_nll` `1.270 -> 1.796 -> 1.605`) without ever emitting `NaN` or `Inf`.

**Proven Primary Root Cause — Unscaled `torch.float16` Backward (`NO GradScaler`) in `recover_kl_distill` on Tesla T4:**

| Run | Hardware / Dtype | Recovery Loop | `lr`, LoRA, `alpha_kl` | Pre-Recovery Logits `[min, max]` | Post-Recovery Logits `[min, max]` | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `ffn5632-l28-kl` | Modal L4 (`bfloat16`) | `recover_kl_distill` (no scaler needed) | `8e-5`, `r=64/128`, `0.85` | `[-44.75, +14.94]` | `[-45.25, +13.06]` | **Converged (`accepted_best_step_80`)** |
| `ffn5632-l28-kl-allfam` | Modal L4 (`bfloat16`) | `recover_kl_distill` (no scaler needed) | `8e-5`, `r=64/128`, `0.85` | `[-44.75, +14.94]` | `[-44.75, +13.38]` | **Converged (`accepted_best_step_84`)** |
| `ffn5632-mac-admin` | Colab T4 (`float16`) | `SFTTrainer(fp16=True)` (**uses `GradScaler`**) | `1e-4`, `r=32/64`, SFT | `[-45.25, +14.66]` | `[-42.50, +14.69]` | **Stable (zero logit shift)** |
| **Attempt 12** | **Kaggle 2x T4 (`float16`)** | **`recover_kl_distill` (NO `GradScaler`!)** | `8e-5`, `r=64/128`, `0.85` | `[-45.25, +14.66]` | **`[-3.20, +45.50]` (+31..+42 shift!)** | **Diverged step 16->28 (`0/12`, `"korrup"` loops)** |

**Numerical Proof (PyTorch reproduction on `V = 131,072`, `T = 2,500`, `n_asst = 900`, `grad_accum = 4`):**

1. In `recover_kl_distill`, `student` runs in `torch.float16` on T4, so `s_logits` and `s_logits.grad` are `float16` (minimum positive normal `6.10e-5`, minimum subnormal `5.96e-8`).
2. Dividing `chunked_kl_divergence` by `n_tokens ≈ 2,500` and `grad_accum = 4` produces per-element logit gradients around `2e-4 * (p_s - p_t)` (KL) and `4.2e-5` (CE) — below `fp16` normal range.
3. Direct measurement of `s_logits.grad` on `V = 131,072`, `T = 2,500`:
   - `fp32` (exact): `zero_frac = 0.0000`, `sum_v(dL/dz_v) = +6.93e-10` (exact softmax zero-sum invariant).
   - `bf16` (L4, unscaled): `zero_frac = 0.0001`, `sum_v(dL/dz_v) = -5.58e-08` (preserves zero-sum via 8-bit exponent).
   - **`fp16` (T4, NO `GradScaler`)**: **`zero_frac = 0.9990` (99.90% of all 131,072 logit gradients flush to exact `0.0`)** and **`sum_v(dL/dz_v) = -2.21e-05`** (>50% of `max|g| = 4.17e-05`, a **30,000× systematic negative bias** because concentrated negative target gradients survive `fp16` while the 131,071 small positive non-target probabilities `p_s(v)` flush to `0.0`).
   - **`fp16` (T4, WITH `GradScaler(65536)`)**: `zero_frac = 0.0033`, `sum_v(dL/dz_v) = +6.54e-10` (**restores exact `fp32` zero-sum precision**).
4. Under `AdamW` (which normalizes small/biased gradients back to full step magnitude `lr`), this systematic negative gradient bias monotonically pushes all logits upward (`[-45.25, +14.66] -> [-3.20, +45.50]`) as soon as warmup reaches peak `lr = 8.0e-5` (step 10), triggering exponential KL blow-up across steps 16–28 (`1.01 -> 1.25 -> 1.42 -> 2.61 -> 14.15`).
5. **No single bad training row caused the spike:** Reconstructing the exact `seed=42` Epoch-1 batch sequence shows steps 12–34 contained ordinary 1–3 task-row + 1–3 general-row mixes (`7.5k–9.5k` chars), and divergence began smoothly at step 16 before accelerating through steps 20–28 and partially relaxing only when cosine LR decayed below `3e-5` (steps 68–102: `unseen_nll` `7.74 -> 4.82`).
6. **Secondary amplifying factor:** The new synthetic CoT dataset has a much higher teacher baseline NLL (`2.112` vs `1.230` on `train_sft.jsonl`) and longer sequences (`~2,000–3,500` tokens), amplifying both the `1/T` underflow and the `15%` off-distribution CE kick at `lr = 8e-5`.

---

## 2. Empirical Breakdown of the 4 Base Failures (`8/12` on Tied Q4_K_M Base)

All 4 failures in `bench/traces/base/*.json` were inspected step-by-step against their prompts and verifier diffs. **Zero prompt-schema or verifier bugs remain:**

| Task | Status | Exact Root Cause in Saved Trace | Category |
| :--- | :--- | :--- | :--- |
| `organize_downloads-500` | `timeout` (`270.1s`) | Base produced **100% exact deliverables** (`output/index.json` 614 B exact match + all 8 files in exact category dirs) and stopped at **step 7–8 (~35s)**. SparkACEHarness's automatic `sparkaceharness-delivery-check` then inspected the synthetic plain-text `.xlsx`/`.docx` fixtures, flagged them as `"corrupt or cannot be opened"`, and trapped base in an impossible 18-step repair loop (compounded by Kaggle's `/etc/python3.13/sitecustomize.py` `ModuleNotFoundError: No module named 'wrapt'` stderr noise) until timeout. | **Fixture/harness interaction** (NOT prompt/verifier bug; NOT base capability failure) |
| `archive_by_month-501` | `ok` (`wrong:output/index.json`) | Base read the 4 input files (e.g. `r_2026-01_0_6g.txt` containing `"receipt 2026-01 0 a871"`), confused the file contents with the filename, and copied files to `output/monthly/2026-01/a871`, `ccup`, `ydgz`, `i3sa` instead of the actual basenames. Prompt & verifier are clean (base passed `archive_by_month-500`). | **Genuine base capability limit** |
| `csv_cleanup-500` | `ok` (`wrong:output/cleaned.csv`) | `output/counts.json` matched exactly, but base passed a bare email string to `csv.writer.writerow(email)` (writing `u,s,e,r,0,z,r,@,...` char-by-char without header/`name`/`team`) and approved it after reading it (also lost 8 steps debugging Kaggle's `wrapt` stderr noise). | **Genuine base capability limit** |
| `search_content-500` | `ok` (`wrong:output/hits.json`) | Base tried to extract matches in-head instead of running `grep`/Python, got confused by fixture lines literally starting with `"line 0 ..."`, emitted 0-based line numbers, and hallucinated all 4 lines of `doc_2_9s4.md` as `FIXME` matches. Prompt & verifier are clean (base passed this exact task on M5). | **Genuine base capability limit** |

*Fair-comparison note:* Leaving `BENCH_SPECS` and `organize_downloads` fixtures unchanged keeps Attempt 13's 12-task benchmark 100% apples-to-apples with the standard tied `Q4_K_M` base (`8/12`, `1,056.15 MiB`).

---

## 3. Empirical CoT Probe Calibration on Unmodified Base (Local M5 `$0`)

Measured directly against unmodified `Spark-X2.6-1.7B-Q4_K_M.gguf` via local M5 `llama-server`:

- **Old 3-part essay `COT_HYGIENE_PROMPT` + `max_new_tokens = 384`:**
  - Unmodified base hit `384/384` unclosed on Kaggle T4 (Attempt 12) and **`2,048/2,048` unclosed** on local M5 (`0/5` closed at `temp=0.6`, `1,536/1,536` unclosed even with `thinking_effort="low"`). The old probe was mathematically unpassable even by the teacher.
- **New concise single-bug `COT_HYGIENE_PROMPT` + `thinking_effort="low"` + `COT_PROBE_MAX_NEW_TOKENS = 1024`:**
  - Greedy (raw Spark template, default effort): `closed=True`, `think=365 tok (1,397 chars)`, `ans=70 tok`, **`total=437 tok`**.
  - Greedy (raw Spark template, `thinking_effort="low"`): `closed=True`, `think=591 tok (2,198 chars)`, `ans=62 tok`, **`total=655 tok`**.
  - Greedy (OpenAI chat endpoint): `closed=True`, `think=737 tok (2,698 chars)`, `ans=68 tok`, **`total=807 tok`**.
  - Sampled (`temp=0.6`, `thinking_effort="low"`, `n=5`): **`5/5 closed=True`**, `think=183–510 tok` (`738–1,880 chars`), `ans=50–72 tok`, **`total=252–578 tok`**.
- **Self-check guard:** `recover_kl_distill` now fails fast **before training** if the unmodified base teacher fails `run_cot_hygiene_probe`.

---

## 4. Repo Bugs Fixed Prior to Attempt 13

All three Attempt 12 repo bugs plus the FP16 `GradScaler` root cause are fixed on `exp/deep-model-pruning` with regression tests in `scripts/pruning/test_pruning.py`:

1. **Single-device pinning (`single_device_map` -> `{"": 0}` on CUDA, `"cpu"` on CPU):** Replaced all 5 `device_map="auto"` sites across `colab_runner.py`, `prune_spark.py`, and `recover_and_export.py` so tied `embed_weight`/`lm_head` never split across 2x T4 GPUs (eliminating the `a12wrap.py` monkey-patch).
2. **Abort & skip GGUF export on guard failure (`RecoveryGuardError`):** When 0 checkpoints pass `python_sanity + general_nll + cot_hygiene`, `recover_kl_distill` persists `recovery_meta.json` (`guard_passed=False, export_skipped=True`) and aborts without merging/exporting unless `--allow-rejected-export` is explicitly passed. `colab_runner.py` records `status="failed_guard"`, skips `export_gguf`, and also blocks `--skip-recover` reuse of rejected `merged_hf` dirs.
3. **Calibrated CoT probe (`COT_PROBE_MAX_NEW_TOKENS = 1024`) + base teacher self-check:** Replaced the unpassable 384-token essay probe with the base-verified concise probe (`thinking_effort="low"`, `max_new_tokens=1024`, `--cot-max-new-tokens`) and fail-fast teacher check.
4. **FP16 `GradScaler` + FP32 LoRA master weights + diagnostics:** `recover_kl_distill` now enforces `float32` LoRA master weights, enables `torch.amp.GradScaler("cuda")` whenever `compute_dtype == torch.float16` on CUDA, logs `avg_ce`, `grad_norm`, and `scale`, and supports `--eval-every`.

---

## 5. Minimal Evidence-Backed Recipe for Attempt 13

Keep everything that worked in `ffn5632-l28` and `Attempt 12` step 17 (`wanda` FFN `6656 -> 5632`, `drop_swa_layers=0`, `train_mac_admin_sft.jsonl` + 112 general rows, `val_mac_admin_sft.jsonl`, `lora_r=64`, `lora_alpha=128`, `temperature=2.0`, `max_seq=4096`), with only four minimal, evidence-backed changes:

1. **FP16 `GradScaler` + FP32 LoRA master weights (in code):** Fixes the 99.9% fp16 gradient underflow and `-2.21e-5` softmax zero-sum bias directly.
2. **Peak LR `8e-5 -> 4e-5`:** Warmup steps 4–12 (`3.2e-5..6.4e-5`) were monotonically healthy before peaking at `8e-5`, and `unseen_nll` only stabilized once cosine LR fell below `3e-5`.
3. **Stronger teacher KL anchor `--alpha-kl-task 0.92` (up from `0.85`):** Halves the off-distribution CE kick from synthetic CoT phrasing (`teacher unseen_nll = 2.112`) while preserving an `8%` CE anchor for `</think>` and structured tool calls.
4. **Tighter checkpoint cadence `--epochs 1.5 --eval-every 8` (~79 opt steps, ~10 evals vs every 17 steps in Attempt 12):** Captures the optimal early/mid-recovery checkpoint (`step ~16–48`) before any over-training and cuts Step A wall time from ~48 min to ~35 min.

### Cost & Schedule

- **Cost:** **`$0.00`** (free Kaggle 2x T4 GPU quota; weekly reset **`2026-12-26 00:00 UTC`**).
- **Runtime:** ~35 min Step A (`2x T4`, teacher on `cuda:1`, student+LoRA on `cuda:0`) + ~20 min Step B (`1x T4`, reusing cached `llama-server-t4.tgz` SHA `933b91ad47b67d9e7f2f4651130ff835fee225070901c545ce13ad7ea5070746`) = **~55 min total**.

### Exact Commands (DO NOT RUN UNTIL AFTER `2026-12-26 00:00 UTC` QUOTA RESET)

#### Step A — Prune (`ffn5632-l28`) + FP16-Scaled SFT+KL Recovery + Guarded Q4_K_M Export

```sh
# Both Kaggle T4 GPUs visible (teacher -> cuda:1, student -> cuda:0); NO wrapper needed.
mkdir -p /kaggle/working/attempt13 /tmp/sb/a13 /tmp/sb/llama.cpp /tmp/sb/base_hf

python3 -u scripts/pruning/colab_runner.py run \
  --work-dir /tmp/sb/a13/ffn5632-mac-cot-kl \
  --base-hf /tmp/sb/base_hf \
  --llama-dir /tmp/sb/llama.cpp \
  --data-dir scripts/pruning/data \
  --train-data scripts/pruning/data/train_mac_admin_sft.jsonl \
  --val-data scripts/pruning/data/val_mac_admin_sft.jsonl \
  --run-name ffn5632-l28-mac-cot-kl-a13 \
  --mode kl_distill \
  --target-intermediate-size 5632 --drop-swa-layers 0 --method wanda \
  --epochs 1.5 --lr 4e-5 --lora-r 64 --lora-alpha 128 --lora-dropout 0.05 \
  --alpha-kl-task 0.92 --temperature 2.0 --max-seq 4096 \
  --max-general-nll-regression 0.15 --min-cot-chars 120 --cot-max-new-tokens 1024 \
  --eval-every 8 \
  --download-base --build-quantize --precision-check
```

#### Step B — 12-Task Kaggle T4 Benchmark vs Standard Tied Q4_K_M Base (`8/12`, `1,056.15 MiB`)

```sh
# Only runs if Step A exits 0 (guard_passed=True and pruned-Q4_K_M.gguf exported).
tar xzf /kaggle/input/<your-server-dataset>/llama-server-t4.tgz -C /tmp/sb/llama.cpp

CUDA_VISIBLE_DEVICES=0 python3 -u scripts/pruning/colab_bench.py run \
  --work-dir /tmp/sb/bench \
  --base-hf /tmp/sb/base_hf \
  --llama-dir /tmp/sb/llama.cpp \
  --llama-server /tmp/sb/llama.cpp/build-t4/bin/llama-server \
  --repo-dir /tmp/sb/harness \
  --model attempt13=/tmp/sb/a13/ffn5632-mac-cot-kl/pruned-Q4_K_M.gguf \
  --download-base --build-quantize --setup-repo \
  --limit 12 --wall-ms 240000 --max-steps 35 --timeout 270 \
  --trace-dir /kaggle/working/attempt13/bench/traces
```

---

## 6. Attempt 13 Acceptance Gates

| Gate | Requirement | Verification Source |
| :--- | :--- | :--- |
| **1. FP16 Stability & No Logit Drift** | `use_grad_scaler = True`, `avg_kl` monotonic/bounded (`< 2.0`), `merged_smoke_check.logits_max < 25` (near base `+14.7`, not Attempt 12's `+45.5`) | `PRUNING_REPORT.json` + `stepA.log` |
| **2. Teacher & Student CoT Guard** | `teacher_baseline.cot_hygiene.passed = True` AND selected checkpoint `cot_hygiene_passed = True` (`>= 120` chars thinking, single clean `</think>`) | `recovery_meta.json` + `val_nll.json` |
| **3. Strict Guard Acceptance** | `guard_passed = True` (`merged_from = accepted_best_step_*`), `general_probe_nll <= base + 0.15`, `python_sanity = 2/2` | `PRUNING_REPORT.json` (hard-enforced by `RecoveryGuardError`) |
| **4. GGUF Size Gate** | `< 1,107,458,944 B` (expected `1,000,799,104 B` / `954.44 MiB`, `-9.63%` vs standard tied `1,056.15 MiB` base), `0` Q4_K fallbacks | `PRUNING_REPORT.json` |
| **5. Trace Hygiene (12 tasks)** | `0` repetition truncations/cancels, `0` `</think>` leaks in visible text, `0` `THINK == TEXT` echoes, mean output `>= 200 tok/call` | `bench/traces/attempt13/*.json` |
| **6. 12-Task Kaggle Bench vs Base (`8/12`)** | Beat Attempt 11 (`1/12`) & Attempt 12 (`0/12`) decisively and reach **>= 7/12** (within 1 task of standard tied Q4_K_M base `8/12`, with `>= 6/8` held-out and `>= 1/4` trained) | `bench/mac_bench_report.json` |
