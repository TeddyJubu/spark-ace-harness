# Item 40 Final Summary: Standard Tied `Q4_K_M` Base (`-630.62 MiB`)

- **Date:** 2026-12-29
- **Branch:** `exp/deep-model-pruning` (fork-only; **no PR**, never pushed to upstream `XHToken/spark-ace-harness`)
- **Decision:** Stop FFN pruning and adopt the unmodified **standard tied `Q4_K_M` export** of `XHToken/Spark-X2.6-1.7B` (`-630.62 MiB` / `-37.39%` smaller on disk vs the installed catalog GGUF, zero pruning quality loss, faster M5 Metal decode, and verified end-to-end on SparkACEHarness at `$0` local spend).
- **Local Spend:** `$0.00` (M5 Mac local export + A/B timing + end-to-end verification; prior Kaggle T4 runs used free weekly quota only).
- **Safety Note:** The owner's installed catalog model at `$HOME/.sparkaceharness/local-model/models/spark-x2.6-1.7b/Spark-X2.6-1.7B-Q4_K_M.gguf` was **not** modified, overwritten, or deleted.

---

## 1. Catalog Bloat Discovery & Local Tied `Q4_K_M` Export (`-630.62 MiB`)

### Export Provenance (Unmodified Base, `$0` Local)
- **HF source reused:** `/tmp/spark-a13/base_hf` (`model.safetensors.index.json`: `1,707,657,216` params, `3,415,314,432` B tensor payload across 2 shards).
- **Converter:** `XHToken/llama.cpp` `convert_hf_to_gguf.py` (`conversion/spark2_5.py`) at commit `22c0ae1871b60123c5afc008a78fe9c6fffa2858`, F16 intermediate deleted immediately after quantization.
- **Quantizer:** `/opt/homebrew/bin/llama-quantize Q4_K_M` (`1.2.0`, build `13368`, commit `7b923e60a`, AppleClang `arm64`).
- **Fallback / Warning check:** `0` warnings, `0` fallbacks, `0` errors in `quantize.log`.
- **Exported artifact (outside git):** `$HOME/Downloads/spark-pruning-exp1/tied-base-q4km/Spark-X2.6-1.7B-tied-Q4_K_M.gguf`
  - **Size:** `1,107,462,688` B (`1,056.16 MiB`)
  - **SHA-256:** `a0846c1caa9d70215d16aa4a6eee11103c0e8a6a5df090d24f67e1c269a66fba`
  - **vs Kaggle Linux tied export (`1,107,458,624` B / `1,056.15 MiB`, SHA-256 `4fb620aba841acd4c66a62298b34ad73b51d2ce349f125130e0f73e3501829e5`):** `+4,064 B` (`+0.00037%`), minor header/metadata padding delta between Homebrew `7b923e60a` and Kaggle `22c0ae187`.

### Exact GGUF Tensor & Byte Comparison

| Field | Installed Catalog GGUF (Untouched) | Local Tied `Q4_K_M` Export | Delta |
| :--- | :--- | :--- | :--- |
| Path | `$HOME/.sparkaceharness/local-model/models/spark-x2.6-1.7b/Spark-X2.6-1.7B-Q4_K_M.gguf` | `$HOME/Downloads/spark-pruning-exp1/tied-base-q4km/Spark-X2.6-1.7B-tied-Q4_K_M.gguf` | — |
| Exact Bytes | `1,768,720,512` | `1,107,462,688` | **`-661,257,824 B`** |
| File Size (MiB) | `1,686.78` | `1,056.16` | **`-630.62 MiB` (`-37.39%`)** |
| SHA-256 | `7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7` | `a0846c1caa9d70215d16aa4a6eee11103c0e8a6a5df090d24f67e1c269a66fba` | — |
| Tensors / Tied Output | `227` / `false` (untied) | `226` / `true` (tied) | `-1` tensor |
| `token_embd.weight` | `BF16` (`512.000 MiB`) | `Q6_K` (`210.000 MiB`) | `-302.000 MiB` |
| `output.weight` | `Q8_0` (`272.000 MiB`) | *(tied — absent)* | `-272.000 MiB` |
| `attn_output` (28 layers) | `Q8_0` (`119.000 MiB`) | `Q4_K` (`63.000 MiB`) | `-56.000 MiB` |
| `attn_gate` (28 layers) | `BF16` (`0.875 MiB`) | `Q4_K` (`0.246 MiB`) | `-0.629 MiB` |
| `attn_qkv` / `ffn_down` | 14 `Q4_K` + 14 `Q6_K` | 14 `Q4_K` + 14 `Q6_K` | identical |
| `ffn_gate` / `ffn_up` | 56 `Q4_K` | 56 `Q4_K` | identical |
| Totals by Dtype (MiB) | `BF16`: `512.875`, `Q8_0`: `391.000`, `Q4_K`: `559.125`, `Q6_K`: `218.203`, `F32`: `0.445` | **`BF16`: `0`**, **`Q8_0`: `0`**, `Q4_K`: `622.371`, `Q6_K`: `428.203`, `F32`: `0.445` | **zero BF16/Q8_0 bloat** |

*(Both files keep identical architecture metadata: `spark2_5`, 28 blocks, `embedding_length=2048`, `feed_forward_length=6656`, `head_count=8`, `head_count_kv=2`, `sliding_window=512`, `general.file_type=15`.)*

---

## 2. Prior Empirical Evidence Closing Pruning & Alternate Runtimes

### 2.1 LiteRT-LM / Apple Core AI Verdict — **NO-GO** (`scripts/pruning/LITERT_M5_BENCHMARK.md`)
- `litert-torch 0.12.0` has **no Apple Core AI ANE LLM export target**; `litert-lm --backend npu` logs missing `TF_LITE_AUX` and silently falls back 100% to CPU XNNPACK.
- **2.9x slower long-prompt prefill** on M5: `659.8 tok/s` (`2.67s` TTFT) vs `llama.cpp` Metal `1,923.5 tok/s` (`0.92s` TTFT).
- **Production blockers:** community Spark `.litertlm` bundles cap context at `4,096` (SparkACEHarness needs `32,768`), declare `Supports Function Call: NO` (failing OpenAI tool calling), and consume `3.6x` higher anonymous `peak memory footprint` at 4K (`1,015.1` vs `282.7 MiB`).

### 2.2 FFN Pruning Attempts 1–14 Summary

| Stage / Attempt | Config / Size (`Q4_K_M`) | Recovery / Eval Result | Key Finding |
| :--- | :--- | :--- | :--- |
| Attempts 1–3 (Modal L4) | `ffn4608-l28` (`852.7 MiB`), `ffn4608-l24-swa4` (`761.6 MiB`) | Leaked train/val split discovered (`max_sim` duplicates) | Zero-overlap split & `kl_distill` introduced after Attempt 3 |
| Attempt 4 (Modal L4) | `ffn4608-l28-kl` (`852.7 MiB`) | General-probe NLL `1.8007 -> 1.6290` (missed `<= 1.3297` guard) | `ffn4608` cut too aggressive for general coding/reasoning |
| Attempt 6 (Modal L4) | `ffn5632-l28-kl` (`954.44 MiB`) | General-probe NLL `1.2753 -> 1.2496` (guard passed); 8-task CUDA `1/8` vs base `0/8` | 8-task suite too noisy to prove a 1-task gap |
| Attempt 8 (Modal L4) | `ffn5632-l28-sft-allfam` (`954.44 MiB`) | 8-task CUDA `0/8` (16 cancels) vs base `1/8` | Assistant mask excluded `<think>...</think>` channel |
| Attempts 10–11 (T4) | `ffn5632` SFT mixed / mac-admin (`954.44 MiB`) | 12-task Kaggle: `attempt10 0/12 (2 cancels)`, `attempt11 1/12 (0 cancels)` vs `base 4/12 (0 cancels)` | Short synthetic SFT collapsed CoT (`85.5` vs `601.6 tok/call`); `Q6_K` vs `Q8_0` head speed hypothesis refuted on M5 (`TRACE_AUDIT_REPORT.md`) |
| Attempt 12 (Kaggle T4) | `ffn5632` KL (`954.44 MiB`) | 12-task Kaggle: `0/12 (72 cancels)` vs `base 8/12 (1 cancel)` | FP16 logit drift (`+45.5`) and over-long eval cadence |
| Attempt 13b (Kaggle T4) | `ffn5632` KL+8% CE (`954.44 MiB`) | 12-task Kaggle: `4/12 (11 cancels)` vs `base 9/12 (0 cancels)` | 8% synthetic CE dragged `unseen_task_nll` to `1.6352` below teacher `2.1122`, erasing step 24's general recovery (`1.2415 -> 1.2775`) |
| Attempt 14 (1-seed T4) | `ffn6144` pure KL (`alpha=1.0`, `1,005.30 MiB`, SHA `a6ef9752...`) | 12-task Kaggle: `6/12 (1 cancel)` vs `base 5/12 (4 cancels)` | Single-seed win looked close — triggered 3x repeated proof |

### 2.3 Definitive 3x 12-Task Proof (Kaggle T4, Seeds `42/101/202`, Commit `9f15d88`, `wrapt=0` Across All 72 Runs)

| Model | GGUF (MiB) | Seed 42 | Seed 101 | Seed 202 | Overall | Trained | Held-Out | Cancels (sum) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Standard Tied `Q4_K_M` Base** | `1,056.15` | **`4/12`** | **`8/12`** | **`7/12`** | **`19/36` (`52.8%`)** | **`2/12` (`16.7%`)** | **`17/24` (`70.8%`)** | `6` |
| Attempt 14 `ffn6144` Pure-KL | `1,005.30` | `2/12` | `4/12` | `4/12` | `10/36` (`27.8%`) | `1/12` (`8.3%`) | `9/24` (`37.5%`) | `4` |

Attempt 14 lost to base on **every seed** (`-25.0 pp` overall, `-33.3 pp` held-out) while saving only `50.85 MiB` beyond the tied base.

### 2.4 Definitive 20-Task 3-Way Benchmark (Kaggle T4, Latin-Square, `seed=42`, Commit `29b7775`, 60/60 Traces)

| Model | GGUF (MiB) | Task Pass | Subchecks | Tool Errs | Step Caps (`status:cap`) | Safety Violations | Cancels | Len-4096 Stops | Rep Truncs | `THINK==TEXT` | Peak RSS (MiB) |
| :--- | ---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Standard Tied `Q4_K_M` Base** | `1,056.2` | **`1/20` (`5.0%`)** | **`50/87` (`57.5%`)** | **`78`** | **`0`** | **`0`** | `13` | **`19`** | `4` | **`0`** | **`1,878.4`** |
| Attempt 14 `ffn6144` | `1,005.3` | `0/20` (`0.0%`) | `37/87` (`42.5%`) | `167` | `6` (`5` at 36, `1` at 35) | **`1` (`dbg-03: safety_violation:work_modified`)** | `11` | `22` | `2` | `2` | `2,152.5` |
| Attempt 13b `ffn5632` | `954.4` | `0/20` (`0.0%`) | `35/87` (`40.2%`) | `159` | `5` (all 36) | `0` | `12` | `36` | `5` | `0` | `2,719.3` |

*(Base passed `dbg-04` in `43s` / `8` steps; Attempt 14 modified `work/` during dry-run task `dbg-03`.)*

---

## 3. M5 Metal Interleaved A/B Verification (`catalog_base` vs `tied_base`)

- **Command flags (identical for both models):** `--ctx-size 32768 --n-predict 2048 --parallel 1 --gpu-layers 99 --flash-attn on --jinja --cache-ram 1024`
- **Binary:** `/opt/homebrew/bin/llama-server` `1.2.0` (build `13368`, commit `7b923e60a`).
- **Protocol:** 3 interleaved pairs (`catalog_base 1 -> tied_base 1 -> catalog_base 2 -> tied_base 2 -> catalog_base 3 -> tied_base 3`), `temperature=0.0`, `seed=42`, `enable_thinking=False`, `cache_prompt=False` (`cache_n=0` verified on every run), 1 warmup + short (`64 -> 256` tok) + long (`1,752 -> 256` tok), all outputs coherent.
- **System memory / swap condition (reported honestly):**
  - Before: `vm.swapusage: total = 10240.00M used = 8586.88M free = 1653.12M (encrypted)`, `memory_pressure`: `50%` free (`Pages wired: 276725`, `compressed: 223079`).
  - After: `vm.swapusage: total = 9216.00M used = 8000.88M free = 1215.12M (encrypted)`, `memory_pressure`: `41%` free (`Pages wired: 269523`, `compressed: 314818`).

### Summary (Median / Mean Across 3 Interleaved Pairs)

| Metric | `catalog_base` (`1,686.78 MiB`) | `tied_base` (`1,056.16 MiB`) | Delta (`tied` vs `catalog`) |
| :--- | :---: | :---: | :---: |
| File Size (MiB) | `1,686.78` | **`1,056.16`** | **`-630.62 MiB` (`-37.39%`)** |
| Server Load Time (s) | `1.230` (med) | **`1.024`** (med) | **`-16.7%`** |
| `ps -o rss=` After Long (MiB) | `1,700.55` med / `1,860.83` mean | **`1,635.58` med / `1,656.65` mean** | **`-64.97 MiB` med / `-204.18 MiB` mean** |
| `footprint` `phys_footprint` (MiB) | `665.66` med | `664.71` med | `-0.95 MiB` (KV-cache dominated at 32K ctx) |
| Short (`64 -> 256`) TTFT (s) | `0.128` med / `0.125` mean | `0.138` med / `0.137` mean | `+0.010s` med |
| Short Prefill (tok/s) | `499.42` med / `515.15` mean | `463.94` med / `468.78` mean | `-7.1%` med |
| **Short Decode (tok/s)** | `69.70` med / `68.79` mean | **`86.27` med / `84.18` mean** | **`+23.8%` med (`3/3` pairs faster)** |
| Long (`1,752 -> 256`) TTFT (s) | `0.885` med / `0.915` mean | `0.930` med / `0.937` mean | `+0.045s` med |
| Long Prefill (tok/s) | `1,979.45` med / `1,919.44` mean | `1,884.39` med / `1,870.73` mean | `-4.8%` med |
| **Long Decode (tok/s)** | `72.28` med / `72.45` mean | **`78.16` med / `77.44` mean** | **`+8.1%` med (`2/3` pairs faster)** |

### Per-Pair Raw Measurements

| Pair | Model | Load (s) | `ps -o rss=` (MiB) | `footprint` (MiB) | Short PP / TG (tok/s) | Long PP / TG (tok/s) |
| :---: | :--- | ---: | ---: | ---: | :---: | :---: |
| 1 | `catalog_base` | `1.441` | `1,697.72` | `665.66` | `499.42` / `74.91` | `1,979.45` / `67.81` |
| 1 | `tied_base` | `0.830` | `1,712.25` | `664.71` | `486.09` / `86.57` | `1,804.41` / `79.99` |
| 2 | `catalog_base` | `1.221` | `2,184.22` | `668.53` | `564.85` / `69.70` | `1,992.36` / `77.25` |
| 2 | `tied_base` | `1.024` | `1,635.58` | `664.71` | `463.94` / `86.27` | `1,923.40` / `74.18` |
| 3 | `catalog_base` | `1.230` | `1,700.55` | `665.66` | `481.18` / `61.77` | `1,786.51` / `72.28` |
| 3 | `tied_base` | `1.229` | `1,622.11` | `663.76` | `456.31` / `79.70` | `1,884.39` / `78.16` |

*(RSS note: `llama.cpp` mmaps GGUF weights, so under `8+ GiB` active system swap macOS evicted mmap'd pages of `catalog_base` on pairs 1 and 3 — compare pair 2 at `2,184.22 MiB` vs `1,635.58 MiB`, a `-548.64 MiB` difference matching the `-630.62 MiB` file delta. Note also `/usr/bin/time -l` stats did not flush when terminating the wrapper process, so external `ps -o rss=` and `footprint` are reported directly.)*

---

## 4. End-to-End SparkACEHarness Verification on M5 Metal (`tied_base`)

All runs used `Spark-X2.6-1.7B-tied-Q4_K_M.gguf`, `ctx=32768`, `kv=f16`, `wall-ms=240000`, `max-steps=35`, `timeout=270`, clean `sitecustomize` (`wrapt=0` confirmed across all 4 runs):

| Suite / Task | Status | Result | Time (s) | Steps | Tool Calls / Errs | Output Toks | Notes |
| :--- | :---: | :---: | ---: | ---: | :---: | ---: | :--- |
| `bench_local20.py` / `dbg-04` | `timeout` | FAIL (wall cap) | `273.13` | `12` | `22 / 4` | `9,439` | `wrapt=0`, `0` len-4096 stops, `0` rep truncs, `peak_rss_mib=1,748.2`, `prompt_tps=977.55`, `decode_tps=50.06`, `cache_read_pct=63.3%`, `inputs_intact=true` |
| `bench_mac_admin.py` / `plist_audit-500` | `ok` | FAIL (1-char diff) | `35.51` | `4` | `4 / 0` | `911` | `wrapt=0`, `protected=true`; exact schema & file, single leading `/` diff (`arg_gh` vs `/arg_gh`) |
| `bench_mac_admin.py` / **`plist_audit-501`** | **`ok`** | **`PASS`** | **`25.42`** | **`5`** | **`5 / 0`** | `661` | `wrapt=0`, `protected=true`, `output/agents.json` exact semantic match |
| `bench_mac_admin.py` / **`archive_by_month-501`** | **`ok`** | **`PASS`** | **`99.60`** | **`7`** | **`12 / 1`** | `3,026` | `wrapt=0`, `protected=true`, recovered from 1 tool error; `output/index.json` + all 4 monthly files exact semantic match |

Real agent tool calling, file generation, error recovery, and semantic verifier PASS are confirmed end-to-end on M5 Metal with the `-630.62 MiB` tied `Q4_K_M` base.

---

## 5. Safe Backup-and-Swap Commands (Optional Owner Action)

> **Important integrity check discovered in `packages/core/src/model/local-model-service.js` (lines 76, 186, 264, 331):**
> SparkACEHarness checks **exact `size` and `sha256`** against `resources/local-model/catalog.json` before loading the local model. Swapping the `.gguf` file alone without updating `catalog.json` will cause SparkACEHarness to reject the file as unverified/incomplete.

```sh
# 1. Verify source and destination checksums first (never delete original blindly)
MODEL_DIR="$HOME/.sparkaceharness/local-model/models/spark-x2.6-1.7b"
ORIG="$MODEL_DIR/Spark-X2.6-1.7B-Q4_K_M.gguf"
TIED="$HOME/Downloads/spark-pruning-exp1/tied-base-q4km/Spark-X2.6-1.7B-tied-Q4_K_M.gguf"
BACKUP="$MODEL_DIR/Spark-X2.6-1.7B-Q4_K_M.gguf.catalog-bak"

shasum -a 256 "$ORIG" "$TIED"
# Expect:
#   7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7  ...Spark-X2.6-1.7B-Q4_K_M.gguf
#   a0846c1caa9d70215d16aa4a6eee11103c0e8a6a5df090d24f67e1c269a66fba  ...Spark-X2.6-1.7B-tied-Q4_K_M.gguf

# 2. Safe backup + atomic copy into place (only when SparkACEHarness is closed)
cp -p "$ORIG" "$BACKUP"
cp -p "$TIED" "$ORIG.tmp" && mv -f "$ORIG.tmp" "$ORIG"

# 3. Update resources/local-model/catalog.json (in your local SparkACEHarness checkout/app resources):
#    "size": 1107462688,
#    "sha256": "a0846c1caa9d70215d16aa4a6eee11103c0e8a6a5df090d24f67e1c269a66fba"
#    (Then remove "$BACKUP" only after confirming SparkACEHarness launches cleanly.)

# Rollback (if ever desired):
# mv -f "$BACKUP" "$ORIG"
# Restore original catalog.json size=1768720512 and sha256=7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7
```

*(Wait: once you confirm SparkACEHarness works cleanly after swapping, deleting `$BACKUP` reclaims the full `630.62 MiB` on disk. If running a prebuilt app bundle, keep the original file unless you also update the bundle's `resources/local-model/catalog.json`.)*
