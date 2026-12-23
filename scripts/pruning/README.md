# Deep Model Pruning Pipeline (`XHToken/Spark-X2.6-1.7B`)

Local-only experimental pruning, KL-distillation recovery fine-tuning, GGUF Q4_K_M export, and fast `llama-server` evaluation pipeline for SparkACEHarness. Uses **only** synthetic SparkACEHarness trajectories (`/var/tmp/spark-rl-iteration1/pilot/expert/{train,val}_sft.jsonl`) plus self-contained synthetic probes — never OfficeBench fixtures or gold answers.

## Verified `spark2_5` Compatibility Findings

Verified directly against upstream `XHToken/Spark-X2.6-1.7B` (`config.json`, `configuration_spark.py`, `modeling_spark.py`) and `XHToken/llama.cpp` (`conversion/spark2_5.py`, `conversion/base.py`, `src/models/spark2-5.cpp`, `src/llama-kv-cache-iswa.cpp`, `src/llama-quant.cpp`):

1. **FFN Width (`intermediate_size` / `feed_forward_length`) — Fully Supported (`% 256 == 0`, uniform):**
   - Base model: `hidden_size = 2048`, `intermediate_size = 6656` (`26 × 256`), 28 layers (`1.145B` of `1.708B` total params = 67%).
   - `src/models/spark2-5.cpp` allocates uniform `{n_embd, n_ff}` (`ffn_gate`, `ffn_up`) and `{n_ff, n_embd}` (`ffn_down`) across all layers.
   - `src/llama-quant.cpp` requires `ne[0] % QK_K == 0` (`QK_K = 256`) for `Q4_K` / `Q6_K`. For `ffn_down`, `ne[0] = intermediate_size`, so `intermediate_size` **must be a multiple of 256** (e.g., `4608 = 18 × 256`, `-30.8%` FFN width; or `4096 = 16 × 256`, `-38.5%` FFN width).
2. **SWA-512 Layer Pruning (`num_hidden_layers` + `layer_types` -> `sliding_window_pattern`) — Fully Supported:**
   - Base model has 28 layers (`21` `sliding_attention` W=512 + `7` `full_attention` global layers at indices `3, 7, 11, 15, 19, 23, 27`).
   - Both `modeling_spark.py` and `XHToken/llama.cpp` (`conversion/spark2_5.py` -> `sliding_window_pattern`, `src/models/spark2-5.cpp` -> `hparams.is_swa_impl`, `src/llama-kv-cache-iswa.cpp` -> `is_swa(il)`) accept arbitrary per-layer boolean arrays without periodic stride constraints.
   - Supported via `--drop-swa-layers N` (drops lowest Block-Influence SWA layers while preserving all 7 `full_attention` layers, layer 0, and >= 1 SWA layer for non-empty ISWA cache).
3. **Unused-Vocab Pruning (`vocab_size = 131072`) — Not Recommended / Kept Intact:**
   - `XHToken/llama.cpp/conversion/base.py:get_vocab_base_pre()` identifies `tokenizer.ggml.pre` by SHA-256 hashing `tokenizer.encode(chktxt)` over a fixed multilingual probe string containing Khmer, Bulgarian Cyrillic, Emoji, CJK, and English.
   - Removing non-EN/ZH tokens or compacting token IDs breaks the pre-tokenizer hash (`NotImplementedError`) and BPE merge DAG unless `XHToken/llama.cpp` itself is patched. Keeping all 131,072 tokens preserves zero-patch GGUF export and native `llama-server` tool-calling.

## Projected Parameter & GGUF Q4_K_M Size Targets

Base Q4_K_M gate: strictly `< 1,107,458,944` bytes (`1,056.2 MiB`).

| Config | `intermediate_size` | Layers (SWA + Global) | Total Params | Est. `Q4_K_M` Size |
| :--- | :---: | :---: | :---: | :---: |
| Base `Spark-X2.6-1.7B` | `6656` (`26×256`) | `28` (`21 + 7`) | `1,707.6M` | `1,107.5 MB` (gate) |
| **Default (FFN-only)** | **`4608` (`18×256`)** | **`28` (`21 + 7`)** | **`1,355.3M` (`-20.6%`)** | **`~895 MB`** |
| Deeper FFN-only | `4096` (`16×256`) | `28` (`21 + 7`) | `1,267.2M` (`-25.8%`) | `~842 MB` |
| FFN + 4 SWA drop | `4608` (`18×256`) | `24` (`17 + 7`) | `1,200.0M` (`-29.7%`) | `~801 MB` |

## Attempt 3 Results (completed on Modal L4, `$1.575` of `$5.00` cap)

Both exports passed the size gate with **0 alignment fallbacks**:

| Model | Bytes | vs gate | SHA-256 | Pre-recovery val NLL (leaked split) |
| :--- | ---: | ---: | :--- | ---: |
| Base `Spark-X2.6-1.7B` Q4_K_M | `1,768,720,512` | — | — | `1.1560` |
| `ffn4608-l28` | `894,139,264` | `-19.26%` | `d1129ce6424fc886dddf672264922b0103adf14ab553420b351ac6ad66f2b963` | `1.3531` |
| `ffn4608-l24-swa4` | `798,630,880` | `-27.89%` | `b81cf49664987d5e2e5ac64a15787521ce7441714c5be49ff81af7926445fb7b` | `2.3361` |

Attempt 3 exposed three flaws fixed in the current commit (before any further GPU spend):

1. **Leaked train/val split:** `train_sft.jsonl` and `val_sft.jsonl` shared all 8 template families (7/16 exact duplicate assistant answers, 15/16 near-duplicates). `distill_data.py` now enforces a strict zero-overlap split: train on 6 families (`invoice, ledger, minutes, photos, queue, receipts`) + 48 diverse EN/ZH/Python/JSON/SQL prompts, validate on 2 unseen families (`memo, slides`) + 12 held-out general probes. `check_train_val_leakage(..., strict=True)` raises on the old split and passes on the new one (`max_similarity=0.7235`).
2. **Broken 0/8 benchmark:** the old eval used a 90s/20-step cap and a partial Python venv (missing `python-docx` deps, `jsonschema`, `duckdb`, etc.). `eval_suite.py` + `bench_bridge.mjs` install the full `resources/python/requirements.in` set, verify imports as `nobody`, and use 240s/35-step limits.
3. **Overfitting SFT recovery:** `recovery_mode="kl_distill"` (default) trains LoRA against the frozen base model's full 131K-vocab soft distribution (chunked KL, T=2.0, alpha_kl_task=0.85, plus assistant-CE anchor) with best-checkpoint selection gated on unseen-task NLL, general-probe NLL regression (`<= +0.15`), and Python AST sanity.

### Local Apple Silicon M5 Metal profile (32K ctx, `llama-server`, 2 trials)

| Model | File size (MiB) | Peak RSS (MiB) | Prefill (tok/s) | Decode (tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| Base | `1686.8` | `2315.3` | `1745.9` | `62.2` |
| `ffn4608-l28` | `852.7` (`-49.4%`) | `1533.8` (`-33.8%`) | `2192.7` (`+25.6%`) | `81.8` (`+31.5%`) |
| `ffn4608-l24-swa4` | `761.6` (`-54.8%`) | `1562.8` (`-32.5%`) | `2573.7` (`+47.4%`) | `84.8` (`+36.3%`) |

### Local M5 base benchmark on fixed eval (`$0`)

- `base_local_m5`: **1/8 passed** (`receipts-08`, reward `0.9966`), mean reward `0.1246`; the other 7 failed on invalid/missing deliverables or the 240s wall cap. Base is now above 0/8 so pruning recovery can be compared.

## Local CPU Unit Tests (`$0`)

```sh
/opt/homebrew/bin/python3.13 -m pytest scripts/pruning/test_pruning.py -v
```

16 tests cover Q4_K alignment, SWA layer plans, Wanda/activation/Taylor pruning, config/GGUF contract, assistant masking, size gate, Modal syntax/stub-linker safety, zero-overlap leakage guard, KL distillation step, Python runtime health gate, and full GPU+CPU+RAM cost accounting.

## Modal Execution & Cost Estimate (GPU Owner Handoff)

Two-stage Modal orchestration in `scripts/pruning/modal_prune.py` ensures CUDA compilation **never** bills L4 GPU time:

1. **`build_cuda_llama_server` (CPU-only: `cpu=16, memory=32768, timeout=1800`, NO `gpu`):**
   - Fast no-op when `/vol/work/llama.cpp/build-cuda/bin/{llama-server,llama-quantize}` already exist (Attempt 3 built them; expected cached verify ~3–5s, `< $0.01`).
   - Builds with `-DLLAMA_USE_PREBUILT_UI=OFF`, cleans stale UI cache, link-time-only CUDA stubs, `vol.commit()`.
2. **`run_deep_pruning` (L4 GPU: `gpu="L4", cpu=8, memory=32768, timeout=2400`):**
   - Calls `vol.reload()`, verifies real NVIDIA driver linkage, never compiles on L4.
   - Runs Wanda calibration -> frozen-teacher KL distillation (`kl_distill`, 2 epochs) -> Q4_K_M export + size gate -> non-overlapping val NLL + general probe NLL -> fixed CUDA `llama-server` benchmark (full venv + 240s/35-step limits).
   - Full Modal rate: L4 `$0.80/h` + 8 CPU cores `$0.3776/h` + 32 GiB RAM `$0.256/h` = **`$1.4336/h` (`~$0.0239/min`)**; the script reports itemized `cost_breakdown`.

## Attempt 4 Results (ffn4608-l28-kl, `$0.3615`; total spent `$1.937` of `$5.00`)

- Trained 48 opt steps (2 epochs, LoRA r=32) with the zero-overlap split; exported `pruned-Q4_K_M.gguf` `894,139,264` B (SHA-256 `339bf5409768fe94be5d02ff28efce61a4d34d724dd908218ca60cac3b1cf157`).
- Leakage report passed (train 96 = 48 task + 48 general; val 16 = 4 unseen-task + 12 probes; 0 exact/near duplicates; max similarity 0.7235).
- Unseen-task NLL: base `1.2295`, pruned pre-recovery `1.3728`, recovered `0.8401` (step 48; below base on all 4 rows — format learning, not proof of superiority).
- General-probe NLL: base `1.1797`, pruned `1.8007`, best recovered `1.6290` (step 24) — guard `<= 1.3297` was never met (recovery closed only ~27% of the general gap). Python sanity passed at every eval.
- Benchmark failed before running: `nobody` could not read Modal's root-only `/pkg/sitecustomize.py` (via `PYTHONPATH=/pkg`), and pip as root treated `/pkg` packages as already installed, leaving `typing_extensions`/`attrs` missing in the venv.

Fixes in the next commit (local-only `exp/deep-model-pruning`):
- `eval_suite.py`: `clean_python_env()` strips `PYTHONPATH`/`PYTHONHOME` for all eval children; `verify_python_runtime` uses `runuser -u nobody -- env -u PYTHONPATH -u PYTHONHOME`; failed venvs are rebuilt and pip runs with `--isolated --ignore-installed --no-cache-dir` via the venv's own python.
- `distill_data.py`: general distillation corpus expanded from 48 to **112** diverse EN/ZH/Python/JSON/SQL/Shell/Office rows (still zero-overlap with the 12 held-out probes; max similarity 0.575 for new rows).
- `recover_and_export.py`: LoRA `r=64, alpha=128`, 3 epochs, 6 evals/epoch; always saves the best-combined checkpoint (`adapter_best_combined`) so a guard miss still merges the best step, not the final step; `combined_nll` is now row-weighted across all 16 validation rows (4 task + 12 probes) instead of 50/50 group averaging.
- `modal_prune.py`: added `run_benchmark_only` / `--benchmark-only` for re-running the fixed benchmark on an existing run without retraining.

### Launch Commands (GPU Owner only)

```sh
# Attempt 5a: improved ffn4608-l28 KL distillation (training + export only, ~25-30 min L4)
modal run scripts/pruning/modal_prune.py \
  --target-intermediate-size 4608 --drop-swa-layers 0 --method wanda \
  --recovery-mode kl_distill --epochs 2.0 --lora-r 64 --lora-alpha 128 \
  --skip-harness-eval --run-name ffn4608-l28-kl2

# Benchmark-only against an existing run (base vs pruned, fixed 8-task eval; no retraining)
modal run scripts/pruning/modal_prune.py --benchmark-only --run-name ffn4608-l28-kl2 --eval-limit 8
```

- **Attempt 5 cost estimate:** training/export ~25 min L4 = **~$0.60**; benchmark-only (base + pruned, 8 tasks, 240s cap) ~25–35 min = **~$0.60–$0.85**. Total `~$1.2–$1.5`, within the `$3.063` remaining of the `$5.00` cap (after Attempt 4).

## Attempt 6 Results (ffn5632-l28-kl, `$0.5265`; total `~$4.19` of `$9.00` cap)

Lighter FFN cut (`intermediate_size=5632 = 22*256`) with expanded-corpus KL recovery (3 epochs, LoRA r=64):

- Leakage passed: train 160 (48 task + 112 general), val 16 (4 unseen task + 12 probes), 0 exact/near duplicates.
- General-probe NLL: base `1.1797`, pruned pre-recovery `1.2753` (already inside guard `<=1.3297`), recovered best step 80 `1.2496` (guard pass, merged from accepted best step 80). Unseen-task NLL: base `1.2295`, recovered `0.6003`. Python sanity passed at every eval.
- GGUF: `1,000,799,104` B (`954.44 MiB`), `106,659,840` B under the `1,107,458,944` gate (`-9.63%`), 0 alignment fallbacks, SHA-256 `d2afcbdfba2be694c8d5ea5a10001cfc66ab9b96249e62effdae070c94b0f1c9`.
- M5 Metal (32K ctx): `954.4 MiB` file, peak RSS `1594.3 MiB`, prefill `2089.7 tok/s`, decode `80.9 tok/s` (base `1686.8 MiB`, `2315.3 MiB`, `1745.9`, `62.2`; ffn4608 `852.7 MiB`, `1533.8 MiB`, `2192.7`, `81.8`).
- Fixed 8-task CUDA benchmark (Attempt 6b): base `0/8`, pruned `1/8` (receipts-08 pass, reward `0.9958`), mean reward `0.1245`, decode `177.82` vs `160.17 tok/s` (`1.11x`), 2 cancelled requests vs 32 for kl2, 0 replies at 4096+ tokens. Unseen families memo/slides failed. Base has scored `0, 1, 2, 0` of 8 across CUDA runs, so the suite is too noisy to prove a one-task gap.
- Local M5 fixed eval of ffn5632: `0/8`, 4 slow-turn timeouts (4096-token reasoning turns at ~30-35 tok/s on M5), 0 repetition truncations.

### Attempt 7 (deployment-mode all-family split, commit `9230e87`)

`--train-all-families` trains on all 8 synthetic families (64 train rows) + 112 general rows; general probes stay strictly held out, while task-val rows share templates with training (reported honestly in `leakage_report`).

```sh
modal run scripts/pruning/modal_prune.py \
  --target-intermediate-size 5632 --drop-swa-layers 0 --method wanda \
  --recovery-mode kl_distill --epochs 2.0 --lora-r 64 --lora-alpha 128 \
  --train-all-families --run-name ffn5632-l28-kl-allfam
```

## Attempt 8 Results (ffn5632-l28-sft-allfam, `$0.6895`; total `~$6.25` of `$9.00` cap)

- SFT recovery (Attempt-3 recipe: epochs 3.0, lr 1.5e-4, r=32/alpha=64/dropout 0.10) on all 64 train_sft rows: task-val NLL `1.2354 -> 0.0047` (memorized), general-probe NLL `1.2753 -> 1.5146` (guard `<=1.3297` missed).
- Fixed 8-task CUDA benchmark: base `1/8` (ledger), pruned `0/8`, 16 cancels; 5 pruned tasks finished in 2 steps with "output inventory" (no output files). GGUF `1,000,799,104` B, sha `0119312d...`.
- Root causes found free on the Mac:
  1. `inject_generation_tags` started the assistant mask after `</think>`, so SFT never trained the reasoning channel or the closing `</think>`. The SFT model emitted `<tool_call>bash...` inside its thinking channel (no structured tool call, repeated until gateway truncation), so no tool ran. Fixed with `include_reasoning=True` in `encode_sft_records` (mask starts right after `<|Bot|>`).
  2. `train_sft.jsonl` hardcoded tool result `"ok"` and had no output verification or error/fix turns. New `scripts/pruning/build_real_sft.py` runs the expert scripts through real bash in the task workspace and records real stdout/stderr, a verification tool call listing `output/`, and one error-and-fix trajectory per family (72 train rows + 16 val rows written to `/var/tmp/spark-rl-iteration1/pilot/expert/{train,val}_real_sft.jsonl`).
  3. Verified all 8 expert scripts pass the checker for the -08 tasks (8/8 pass).

### Attempt 9 command (real-SFT data + reasoning-in-mask, commit after `6976d7b`)

```sh
modal run scripts/pruning/modal_prune.py \
  --target-intermediate-size 5632 --drop-swa-layers 0 --method wanda \
  --recovery-mode sft --epochs 3.0 --lr 1.5e-4 \
  --lora-r 32 --lora-alpha 64 --lora-dropout 0.10 \
  --train-all-families --run-name ffn5632-l28-sft-real
```

## Colab / T4 runner (`scripts/pruning/colab_runner.py`, commit after `f67a1a9`)

Modal-free runner for the next attempt on Google Colab free T4 (or Kaggle T4). It bundles the synthetic
data under `scripts/pruning/data/` and supports resume (`--skip-prune/--skip-recover/--skip-export`).
Put `--work-dir` on a Google Drive mount so checkpoints (`pruned_hf/`, `adapter/`,
`adapter_best_combined/`, `merged_hf/`, GGUF) survive a session cutoff.

```sh
# 0) optional dependency install (Colab already has torch):
python scripts/pruning/colab_runner.py run --work-dir /content/drive/MyDrive/spark-pruning/ffn5632-sft-real \
  --base-hf /content/base_hf --llama-dir /content/llama.cpp \
  --install-deps --precision-check-only --download-base --build-quantize

# 1) short T4 fp16 precision check only (3 LoRA steps, finite loss/grads):
python scripts/pruning/colab_runner.py run --work-dir /content/drive/MyDrive/spark-pruning/ffn5632-sft-real \
  --base-hf /content/base_hf --llama-dir /content/llama.cpp \
  --mode sft --precision-check-only --download-base --build-quantize

# 2) full run (Attempt 10 recipe: 72 real-SFT task rows + 112 general rows, 2 epochs, lr 1e-4):
python scripts/pruning/colab_runner.py run --work-dir /content/drive/MyDrive/spark-pruning/ffn5632-sft-mixed \
  --base-hf /content/base_hf --llama-dir /content/llama.cpp \
  --data-dir scripts/pruning/data \
  --mode sft --target-intermediate-size 5632 \
  --epochs 2.0 --lr 1e-4 --lora-r 32 --lora-alpha 64 --lora-dropout 0.10 \
  --train-all-families --download-base --build-quantize --precision-check
```

`train_real_mixed_sft.jsonl` (184 rows = 72 task + 112 general) is selected automatically for SFT when
present; SFT checkpoint selection now uses combined task-val + general-probe NLL per epoch.

T4 dtype fallback: `cuda_bf16_supported()` uses `is_bf16_supported(including_emulation=False)` so a T4
(emulated bf16) picks fp16; Ampere+ picks bf16; CPU picks fp32. `run_pruning_pipeline(dtype="auto")`
follows the same rule. `llama-quantize` is built CPU-only (`-DGGML_CUDA=OFF`, target `llama-quantize`).
Keep the base model and llama.cpp outside the Drive work-dir (defaults `/content/base_hf` and
`/content/llama.cpp`); the harness benchmark is separate (Mac free eval or a matched CUDA machine).

## MacBook file-management / file-system / admin synthetic SFT data (`build_mac_admin_sft.py`)

20 synthetic Mac admin families with genuinely distinct variants (prompt wording, folder/file names,
contents, thresholds, dates, output names, commands and real tool outputs all vary; final messages
report actual findings): 16 trained families get 5 train variants each (80 rows) + 4 error-fix rows
= 84 train rows; validation has 44 rows = 2 unseen variants of each trained family (32) + 3 variants
each of 4 whole held-out families (plist_audit, log_rotation, broken_symlink_audit,
archive_by_month). Zero train/val prompt overlap and zero assistant-message overlap; 84/84 distinct
train assistant sets; neutral `<cwd>/workspace/project</cwd>` in the system prompt.
The other 16 families: organize_downloads, find_duplicates, large_files_report,
recent_files_report, bulk_rename, folder_inventory, disk_usage_report, search_content,
archive_old_files, remove_empty_dirs, zip_backup, permissions_audit, hidden_files_audit,
csv_cleanup, json_merge, system_info_report (read-only sw_vers/uname/sysctl/df).

Bundled in `scripts/pruning/data/`: `train_mac_admin_sft.jsonl` (84 rows), `val_mac_admin_sft.jsonl`
(44 rows), `train_mac_admin_mixed_sft.jsonl` (196 rows = 84 mac-admin + 112 general rows, no doubling),
`mac_admin_data_report.json`.

```sh
# Colab T4 run on the Mac-admin mixed data (after Attempt 10 session is free):
python scripts/pruning/colab_runner.py run \
  --work-dir /content/work/ffn5632-mac-admin \
  --base-hf /content/base_hf --llama-dir /content/llama.cpp \
  --data-dir scripts/pruning/data \
  --train-data scripts/pruning/data/train_mac_admin_mixed_sft.jsonl \
  --val-data scripts/pruning/data/val_mac_admin_sft.jsonl \
  --mode sft --target-intermediate-size 5632 \
  --epochs 2.0 --lr 1e-4 --lora-r 32 --lora-alpha 64 --lora-dropout 0.10 \
  --train-all-families --download-base --build-quantize --precision-check
```

## Attempt 11 Results (ffn5632-mac-admin, Colab T4 `$0`)

Trained on rebuilt 84-row Mac admin dataset + 112 general rows (196 total), 2 epochs lr 1e-4, fp16 T4.

- Precision check passed (torch.float16, finite losses/grads).
- SFT history (task-val / general / combined): epoch0 1.2625/1.2773/1.2657; epoch1 0.1493/0.9099/0.3123; epoch2 0.1217/0.9343/0.2959 (best, exported).
- Mac admin val NLL: all 44 rows 1.2818 -> 0.1223; 16 trained families 1.2532 -> 0.0435; 4 held-out families 1.3658 -> 0.3531 (plist_audit 0.2688, broken_symlink_audit 0.3182, log_rotation 0.3529, archive_by_month 0.4423).
- Office task-val/general: base 1.1549/1.1820 -> recovered 1.0570/0.9325 (guard 1.3297 PASSED); general better than base on 10/12 probes.
- Python sanity: both prompts pass (base passes both; pre-recovery fails prompt 2).
- GGUF 1,000,799,104 B (-9.63% under gate), 0 alignment fallbacks, SHA-256 `a18c71cb3bc092bc8c5b414fc782394d9c6f7f0914073dfac1ff3bea49213ceb`.

### Mac admin benchmark (`scripts/pruning/bench_mac_admin.py`)

Runs the real SparkACEHarness engine on 12 new Mac admin variants (4 held-out families x 2 + 4 trained
families x 1), checks output files semantically against reference solutions, and compares base,
Attempt 10 and Attempt 11 on the same Mac.

### Colab CUDA benchmark (240s limits, same machine for base/attempt10/attempt11)

```sh
python scripts/pruning/colab_bench.py run \
  --work-dir /content/work/mac-bench \
  --model attempt10=/content/work/attempt10-Q4_K_M.gguf \
  --model attempt11=/content/work/attempt11-Q4_K_M.gguf \
  --download-base --build-server --build-quantize --setup-repo \
  --limit 12 --wall-ms 240000 --max-steps 35 --timeout 270
```

It builds a T4 CUDA `llama-server` (`sm_75`), clones/sets up the harness repo + venv (using
`venv --without-pip` + host `pip --python` / `uv` / `virtualenv` fallback so Colab Python 3.13
without `ensurepip` works), exports `base-Q4_K_M.gguf` from `base_hf` if missing (added
automatically), and runs `bench_mac_admin.py` per model, writing `mac_bench_report.json`.

- **Do not run base GGUF export (`llama-quantize`) concurrently with the `sm_75` CUDA
  `llama-server` build** on 2-core Colab boxes; `colab_bench.py` runs them sequentially and
  defaults `--quantize-timeout` to `1200` seconds (overridable).
- Pass `--llama-server /path/to/saved/llama-server` (or keep it at
  `<llama-dir>/build-t4/bin/llama-server`) to skip rebuilding when a saved binary already exists.
- On Kaggle 2x T4 (4 CPU cores), override the `/content/*` defaults via `--work-dir`,
  `--base-hf`, `--llama-dir`, and `--repo-dir` under `/kaggle/working`.
