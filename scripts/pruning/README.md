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

### Launch Command (GPU Owner only — runs both stages automatically)

```sh
# Attempt 4: ffn4608-l28 frozen-teacher KL distillation recovery
modal run scripts/pruning/modal_prune.py \
  --target-intermediate-size 4608 \
  --drop-swa-layers 0 \
  --method wanda \
  --recovery-mode kl_distill \
  --epochs 2.0 \
  --run-name ffn4608-l28-kl
```

- **Attempt 4 cost estimate:** cached CPU verify (`< $0.01`) + ~20–30 min L4 run (`~$0.48–$0.72`) = **~$0.55–$0.85 total**, well inside the `$3.425` remaining of the `$5.00` cap.
