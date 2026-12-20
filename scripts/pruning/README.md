# Deep Model Pruning Pipeline (`XHToken/Spark-X2.6-1.7B`)

Local-only experimental pruning, recovery fine-tuning, GGUF Q4_K_M export, and fast `llama-server` evaluation pipeline for SparkACEHarness. Uses **only** synthetic SparkACEHarness trajectories (`/var/tmp/spark-rl-iteration1/pilot/expert/{train,val}_sft.jsonl`), never OfficeBench fixtures or gold answers.

## Verified `spark2_5` Compatibility Findings

Verified directly against upstream `XHToken/Spark-X2.6-1.7B` (`config.json`, `configuration_spark.py`, `modeling_spark.py`) and `XHToken/llama.cpp` (`conversion/spark2_5.py`, `conversion/base.py`, `src/models/spark2-5.cpp`, `src/llama-kv-cache-iswa.cpp`, `src/llama-quant.cpp`):

1. **FFN Width (`intermediate_size` / `feed_forward_length`) — Fully Supported (`% 256 == 0`, uniform):**
   - Base model: `hidden_size = 2048`, `intermediate_size = 6656` (`26 × 256`), 28 layers (`1.145B` of `1.708B` total params = 67%).
   - `src/models/spark2-5.cpp` allocates uniform `{n_embd, n_ff}` (`ffn_gate`, `ffn_up`) and `{n_ff, n_embd}` (`ffn_down`) across all layers.
   - `src/llama-quant.cpp` requires `ne[0] % QK_K == 0` (`QK_K = 256`) for `Q4_K` / `Q6_K`. For `ffn_down`, `ne[0] = intermediate_size`, so `intermediate_size` **must be a multiple of 256** (e.g., `4608 = 18 × 256`, `-30.8%` FFN width; or `4096 = 16 × 256`, `-38.5%` FFN width).
2. **SWA-512 Layer Pruning (`num_hidden_layers` + `layer_types` -> `sliding_window_pattern`) — Fully Supported:**
   - Base model has 28 layers (`21` `sliding_attention` W=512 + `7` `full_attention` global layers at indices `3, 7, 11, 15, 19, 23, 27`).
   - Both `modeling_spark.py` and `XHToken/llama.cpp` (`conversion/spark2_5.py` -> `sliding_window_pattern`, `src/models/spark2-5.cpp` -> `hparams.is_swa_impl`, `src/llama-kv-cache-iswa.cpp` -> `is_swa(il)`) accept arbitrary per-layer boolean arrays without periodic stride constraints.
   - Supported via `--drop-swa-layers N` (drops lowest Block-Influence SWA layers while preserving all 7 `full_attention` layers, layer 0, and >= 1 SWA layer for non-empty ISWA cache). Default is `0` (FFN-only first for minimal NLL shock on 64 trajectories), with `2` or `4` ready as a one-flag ablation.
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

## Local CPU Unit Tests (`$0`)

```sh
/opt/homebrew/bin/python3.13 -m pytest scripts/pruning/test_pruning.py -v
```

## Modal Execution & Cost Estimate (GPU Owner Handoff)

Two-stage Modal orchestration in `scripts/pruning/modal_prune.py` ensures CUDA compilation **never** bills L4 GPU time:

1. **`build_cuda_llama_server` (CPU-only: `cpu=16, memory=32768, timeout=1800`, NO `gpu`):**
   - Fast no-op (~3–5s) when `/vol/work/llama.cpp/build-cuda/bin/{llama-server,llama-quantize}` already exist.
   - Reuses any partial `/vol/work/llama.cpp/build-cuda` ninja cache (e.g. Attempt 1's 51/147 compiled CUDA files), builds remaining targets at `-j 16` with SM-89 + link-time-only CUDA stubs (`-DCMAKE_SKIP_BUILD_RPATH=ON` + `-Wl,-rpath-link,...`), verifies `readelf -d`/`ldd` contain zero stub runtime paths, and calls `vol.commit()`.
   - Estimated wall time & cost: ~2–4 min on 16 vCPU / 32 GiB (**~$0.03–$0.07**; `$0.00` GPU).
2. **`run_deep_pruning` (L4 GPU: `gpu="L4", cpu=8, memory=32768, timeout=2400`):**
   - Calls `vol.reload()` at startup, verifies `ldd` resolves the real NVIDIA driver `libcuda.so.1`, and refuses to compile on L4.
   - Runs Wanda calibration (~15–25s) → BF16 LoRA recovery (`r=32, alpha=64, dropout=0.10`, 3 epochs with best-val-NLL checkpointing) + CPU merge (~2–3 min) → `Q4_K_M` export + size gate (`< 1,107,458,944` B) (~45s; +45s once for cached `base-Q4_K_M.gguf`) → 16-task val NLL (~30s) → fast CUDA `llama-server` benchmark (~1.5–2.5 min).
   - Hard timeout guard: `2400s` (40 min).
   - Estimated wall time & cost:
     - **Attempt 2 (finishing partial build + first L4 run):** ~2–3 min CPU build (`~$0.04`) + ~6–9 min L4 (`~$0.10–$0.20`) = **~$0.14–$0.24 total** (well inside the `$4.858` remaining budget of the `$5.00` cap).
     - **Warm follow-up ablations (build cached):** ~5s CPU no-op + ~5–7 min L4 = **~$0.08–$0.16 total**.

### Launch Commands (GPU Owner only — runs both stages automatically)

```sh
# 1. Default FFN-only structured pruning (6656 -> 4608, 28 layers, Wanda)
modal run scripts/pruning/modal_prune.py \
  --target-intermediate-size 4608 \
  --drop-swa-layers 0 \
  --method wanda \
  --epochs 3.0

# 2. Optional deeper ablation (FFN 4608 + drop 4 lowest-BI SWA-512 layers -> 24 layers, ~800 MB)
modal run scripts/pruning/modal_prune.py \
  --target-intermediate-size 4608 \
  --drop-swa-layers 4 \
  --method wanda \
  --epochs 3.0
```
