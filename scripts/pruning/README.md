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

## Modal L4 Execution & Cost Estimate (GPU Owner Handoff)

- **Hardware:** Modal `L4` (`$0.80 / hr` = `$0.000222 / s`), volume `spark-loop-a` (reuses cached `/vol/work/base_hf`, `/vol/work/llama.cpp`, `/vol/work/repo`, `/vol/work/pyvenv`).
- **Hard Timeout Guard:** `2400s` (40 min) → worst-case ceiling **`$0.53`**, ~10× under the `$5.00` cap.
- **Estimated Wall Time & Cost (1 run):**
  - One-time CUDA `llama-server` SM-89 build + `base-Q4_K_M.gguf` export (cached on `/vol/work` for all subsequent runs): ~5–7 min (`~$0.07–$0.09`).
  - Wanda calibration (64 synthetic trajectories, no backward): ~15–25s.
  - BF16 LoRA recovery (`r=32, alpha=64, dropout=0.10`, 3 epochs with epoch-level best-val-NLL selection) + CPU merge: ~2.5–3.5 min.
  - Pruned F16 → `Q4_K_M` export + size gate check: ~45s.
  - 16-task val NLL (base + pre-recovery + recovered): ~30s.
  - Fast CUDA `llama-server` benchmark (base vs pruned, 8 val tasks each at ~5–8s/task, fixing iteration 1's slow PyTorch eager `hf_server.py` 90s timeout bug): ~1.5–2.5 min.
  - **Total cold first run:** ~12–16 min (**~$0.16–$0.22**).
  - **Total warm follow-up run (ablation):** ~5–8 min (**~$0.07–$0.11**).

### Launch Commands (Do NOT run until GPU Owner approves)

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
