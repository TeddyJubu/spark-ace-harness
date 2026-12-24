# LiteRT-LM / Apple Core AI vs `llama.cpp` Metal Benchmark on Apple M5

- **Date:** 2026-12-24
- **Branch:** `exp/deep-model-pruning` (local only; $0 spend)
- **Verdict:** **NO-GO** for migrating SparkACEHarness local inference on Apple M5 from `llama.cpp` Metal to LiteRT-LM / Apple Core AI today.

## 1. Environment & Toolchain Status

| Component | Observed Value / Status |
| :--- | :--- |
| Hardware | Apple M5 (`Mac17,3`), 10-core CPU (4P + 6E), 16 GiB unified memory, `arm64` |
| macOS | `27.4` (Build `26D5036l`) |
| Xcode / `xcode-select` | `Xcode 27.0` (Build `27A266a`), `/Applications/Xcode.app/Contents/Developer` |
| `CoreAI.framework` | Present in `/System/Library/Frameworks/CoreAI.framework` and Xcode 27.0 SDK |
| `coreai-build` / MetalToolchain | **Missing** (`xcrun -f coreai-build` fails; `xcodebuild -showComponent MetalToolchain` -> `Build Version: 27A266a, Status: uninstalled`). Only required for offline SoC-specific `.aimodelc`; portable `APPLE_SILICON` `.aimodel` compiles on-device on load. |
| System Python / `uv` | Homebrew Python `3.15.3` (no `ai-edge-litert` `cp315` wheel); `uv 0.13.10` |
| Isolated scratch venvs | `/tmp/litert-m5-bench/venv` (CPython `3.13.18`) & `/tmp/litert-m5-bench/venv314` (CPython `3.14.11`) |
| Installed LiteRT packages | `ai-edge-litert==2.5.0`, `ai-edge-litert-sdk-apple-coreai==2.5.0`, `coreai-core==1.0.0`, `litert-lm==0.21.0`, `litert-lm-api==0.21.0`, `litert-lm-builder==0.21.0` |
| Existing `llama-server` | `/opt/homebrew/bin/llama-server` v`1.2.0` (build `13368`, commit `7b923e60a`, AppleClang `arm64`) |
| `litert-torch` (PyPI latest) | `0.12.0` (wheel inspected read-only) |

### Apple Core AI (ANE) Runtime Verification & Caveats

1. **`coreai-core==1.0.0` loads macOS 27.4's local Core AI Framework** (`ComputeUnitKind.available_kinds()` returns `['Neural Engine', 'CPU', 'GPU']`), and `ai-edge-litert-sdk-apple-coreai==2.5.0` ships `libLiteRtDispatch_AppleCoreAI.dylib` (977 KB).
2. **Python 3.13 bug in `ai-edge-litert==2.5.0`**: `ai_edge_litert/aot/vendors/apple_coreai/core/compiler.py:102` evaluates `memoryview[int]` at runtime without `from __future__ import annotations`, raising `TypeError: type 'memoryview' is not subscriptable` on Python 3.11–3.13.
3. **Python 3.14 end-to-end ANE smoke test SUCCEEDED**: On CPython `3.14.11`, portable AOT compilation (`Apple_APPLE_SILICON`) of a minimal `ADD` TFLite model + execution via `CompiledModel` (`HardwareAccelerator.NPU`, `AppleCoreAiComputeUnit.NEURAL_ENGINE`) delegated **1/1 node to `NpuAccelerator` (`hardware_type=4`)** with `max_err=0.0` (3,443 ms including first-run on-device specialization).
4. **LLM NPU blocker**: Running `litert-lm --backend npu` on `Spark-X2.5-1.7B_int4.litertlm` registers `NpuAccelerator`, logs:
   > `W... llm_litert_compiled_model_executor_factory.cc:338] NPU backend requested, but TF_LITE_AUX is not packaged in the model. Using the generic LiteRT compiler-plugin path.`
   and **silently falls back 100% to `TfLiteXNNPackDelegate` (CPU)** (0 ops on ANE).

## 2. Hugging Face `litert-community/Spark-X2.5-1.7B` Inspection

- `Spark-X2.5-1.7B_int4.litertlm` — **1,205.7 MiB** (`1,264,287,744 B`, sha256 `e3441c7c...`): int4 blockwise-32 + OCTAV on linears, externalized int8 embedder (runs on CPU). Downloaded to `/tmp/litert-m5-bench/models/` for benchmarking.
- `Spark-X2.5-1.7B_int8.litertlm` — **1,750.7 MiB** (`1,835,761,664 B`): export-time dynamic per-channel int8 linears + embedding.
- `litert-lm describe` metadata:
  - `Max Context Tokens: 4096` (`Is Dynamic Context: NO`)
  - `Supports Function Call: NO`
  - `Text Backends: CPU GPU` (no NPU artifact shipped)
- **Confirmed M5 backends (via `--verbose` delegation logs)**:
  - `gpu`: **Works** — 100% of graph nodes (1757/1757 prefill, 1591/1591 prefill_1) delegated to `LITERT_WEBGPU` on **Apple M5 Metal** (`arch=metal-3, backend=Metal`).
  - `cpu`: **Works** — 1663/1757 prefill and 1543/1638 decode nodes delegated to `TfLiteXNNPackDelegate`.
  - `npu`: **Silently falls back 100% to CPU XNNPACK** (no `TF_LITE_AUX` / Apple Core AI bytecode in bundle).
- **Bonus observation**: `litert-community/Spark-X2.6-1.7B` also exists (`Spark-X2.6-1.7B_int4-mlp.litertlm`, 1,626.9 MiB; `Spark-X2.6-1.7B_int8.litertlm`, 1,750.7 MiB) with the same constraints: fixed 4,096 context, CPU/GPU only, no tool-calling template branches.

## 3. Apples-to-Apples M5 Speed & RAM Benchmark

> **Architecture comparability caveat:** `Spark-X2.5-1.7B` (LiteRT) and `Spark-X2.6-1.7B` (`llama.cpp`) share the identical `spark2_5` 1.71B architecture (28 layers, `H=2048`, `FFN=6656`, 8Q/2KV `head_dim=256`, 3:1 SWA-512, 131,072 vocab) but differ in post-training weights and embedding quantization (`Spark-X2.6-1.7B-Q4_K_M.gguf` stores untied `BF16` `token_embd` + `Q8_0` `output.weight` & `attn_output`, whereas `Spark-X2.5-1.7B_int4.litertlm` uses int4 blockwise-32 linears + externalized int8 embedder). Speed and RAM are apples-to-apples; task accuracy is not.

- **Protocol** (`scripts/pruning/bench_litert_vs_llamacpp.py`): Identical prompts (`temperature=0.0`, thinking disabled, `max_output_tokens=256`, 1 warmup + 3 timed runs, `cache_prompt=false` with `cache_n=0` verified on every `llama.cpp` run, fresh `Conversation` per LiteRT-LM run). Both engines tokenized to **exactly 64 tokens** (short) and **1,752 tokens** (long), and generated **256 coherent output tokens** on every run.
- **Memory measurement**: External `/usr/bin/time -l` reporting both `maximum resident set size` (Max RSS, which includes mmap'd GGUF file pages on `llama.cpp`) and macOS `peak memory footprint` (`phys_footprint`, capturing anonymous/Metal allocations).

### Short Prompt (64 prompt tokens -> 256 output tokens)

| Runtime / Model / Ctx | File (MiB) | Peak RSS (MiB) | Peak Footprint (MiB) | TTFT Med / Mean (s) | Prefill Med / Mean (tok/s) | Decode Med / Mean (tok/s) | Coherent |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp` Metal — Base Spark-X2.6 Q4_K_M (4K) | 1686.8 | 1862.6 | **282.7** | **0.110** / 0.111 | 590.3 / 586.2 | 79.6 / 79.4 | Yes |
| `llama.cpp` Metal — Base Spark-X2.6 Q4_K_M (32K) | 1686.8 | 2265.9 | 676.9 | 0.112 / 0.117 | 579.0 / 561.5 | 73.1 / 71.6 | Yes |
| `llama.cpp` Metal — Pruned ffn5632 Q4_K_M (4K) | **954.4** | 1156.5 | 283.8 | 0.176 / 0.180 | 372.8 / 373.1 | 63.5 / 63.8 | Yes |
| `llama.cpp` Metal — Pruned ffn5632 Q4_K_M (32K) | **954.4** | 1611.9 | 678.0 | 0.153 / 0.156 | 422.2 / 414.8 | 63.1 / 58.4 | Yes |
| `litert-lm` GPU (Metal/WebGPU) — Spark-X2.5 int4 (4K, warm cache) | 1205.7 | **775.4** | 1015.1 | 0.118 / 0.117 | **595.8** / 605.5 | **92.4** / 92.8 | Yes |
| `litert-lm` CPU (XNNPACK) — Spark-X2.5 int4 (4K) | 1205.7 | 1914.7 | 1112.6 | 0.385 / 0.408 | 181.8 / 172.7 | 30.1 / 29.5 | Yes |

### Long Prompt (1,752 prompt tokens -> 256 output tokens)

| Runtime / Model / Ctx | File (MiB) | Peak RSS (MiB) | Peak Footprint (MiB) | TTFT Med / Mean (s) | Prefill Med / Mean (tok/s) | Decode Med / Mean (tok/s) | Coherent |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp` Metal — Base Spark-X2.6 Q4_K_M (4K) | 1686.8 | 1862.6 | **282.7** | **0.919** / 0.922 | **1923.5** / 1919.9 | 76.5 / 75.4 | Yes |
| `llama.cpp` Metal — Base Spark-X2.6 Q4_K_M (32K) | 1686.8 | 2265.9 | 676.9 | 0.965 / 1.003 | 1831.8 / 1766.9 | 68.5 / 70.9 | Yes |
| `llama.cpp` Metal — Pruned ffn5632 Q4_K_M (4K) | **954.4** | 1156.5 | 283.8 | 1.468 / 1.461 | 1203.2 / 1222.0 | 57.3 / 59.7 | Yes |
| `llama.cpp` Metal — Pruned ffn5632 Q4_K_M (32K) | **954.4** | 1611.9 | 678.0 | 1.774 / 1.753 | 1023.1 / 1024.6 | 50.6 / 49.5 | Yes |
| `litert-lm` GPU (Metal/WebGPU) — Spark-X2.5 int4 (4K, warm cache) | 1205.7 | **775.4** | 1015.1 | 2.667 / 2.667 | 659.8 / 659.7 | **85.8** / 85.9 | Yes |
| `litert-lm` CPU (XNNPACK) — Spark-X2.5 int4 (4K) | 1205.7 | 1914.7 | 1112.6 | 11.504 / 11.945 | 152.9 / 148.2 | 21.4 / 21.8 | Yes |

### Important Benchmark Observations

- **Cold-cache & thermal caveat on `litert-lm` GPU**: On its first cold run (compiling WebGPU/Metal shaders immediately after 4 consecutive `llama-server` GPU runs), `litert-lm` GPU took `init=6.58 s`, reached `1191.5 MiB` Peak RSS (`1155.8 MiB` footprint), and throttled to `67.2 tok/s` short decode / `473.1 tok/s` long prefill / `53.1 tok/s` long decode. The table above shows the fair warm-cache, cooled-M5 measurement (`init=0.72 s`, `775.4 MiB` RSS, `92.4`/`85.8 tok/s` decode, `659.8 tok/s` long prefill).
- **Why `pruned-Q4_K_M.gguf` is slower than Base `Spark-X2.6-1.7B-Q4_K_M.gguf` despite being 43% smaller**: GGUF header inspection shows Base keeps `output.weight` (131,072 vocab) and `attn_output` in `Q8_0` (untied `BF16` `token_embd`), whereas Attempt 11 pruned ties `token_embd`/`output` in `Q6_K` and quantizes `attn_output` to `Q4_K`; Metal's `Q6_K` matvec on the 131k-vocab LM head is slower than `Q8_0`.
- **Memory nuance**: `llama.cpp` mmaps GGUF weights, so OS file-cache pages inflate `Max RSS` (`1862.6 MiB` at 4K) while anonymous `peak memory footprint` is only **`282.7 MiB`** (`676.9 MiB` at 32K). `litert-lm` GPU copies weights into WebGPU/Metal allocations, giving lower `Max RSS` (`775.4 MiB` warm) but **3.6x higher anonymous `peak memory footprint` (`1015.1 MiB`)** even at 4K context.

## 4. Feasibility Probes

### `litert-lm serve` & OpenAI Tool-Call Probe
- `GET /v1/models` -> HTTP `200`, valid OpenAI `object: "list"`.
- `POST /v1/chat/completions` (plain chat) -> HTTP `200`, valid OpenAI `chat.completion` (`"Hello, welcome, glad"`).
- `POST /v1/chat/completions` (with `tools: [get_weather]`, `tool_choice: "auto"`):
  - **FAILED to emit a tool call**: returned HTTP `200`, `finish_reason: "stop"`, `tool_calls: null`, `prompt_tokens: 31` (the tool JSON schema was silently omitted from the prompt), and plain prose (`"I'm unable to retrieve real-time weather data directly. You can use the **get_weather** tool..."`).
  - Root cause: `Spark-X2.5-1.7B_int4.litertlm` declares `Supports Function Call: NO`, and both community Spark `.litertlm` repos omit tool-calling Jinja template branches. (Additionally, upstream README documents known LiteRT-LM multi-turn KV-cache zero-embedding issues for externalized-embedder int4 bundles and trailing-punctuation drops at EOS.)

### `litert-torch==0.12.0` Pruned `ffn5632` (`spark2_5`) Conversion Feasibility
- **No out-of-the-box `spark2_5` support**: Zero mentions of `spark` across all 609 files in `litert_torch-0.12.0-py3-none-any.whl` (no `ModelExtension` or example).
- **Custom `intermediate_size=5632` (CPU/GPU export)**: **Feasible with custom engineering.** `export_hf` loads generic `AutoModelForCausalLM(..., trust_remote_code=True)` and reads `intermediate_size` dynamically from `config.json`. However, `modeling_spark.py` must be patched to route attention through transformers' registered attention interface (as in `john-rocky/hf-to-litertlm`), and we would also have to build custom tool-calling Jinja templates/metadata and test whether 32K KV-cache export is viable on Metal.
- **Apple Core AI (ANE) LLM export**: **NOT SUPPORTED.** `litert_torch/generative/export_hf/experimental/npu_export/configs/vendor_configs.py` only supports `qualcomm`, `mediatek`, `intel`, `google_tensor`, and `samsung` — there is no Apple Core AI LLM export pipeline in `litert-torch 0.12.0`.

## 5. Go / No-Go Verdict

**NO-GO** for switching SparkACEHarness on Apple M5 from `llama.cpp` Metal to LiteRT-LM / Apple Core AI:

1. **No Apple Core AI (ANE) LLM acceleration exists today**: `ai-edge-litert 2.5.0` can run toy AOT ops on M5 ANE (on Python 3.14 only), but `litert-torch 0.12.0` has no Apple Core AI LLM export target, no ANE Spark bundle exists, and `litert-lm --backend npu` silently falls back 100% to CPU.
2. **2.9x slower long-prompt prefill**: At 1,752 prompt tokens, `litert-lm` GPU (Metal/WebGPU) prefills at **659.8 tok/s (`2.67 s` TTFT)** vs `llama.cpp` Metal's **1,923.5 tok/s (`0.92 s` TTFT)** (and **1,831.8 tok/s** even at 32K context). Agentic SparkACEHarness turns are prefill-dominated.
3. **Production blockers**: Community Spark `.litertlm` bundles are hard-capped at **4,096 context** (SparkACEHarness needs **32,768**), fail OpenAI tool calling (`Supports Function Call: NO`), and consume **3.6x more anonymous `peak memory footprint`** at 4K (`1,015 MiB` vs `283 MiB`).
4. **Only positive signal**: Warm `litert-lm` GPU decode reached `85.8–92.4 tok/s` (+12–16% vs `llama.cpp` Base `76.5–79.6 tok/s`, aided by int4 vs BF16/Q8_0 embeddings) with lower mmap-inclusive Max RSS (`775 MiB`), which does not justify the 2.9x prefill regression and missing ANE/32K/tool-call stack.

**Revisit only when** `litert-torch` adds native Apple Core AI (`npu:apple_coreai`) LLM split-cache export with >=32K context and native tool-calling support in `litert-lm`.
