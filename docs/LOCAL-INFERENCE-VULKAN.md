# On-Device Inference & Hardware Acceleration

SparkACEHarness runs local inference directly on laptop hardware with zero cloud dependency, shipping prebuilt, SHA-256-verified inference runtimes for **macOS ARM64 (Metal)** and **Windows x64 (Vulkan + DSpark generation acceleration)**.

## Runtime Backends & Acceleration Stack

| Platform | Default Backend | Acceleration Layers | Distribution |
| --- | --- | --- | --- |
| **macOS ARM64** | Apple Metal | Native Metal GPU offload with automatic layer fitting | Prebuilt GitHub Release archive, verified against `runtime-manifest.json` |
| **Windows x64** | Vulkan (Intel / AMD / NVIDIA iGPU & dGPU) | `token32 V8` KV-cache layout + **DSpark D3** generation acceleration (default on for supported GPUs) | Prebuilt GitHub Release archive, verified against `runtime-manifest.json` |
| **CPU Fallback** | Multi-threaded CPU | Automatic multi-ISA GGML CPU backends | Bundled in the same prebuilt archive |

All model weights and acceleration components are integrity-checked by SHA-256 on download, import, and load (`resources/local-model/catalog.json` and `resources/local-model/runtime.json`).

---

## Windows Vulkan KV Optimization & DSpark Generation Acceleration

Standard local inference stacks are typically tuned for discrete server GPUs. On thin-and-light Windows office laptops with integrated GPUs (UMA shared memory), memory bandwidth during long-context decode becomes the primary bottleneck. SparkACEHarness addresses this in two layers:

1. **Quantized KV-Cache Layout (`token32 V8`)**
   - Uses global `Q8_0` K/V cache with `FP16` sliding-window attention and packs global V tensors in 32-token blocks (`VPLANE_PACK_V8` / `flash_attn_vplane_q8`) to maximize integrated-GPU memory coalescing and long-context decode throughput.
   - Hardware capability probing checks FP16 support, integer dot product, subgroup operations (`clustered`, `shuffle`, `vote`, subgroup width ≥ 8), workgroup size (≥ 128 threads), shared memory (≥ 32 KiB), and storage buffer descriptor limits across Intel, AMD, and NVIDIA Vulkan adapters.
2. **DSpark D3 Generation Acceleration**
   - Uses a compact companion draft model (`Q8_0`, ~404 MB, auto-quantized and SHA-256 verified from the pinned upstream draft) to accelerate multi-token generation while preserving main-model distribution fidelity.
   - Enabled by default on supported GPUs via the **Generation Acceleration** toggle on the **Spark-X2.6-1.7B** card in **Settings → Models**. When downloading 1.7B on a supported Vulkan device, acceleration assets are prepared automatically in parallel.
   - For greedy-decoding requests that cannot use the probabilistic draft sampling kernel, the engine seamlessly falls back to the main model within the same live process and KV cache—no restart or cache flush required.

---

## Automatic Capability Probing & Graceful Fallback

In **Settings → Models → Parameters → KV Cache Layout**, the default mode is `auto`. Hardware capabilities are probed per adapter, and every optimization stage degrades cleanly without breaking user sessions:

| Configured Mode | Execution & Fallback Chain |
| --- | --- |
| `auto` or `token32` | Probed Vulkan device tries `token32 V8` → `Q8_0` → runtime default (`FP16`). Multi-GPU selection intersects capabilities across selected devices. |
| `q8` (or adapter supports Q8 only) | `Q8_0` → runtime default (`FP16`). |
| `f16`, CPU (`device=none`), `gpuLayers=0`, or macOS Metal | Runtime default KV cache. |
| **DSpark D3** (`generationAcceleration: true`) | Activates when 1.7B draft assets are verified, free memory is sufficient, and the selected Vulkan adapter reports `dspark=1` with `token32 V8` active. Any initialization failure falls back cleanly to main-model V8 and then the KV chain above. |

Warmup verifies that the target kernels (`token32 V8 enabled`, `dispatched VPLANE_PACK_V8`, `dispatched flash_attn_vplane_q8`) actually dispatch on the selected adapter. Process exit, warmup timeout, or pre-first-chunk failure triggers automatic fallback and caches the verified layout for the active `(device, driver, runtime, model, settings)` tuple.

---

## Integrated-GPU Benchmarks (Windows Office Laptop)

Measured on a standard Windows office laptop with **Intel Arc integrated GPU (`8086:7d55`, driver `32.0.101.6078`, UMA)** running **Spark-X2.6-1.7B (`Q4_K_M`, 1.65 GB)** with 29/29 layers offloaded on `Vulkan0`. All paired runs use identical request SHA-256, seeds, cache hits, and fixed output length.

### 1. Long-Context KV Acceleration (`Q8_0` vs. `token32 V8`, DSpark off)

Median across 3 paired runs per context length (global `Q8_0` K/V, sliding-window `FP16`, Flash Attention, 512 appended tokens, 128 generated tokens):

| Context Length | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode Speedup | Total Time (s) | Wall-Time Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short QA | 474 → 481 | 53.30 → 52.51 | 29.07 → 31.55 | **+8.5%** | 2.64 → 2.60 | **−1.5%** |
| 8K | 2,427 → 2,151 | 211.40 → 238.64 | 24.98 → 24.03 | −3.8% | 7.53 → 7.17 | **−4.7%** |
| 16K | 3,732 → 3,367 | 137.61 → 152.52 | 21.33 → 24.52 | **+15.0%** | 9.69 → 8.56 | **−11.8%** |
| 32K | 5,092 → 4,544 | 100.72 → 113.03 | 16.08 → 21.72 | **+35.1%** | 13.43 → 10.12 | **−24.7%** |

As context grows from 16K to 32K, `token32 V8` delivers up to **+35.1% faster decode** and **24.7% lower total latency** directly on integrated graphics.

### 2. DSpark D3 Generation Acceleration (Fixed 1,024-Token Generation)

Paired runs generating 1,024 tokens with identical request hash and seed on the same Intel Arc iGPU:

| Workload | `Q8_0` Total | `token32 V8` Total | `V8 + DSpark D3` Total | D3 Speedup vs. V8 | Draft Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long QA (`QA-02`) | 41.49 s | 41.08 s | **27.37 s** | **−33.4%** | 71.3% |
| Document Analysis (`EX-02`) | 43.28 s | 48.73 s | **32.83 s** | **−32.6%** | 63.0% |

Combining `token32 V8` with **DSpark D3** cuts 1,024-token generation wall time by **~33%** on an integrated-GPU office laptop.

### 3. Numerical & Stability Verification

- GPU V8 pack, gather, attention (single-batch and multi-batch decode), and prefill shaders are validated against FP64 CPU reference tests (`test-vulkan-vplane --gpu-v8` and `--gpu-prefill-v8`) up to 131K KV length, with max NRMSE ≤ `0.0068` on decode and ≤ `0.0021` on prefill.
- Half-precision scale rounding uses explicit round-to-nearest-even (including subnormals) to keep GPU and CPU quantization behavior consistent across GPU vendors.

---

## Building from Source & Smoke Verification

Most users do not need to compile anything—`pnpm web` automatically fetches the pinned prebuilt runtime archive. To build or verify locally on Windows x64 (requires MSVC C++ Build Tools, CMake, and LunarG Vulkan SDK):

```powershell
pnpm install --frozen-lockfile
pnpm runtime:build
pnpm check
```

To smoke-test the local Vulkan runtime against a downloaded `Spark-X2.6-1.7B-Q4_K_M.gguf` model:

```powershell
node scripts/smoke-local-vulkan.mjs .cache/smoke-auto <path-to-model.gguf> --expect-layout token32
node scripts/smoke-local-vulkan.mjs .cache/smoke-fallback <path-to-model.gguf> --fail-v8 --expect-layout q8
```

For custom mirrors, offline installation, and CI runtime release workflows, see [Configuration](CONFIGURATION.md) and [Releasing](RELEASING.md).
