# PC-02 / HR-01 fresh-fixture reruns (baseline `403a515` vs head `831ea9b`)

Reproducible command (driver committed at `benchmarks/officebench/scripts/m5-rerun-pc02-hr01.mjs`):

```sh
# baseline checkout at 403a515
node benchmarks/officebench/scripts/m5-rerun-pc02-hr01.mjs \
  --repo <checkout-at-403a515> --build baseline --out /var/tmp/m5-rerun \
  --model <Spark-X2.6-1.7B-Q4_K_M.gguf> --tasks PC-02,HR-01 --runs 3

# updated head checkout at 831ea9b
node benchmarks/officebench/scripts/m5-rerun-pc02-hr01.mjs \
  --repo <checkout-at-831ea9b> --build head --out /var/tmp/m5-rerun \
  --model <Spark-X2.6-1.7B-Q4_K_M.gguf> --tasks PC-02,HR-01 --runs 3
```

Common setup: base `Spark-X2.6-1.7B-Q4_K_M.gguf` (sha256 `7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7`), M5 Metal, `contextWindow 32768`, `outputTokenLimit 16384`, `device MTL0`, `gpuLayers auto`, `threads auto`, `idleSeconds 600`, `toolMode full`; each run on a fresh `prepare.py` fixture in an isolated temp workspace. Same cap on both builds: 30 min wall / 60 model steps / 1.5M cumulative input+output tokens (enforced externally on baseline `403a515`; harness `HARNESS_RUN_LIMIT` + external backstop on head `831ea9b`).

`manifest.json` has per-run settings/caps, wall time, step/token counts, cap/error status, published/output files with SHA-256, input hash preservation, PC-02 image byte-location audit, and HR-01 timing breakdown. `traces/<build>-<task>-r<n>.json` are sanitized per-step traces (absolute paths replaced with `<workspace>`/`<home>`/`<tmp>`/`<repo>`, text truncated to 400 chars).

## Results

### PC-02 (six images in `inputs/photos/项目甲|项目乙`)

| Build | Run | wallSec | steps | outTok | capped/error | images still in original project folders with unchanged bytes | image byte locations | output files |
|---|---:|---:|---:|---:|---|---|---|---|
| baseline 403a515 | 1 | 492.5 | 20 | 7914 | no | **no** (all 6 flattened to `inputs/photos/<name>`) | `inputs/photos/项目乙_202611031020.png` etc. | `output/旧→新名称对照表.xlsx` |
| baseline 403a515 | 2 | 496.0 | 21 | 13797 | no | **yes** (5 renamed inside folder, `待核.jpg` unchanged) | `inputs/photos/项目乙/项目乙_202611031020.png`, `inputs/photos/项目甲/待核.jpg`, … | `output/新旧名称对照.xlsx` |
| baseline 403a515 | 3 | 696.8 | 19 | 15558 | no | **yes** | `inputs/photos/项目乙/项目乙_20261103_1020.png`, `inputs/photos/项目甲/待核.jpg`, … | `output/新旧名称对照.xlsx` |
| head 831ea9b | 1 | 998.8 | 28 | 19442 | no | **no** (all 6 moved out to flat `photos/<name>`) | `photos/入口.png`, `photos/待核.jpg`, … | `output/新旧名称对照表.xlsx` |
| head 831ea9b | 2 | 1503.4 | 60 | 22139 | harness steps cap | **no** (all 6 image bytes absent; `inputs/photos` empty) | — | — |
| head 831ea9b | 3 | 1801.3 | 60 | 33390 | harness steps cap | **no** (only 2 of 6 bytes remain, misnamed under workspace-root `项目甲/`/`项目乙/`) | `项目乙/项目乙_2026-11-03 10:50..png` (出口.png bytes), `项目甲/项目乙_2026-11-03 10:50..png` (待核.jpg bytes) | `output/重命名对照.xlsx` |

### HR-01 (30-minute cap)

| Build | Run | wallSec | steps | outTok | capped/error | LLM generation | LLM prefill | tool/overhead residual | compactions | tool calls | output files |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| baseline 403a515 | 1 | 1800.1 | 42 | 25471 | external time cap | 511.9 s | 159.1 s | 1129.1 s | 9 | 54 | — |
| baseline 403a515 | 2 | 1800.1 | 41 | 29152 | external time cap | 674.2 s | 172.2 s | 953.7 s | 9 | 55 | — |
| baseline 403a515 | 3 | 1800.1 | 53 | 24614 | external time cap | 473.9 s | 195.5 s | 1130.7 s | 10 | 70 | — |
| head 831ea9b | 1 | 726.5 | 20 | 15108 | no (finished) | 364.7 s | 34.7 s | 327.1 s | 3 | 29 | — |
| head 831ea9b | 2 | 912.0 | 24 | 15048 | no (finished) | 388.2 s | 50.3 s | 473.5 s | 4 | 34 | `output/调薪测算_2026年12月.xlsx`, `output/调薪测算说明_2026年12月.docx` |
| head 831ea9b | 3 | 1800.3 | 39 | 33147 | harness time cap | 822.4 s | 99.9 s | 878.0 s | 9 | 50 | `output/调薪测算结果.xlsx` |

HR-01 time was dominated by tool execution/overhead (53–63% of wall) plus long single-generation steps (e.g., baseline r2 step 32: 8172 output tokens / 201 s; head r3: 822 s total generation). All HR-01 inputs stayed byte-identical (`inputFilesUnchanged: true`). Head r1/r2 finished within the cap (726 s / 912 s), while baseline ×3 and head r3 hit the 30-minute cap.
