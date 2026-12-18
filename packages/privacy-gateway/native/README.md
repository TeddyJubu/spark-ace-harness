# 原生推理运行时

运行时使用 Spark llama.cpp 读取逐 token 隐藏特征，在同一进程内完成字符池化和 FP32 定位头推理。使用独立的 GGUF 基座和配套 F32 GGUF LoRA。原始定位头权重、Prompt、阈值、标签顺序及分段设置来自配对模型包。

RC6 的 `runtime-manifest.json` 通过 `base_gguf_variants` 登记受信的 BF16、Q8_0 和 Q4_K_M 基座文件，包含官方标准文件与本地已登记的三种变体。同一类型的值可以是多个受信 SHA256 的数组，不能假设一个类型只有一个哈希。使用者另行准备清单对应的原件及匹配的原始 Spark 分词文件，通过 `--base-model` 选择；三种变体共用同一配对 LoRA、定位头、Prompt 和阈值。

官方文件位于 [ModelScope GGUF 文件页](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B-GGUF/files)：BF16 为 `Spark-X2.6-1.7B.gguf`，Q8_0 为 `Spark-X2.6-1.7B-Q8_0.gguf`，Q4_K_M 为 `Spark-X2.6-1.7B-Q4_K_M.gguf`。原始 `tokenizer.json` 和 `chat_template.jinja` 来自 [原始模型文件页](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B/files)。文件名不参与身份判断，整文件 SHA256 必须匹配清单；相同架构或量化类型不能代替来源和字节校验。新增转换产物需要独立核验后再纳入受信清单。受信身份不代表不同量化具有相同输出质量，Q4_K_M 尚未完成全量质量评测。

在 SparkACEHarness 的「脱敏设置」中，用「原生运行时目录」选择运行库。上游基座、分词文件、配对 LoRA 和定位头各自使用本机路径。完整 Transformers 基座可用于独立命令行的 PyTorch 路径。 [脱敏配置与启动](../README.md#start-sparkaceharness)。

## Apple Silicon 构建与启动

需要 Apple Silicon Mac、原生 arm64 Python 3.11 或更新版本、Xcode Command Line Tools、CMake 3.20 或更新版本，以及包含固定提交的 Spark llama.cpp 本地仓库。构建使用系统 Metal 框架，并把着色器嵌入运行库。请另行准备清单登记的 1.7B GGUF 及同源分词文件。

在 `packages/privacy-gateway` 目录执行以下命令。将示例路径换成实际目录。

```bash
python -m pip install '.[native,serve]'
python native/build_macos.py \
  --llama-source /path/to/spark-llama.cpp \
  --base-model /path/to/Spark-X2.6-1.7B.gguf

python -m privacy_inference serve \
  --backend embedded --engine llama_cpp --device auto --warmup \
  --base-model /path/to/Spark-X2.6-1.7B.gguf \
  --tokenizer-path /path/to/Spark-X2.6-1.7B \
  --model-package /path/to/models/spark-x26-17b-replay65-850 \
  --native-runtime native/darwin-arm64 --host 127.0.0.1 --port 18320
```

构建命令可使用清单登记的 BF16、Q8_0 或 Q4_K_M。默认输出 `native/darwin-arm64`，包含两个 arm64 `.dylib` 和 `runtime-manifest.json`。`--device auto` 会探测可用设备，`--device cpu` 可指定 CPU。Apple Silicon 真机编译和推理待验证。

首次在 Mac 上验收时，先设置 `PRIVACY_NATIVE_TEST_RUNTIME` 指向产物目录并运行 `python -m pytest tests/test_native_runtime.py`，核对 C++ 定位头与冻结分数。然后用 `recognize` 分别测试 `--device auto` 和 `--device cpu`，用同一批输入比较原文端点、实体类别和漏保护字符。将 `--prefix-cache` 与 `--no-prefix-cache` 对照也应覆盖短文、长文和相邻窗口。

## Windows x64 构建

GitHub 源码用户需另行取得或构建 RC6 原生运行库。`pnpm web` 下载的是聊天推理运行时和 `uv`。使用外置预编译运行库时，保留其中的 `spark17_backbone.dll`、`spark17_head.dll`、`runtime-manifest.json` 及配套依赖 DLL，在「原生运行时目录」中选择整个目录。目标机需要 Microsoft Visual C++ 2015–2022 x64 Redistributable。使用 Vulkan 运行库时还需支持 Vulkan 的显卡驱动。

本地构建需要 Visual Studio 2022 C++ Build Tools、可从 PowerShell 调用的 CMake 3.20+，以及 Spark llama.cpp 源码。在 `packages/privacy-gateway` 目录运行以下命令。将 `$sparkLlama` 设为 `XHToken/llama.cpp` 固定提交的干净工作树。源码补丁让骨干保留逐 token 隐藏特征供定位头读取。 [上游 MIT 许可证](LICENSE-llama.cpp)。

```powershell
$sparkLlama = 'C:\path\to\spark-llama.cpp'
$llamaCommit = '4a3635c32fc9f044c2bde9ebeabf50c7e1ec5991'
if ((git -C $sparkLlama rev-parse HEAD) -ne $llamaCommit) { throw 'Check out the required Spark llama.cpp commit' }
$featurePatch = (Resolve-Path -LiteralPath 'native\spark-feature-only.patch').Path
git -C $sparkLlama apply --check $featurePatch
if ($LASTEXITCODE -ne 0) { throw 'Spark source does not match the required patch' }
git -C $sparkLlama apply $featurePatch
if ($LASTEXITCODE -ne 0) { throw 'Unable to apply the Spark patch' }
cmake -S native -B build\native-cpu -G 'Visual Studio 17 2022' -A x64 "-DSPARK_LLAMA_SOURCE=$sparkLlama" -DGGML_CUDA=OFF -DGGML_VULKAN=OFF
if ($LASTEXITCODE -ne 0) { throw 'Runtime configuration failed' }
cmake --build build\native-cpu --config Release --target spark17_backbone spark17_head
if ($LASTEXITCODE -ne 0) { throw 'Runtime build failed' }

$privacyRuntime = (Resolve-Path -LiteralPath 'build\native-cpu\runtime').Path
$privacyManifest = [ordered]@{
  platform = 'win32-x64'
  llama_commit = $llamaCommit
  base_gguf_variants = (Get-Content -LiteralPath 'native\base-variants.json' -Raw | ConvertFrom-Json)
  backbone_dll_sha256 = (Get-FileHash -LiteralPath (Join-Path $privacyRuntime 'spark17_backbone.dll') -Algorithm SHA256).Hash.ToLowerInvariant()
  head_dll_sha256 = (Get-FileHash -LiteralPath (Join-Path $privacyRuntime 'spark17_head.dll') -Algorithm SHA256).Hash.ToLowerInvariant()
}
$privacyManifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $privacyRuntime 'runtime-manifest.json') -Encoding ascii
```

生成的清单保留仓库登记的基座哈希，并记录本次构建的两份 DLL。若采用上游默认 OpenMP 配置，目标机还需 MSVC OpenMP 运行库。回到 SparkACEHarness 仓库根目录运行 `pnpm web`，在「脱敏设置」中选择生成的运行库目录，推理设备设为 CPU。 [本机处理设置](../README.md#本机处理)。

自建 Vulkan 运行库时还需 Vulkan SDK。使用另一个构建目录，配置 `-DGGML_VULKAN=ON`，从该目录的 `runtime` 生成对应清单，再将「推理设备」设为「自动」。已有同版本 CPU MSVC 静态库时可通过 `SPARK_LLAMA_STATIC_BUILD` 复用。

## 文件校验与行为

- 运行时清单记录受信基座变体和两份原生程序文件的 SHA-256。可先用 `python -m privacy_inference verify --engine llama_cpp` 及相应的资产参数检查配置。 [完整命令](../README.md#独立命令行)。
- 配对模型包另含 `adapter/adapter_model.f32.gguf` 与 `adapter/native-manifest.json`。其中 `adapter_source_sha256`、`adapter_config_sha256` 和 `adapter_gguf_sha256` 把 GGUF 文件绑定到原始 adapter 张量和缩放配置。模型包可以独立替换。
- 外部分词文件夹需提供 GGUF 对应 Spark 模型的 `tokenizer.json` 和 `chat_template.jinja`。每次推理验证 GGUF 与配套 tokenizer 的 token IDs 一致。
- 固定系统前缀按 128-token 微批边界复用。请求结束后，原生运行时从活动序列移除正文与模板后缀。前缀不匹配时重新计算。关闭缓存时每次都执行完整前向。
- 正式推理最多接收 2,000 字符和完整提示合计 8,192 tokens。定位头为每个起点扫描最多 315 个候选结束位置，只保留超过阈值的候选供排序解码。数值测试中可以单独计算完整跨度分数矩阵。

从 `packages/privacy-gateway` 运行专项检查时，可设置 `PRIVACY_NATIVE_TEST_RUNTIME` 指向构建产物，然后执行 `python -m pytest tests/test_native_runtime.py`。
