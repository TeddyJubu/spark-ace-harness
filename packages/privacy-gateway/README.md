# 端侧文本脱敏（Privacy Gateway）

SparkACEHarness 内置「文本脱敏」工作台，支持**本机离线**与 **API 服务**双模式运行，并提供**智能脱敏（规则 + 模型 + 策略双通道协同）**与**纯模型定位**两档流程。本机离线模式直接复用本地 **Spark-X2.6-1.7B** GGUF 权重，联合配对训练的 **LoRA 与字符定位头**直出原文敏感跨度；9,000 篇评测（含正式 PII、聊天及长文综合集）中完整脱敏流程达到**实体精确率 97.23%、实体 F1 95.37%、严格位置 F1 92.83%**（执行成功率 100%，实体 F1 领先主流开源脱敏框架 26+ 个百分点），Windows 核显实测中位耗时 **1.35 s/篇**。许可说明见 [LICENSE_STATUS.md](LICENSE_STATUS.md)。

---

## 模型与资产准备

| 资产 | 路径要求 | 获取方式 |
| --- | --- | --- |
| **Spark-X2.6-1.7B GGUF** | 单个 `.gguf` 文件 | 在应用「设置 → 模型」中直接下载或导入（[ModelScope GGUF 仓库](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B-GGUF/files)） |
| **配对分词文件** | 模型包内置 `tokenizer/` 目录 | 随配对模型包分发；也可兼容官方完整基座分词文件（[ModelScope 基座仓库](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B/files)） |
| **脱敏 LoRA 与定位头模型包** | 包含完整清单与权重的模型包目录 | 在「文本脱敏」页面或脱敏设置中一键从 [ModelScope 脱敏模型包仓库](https://www.modelscope.cn/models/XHToken/Spark-X2.6-1.7B-deidentification) 自动拉取（约 134 MB，支持断点续传、SHA-256 校验与本地魔搭缓存复用），也可手动指定本地目录 |
| **平台原生运行时** | 含 `runtime-manifest.json`、骨干库与定位头库的目录 | 使用配套平台预编译运行时，或按 [原生构建说明](native/README.md) 本地构建 |

基座 GGUF 兼容 BF16（`Spark-X2.6-1.7B.gguf`）、Q8_0（`Spark-X2.6-1.7B-Q8_0.gguf`）与 Q4_K_M（`Spark-X2.6-1.7B-Q4_K_M.gguf`），加载前按 `runtime-manifest.json` 中的 `base_gguf_variants` 核验 SHA-256。

脱敏推理复用同源 `chat_template.jinja` 构造输入，并借助 `tokenizer.json` 将定位头输出的 Token 跨度精确回映到原文字符区间。配对模型包目录结构如下：

```text
model-package/
├── manifest.json
├── entity_head.safetensors
├── head_config.json
├── system_prompt.txt
├── tokenizer/
│   ├── tokenizer.json
│   └── chat_template.jinja
└── adapter/
    ├── adapter_model.safetensors
    ├── adapter_config.json
    ├── adapter_model.f32.gguf
    └── native-manifest.json
```

---

## 在 SparkACEHarness 中使用

在仓库根目录执行（需 Node.js 24.11+ 与 pnpm 11）：

```sh
pnpm install --frozen-lockfile
pnpm web
```

在左侧栏点击 **「文本脱敏」** 进入工作台，通过右上角模式胶囊切换运行方式（`本机离线` / `API 服务`）与脱敏模式（`智能脱敏` / `纯模型定位`）。

| 脱敏模式 | 单次上限 | 机制说明 |
| --- | --- | --- |
| **智能脱敏（默认）** | 10,000 字符 | 规则与 1.7B 模型双通道协同，结合分段识别与策略归并，精确映射回原文跨度 |
| **纯模型定位** | 2,000 字符 | 仅按模型输出的实体跨度执行替换 |

### 本机离线模式

在「设置 → 模型」中安装 **Spark-X2.6-1.7B** 后，脱敏工作台自动复用该 1.7B GGUF 基座，不受聊天界面切换其他模型影响。应用数据目录默认位于 macOS `~/.sparkaceharness` 或 Windows `%USERPROFILE%\.sparkaceharness`：

| 资产 | 默认目录 |
| --- | --- |
| 配对模型包 | `<数据目录>/privacy/model-package/`（应用内从魔搭一键下载并校验 SHA-256 后自动落盘） |
| 分词文件 | 优先读取模型包内置 `tokenizer/`，次选 `<数据目录>/privacy/tokenizer/` |
| 原生运行时 | `<数据目录>/privacy/native/<平台目录>/` 或 `packages/privacy-gateway/native/<平台目录>/` |

若资产位于自定义目录，可在脱敏设置的 **「高级路径配置」** 中指定覆盖路径。

- **Windows x64**（`win32-x64` / `win32-x64-vulkan`）：需安装 Microsoft Visual C++ 2015–2022 x64 Redistributable，支持自动探测 Vulkan GPU 或锁定 CPU（见 [Windows 构建说明](native/README.md#windows-x64-构建)）。
- **macOS Apple Silicon**（`darwin-arm64`）：包含 `libspark17_backbone.dylib` 与 `libspark17_head.dylib`，支持自动探测 Metal 或锁定 CPU（见 [Apple Silicon 构建说明](native/README.md#apple-silicon-构建与启动)）。

Python 环境默认通过随仓 `uv` 在后台自动准备（Python 3.13 隔离环境，首次安装后长期复用），也可在高级路径中指定已安装 `native` 与 `web` 依赖的 Python 3.11+ 解释器。

### API 服务模式

在「设置 → 模型」启用 OpenAI 兼容服务后，于脱敏设置中切换为 **API 服务**即可直接复用已配置的接口地址、模型与凭据：

- **Chat Completions（默认）**：配置 `/v1` 根地址时请求 `POST /v1/chat/completions`，对返回的结构化实体与字符跨度严格校验后再执行替换。
- **专用实体跨度接口**：显式填写完整 `/v1/entities` 地址时自动切换至专用跨度协议。

### 输入与结构校验

支持直接粘贴、拖拽或导入 UTF-8 编码的 `.txt` / `.md` 文件，结果支持一键复制或按原格式导出。Markdown 文本内置结构完整性校验，若替换可能破坏文档结构将中止导出并保留原文。

---

## 独立命令行与还原

在 `packages/privacy-gateway` 目录下运行原生推理命令行，支持资产校验、离线脱敏、实体识别与映射还原：

```bash
python -m pip install '.[native]'

# 校验基座、配对模型包与原生运行时完整性
python -m privacy_inference verify \
  --engine llama_cpp --base-model /path/to/base.gguf \
  --model-package /path/to/model-package \
  --native-runtime /path/to/runtime

# 执行双通道智能脱敏（纯模型模式传 --pipeline model_only）
python -m privacy_inference redact --pipeline harness --backend embedded \
  --engine llama_cpp --base-model /path/to/base.gguf \
  --model-package /path/to/model-package \
  --native-runtime /path/to/runtime --input examples/input.txt

# 按同次请求的替换映射表还原原文
python -m privacy_inference restore \
  --input examples/redacted_demo.txt \
  --mapping examples/demo_mapping.json
```

- **PyTorch 后端**：安装 `.[local]` 并传 `--engine torch`、`--base-model <Transformers 目录>`（见 [本地调用示例](examples/local_model.py)）。
- **独立服务模式**：安装 `.[serve]` 后通过 `serve` 子命令暴露 `/healthz`、`/v1/models` 与 `/v1/entities`；命令行连接专用 API 服务可使用 `--backend api --config config/api.example.yaml`（密钥读取 `PRIVACY_GATEWAY_LOCAL_LLM_API_KEY`）。更多配置样例见 [config/](config)。

---

## 测试与离线评测

在 `packages/privacy-gateway` 安装 `.[dev,native,web,serve]` 后运行单元与离线评测：

```bash
python -m pytest -q tests
privacy-evaluate --gold /path/to/gold.jsonl --predictions /path/to/predictions.jsonl --output-dir results/offline
```
