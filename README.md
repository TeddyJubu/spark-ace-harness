<div align="center">

<p>
  <img src="docs/assets/logo.svg" alt="SparkACEHarness Logo" width="52" />
</p>

<h1>SparkACEHarness</h1>

<p><sub><strong>Edge–Cloud Asymmetry · High-Floor, Low-Burden On-Device Agent Harness</strong></sub></p>

<br/>

<img src="docs/assets/readme/hero.webp" alt="SparkACEHarness: Edge-Cloud Asymmetry — 1.7B + Cloud-Style Harness vs. 1.7B + SparkACEHarness" width="100%" />

<br/><br/>

<p>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Model-Spark--X2.6--1.7B-6366F1?style=flat-square&labelColor=18181B" alt="Model" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-3F3F46?style=flat-square&labelColor=18181B" alt="Platform" /></a>
  <a href="docs/LOCAL-INFERENCE-VULKAN.md"><img src="https://img.shields.io/badge/Acceleration-Metal%20%7C%20Vulkan%20%2B%20DSpark-4F46E5?style=flat-square&labelColor=18181B" alt="Acceleration" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-16A34A?style=flat-square&labelColor=18181B" alt="License" /></a>
</p>

<p>
  <b>English</b> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="#benchmark">Benchmark</a> &nbsp;·&nbsp;
  <a href="#key-highlights">Key Highlights</a> &nbsp;·&nbsp;
  <a href="#sparkaceharness-design-philosophy">Design Philosophy</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#documentation">Documentation</a>
</p>

</div>

<br/>

## What is SparkACEHarness

> [!IMPORTANT]
> **Edge–Cloud Asymmetry is the first principle of on-device agent harnesses.**

On-device models are everywhere—yet why can your laptop still not run a reliable local agent? As the industry embraces **Unhobbling** (inspired by Claude Code and MiniMax Code) and copies minimal, rule-free shells onto local hardware, porting a trillion-parameter cloud harness straight onto a **1.7B** laptop model causes complex task success to plunge to **21.3%**.

Today we open-source **SparkACEHarness** in full—a **High Floor, Low Burden** reference paradigm and production implementation that lets **1.7B** reliably ship complex multi-step work on an ordinary office laptop, running locally in three commands.

<br/>

<table width="100%">
  <tr>
    <td align="center" width="25%">
      <h3>90%</h3>
      <sub>1.7B office-usable rate (20-task suite)</sub>
    </td>
    <td align="center" width="25%">
      <h3>70%</h3>
      <sub>Strict pass rate (100% completion)</sub>
    </td>
    <td align="center" width="25%">
      <h3>1.7B</h3>
      <sub>1.65 GB weights · 16 GB laptop ready</sub>
    </td>
    <td align="center" width="25%">
      <h3>−33%</h3>
      <sub>DSpark wall-time · +35.1% iGPU decode</sub>
    </td>
  </tr>
</table>

<br/>

### Benchmark

On the open-sourced **[Spark-ACE OfficeBench V1.1](benchmarks/officebench/README.md)** 20-task multi-format office benchmark (document synthesis, spreadsheet calculation, slide review, cross-format policy Q&A, and local file operations—[dataset & reproduction guide](benchmarks/officebench/README.md#quick-start)), running **Spark-X2.6-1.7B (`Q4_K_M`)** 100% offline end to end:

| Natural Delivery | Office-Usable | Strict Pass | Latency (Median / Mean) | Avg Tokens / Task (In / Out) | Avg Tool Calls |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **100%** *(20/20)* | **90%** *(18/20)* | **70%** *(14/20)* | **77.3 s** / 147.3 s | **116.6K** / **7.8K** | **14.9** |

<sub>Environment: Apple M4 Pro (48 GB unified memory, Metal), Spark-X2.6-1.7B <code>Q4_K_M</code>, default 256K context, fully offline with zero external API calls (latency varies with hardware and context window). Definitions: <strong>Natural Delivery</strong> = completed with zero timeouts/crashes and valid on-disk deliverables; <strong>Office-Usable</strong> = directly usable or needing only minor edits; <strong>Strict Pass</strong> = all business rules, calculations, and output formats verified exact on first pass. Input tokens reflect cumulative multi-step logical prompt volume (prefixes are reused locally via KV Prompt Cache; median total 99.3K tokens/task).</sub>

<br/>

### Key Highlights

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h4>1.7B Shipping Real Long-Horizon Work</h4>
      <p>An on-device execution harness for small models—research, spreadsheet calculation, formatted Word reports, and file updates verified on disk instead of self-reported.</p>
      <p><kbd>docx</kbd> <kbd>xlsx</kbd> <kbd>pptx</kbd> <kbd>pdf</kbd> <kbd>Disk-Verified</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>Ready on a 16 GB Office Laptop</h4>
      <p>Zero-compile local runtime optimized for macOS Metal and Windows iGPU Vulkan / DSpark—no discrete GPU required, keeping sensitive files on device.</p>
      <p><kbd>macOS Metal</kbd> <kbd>Windows Vulkan</kbd> <kbd>DSpark</kbd></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>Cloud-Distilled Skills for Edge</h4>
      <p>Stop making small models rediscover workflows from scratch—solve a complex task once in the cloud, distill it into a validated skill, and run recurring batches offline on local 1.7B; <strong>cloud explores the ceiling, edge holds the floor</strong> (<a href="packages/skill-cloud-edge-v0.1/README.md">Skill Package</a>).</p>
      <p><kbd>Cloud-to-Edge</kbd> <kbd>skill-from-success</kbd> <kbd>Edge QA</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>Same-Base On-Device Text Redaction</h4>
      <p>No plaintext leaks and no extra security LLM—reuses local 1.7B weights with a joint LoRA and span head via rule + model dual-channel detection (<strong>98.91% precision, 98.48% F1</strong>; 10K-char Markdown-safe) before data leaves your device (<a href="packages/privacy-gateway/README.md">Docs</a>).</p>
      <p><kbd>98.91% Precision</kbd> <kbd>98.48% F1</kbd> <kbd>Shared Base</kbd></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>On-Device Office Agent Benchmark</h4>
      <p>Move beyond chat leaderboards and single-turn toy prompts—<strong>Spark-ACE OfficeBench V1.1</strong> sets a file-grounded evaluation standard across 6 office formats, rule boundaries, and disk verification so small models and harnesses can be compared reproducibly (<a href="benchmarks/officebench/README.md">Get Benchmark</a>).</p>
      <p><kbd>Spark-ACE OfficeBench</kbd> <kbd>Disk-Verified</kbd> <kbd>Reproducible</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>Model-Agnostic &amp; Open Ecosystem</h4>
      <p>A reusable on-device harness reference—ships with <strong>Spark-X2.6-1.7B</strong> and works with any local GGUF or OpenAI-compatible endpoint; native MCP and Agent Skills support under Apache-2.0.</p>
      <p><kbd>GGUF</kbd> <kbd>MCP</kbd> <kbd>Agent Skills</kbd> <kbd>Apache-2.0</kbd></p>
    </td>
  </tr>
</table>

<br/>

### SparkACEHarness Design Philosophy

> In the cloud, the system **steps back** to give the model freedom; on device, the system **steps forward** to deliver certainty to the user.

<br/>

<table width="100%">
  <tr>
    <td width="46%" valign="middle">
      <p><kbd>01</kbd> &nbsp;<strong>Behavior Bounds: Hard Control over Soft Prompting</strong></p>
      <p><sub><em>Cloud Unhobbling: guides via prompts and retries whole turns on drift.</em></sub></p>
      <ul>
        <li><strong>Budget Forcing</strong>: converts runaway thoughts into action in-step</li>
        <li><strong>Recent-Step Shaping</strong>: keeps only the latest reasoning out of long context</li>
        <li><strong>Stream Repetition Guard</strong>: cuts tail loops immediately with zero history pollution</li>
      </ul>
      <p>……</p>
    </td>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-1-decode.webp" alt="1. Behavior Bounds: Hard Control over Soft Prompting" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-2-attention.webp" alt="2. Attention Management: Curated Facts over Raw Accumulation" width="100%" />
    </td>
    <td width="46%" valign="middle">
      <p><kbd>02</kbd> &nbsp;<strong>Attention Management: Curated Facts over Raw Accumulation</strong></p>
      <p><sub><em>Cloud Unhobbling: retains full history and relies on massive windows.</em></sub></p>
      <ul>
        <li><strong>Per-Turn Skill Routing</strong>: locks the active skill surface to preserve Prompt Cache</li>
        <li><strong>Live Task-State Card</strong>: injects objective facts each step without prescribing decisions</li>
        <li><strong>Offload &amp; Bad-Arg Fold</strong>: offloads stale tool outputs and folds failed args to keep attention sharp</li>
      </ul>
      <p>……</p>
    </td>
  </tr>
  <tr>
    <td width="46%" valign="middle">
      <p><kbd>03</kbd> &nbsp;<strong>Capability Split: High-Floor Skills over Freehand Scripts</strong></p>
      <p><sub><em>Cloud Unhobbling: hands over long docs and lets the model write ad-hoc scripts.</em></sub></p>
      <ul>
        <li><strong>Declarative Structured Skills</strong>: model states intent while deterministic code handles math and layout</li>
        <li><strong>Schema Auto-Repair</strong>: heals malformed calls pre-validation and reports unfixable errors without echoing bad args</li>
        <li><strong>Execution Guardrails</strong>: Office-native reading, repeated-error steering, and bounded shell watchdogs</li>
      </ul>
      <p>……</p>
    </td>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-3-skills.webp" alt="3. Capability Split: High-Floor Skills over Freehand Scripts" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-4-delivery.webp" alt="4. Objective Verification: Disk Facts over Self-Report" width="100%" />
    </td>
    <td width="46%" valign="middle">
      <p><kbd>04</kbd> &nbsp;<strong>Objective Verification: Disk Facts over Self-Report</strong></p>
      <p><sub><em>Cloud Unhobbling: treats the model's final summary as completion.</em></sub></p>
      <ul>
        <li><strong>Disk Delivery Gate</strong>: inspects generated files on disk before settling</li>
        <li><strong>Defect Detection</strong>: catches unpublished outputs, empty sheets, broken files, and unfilled placeholders</li>
        <li><strong>Targeted Auto-Rework</strong>: sends defective deliverables back until objective checks pass</li>
      </ul>
      <p>……</p>
    </td>
  </tr>
  <tr>
    <td width="46%" valign="middle">
      <p><kbd>05</kbd> &nbsp;<strong>On-Device Foundation: Local Acceleration over Cloud Clusters</strong></p>
      <p><sub><em>Cloud Unhobbling: depends on remote GPU clusters and persistent cloud sessions.</em></sub></p>
      <ul>
        <li><strong>Fresh Kernel per Turn</strong>: isolated local process per turn with zero crash or upgrade residue</li>
        <li><strong>Hardware Inference Acceleration</strong>: macOS Metal, Windows integrated-GPU Vulkan, and DSpark generation acceleration</li>
      </ul>
      <p>……</p>
    </td>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-5-foundation.webp" alt="5. On-Device Foundation: Local Acceleration over Cloud Clusters" width="100%" />
    </td>
  </tr>
</table>

<br/>

## Quick Start

<p>
  <kbd>Node.js 24.11+</kbd> &nbsp;
  <kbd>pnpm 11</kbd> &nbsp;
  <kbd>macOS ARM64</kbd> &nbsp;
  <kbd>Windows x64</kbd> &nbsp;
  <kbd>Zero-Compile</kbd>
</p>

```sh
git clone https://github.com/XHToken/spark-ace-harness.git && cd spark-ace-harness
pnpm install --frozen-lockfile
pnpm web
```

First launch automatically fetches the prebuilt inference runtime and opens the local web UI. Download or import a GGUF in **Settings → Models** to start using the local agent and the sidebar **Text Redaction** workspace.

<br/>

## Documentation

Engineering specifications, capability packages, threshold rationale, and benchmark evidence live in `docs/` and `packages/`:

| Document | Contents |
|:---|:---|
| [Mechanisms](docs/MECHANISMS.md) | Engineering design, threshold rationale, and empirical evidence across all four layers |
| [Local Inference](docs/LOCAL-INFERENCE-VULKAN.md) | macOS Metal, Windows iGPU Vulkan & DSpark generation acceleration specification and benchmarks |
| [Architecture](docs/ARCHITECTURE.md) | Per-turn process isolation, lifecycle hooks, event protocol, and local security boundary |
| [Configuration](docs/CONFIGURATION.md) | Model settings, environment variables, MCP servers, and custom skill extensions |
| [On-Device Text Redaction](packages/privacy-gateway/README.md) | Local & API redaction architecture, matched model package deployment, CLI restore, and evaluation |
| [Cloud-to-Edge Skills](packages/skill-cloud-edge-v0.1/README.md) | Distilling cloud trajectories into reusable skills (`skill-from-success`), edge QA standard, and multi-month example |
| [Spark-ACE OfficeBench V1.1](benchmarks/officebench/README.md) | Open-sourced 20-task multi-format office benchmark, 14-criterion rubric, and isolated workspace helper |
| [Releasing](docs/RELEASING.md) | Application release workflow and prebuilt runtime build/distribution pipeline |

<br/>

## Contributing

Issues and pull requests are welcome; please read the [contributing guide](CONTRIBUTING.md) first. This project participates in the [XHToken community](https://github.com/XHToken/community) and follows its [Code of Conduct](CODE_OF_CONDUCT.md); contributors sign the [CLA](https://github.com/XHToken/community/blob/main/CLA.md). Report security issues privately as described in [SECURITY.md](SECURITY.md).

Community channels: [GitHub Discussions](https://github.com/XHToken/community/discussions) · [Discord](https://discord.gg/kTDE2Hg8aw) · [Slack](https://join.slack.com/t/tokenspark/shared_invite/zt-432qf8l2f-5~dLyXv8uETr0P0UuC07nw) · [X](https://x.com/sparkllm) · [WeChat Group](https://github.com/XHToken/community/blob/main/docs/images/xhtoken-wechat.jpg)

## License

The code is released under [Apache-2.0](LICENSE). Third-party components and model weights keep their own licenses; see [NOTICE](NOTICE).

<br/>

---

<div align="center">
  <sub><strong>SparkACEHarness</strong> · Edge–Cloud Asymmetry · High Floor, Low Burden</sub>
</div>
