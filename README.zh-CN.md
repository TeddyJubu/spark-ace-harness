<div align="center">

<p>
  <img src="docs/assets/logo.svg" alt="SparkACEHarness Logo" width="52" />
</p>

<h1>SparkACEHarness</h1>

<p><sub><strong>Edge Models Need Edge-Native Agent Harnesses · 高下限、低负担的端侧 Agent Harness</strong></sub></p>

<br/>

<img src="docs/assets/readme/hero.webp" alt="SparkACEHarness：端云非对称范式对比 — 1.7B + 云端式外框 vs 1.7B + SparkACEHarness" width="100%" />

<br/><br/>

<p>
  <a href="docs/whitepaper/SPARK-ACE-HARNESS-WHITEPAPER.zh-CN.md"><img src="https://img.shields.io/badge/Whitepaper-Spark--ACE-0EA5E9?style=flat-square&labelColor=18181B" alt="Whitepaper" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Model-Spark--X2.6--1.7B-6366F1?style=flat-square&labelColor=18181B" alt="Model" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-3F3F46?style=flat-square&labelColor=18181B" alt="Platform" /></a>
  <a href="docs/LOCAL-INFERENCE-VULKAN.md"><img src="https://img.shields.io/badge/Acceleration-Metal%20%7C%20Vulkan%20%2B%20DSpark-4F46E5?style=flat-square&labelColor=18181B" alt="Acceleration" /></a>
  <a href="https://github.com/XHToken/spark-ace-harness/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/XHToken/spark-ace-harness/ci.yml?branch=main&style=flat-square&label=CI&labelColor=18181B" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-16A34A?style=flat-square&labelColor=18181B" alt="License" /></a>
</p>

<p>
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <b>简体中文</b> &nbsp;·&nbsp;
  <a href="docs/whitepaper/SPARK-ACE-HARNESS-WHITEPAPER.zh-CN.md">技术白皮书</a> &nbsp;·&nbsp;
  <a href="#端侧实测表现">实测表现</a> &nbsp;·&nbsp;
  <a href="#核心特性">核心特性</a> &nbsp;·&nbsp;
  <a href="#sparkaceharness-设计哲学">设计哲学</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#文档">工程文档</a>
</p>

</div>

<br/>

## 什么是 SparkACEHarness

> [!IMPORTANT]
> **端云非对称，才是端侧 Harness 的第一性原理。**

端侧开源模型已超过 **10 万个**，为什么你的电脑依然跑不出一个靠谱的本地 Agent？**问题不在小模型太弱，而在于业内一直在拿「云端 Harness」硬套端侧。** 云端外框（如 Claude Code、MiniMax Code 代表的 Unhobbling 松绑哲学）默认长链路试错、开放式自由规划与高频 Tool Call；把同一套思路照搬到个人 PC 的 **4B** 本地模型上，复杂任务成功率会直接断崖式**跌破 5%**。

> **别再听各家吹单轮跑分了——拉下 SparkACEHarness，3 行命令、5 分钟在你的电脑上跑出第一个不算错数、不卡电脑、不交空气的本地 Agent。** 我们首次仅凭 **1.7B 纯本地模型 + 端侧 Harness** 攻克 **40%** 的日常办公任务。

**不用在「纯云泄密太贵」和「纯端太弱干不完活」之间做选择题。** 让云端旗舰一次性把复杂业务编译验证成带确定性脚本的 **Skills** 下发，让本地端侧运行时**断网、零成本、反复交出成品文件**；实在遇到超纲难题，用同基座**本地脱敏模型**守门后再协同云端。

<br/>

<table width="100%">
  <tr>
    <td align="center" width="25%">
      <h3>90%</h3>
      <sub>1.7B 真实办公可用率（20 题基准）</sub>
    </td>
    <td align="center" width="25%">
      <h3>70%</h3>
      <sub>严格口径通过率（自然交付 100%）</sub>
    </td>
    <td align="center" width="25%">
      <h3>1.7B</h3>
      <sub>1.65 GB 权重 · 16 GB 办公本直跑</sub>
    </td>
    <td align="center" width="25%">
      <h3>−33%</h3>
      <sub>DSpark 生成耗时降幅 · 核显提速 +35.1%</sub>
    </td>
  </tr>
</table>

<br/>

### 端侧实测表现

在现已随仓开源的 **[Spark-ACE OfficeBench V1.1](benchmarks/officebench/README.zh-CN.md)** 20 题多格式真实办公基准测试上（覆盖文档汇总、表格核算、演示文稿审校、跨格式制度问答与本地文件整理；[获取题库与复现脚本](benchmarks/officebench/README.zh-CN.md#快速开始)），仅凭本机 **Spark-X2.6-1.7B（Q4_K_M）** 全离线端到端运行结果如下：

| 自然交付率 | 办公可用率 | 严格通过率 | 单题耗时（中位 / 平均） | 单题平均 Token（输入 / 输出） | 平均工具调用 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **100%** *(20/20)* | **90%** *(18/20)* | **70%** *(14/20)* | **77.3 s** / 147.3 s | **116.6K** / **7.8K** | **14.9 次** |

<sub>实测环境：Apple M4 Pro（48 GB 统一内存，Metal）、Spark-X2.6-1.7B <code>Q4_K_M</code>、默认 256K 上下文、全本地离线零外网 API（不同机型与上下文窗口下耗时会有差异）。指标口径：<strong>自然交付率</strong> = 无超时或崩溃并正常交付磁盘产物；<strong>办公可用率</strong> = 产物可直接投入使用或仅需少量微调；<strong>严格通过率</strong> = 全部业务口径、数值核算与文件格式一次过检；输入 Token 为多步累计逻辑请求量（端侧 KV Prompt Cache 自动复用前缀，单题中位总计 99.3K）。</sub>

<br/>

### 核心特性

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h4>1.7B 扛起复杂长程任务</h4>
      <p>面向端侧小模型的本地执行外框——资料检索、数据核算、文档排版与改表全流程跑通，以磁盘产物验真替代口头完成。</p>
      <p><kbd>docx</kbd> <kbd>xlsx</kbd> <kbd>pptx</kbd> <kbd>pdf</kbd> <kbd>磁盘验真</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>16 GB 办公本开箱即跑</h4>
      <p>免编译端侧推理承载层——针对 macOS Metal 与 Windows 核显 Vulkan / DSpark 专项加速，无需独显，敏感文档全程留在本地。</p>
      <p><kbd>macOS Metal</kbd> <kbd>Windows Vulkan</kbd> <kbd>DSpark</kbd></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>云端编译 Skill，端侧断网复用</h4>
      <p>云端旗舰一次性把复杂业务编译验证为带确定性脚本的 <strong>Skills</strong> 下发，本机 1.7B 面向高频新数据<strong>断网、零成本、反复交出成品文件</strong>——云端探上限、端侧兜下限（<a href="packages/skill-cloud-edge-v0.1/README.md">能力包与规范</a>）。</p>
      <p><kbd>Cloud-to-Edge</kbd> <kbd>确定性脚本</kbd> <kbd>零成本复用</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>同基座本地脱敏，守门协同云端</h4>
      <p>遇超纲难题需协同云端时，直接复用本机 1.7B 权重联合 LoRA 与字符定位头，9,000 篇实测<strong>实体精确率 97.23%、实体 F1 95.37%、严格位置 F1 92.83%</strong>（领先主流开源脱敏框架 26+ 个百分点，原文定位精度大幅反超云端生成式方案），核显端侧中位 <strong>1.35 s</strong> 完成，零明文出端（<a href="packages/privacy-gateway/README.md">脱敏说明</a>）。</p>
      <p><kbd>9,000 篇实测</kbd> <kbd>精确率 97.23%</kbd> <kbd>F1 95.37%</kbd> <kbd>位置 F1 92.83%</kbd></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>端侧办公 Agent 评测基准</h4>
      <p>开源 <strong>Spark-ACE OfficeBench V1.1</strong>，以 6 类真实办公格式、业务规则边界与磁盘成品验真立下端侧交付标准，让不同小模型与外框在同一把硬尺子下可验证、可横评（<a href="benchmarks/officebench/README.zh-CN.md">获取基准</a>）。</p>
      <p><kbd>Spark-ACE OfficeBench</kbd> <kbd>文件交付验真</kbd> <kbd>防污染可复现</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>模型无关，开放生态</h4>
      <p>通用端侧 Harness 参考基座——内置 <strong>Spark-X2.6-1.7B</strong> 开箱即用，接入任意 GGUF 或 OpenAI 兼容服务同样生效；原生兼容 MCP 与 Agent Skills，Apache-2.0 商用友好。</p>
      <p><kbd>GGUF</kbd> <kbd>MCP</kbd> <kbd>Agent Skills</kbd> <kbd>Apache-2.0</kbd></p>
    </td>
  </tr>
</table>

<br/>

### SparkACEHarness 设计哲学

> 云端，系统**退一步**，把自由还给模型；端侧，系统**进一步**，把确定性留给用户。

<br/>

<table width="100%">
  <tr>
    <td width="46%" valign="middle">
      <p><kbd>01</kbd> &nbsp;<strong>行为边界：硬约束，替代软提示</strong></p>
      <p><sub><em>云端松绑：靠 Prompt 引导，失控整轮重来。</em></sub></p>
      <ul>
        <li><strong>思考预算强制</strong>：推理超界即转行动，单步纠偏</li>
        <li><strong>近步思考整形</strong>：仅留近步推理，旧思考不占窗口</li>
        <li><strong>流式复读守卫</strong>：复读即检即断，零残留不污染会话</li>
      </ul>
      <p>……</p>
    </td>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-1-decode.webp" alt="1. 行为边界：硬约束替代软提示" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-2-attention.webp" alt="2. 注意力管理：精炼事实替代全量堆积" width="100%" />
    </td>
    <td width="46%" valign="middle">
      <p><kbd>02</kbd> &nbsp;<strong>注意力管理：精炼事实，替代全量堆积</strong></p>
      <p><sub><em>云端松绑：全量堆砌历史，靠大窗口硬吸收。</em></sub></p>
      <ul>
        <li><strong>轮前技能路由</strong>：轮前锁定技能面，稳住 Prompt Cache</li>
        <li><strong>任务状态卡</strong>：每步注入客观事实，只锚定不替决策</li>
        <li><strong>动态卸载与折叠</strong>：历史动态卸载，错参折叠，注意力始终在线</li>
      </ul>
      <p>……</p>
    </td>
  </tr>
  <tr>
    <td width="46%" valign="middle">
      <p><kbd>03</kbd> &nbsp;<strong>能力分工：高下限 Skills，替代自由脚本</strong></p>
      <p><sub><em>云端松绑：丢长文档让模型手写脚本。</em></sub></p>
      <ul>
        <li><strong>声明式结构化技能</strong>：模型只给意图，计算排版全交代码</li>
        <li><strong>Schema 自动修参</strong>：畸形参校验前自愈，报错不回显</li>
        <li><strong>执行容错护栏</strong>：Office 原生解析、报错纠偏、有界 Shell</li>
      </ul>
      <p>……</p>
    </td>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-3-skills.webp" alt="3. 能力分工：高下限 Skills 替代自由脚本" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-4-delivery.webp" alt="4. 结果验收：客观事实替代口头自述" width="100%" />
    </td>
    <td width="46%" valign="middle">
      <p><kbd>04</kbd> &nbsp;<strong>结果验收：客观事实，替代口头自述</strong></p>
      <p><sub><em>云端松绑：以模型口头总结作为完成判据。</em></sub></p>
      <ul>
        <li><strong>磁盘级交付闸门</strong>：结算前直检本地产物与结构</li>
        <li><strong>空表坏档拦截</strong>：自动识别未发布、空表与残留占位符</li>
        <li><strong>自动点名返工</strong>：缺陷产物定点回炉，达标才结算</li>
      </ul>
      <p>……</p>
    </td>
  </tr>
  <tr>
    <td width="46%" valign="middle">
      <p><kbd>05</kbd> &nbsp;<strong>端侧承载：本机加速，替代云端堆算力</strong></p>
      <p><sub><em>云端松绑：依赖云端多卡集群与常驻长连接。</em></sub></p>
      <ul>
        <li><strong>单轮独立内核进程</strong>：每轮独立隔离，崩溃升级零残留</li>
        <li><strong>端侧硬件推理加速</strong>：macOS Metal、Windows 核显 Vulkan 与 DSpark 加速</li>
      </ul>
      <p>……</p>
    </td>
    <td width="54%" valign="middle">
      <img src="docs/assets/readme/pillar-5-foundation.webp" alt="5. 端侧承载：本机加速替代云端堆算力" width="100%" />
    </td>
  </tr>
</table>

<br/>

## 快速开始

<p>
  <kbd>Node.js 24.11+</kbd> &nbsp;
  <kbd>pnpm 11</kbd> &nbsp;
  <kbd>macOS ARM64</kbd> &nbsp;
  <kbd>Windows x64</kbd> &nbsp;
  <kbd>免编译</kbd>
</p>

```sh
git clone https://github.com/XHToken/spark-ace-harness.git && cd spark-ace-harness
pnpm install --frozen-lockfile
pnpm web
```

在 macOS ARM64 和 Windows x64 上，首次启动会拉取预编译推理引擎并打开本机界面。在「设置 → 模型」下载或导入 GGUF 即可使用本地 Agent 与侧栏「文本脱敏」工作台。

[当前推理运行时](docs/RELEASING.md) 支持 macOS ARM64 和 Windows x64。Linux x64 上网页界面可能打开并下载模型，启用时可能提示缺少 `resources/local-model/runtime/linux-x64/runtime-manifest.json`。要按上述步骤使用本地模型，请选择已有运行时发行包的平台。

<br/>

## 文档

详细机制、工程阈值、能力包与实测数据见文档目录：

| 文档 | 内容 |
|:---|:---|
| [技术白皮书](docs/whitepaper/SPARK-ACE-HARNESS-WHITEPAPER.zh-CN.md) | *Edge Models Need Edge-Native Agent Harnesses* — 端侧 Agent Harness 工程标准、L1–L4 成熟度模型、总体架构与 OfficeBench / 脱敏实测（[English](docs/whitepaper/SPARK-ACE-HARNESS-WHITEPAPER.md)） |
| [机制详解](docs/MECHANISMS.md) | 端侧四层护栏的工程设计、阈值依据与实测分析 |
| [本机推理](docs/LOCAL-INFERENCE-VULKAN.md) | macOS Metal、Windows 核显 Vulkan 与 DSpark 生成加速规范及实测 |
| [架构说明](docs/ARCHITECTURE.md) | 单轮隔离模型、生命周期挂载点、事件协议与本地安全边界 |
| [配置指南](docs/CONFIGURATION.md) | 模型配置、环境变量、MCP 与自定义技能扩展 |
| [端侧文本脱敏](packages/privacy-gateway/README.md) | 本机离线与 API 双模式脱敏架构、配对模型包部署、CLI 还原与评测 |
| [云端生成、端侧执行 Skill](packages/skill-cloud-edge-v0.1/README.md) | 云端解题沉淀业务 Skill（`skill-from-success`）、端侧验收标准与双月案例 |
| [Spark-ACE OfficeBench V1.1](benchmarks/officebench/README.zh-CN.md) | 20 题多格式端侧办公基准题库、14 项评分标准与隔离工作区复现工具 |
| [发布说明](docs/RELEASING.md) | 应用版本与预编译推理运行时的构建和发布流程 |

<br/>

## 参与贡献

欢迎更多开发者与社区团队参与 SparkACEHarness 的开源共建——无论是提交 Issue、贡献代码与护栏改进，还是封装行业 Skill、分享端侧办公与端云协同实践，期待与你一起推动端云一体星火 Harness 的持续演进与落地。

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h4>生态共建与贡献方向</h4>
      <p>提交 Issue / PR、补充垂直场景高下限 Skill、适配更多端侧模型与硬件后端，或基于 OfficeBench 提交实测反馈。</p>
      <p><kbd>Issue &amp; PR</kbd> <kbd>行业 Skill</kbd> <kbd>模型适配</kbd> <kbd>基准评测</kbd></p>
    </td>
    <td width="50%" valign="top">
      <h4>社区规范与交流渠道</h4>
      <p>参与前请查阅 <a href="CONTRIBUTING.md">贡献指南</a>、<a href="CODE_OF_CONDUCT.md">行为准则</a> 与 <a href="https://github.com/XHToken/community/blob/main/CLA.md">CLA</a>；安全问题请按 <a href="SECURITY.md">SECURITY.md</a> 私下报告。</p>
      <p>分享可复现的端侧工作流或提出 HER Hack-Astron 悬赏赛题，请查看 <a href="cases/README.md#案例收录与悬赏">案例与悬赏指南</a>。</p>
      <p><a href="https://github.com/XHToken/community/discussions">Discussions</a> · <a href="https://discord.gg/kTDE2Hg8aw">Discord</a> · <a href="https://join.slack.com/t/tokenspark/shared_invite/zt-432qf8l2f-5~dLyXv8uETr0P0UuC07nw">Slack</a> · <a href="https://www.zhihu.com/people/zhiikz7qh7m">知乎</a> · <a href="https://github.com/XHToken/community/blob/main/docs/images/xhtoken-wechat.jpg">微信群</a></p>
    </td>
  </tr>
</table>

> [!NOTE]
> **特别鸣谢 · 社区共建**
> 感谢在 [Spark-X2.5 端侧模型创新挑战赛](https://challenge.xfyun.cn/topic/info?type=Spark-X25) 中 **「开拓启航」团队** 带来的行业能力共建——经团队同意，本仓库的端侧文本脱敏能力采纳了其脱敏方案并共同完善落地，有力促进了端云一体星火 Harness 的发展与实践。诚挚欢迎更多参赛团队与社区开发者加入共建。

## 许可

代码以 [Apache-2.0](LICENSE) 发布。第三方组件与模型权重遵循各自的许可，见 [NOTICE](NOTICE)。

<br/>

---

<div align="center">
  <sub><strong>SparkACEHarness</strong> · Edge–Cloud Asymmetry · High Floor, Low Burden</sub>
</div>
