# 许可与来源

脱敏运行代码及其中由 SparkACEHarness 项目提供的原生运行组件采用 [Apache License 2.0](LICENSE)。版权归属见仓库 [NOTICE](../../NOTICE)。

原 Harness 源自 `privacy_gateway` 仓库的 `new_lora` 分支，提交 `d956c27c03b8ec6ea139f7920d6c86c4ea4b9dec`。上游 `pyproject.toml` 标注 Apache-2.0。原生运行器所用的 llama.cpp 及其衍生部分遵循 [MIT 许可证](native/LICENSE-llama.cpp)，第三方运行库沿用其各自的许可及声明。

配对 LoRA 权重（含 GGUF 转换件）和字符定位头由模型仓库另行分发，采用 Apache-2.0。

原Spark-X2.6-1.7B基座由使用者自行从指定上游取得，遵循其自身许可证；基座权重、模型定义和Tokenizer不包含在本候选中，仅保存兼容版本与资产SHA信息。

训练模型由 Hugging Face 和 ModelScope 独立分发，使用模型仓库提供的模型卡及许可说明。9000条业务评测数据、训练业务正文、内部复现包、服务器部署密钥和真实替换映射均不包含在本候选发布附件中。合成测试夹具仅用于数值回归。
