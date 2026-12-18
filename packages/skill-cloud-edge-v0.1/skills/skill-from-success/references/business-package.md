# 结构化业务包兼容约定

生成 Skill 通常由同一 Agent 在云端任务完成后调用，切换端侧模型继续使用共享 Skill。原生 Skill 无需遵循下列清单格式。本节只适用于目标宿主要求结构化业务包时的兼容整理，完整标准见 `docs/01-技术规范.md`。Skill 调用、脚本执行和安装目录解析由目标 Agent 提供。

本节描述目标业务包形态，不授权生成阶段补开发。所需计算、模板、适用检查和业务恢复代码应由云端执行阶段完成；缺失报告 transfer_gaps。生成阶段只组织已有资源并做必要封装适配。

生成文件：SKILL.md（name/description）、manifest.json、必要脚本与资源。SKILL.md 指导当次模型完成需要判断和写作的部分，不写死固定正文。依赖文件与素材按需增加，不把原始成功产物作为所有任务的最终答案。

manifest 必需字段：schema_version=`0.1`，id，version（如0.1.0），description，platforms，runtime（python_min/python_packages/executables），permissions（network=false、tools），inputs，outputs，steps。

inputs 每项声明 role、filename、suffix；outputs 声明相对产物目录的 path、label。路径不写盘符，不上跳。只有宿主在实际运行时绑定绝对路径。

steps 采用两类：

- script：id、kind、entry（包内.py）、args数组、timeout_seconds。参数支持 `{inputs}`、`{output}`、`{skill}`。应已由云端实现为有界且可安全重跑；封装阶段核对而非临时重写。
- write：id、kind、read数组、write、completion_marker=`<!-- complete -->`；路径相对产物目录。可带 validator，检查必要结构和已知引用。

端侧动作：run_command 提供 argv；write_file 提供当前 read/write 和 after_write_argv；final_response 提供 artifacts 与 delivery_markdown；blocked 提供 error。收到 final_response 才结束整个任务。

本包不附独立的 `skillctl.py`、打包器或端侧运行器。独立使用生成 Skill 时，需由目标 Agent 提供兼容的 Skill 导入、工具调用和文件交付能力，不能假设本包自带 Python、TeX 或端侧模型。

生成 Skill 本身在云端 Agent 中运行，不是上述 script/write 业务工作流，无需给生成 Skill 强加业务 manifest。


## 可靠性接口增补

runtime可加import_modules作为实际导入探针。outputs可加dependencies（文件或目录）和source_bundle（须也是dependency）；delivery声明validator脚本与recover_step，仅允许最后的script。首次交付保存依赖哈希，损坏后最多恢复一次末端生成，不重写正文或重拟合。

准备阶段要在任务内受控临时目录生成，再提交拥有的工作子目录；Windows下不能重命名仍被子进程当作cwd的输出目录。完成回执绑定输入哈希，中断保留证据；不得覆盖用户已完成写作。

适用条件应可程序检查（例如二分类两类样本量与单位）。只要求端侧修当前错误；字数、版面与完整论证由云端验收另行评价，不能将检查堆给端侧。工具重试与模型写作重试均需有界并留痕。
