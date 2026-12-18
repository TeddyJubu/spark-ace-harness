# 云端任务成功记录

本文件定义成功记录的机器检查格式，供生成阶段从当前 session 和实际文件整理事实。用户无需预先填写。它不是端侧业务输入，不放入业务 Skill 运行材料。共享 Skill 原生调用的证据要求见 `skill-dependencies.md`。附带脚本不解析目标 Agent 的 Skill 注册表，也不要求为纯指令 Skill 伪造 `validated_code`。

必须字段：

| 字段 | 要求 |
|---|---|
| schema_version | 固定 `1.0`，独立于业务包协议版本 |
| task_id | 本次云端任务标识 |
| status | 必须是 completed |
| execution_kind | 必须是 cloud_model_task；不能把 toolchain_fixture 等改名为真实任务 |
| cloud_model | name 与 version；精确版本未记录时明确写“未记录”，不猜测 |
| task.objective | 原始任务目标 |
| task.input_contract | 输入结构和语义 |
| task.reuse_scope | 可复用任务范围 |
| task.exclusions | 不适用条件数组，至少一条 |
| resources | role/path/sha256 数组；path 相对本记录目录 |
| acceptance | id/rule/result/evidence 数组；result 均为 passed，evidence 引用 validation 资源路径 |
| generation_context | approved_for_generation=true 与 summary，代表对将进入生成上下文的材料完成审阅 |

resources 必须覆盖 artifact（已验收产物）、validated_code（实际成功执行的代码）、execution_record（可观察记录）、validation（验收依据）四类。可以额外提供 input_schema、template 或其他材料。每个文件都需完整 SHA256。文件应为当前任务使用的版本，不能把后来修改的代码配上旧验证结果。

只记录公开可见的任务过程与工具结果，不记录隐藏思维链。成功声明和模型身份由任务执行方负责，脚本只能检查字段及文件是否一致，不能证明记录不可伪造。

同一云端 Agent 后续调用生成 Skill 时，可读取原任务上下文及文件。可选纯文本 API 适配器只发送 task、验收规则描述、模型标识和经过审阅的 summary，不自动发送文件内容、原始轨迹、文件路径或业务附件。summary 应包含足够的方法与代码说明；无法承载完整代码的任务优先使用具备文件工具的云端 Agent。

approved_for_generation 表示整个投影到生成请求的内容已审阅，不仅是 summary。不应通过简单修改布尔值绕过实际数据边界审阅。该字段不代表允许重新上传任意文件。

当前案例状态若是 awaiting_cloud_reference，表示需要补真实云端完成记录；不能为了通过检查将其直接改为 completed。

## 生成契约增补

正式生成入口另要求transfer_contract：inputs（角色到扩展名）、outputs（主要文件列表）、required_steps（关键步骤ID）。resources中允许原样复用的代码/模板需标reuse_allowed=true，role为validated_code或validated_template；不可把原始数据、日志、正文当作可复用代码授权。生成响应reuse_files为目标相对路径到资源路径的映射，导入器本地校验后复制。修改代码另列files并说明适配，重验后接受。

## 前置执行与封装就绪契约（1.2）

正式生成入口新增只读 `--readiness` 检查；默认旧模式仅检查证据一致，不能作为封装就绪依据。成功记录增加 handoff：

| 字段 | 内容 |
|---|---|
| preparation | 实际创建并加载前置任务包的任务用recorded_before_execution；任何未前置记录的已完成任务如实用legacy_not_recorded |
| execution_packet | 前置模式下，resources 中 role=execution_contract 的任务包相对路径 |
| data_boundary | cloud_input_kind 为 desensitized/public_representative/synthetic；edge_input_kind=real_local；invariants 与 limitations 为非空数组 |
| required_resources | 必须原已具备的代码/模板路径列表，均已验证且 reuse_allowed=true |
| endpoint_role | executor（无模型槽位）或 bounded_filler（有限选择、填充、表达） |
| model_slots | 每项声明 id/input/output/constraints，executor 使用空数组 |
| recompute_outputs | 端侧必须依据当次输入重新生成的结果 |
| transfer_contract | 与顶层 transfer_contract 完全一致 |

如果宿主支持显式前置任务包，可以在云端执行前生成任务契约，由云端 Agent 加载并在封装时核对交接信息。也可以由 Agent 配置通用复用要求，用户正常完成任务后再调用生成 Skill。未创建任务包不影响按已有事实整理。创建文件和哈希不能证明 Agent 遵守要求，需要可观察证据。

旧任务允许根据已有材料补录真实契约；不为补历史前置证据而强制复跑。关键实现缺失返回 transfer_gaps，owner=cloud_execution；哈希不一致为 blocked。生成 Skill 不补业务代码、不运行原任务，automatic_repair 与 rerun_original_task 都为 false。只有 ready_for_packaging 才进入正式生成；它仍不代表端侧效果已通过。
