// The skill tools every run offers, and one tool per structured skill operation. Operation
// tools take business parameters directly; the host resolves the skill and operation from the
// tool name (`_meta['sparkaceharness/skill']`), so the model never carries ids or digests.
const SKILL_TOOLS = [
  { name: 'list', description: 'List the skills available in this run. Returns summaries only; use skills_load before using one.', inputSchema: { type: 'object', additionalProperties: false, properties: { query: { type: 'string', maxLength: 100 } } } },
  { name: 'load', description: 'Load the skill selected by ID. Structured skills return the guide and operation tool names; invoke those tools directly with business parameters. References use skills_read_resource.', inputSchema: { type: 'object', additionalProperties: false, properties: { id: { type: 'string', maxLength: 250 } }, required: ['id'] } },
  { name: 'read_resource', description: 'Read a UTF-8 reference file of a loaded skill. Paths are relative to the skill package.', inputSchema: { type: 'object', additionalProperties: false, properties: { id: { type: 'string', maxLength: 250 }, path: { type: 'string', maxLength: 500 }, offset: { type: 'integer', minimum: 0 }, limit: { type: 'integer', minimum: 1, maximum: 8000 } }, required: ['id', 'path'] } },
]

export function skillTools(contracts = []) {
  const names = new Set(SKILL_TOOLS.map(tool => tool.name))
  const operations = contracts.flatMap(({ id, operations }) => Object.entries(operations).map(([operation, item]) => {
    if (!/^op_[a-z0-9_]{1,54}$/.test(item.tool) || names.has(item.tool)) throw new Error('技能操作工具名称无效或重复：' + item.tool)
    names.add(item.tool)
    return { name: item.tool, description: item.description, inputSchema: item.parameters, _meta: { 'sparkaceharness/skill': { id, operation } } }
  }))
  return [...SKILL_TOOLS, ...operations]
}
