const SCHEMA_MAPS = ['properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas']
const SCHEMA_CHILDREN = ['items', 'additionalProperties', 'contains', 'propertyNames', 'not', 'if', 'then', 'else', 'unevaluatedProperties', 'unevaluatedItems']
const SCHEMA_ARRAYS = ['allOf', 'anyOf', 'oneOf', 'prefixItems']

const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value)

function valueType(value) {
  if (value === null) return 'null'
  if (Array.isArray(value)) return 'array'
  if (Number.isInteger(value)) return 'integer'
  return typeof value === 'number' ? 'number' : typeof value
}

function inferredType(schema) {
  if (Array.isArray(schema.enum) && schema.enum.length) {
    const types = new Set(schema.enum.map(valueType))
    if (types.size === 1) return [...types][0]
  }
  if (Object.hasOwn(schema, 'const')) return valueType(schema.const)
  if (isObject(schema.properties) || Array.isArray(schema.required) || isObject(schema.additionalProperties)) return 'object'
  if (schema.items !== undefined || Array.isArray(schema.prefixItems)) return 'array'
  return null
}

function normalizeSchema(schema) {
  if (!isObject(schema)) return schema
  let next = schema
  const change = (key, value) => { next = next === schema ? { ...schema } : next; next[key] = value }

  if (!Object.hasOwn(schema, 'type')) {
    const type = inferredType(schema)
    if (type) change('type', type)
  }
  for (const key of SCHEMA_MAPS) {
    if (!isObject(schema[key])) continue
    let map
    for (const [name, child] of Object.entries(schema[key])) {
      const normalized = normalizeSchema(child)
      if (normalized !== child) (map ||= { ...schema[key] })[name] = normalized
    }
    if (map) change(key, map)
  }
  for (const key of SCHEMA_CHILDREN) {
    const normalized = normalizeSchema(schema[key])
    if (normalized !== schema[key]) change(key, normalized)
  }
  for (const key of SCHEMA_ARRAYS) {
    if (!Array.isArray(schema[key])) continue
    let children
    schema[key].forEach((child, index) => {
      const normalized = normalizeSchema(child)
      if (normalized !== child) (children ||= [...schema[key]])[index] = normalized
    })
    if (children) change(key, children)
  }
  return next
}

function normalizeTool(tool) {
  if (!isObject(tool)) return tool
  if (isObject(tool.function?.parameters)) {
    const parameters = normalizeSchema(tool.function.parameters)
    return parameters === tool.function.parameters ? tool : { ...tool, function: { ...tool.function, parameters } }
  }
  for (const key of ['parameters', 'input_schema']) {
    if (!isObject(tool[key])) continue
    const normalized = normalizeSchema(tool[key])
    if (normalized !== tool[key]) return { ...tool, [key]: normalized }
  }
  return tool
}

// Moonshot's function-calling schema parser requires an explicit type on enum
// and const properties. Adding the inferred type is equivalent for valid JSON
// Schema and keeps the shared tool catalog portable across providers.
export function normalizeProviderToolSchemaTypes(payload) {
  if (!isObject(payload) || !Array.isArray(payload.tools)) return payload
  let tools
  payload.tools.forEach((tool, index) => {
    const normalized = normalizeTool(tool)
    if (normalized !== tool) (tools ||= [...payload.tools])[index] = normalized
  })
  return tools ? { ...payload, tools } : payload
}

export function registerToolSchemaCompatibility(kernel) {
  kernel.on('before_provider_request', event => normalizeProviderToolSchemaTypes(event.payload))
}
