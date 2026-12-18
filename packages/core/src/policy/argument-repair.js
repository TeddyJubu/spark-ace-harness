// Schema-guided repair of tool arguments from weak models, applied in the kernel's prepareArguments
// (before the kernel validates). Every rule below comes from real edge-run calls and is decided by the
// tool's schema alone, never by tool names:
//   1. an array/object argument sent as a JSON string (KB-01 register_facts `records`; ten-case
//      run: 12 of 12 stringified excel `spec`s). Small-model JSON text is parsed leniently only
//      in ways that cannot change its content: a trailing comma before `]`/`}` (5 of 12), extra
//      closing brackets after a complete value (3 of 12) and a Markdown code fence;
//   2. a field placed one level too high moves into the one nested object that declares it,
//      creating that object when it is missing (QA-01 inspect `{name, file, sheet}` without
//      `source`) and dropping a top-level copy equal to the nested value;
//   3. a single unknown field becomes the single missing required field when its value fits
//      that field's schema (PC-01 sent `path` for the required `output`);
//   4. a field one level too low moves up (HR-01 repeated `output` inside `spec`);
//   5. a bare string where an array of strings is declared becomes a one-item array.
// Cline lets weak-model calls with "bare string for a string[] arg" reach lenient executors;
// agent-harness-rs repairs stringified arrays and commits a repair only when a second validation
// pass is clean. The same rule applies here: a repair is used only if the result is fully valid.
// Truncated or mismatched JSON is never completed or rebalanced (Cline #13001: repairing cut-off
// arguments silently executes corrupted values); the error instead points at the broken spot.
// When arguments stay invalid the error keeps the kernel's format, reports the errors of the repaired
// form (a parsed `spec` shows its real problem instead of "must be object"), does not echo the
// failed arguments and adds an example built from the schema (agent-harness-rs example_for_schema).
import Ajv from 'ajv'

const ajv = new Ajv({ strict: false, allErrors: true, coerceTypes: true })
const validators = new WeakMap()

function validatorFor(schema) {
  if (!validators.has(schema)) validators.set(schema, ajv.compile(schema))
  return validators.get(schema)
}

const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value)
const types = schema => [schema?.type].flat().filter(Boolean)

// The kernel drops null for optional properties and coerces scalars before validating; mirror both so
// arguments the kernel would accept are never reported or repaired here.
function withoutOptionalNulls(value, schema) {
  if (Array.isArray(value)) return value.map(item => withoutOptionalNulls(item, schema?.items))
  if (!isObject(value) || !isObject(schema?.properties)) return value
  const required = new Set(schema.required || [])
  return Object.fromEntries(Object.entries(value)
    .filter(([key, item]) => item !== null || required.has(key))
    .map(([key, item]) => [key, withoutOptionalNulls(item, schema.properties[key])]))
}

function check(schema, args) {
  const validate = validatorFor(schema)
  // Ajv coerces in place; return the coerced clone so callers get the exact object that validated
  // (the bridge validates again with coerceTypes:false).
  const value = withoutOptionalNulls(structuredClone(args), schema)
  const valid = validate(value)
  return { valid, errors: valid ? [] : validate.errors, value }
}

/** Removes commas that directly precede `]` or `}` outside strings. */
function withoutTrailingCommas(text) {
  let out = '', inString = false, escaped = false
  for (let index = 0; index < text.length; index++) {
    const char = text[index]
    if (inString) {
      out += char
      if (escaped) escaped = false
      else if (char === '\\') escaped = true
      else if (char === '"') inString = false
      continue
    }
    if (char === '"') inString = true
    if (char === ',' && /^\s*[\]}]/.test(text.slice(index + 1))) continue
    out += char
  }
  return out
}

/**
 * Parses JSON written by a small model. Returns { value } or { error } where error names the
 * line, column and surrounding text, so the model can fix the exact spot.
 */
export function parseLenientJson(text) {
  let source = text.trim().replace(/^```(?:json)?\s*\n([\s\S]*?)\n?```$/, '$1').trim()
  source = withoutTrailingCommas(source)
  try { return { value: JSON.parse(source) } } catch (error) {
    // A complete value followed only by closing brackets: the extra closers carry no content.
    const position = Number(error.message.match(/after JSON at position (\d+)/)?.[1])
    if (Number.isInteger(position) && /^[\s\]}]*$/.test(source.slice(position))) {
      try { return { value: JSON.parse(source.slice(0, position)) } } catch { /* fall through */ }
    }
    const at = Number(error.message.match(/position (\d+)/)?.[1])
    if (!Number.isInteger(at)) return { error: `Incomplete JSON (${error.message.split('\n')[0]})` }
    const before = source.slice(0, at), line = before.split('\n').length, column = at - before.lastIndexOf('\n')
    const near = source.slice(Math.max(0, at - 40), at + 20).replace(/\n/g, '\\n')
    return { error: `Invalid JSON: brackets or quotes do not match near “${near}” on line ${line}, column ${column}` }
  }
}

function parseStringified(value, schema, problems, path) {
  if (typeof value !== 'string' || !(types(schema).includes('array') || types(schema).includes('object'))) return value
  // A bare string where an array of strings is declared is that one item (Cline: "bare string for
  // a string[] arg"; `data: "inputs/台账.xlsx"` for the list of table files).
  if (!/^\s*(```|[[{])/.test(value)) return types(schema).includes('array') && types(schema.items).includes('string') ? [value] : value
  const parsed = parseLenientJson(value)
  if (parsed.error) { problems.push(`  - ${path || 'root'}: ${parsed.error}. Pass a JSON ${types(schema).includes('array') ? 'array' : 'object'} directly, without encoding it as a string.`); return value }
  if (Array.isArray(parsed.value) ? types(schema).includes('array') : isObject(parsed.value) && types(schema).includes('object')) return parsed.value
  return value
}

const fits = (schema, value) => check(schema, value).valid
const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b)

function repairValue(value, schema, problems, path = '') {
  value = parseStringified(value, schema, problems, path)
  if (Array.isArray(value) && schema?.items) return value.map((item, index) => repairValue(item, schema.items, problems, `${path}.${index}`.replace(/^\./, '')))
  if (!isObject(value) || !isObject(schema?.properties)) return value
  const properties = schema.properties, out = {}
  for (const [key, item] of Object.entries(value)) out[key] = key in properties ? repairValue(item, properties[key], problems, `${path}.${key}`.replace(/^\./, '')) : item
  if (schema.additionalProperties !== false) return out
  // A key a nested object does not declare but this level does moves up when this level lacks it
  // or holds the same value (HR-01 repeated the top-level `output` inside `spec`).
  for (const [child, childSchema] of Object.entries(properties)) {
    if (!isObject(out[child]) || childSchema?.additionalProperties !== false || !isObject(childSchema.properties)) continue
    for (const key of Object.keys(out[child])) {
      if (key in childSchema.properties || !(key in properties) || (key in out && !sameValue(out[key], out[child][key]))) continue
      out[key] = out[child][key]
      out[child] = Object.fromEntries(Object.entries(out[child]).filter(([name]) => name !== key))
    }
  }
  // A key unknown here that exactly one nested object declares moves into that object (created
  // when absent); a copy equal to the nested value is dropped.
  for (const key of Object.keys(out).filter(key => !(key in properties))) {
    const homes = Object.entries(properties).filter(([child, childSchema]) =>
      isObject(childSchema?.properties) && key in childSchema.properties && (out[child] === undefined || isObject(out[child])))
    if (homes.length !== 1) continue
    const [child] = homes[0]
    if (isObject(out[child]) && key in out[child]) {
      if (sameValue(out[child][key], out[key])) delete out[key]
      continue
    }
    out[child] = { ...out[child], [key]: out[key] }
    delete out[key]
  }
  // One unknown key and one missing required key: a misnamed field when the value fits.
  const unknown = Object.keys(out).filter(key => !(key in properties))
  const missing = (schema.required || []).filter(key => !(key in out))
  if (unknown.length === 1 && missing.length === 1 && fits(properties[missing[0]] || {}, out[unknown[0]])) {
    out[missing[0]] = out[unknown[0]]
    delete out[unknown[0]]
  }
  return out
}

function placeholder(schema) {
  const description = typeof schema?.description === 'string' ? schema.description.split(/[，,；;。（(]/)[0].trim().slice(0, 24) : ''
  return description ? `<${description}>` : '<string>'
}

/** Minimal valid-shaped example: required fields, or every property when none are required. */
export function exampleFor(schema) {
  if (Array.isArray(schema?.enum) && schema.enum.length) return schema.enum[0]
  const type = types(schema)[0]
  if (type === 'object' || isObject(schema?.properties)) {
    const properties = schema.properties || {}
    const keys = schema.required?.length ? schema.required : Object.keys(properties)
    return Object.fromEntries(keys.filter(key => key in properties).map(key => [key, exampleFor(properties[key])]))
  }
  if (type === 'array') return schema.items ? [exampleFor(schema.items)] : []
  if (type === 'integer' || type === 'number') return schema.minimum ?? 1
  if (type === 'boolean') return true
  return placeholder(schema)
}

function errorPath(error) {
  const base = error.instancePath.split('/').filter(Boolean).join('.')
  const field = error.params?.missingProperty ?? error.params?.additionalProperty
  const full = [base, field].filter(Boolean).join('.')
  return full || 'root'
}

// The failed arguments are not echoed back: the model's own wrong text in context is what it
// copies into the retry (Feedback That Backfires). The failing fields and a correct example are.
function validationError(name, schema, lines) {
  return `Validation failed for tool "${name}":\n${[...new Set(lines)].join('\n')}\n\nExpected shape (example):\n${JSON.stringify(exampleFor(schema), null, 2)}`
}

/**
 * Returns the original arguments when valid, a repaired copy when the repair is fully valid,
 * and otherwise throws a teaching validation error (the kernel reports a throw here as the tool result).
 */
export function prepareArguments(name, schema, args) {
  if (!isObject(schema)) return args
  const initial = check(schema, args)
  if (initial.valid) return initial.value
  const problems = []
  const repaired = repairValue(structuredClone(args), schema, problems)
  const result = check(schema, repaired)
  if (result.valid) return result.value
  // A JSON text that failed to parse is reported by its broken spot, not as "must be object".
  const unparsed = new Set(problems.map(line => line.match(/^ {2}- (\S+):/)[1]))
  // The same mistake in every row is one mistake: report it once with its count.
  const groups = new Map()
  for (const error of result.errors) {
    const path = errorPath(error)
    if (unparsed.has(path)) continue
    const key = `${path.replace(/\.\d+(?=\.|$)/g, '.N')}\0${error.message}`
    if (!groups.has(key)) groups.set(key, { path, message: error.message, count: 0 })
    groups.get(key).count++
  }
  const lines = [...problems, ...[...groups.values()].map(({ path, message, count }) => `  - ${path}: ${message}${count > 1 ? ` (${count} occurrences)` : ''}`)]
  throw new Error(validationError(name, schema, lines))
}
