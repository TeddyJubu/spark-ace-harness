import fs from 'node:fs/promises'
import path from 'node:path'
import { ARTIFACT_TOOL } from '../harness/protocol.js'

// Deliverables are files the model names explicitly, never whatever a script happened to write.
// The tool checks that each path is a regular file inside the workspace and returns their sizes;
// the host turns the completed call into deliverable cards. The delivery gate
// (delivery-gate.js) checks the published files on disk before the run settles.
export const ARTIFACT_DEFINITION = {
  name: ARTIFACT_TOOL,
  description: 'Publish final deliverable files from the current workspace to the user. After all generation, edits and verification, call once with all final paths. File writes, shell/Python outputs and paths in replies do not publish files. Do not publish temporary or intermediate files, helper scripts, caches or input materials. Paths must stay inside the workspace.',
  parameters: { type: 'object', additionalProperties: false, required: ['paths'], properties: { paths: { type: 'array', minItems: 1, maxItems: 20, uniqueItems: true, items: { type: 'string', minLength: 1, maxLength: 4096 } } } },
}

export function registerArtifactTool(kernel, { cwd = () => process.cwd() } = {}) {
  kernel.registerTool({
    ...ARTIFACT_DEFINITION, label: 'Publish files', executionMode: 'sequential',
    promptGuidelines: ['When final files are ready, publish them with artifact, listing all deliverables in paths. Exclude inputs and intermediate files. Then explain the result and its limitations in two or three sentences.'],
    async execute(toolCallId, input) {
      const root = await fs.realpath(cwd())
      const files = []
      for (const name of input.paths) {
        const target = path.resolve(root, name)
        const real = await fs.realpath(target).catch(() => { throw new Error(`File not found: ${name}. Generate it first, then publish it using a workspace-relative path.`) })
        const relative = path.relative(root, real)
        if (relative.startsWith('..') || path.isAbsolute(relative)) throw new Error(`${name} is outside the workspace. Publish files from inside the workspace.`)
        const stat = await fs.stat(real)
        if (!stat.isFile()) throw new Error(`${name} is not a file. Only files can be published.`)
        files.push({ path: relative.split(path.sep).join('/'), size: stat.size })
      }
      return { content: [{ type: 'text', text: JSON.stringify({ published: files }) }], details: { published: files } }
    },
  })
}
