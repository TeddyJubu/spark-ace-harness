import fs from 'node:fs/promises'
import path from 'node:path'
import { pythonProcess } from './python-process.js'

export class StructuredSkillExecutor {
  constructor({ directory }) { this.directory = directory }
  async run(request, { python, signal, environment, runtimeDirectory = this.directory } = {}) {
    if (!python || !path.isAbsolute(python)) throw new Error('Structured skills require an installed Python runtime')
    const manifest = JSON.parse(await fs.readFile(path.join(runtimeDirectory, 'manifest.json'), 'utf8'))
    if (manifest.version !== 1) throw new Error('Invalid skill runtime version')
    const output = await pythonProcess({ python, signal, environment, directory: request.directory, args: [path.join(runtimeDirectory, manifest.executor)] }, JSON.stringify(request))
    return JSON.parse(output)
  }
  async execute({ skill, baseDirectory, operation, parameters, directory, authorize, startedAt, ...runtime }) {
    if (!skill.executor) throw new Error('The skill does not declare a structured execution contract')
    const manifest = path.join(baseDirectory, skill.executor)
    const contract = JSON.parse(await fs.readFile(manifest, 'utf8'))
    if (contract.version !== 1) throw new Error('Invalid skill execution contract version')
    if (operation === 'describe') return { result: Object.fromEntries(Object.entries(contract.operations).map(([name, item]) => [name, { description: item.description, parameters: item.parameters }])) }
    if (!Object.hasOwn(contract.operations, operation)) throw new Error('Unknown skill operation: ' + operation)
    // overwrite_since: outputs modified after the run started are the run's own and may be regenerated.
    const request = { manifest, operation, parameters, directory, authorized_reads: [], ...(startedAt ? { overwrite_since: startedAt / 1000 } : {}) }
    let prepared
    for (;;) {
      runtime.signal.throwIfAborted()
      const response = await this.run({ ...request, command: 'prepare' }, runtime)
      if (response.prepared) { prepared = response.prepared; break }
      if (!response.needs_read || request.authorized_reads.includes(response.needs_read)) throw new Error('Skill read authorization made no progress')
      await authorize({ tool: 'read', targets: [response.needs_read], skill: skill.id, operation })
      request.authorized_reads.push(response.needs_read)
    }
    await authorize({ tool: 'write', targets: [...prepared.writes, ...prepared.mutates], skill: skill.id, operation, confirmation: contract.operations[operation].confirmation === true })
    runtime.signal.throwIfAborted()
    return this.run({ ...request, command: 'execute', prepared }, runtime)
  }
}
