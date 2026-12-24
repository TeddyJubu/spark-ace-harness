// Clean SparkACEHarness evaluation bridge for both local macOS Metal and Modal CUDA llama-server.
// Replaces the pilot 90s/20-step hardcoded limits with realistic configurable ceilings (default 240s / 35 steps).
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const { SparkACEHarness } = await import(pathToFileURL(process.env.SPARK_ENTRY));
const [workspace, prompt, record] = process.argv.slice(2);
const dataDir = workspace + '/../runtime-data';
await fs.mkdir(dataDir, { recursive: true });

const contextWindow = Number(process.env.SPARK_CONTEXT_WINDOW || '32768');
const outputTokenLimit = Number(process.env.SPARK_OUTPUT_LIMIT || '4096');
const wallMs = Number(process.env.SPARK_WALL_MS || '240000');
const steps = Number(process.env.SPARK_MAX_STEPS || '35');
const tokens = Number(process.env.SPARK_MAX_TOKENS || '600000');

const settings = {
  model: {
    source: 'custom',
    baseUrl: process.env.SPARK_BASE_URL,
    modelId: process.env.SPARK_MODEL_ID || 'spark-x2.6-1.7b',
    contextWindow,
    outputTokenLimit,
    sampling: {
      temperature: 0.6,
      topP: 0.95,
      topK: 20,
      presencePenalty: 0.5,
    },
  },
  toolMode: 'full',
  workspace,
  disabledSkills: [],
};
await fs.writeFile(dataDir + '/settings.json', JSON.stringify(settings));

if (process.env.SPARK_PYTHON) {
  await fs.mkdir(dataDir + '/runtime', { recursive: true });
  const link = dataDir + '/runtime/python';
  await fs.rm(link, { recursive: true, force: true });
  await fs.symlink(process.env.SPARK_PYTHON, link);
}

const gatewayWarnings = [];
const origWarn = console.warn;
console.warn = (...args) => {
  const line = args.map((a) => (typeof a === 'string' ? a : JSON.stringify(a))).join(' ');
  if (line.includes('[gateway]')) {
    gatewayWarnings.push(line);
  }
  origWarn(...args);
};

const engine = await SparkACEHarness.open({ dataDir, resourcesDir: process.env.SPARK_RESOURCES });
try {
  const { id: conversationId } = await engine.createConversation({ workspace });
  let status = 'failure';
  let error = null;
  let runFinished = null;
  const phases = [];
  const interactions = [];
  try {
    for await (const e of engine.send({ conversationId, text: prompt, limits: { wallMs, steps, tokens } })) {
      if (e.type === 'run.phase') {
        phases.push({ phase: e.phase, detail: e.detail || null });
      }
      if (e.type === 'interaction.requested') {
        interactions.push({ id: e.interaction.id, kind: e.interaction.kind, title: e.interaction.title || null });
        engine.respond(e.interaction.id, e.interaction.kind === 'permission' ? 'deny' : null);
      }
      if (e.type === 'run.finished') {
        runFinished = e;
        error = e.error || null;
        status =
          e.code === 'HARNESS_RUN_LIMIT'
            ? 'cap'
            : error || e.stopped || e.status === 'failed' || e.status === 'stopped'
              ? 'failure'
              : 'ok';
      }
    }
  } catch (e) {
    error = String(e);
    status = 'failure';
  }
  const { messages } = await engine.conversations.get(conversationId);
  const sessionEntries = [];
  try {
    const sessionFile = path.join(engine.conversations.directory(conversationId), 'sessions', 'conversation.jsonl');
    const rawSession = await fs.readFile(sessionFile, 'utf8');
    for (const line of rawSession.split('\n')) {
      if (!line.trim()) continue;
      try {
        sessionEntries.push(JSON.parse(line));
      } catch {
        sessionEntries.push({ type: 'parse_error', raw: line });
      }
    }
  } catch {
    // Kernel session file may not exist if run failed before starting.
  }
  await fs.writeFile(
    record,
    JSON.stringify({
      status,
      error,
      conversationId,
      limits: { wallMs, steps, tokens, contextWindow, outputTokenLimit },
      runFinished,
      phases,
      interactions,
      gatewayWarnings,
      messages,
      sessionEntries,
    }),
  );
} finally {
  console.warn = origWarn;
  await engine.close();
}
