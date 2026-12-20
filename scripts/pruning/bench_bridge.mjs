// Clean SparkACEHarness evaluation bridge for both local macOS Metal and Modal CUDA llama-server.
// Replaces the pilot 90s/20-step hardcoded limits with realistic configurable ceilings (default 240s / 35 steps).
import fs from 'node:fs/promises';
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

const engine = await SparkACEHarness.open({ dataDir, resourcesDir: process.env.SPARK_RESOURCES });
try {
  const { id: conversationId } = await engine.createConversation({ workspace });
  let status = 'failure';
  let error = null;
  try {
    for await (const e of engine.send({ conversationId, text: prompt, limits: { wallMs, steps, tokens } })) {
      if (e.type === 'interaction.requested') {
        engine.respond(e.interaction.id, e.interaction.kind === 'permission' ? 'deny' : null);
      }
      if (e.type === 'run.finished') {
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
  await fs.writeFile(record, JSON.stringify({ status, error, messages }));
} finally {
  await engine.close();
}
