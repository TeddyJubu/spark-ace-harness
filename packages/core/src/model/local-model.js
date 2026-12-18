export function localModelSettings(value) {
  const keys = ['contextWindow', 'outputTokenLimit', 'device', 'gpuLayers', 'threads', 'idleSeconds']
  const optional = ['kvCache', 'generationAcceleration']
  if (!value || Object.keys(value).some(key => !keys.includes(key) && !optional.includes(key)) || keys.some(key => !(key in value))) throw new Error('本地模型配置字段无效')
  if ('generationAcceleration' in value && typeof value.generationAcceleration !== 'boolean') throw new Error('生成加速设置无效')
  if ('kvCache' in value && !['auto', 'f16', 'q8', 'token32'].includes(value.kvCache)) throw new Error('KV 缓存布局无效')
  for (const key of ['contextWindow', 'outputTokenLimit', 'idleSeconds']) if (!Number.isSafeInteger(value[key]) || value[key] <= 0) throw new Error(key + ' 必须为正整数')
  // threads is a count, or 'auto': llama-server uses the CPU's performance cores.
  if (!(value.threads === 'auto' || Number.isSafeInteger(value.threads) && value.threads > 0)) throw new Error('threads 必须为 auto 或正整数')
  if (value.outputTokenLimit >= value.contextWindow) throw new Error('最大输出必须小于上下文窗口，需保留输入空间')
  // gpuLayers is a layer count, or 'auto': llama-server places as many layers on the device as its free memory holds.
  if (typeof value.device !== 'string' || !/^[a-zA-Z0-9_,.-]+$/.test(value.device) || !(value.gpuLayers === 'auto' || Number.isSafeInteger(value.gpuLayers) && value.gpuLayers >= 0)) throw new Error('请选择有效设备及卸载层数')
  if (value.device === 'none' && value.gpuLayers !== 0) throw new Error('CPU 模式的 GPU 层数必须为 0')
  return structuredClone(value)
}

export function inferenceLayouts(model, settings, devices) {
  const selected = settings.device.split(',').map(id => devices.find(device => device.id === id))
  const requested = settings.kvCache ?? 'auto'
  const driver = selected.map(device => device?.kv?.driver ?? 'unknown').join(',')
  const defaults = reason => ({ layouts: ['default'], driver, reason, draftDevice: null })
  if (requested === 'f16') return defaults(null)
  if (settings.gpuLayers === 0 || settings.device === 'none') return defaults('CPU 模式')
  if (selected.some(device => !device)) return defaults('未探测到所选设备')
  const metal = device => /^MTL\d+$/i.test(device.id)
  if (selected.some(metal) && selected.every(metal)) {
    // Apple Metal (MTL0 on M5): flash attention with Q8 KV cache; there is no Vulkan V8 packing.
    return { layouts: ['q8', 'default'], driver: selected[0].kv?.driver ?? 'metal', reason: null, draftDevice: null }
  }
  if (selected.some(device => !/^Vulkan\d+$/.test(device.id))) return defaults('所选后端使用默认缓存')
  if (selected.some(device => !device.kv)) return defaults('运行时缺少 KV 能力信息')
  if (!selected.every(device => device.kv.q8)) return defaults('设备不支持 Q8')
  const ordinary = { layouts: ['q8', 'default'], driver, draftDevice: null }
  if (requested === 'q8') return { ...ordinary, reason: null }
  if (selected.some(device => device.kv.legacy)) return { ...ordinary, reason: '旧运行时使用普通 Q8' }
  if (!selected.every(device => device.kv.v8)) return { ...ordinary, reason: '设备不支持 V8' }
  if (settings.contextWindow > 1048576) return { ...ordinary, reason: '上下文超过 V8 上限' }
  // The engine validates the loaded model's geometry and actual layer placement during warmup.
  const draftDevice = model.draft && selected.length === 1 && selected[0].kv.dspark ? selected[0].id : null
  return { layouts: ['token32', 'q8', 'default'], driver, reason: null, draftDevice }
}

export function inferenceArguments(layout, draft, device) {
  if (layout === 'default') return []
  // The Apple Metal build supports flash attention and Q8 KV; the SWA cache-type and V8 token32 flags are Vulkan-only.
  if (/^MTL\d+$/i.test(String(device || ''))) return ['--flash-attn', 'on', '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0']
  const cache = ['--flash-attn', 'on', '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0',
    '--cache-type-k-swa', 'f16', '--cache-type-v-swa', 'f16', layout === 'token32' ? '--kv-v-token32' : '--no-kv-v-token32']
  if (!draft) return cache
  return [...cache, '--spec-type', 'draft-dspark', '--model-draft', draft, '--device-draft', device,
    '--gpu-layers-draft', '99', '--cache-type-k-draft', 'f16', '--cache-type-v-draft', 'f16',
    '--spec-draft-n-max', '3', '--spec-draft-p-min', '0', '--spec-draft-sampling', 'probabilistic',
    '--no-spec-adaptive', '--no-spec-draft-backend-sampling']
}
// llama-server keeps the prompt states a single slot swaps out (another conversation, the router, a
// report step) in RAM so they need not be computed again; its 8 GiB default is too much beside the
// model on a 16 GB machine. Spark 1.7B keeps about 14 KB per token, so 1 GiB still holds a few long
// conversations.
export function promptCacheMiB(totalMemoryBytes) {
  const gib = totalMemoryBytes / 1024 ** 3
  return gib <= 16 ? 1024 : gib <= 32 ? 4096 : 8192
}

// The API key goes in LLAMA_API_KEY: --api-key-file opens its path with the system code page on Windows.
export function llamaArguments({ model, filename, settings, port, cacheRamMiB, extra = [] }) {
  localModelSettings(settings)
  if (!Number.isSafeInteger(cacheRamMiB) || cacheRamMiB < 0) throw new Error('提示缓存大小无效')
  return ['--model', filename, '--alias', model.id, '--host', '127.0.0.1', '--port', String(port),
    '--ctx-size', String(settings.contextWindow), '--n-predict', String(settings.outputTokenLimit), '--parallel', '1',
    '--device', settings.device, ...(settings.gpuLayers === 'auto' ? ['--fit', 'on'] : ['--gpu-layers', String(settings.gpuLayers), '--fit', 'off']),
    ...(settings.threads === 'auto' ? [] : ['--threads', String(settings.threads)]), '--sleep-idle-seconds', String(settings.idleSeconds), '--cache-ram', String(cacheRamMiB), ...extra]
}
