import { modelTokenLimits } from '../policy/context-budget.js'
import { RESPONSE_TOKENS } from '../model/edge-model-gateway.js'

// The gateway caps one response at RESPONSE_TOKENS, so a length stop at that cap is not evidence of
// a cramped context even when the model's declared output limit is larger.
const effectiveOutputLimit = profile => Math.min(modelTokenLimits(profile).output ?? RESPONSE_TOKENS, RESPONSE_TOKENS)

// null means the message did not say what it contained. false means it contained neither answer text nor a tool call.
function lengthProducedAnswer(message) {
  const content = message?.content
  if (typeof content === 'string') return content.trim().length > 0
  if (!Array.isArray(content)) return null
  return content.some(block => block?.type === 'toolCall' || block?.type === 'text' && typeof block.text === 'string' && block.text.trim().length > 0)
}

// Classify model service diagnostics without exposing raw payloads, prompts or keys.
// `sessionResumable` marks failures that say nothing against the session content (output limit,
// rate state), so the next turn continues the native session as it is.
export function kernelModelError(message, profile) {
  const diagnostic = typeof message.errorMessage === 'string' ? message.errorMessage.toLowerCase() : ''
  let reason, resumable = false
  const produced = message.stopReason === 'length' ? lengthProducedAnswer(message) : null
  if (produced === false) reason = '这一轮只生成了思考，没有正文或工具调用，并已达到单次输出上限。请重试、缩小这一步，或调高输出上限。'
  else if (message.stopReason === 'length' && Number.isFinite(message.usage?.output) && message.usage.output < effectiveOutputLimit(profile))
    reason = '响应在达到配置的输出上限前被截断，可能是上下文挤占了输出空间，已保留生成内容。请减少输入或历史后重试。'
  else if (message.stopReason === 'length') { resumable = true; reason = '输出达到长度上限，已保留生成内容。可发送“继续”，或提高模型输出上限、将任务拆分后重试。' }
  else if (/truncated response recovery failed/.test(diagnostic)) reason = '压缩重试后响应仍被提前截断，已停止自动重试并保留生成内容。请减少输入或历史后重试。'
  else if (/invalid_api_key|incorrect api key|authentication_error|\b401\b/.test(diagnostic)) { resumable = true; reason = '模型服务拒绝了访问密钥，请检查模型服务配置。' }
  else if (/rate_limit|rate limit|\b429\b|\b503\b/.test(diagnostic)) { resumable = true; reason = '模型服务正忙，请稍后重试。' }
  else if (/context_length_exceeded|maximum context length|context window|exceeds the available context size/.test(diagnostic)) reason = '请求超过模型上下文窗口，请减少附件或历史内容，或新建对话。'
  else reason = `请求未正常完成：${(message.errorMessage || message.stopReason || '未知错误').toString().replace(/[\x00-\x1f\x7f]/g, ' ').slice(0, 300)}`
  const error = new Error(`SparkACEHarness 模型请求失败（${profile.modelId}）：${reason}`)
  error.sessionResumable = resumable
  return error
}
