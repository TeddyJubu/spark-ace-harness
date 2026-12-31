import { toolPreview } from '@sparkaceharness/core/locale'
import { useLanguage, useNotice, useTranslation } from '../../i18n.js'
import { memo, useMemo, useState } from 'react'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { FileTypeIcon, fileExtension } from '../../ui/FileTypeIcon.jsx'
import { DisclosureRow, StateDot, TextShimmer } from '../../ui/primitives.jsx'
import { Markdown } from '../../ui/Markdown.jsx'
import { LibraryPending, LibraryTurn } from '../knowledge/LibraryReply.jsx'
import chat from '../../ui/ChatView.module.css'
import item from '../../ui/MessageItem.module.css'
import bubble from '../../ui/UserMessageBubble.module.css'
import actionsCss from '../../ui/MessageIconActions.module.css'
import assistant from '../../ui/AssistantMarkdown.module.css'
import reasoning from '../../ui/ReasoningRow.module.css'
import tool from '../../ui/ToolRow.module.css'
import deliverables from '../../ui/Deliverables.module.css'
import present from '../../ui/PresentRow.module.css'
import tail from '../../ui/TurnTailNodeView.module.css'

const PHASES = { starting: '正在启动', routing: '正在匹配技能', python: '正在准备技能环境', model: '正在思考', retrying: '模型重试中', compacting: '正在整理上下文' }

const pad = value => String(value).padStart(2, '0')
function clock(time, t) {
  const date = new Date(time), now = new Date()
  const hm = `${pad(date.getHours())}:${pad(date.getMinutes())}`
  if (date.toDateString() === now.toDateString()) return hm
  return date.getFullYear() === now.getFullYear() ? t("§0月§1日 §2", date.getMonth() + 1, date.getDate(), hm) : t("§0年§1月§2日 §3", date.getFullYear(), date.getMonth() + 1, date.getDate(), hm)
}

function parse(text) { try { return JSON.parse(text) } catch { return null } }

function MessageActions({ text, time, side, className, extra }) {
  const t = useTranslation()
  const [copied, setCopied] = useState(false)
  const copy = () => void navigator.clipboard.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1000) })
  const clockEl = time === undefined ? null : <span className={side === 'start' ? actionsCss.timeStart : actionsCss.timeEnd}>{clock(time, t)}</span>
  return (
    <div className={clsx(actionsCss.actions, className)} data-clock={side}>
      {side === 'start' && clockEl}
      <button type="button" className={actionsCss.action} aria-label={copied ? t("已复制") : t("复制")} title={copied ? t("已复制") : t("复制")} onClick={copy}>
        <Icon name={copied ? 'check-outline' : 'copy-outline'} />
      </button>
      {side === 'end' ? <span className={actionsCss.endInfo}>{extra}{clockEl}</span> : extra}
    </div>
  )
}

const basename = path => path.split(/[\\/]/).pop()

function UserMessage({ message }) {
  const t = useTranslation()
  const { setComposerDraft } = useStore.getState()
  const text = message.parts[0].text
  const editBtn = text ? (
    <button type="button" className={actionsCss.action} aria-label={t("编辑并重发")} title={t("编辑并重发")} onClick={() => setComposerDraft(text)}>
      <Icon name="edit-outline" />
    </button>
  ) : null
  return (
    <div className={item.userRow}>
      <div className={item.userStack}>
        {message.files?.length > 0 && (
          <div className={item.attachmentRow} data-message-attachments="">
            {message.files.map(file => (
              <span key={file} className={item.fileCard} title={file}>
                <FileTypeIcon path={file} className={item.fileIcon} />
                <span className={item.fileContent}>
                  <span className={item.fileName}>{basename(file)}</span>
                  <span className={item.fileMeta}>{fileExtension(file).toUpperCase().slice(0, 8)}</span>
                </span>
              </span>
            ))}
          </div>
        )}
        {text && <div className={bubble.bubble} data-message-bubble="">{text}</div>}
      </div>
      <MessageActions text={text} time={message.createdAt} side="start" extra={editBtn} />
    </div>
  )
}

/** First line of the latest paragraph that already ended: the collapsed think row's live summary. */
function latestParagraphLine(text) {
  let summary = '', start = 0
  const separator = /\r?\n(?:[\t ]*\r?\n)+/g
  while (true) {
    const next = separator.exec(text)
    const end = next === null ? text.length : next.index + next[0].indexOf('\n')
    const newline = text.indexOf('\n', start)
    if (newline !== -1 && newline <= end) { const candidate = text.slice(start, newline).trim(); if (candidate) summary = candidate }
    if (next === null) return summary || text.split('\n')[0].trim()
    start = next.index + next[0].length
  }
}

const ReasoningRow = memo(function ReasoningRow({ part }) {
  const t = useTranslation()
  const [open, setOpen] = useState(false)
  const running = part.status === 'running'
  const summary = latestParagraphLine(part.text).replaceAll('**', '')
  return (
    <div className={reasoning.root} data-variant="think" data-state={running ? 'running' : 'ok'} data-expanded={open || undefined}>
      <DisclosureRow rowClassName={reasoning.row} leadingClassName={reasoning.leading} titleClassName={reasoning.title}
        icon={<Icon name="think-outline" />} title={t("思考")} running={running} open={open} expandable onToggle={() => setOpen(!open)}
        collapsedContent={<>
          <span className={reasoning.separator} aria-hidden="true" />
          <span className={reasoning.summary} data-streaming={running || undefined}><span className={reasoning.summaryText}><TextShimmer>{summary}</TextShimmer></span></span>
        </>}>
        <div className={reasoning.thinkBody}><Markdown text={part.text} streaming={running} compact /></div>
      </DisclosureRow>
    </div>
  )
})

const TOOL_TITLES = { bash: '运行命令', read: '读取', write: '写入', edit: '编辑', grep: '搜索', find: '查找文件', ls: '列出目录', question: '提问', skills_list: '查看技能', skills_load: '加载技能', skills_read_resource: '读取技能资料' }
const TOOL_ICONS = { bash: 'code-outline', read: 'eye-outline', write: 'edit-outline', edit: 'edit-outline', grep: 'search-outline', find: 'search-outline', ls: 'folder-open-outline', question: 'question-outline' }
const toolState = status => ({ completed: 'ok', failed: 'error', cancelled: 'stopped' })[status] ?? 'running'

function toolTitle(name, t) {
  if (TOOL_TITLES[name]) return t(TOOL_TITLES[name])
  if (name.startsWith('skills_op_')) return t("技能操作 · §0", name.slice('skills_op_'.length))
  // MCP tools are mcp__<server>__<tool>; the kernel's resource tools read what servers offer.
  const mcp = /^mcp__(.+?)__(.+)$/.exec(name)
  if (mcp) return `MCP · ${mcp[1]} · ${mcp[2]}`
  if (/_mcp_resource/.test(name)) return t("MCP 资源")
  return name
}

function toolSummary(name, input, t) {
  const args = parse(input)
  if (!args) return input.replace(/\s+/g, ' ')
  if (name === 'question' && Array.isArray(args.questions)) return `${args.questions[0]?.question ?? ''}${args.questions.length > 1 ? t("（共 §0 个问题）", args.questions.length) : ''}`
  const first = args.command ?? args.path ?? args.file_path ?? args.pattern ?? args.id ?? args.query
  return typeof first === 'string' ? first.replace(/\s+/g, ' ') : JSON.stringify(args)
}

const ToolRow = memo(function ToolRow({ part }) {
  const t = useTranslation(), language = useLanguage()
  const [open, setOpen] = useState(false)
  const state = toolState(part.status)
  const summary = toolSummary(part.name, part.input || '', t)
  const icon = TOOL_ICONS[part.name] ?? (part.name.startsWith('skills_') ? 'skill-outline' : /mcp/.test(part.name) ? 'plugin-pinwheel-outline' : 'cordis-plugin-outline')
  return (
    <div className={tool.root} data-variant="generic" data-tool={part.name} data-state={state}>
      <DisclosureRow rowClassName={tool.row} leadingClassName={tool.leading} titleClassName={tool.title}
        icon={<Icon name={icon} />} title={toolTitle(part.name, t)} running={state === 'running'} open={open} expandable onToggle={() => setOpen(!open)} keepContentWhenOpen
        collapsedContent={summary !== '' && <>
          <span className={tool.sep} aria-hidden="true" />
          <span className={clsx(tool.summary, state === 'error' && tool.errorSummary, state === 'stopped' && tool.stoppedSummary)}><TextShimmer>{summary}</TextShimmer></span>
        </>}>
        <div className={tool.bodyWrap}>
          <div className={tool.ioCard}>
            <div className={tool.ioSection}><span className={tool.ioLabel}>{t("输入")}</span><span className={tool.ioText}>{part.input}</span></div>
            {part.summary && <>
              <span className={tool.ioDivider} aria-hidden="true" />
              <div className={tool.ioSection}><span className={tool.ioLabel}>{t("输出")}</span><span className={tool.ioText} data-error={state === 'error' || undefined}>{toolPreview(part.summary, part.name, language)}</span></div>
            </>}
          </div>
        </div>
      </DisclosureRow>
    </div>
  )
})

const resolvePath = (file, workspace) => (file.startsWith('/') || /^[A-Z]:/i.test(file) ? file : `${workspace.replace(/[\\/]$/, '')}/${file}`)

function DeliverableCards({ paths, workspace, conversationId }) {
  const t = useTranslation()
  const { api, guard, setComposerDraft } = useStore.getState()
  return (
    <div className={deliverables.root}>
      <div className={deliverables.presented} data-single={paths.length === 1 || undefined}>
        {paths.map(file => {
          const full = resolvePath(file, workspace)
          const downloadHref = conversationId ? `/api/conversations/${encodeURIComponent(conversationId)}/artifact?path=${encodeURIComponent(file)}` : null
          return (
            <div key={file} className={deliverables.file}>
              <button type="button" className={deliverables.cardPreview} title={full} aria-label={t("打开 §0", basename(file))} onClick={() => guard(() => api('openPath', full))} />
              <span className={deliverables.fileIcon}><FileTypeIcon path={file} size={20} /></span>
              <div className={deliverables.fileBody}>
                <div className={deliverables.details}>
                  <span className={deliverables.fileName}>{basename(file)}</span>
                  <span className={deliverables.description}><span className={deliverables.secondaryText}>{fileExtension(file).toUpperCase()}</span><span className={deliverables.previewHint}>{t("点击打开")}</span></span>
                </div>
                <span className={deliverables.actions}>
                  {downloadHref && (
                    <a href={downloadHref} download={basename(file)} className={actionsCss.action} aria-label={t("下载 §0", basename(file))} title={t("下载 §0", basename(file))} onClick={e => e.stopPropagation()}>
                      <Icon name="download-outline" />
                    </a>
                  )}
                  <button type="button" className={actionsCss.action} aria-label={t("在下一条消息中引用")} title={t("在下一条消息中引用")}
                    onClick={e => { e.stopPropagation(); setComposerDraft(`@${file} `) }}>
                    <Icon name="paperclip-outline" />
                  </button>
                </span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

const PresentRow = memo(function PresentRow({ part }) {
  const t = useTranslation(), language = useLanguage()
  const [open, setOpen] = useState(false)
  const state = toolState(part.status)
  const paths = parse(part.input)?.paths ?? []
  const label = { ok: t("已交付"), running: t("正在交付"), error: t("交付失败"), stopped: t("已停止") }[state]
  return (
    <div className={tool.root} data-variant="present" data-state={state}>
      <DisclosureRow rowClassName={tool.row} leadingClassName={tool.leading} titleClassName={tool.title}
        icon={<Icon name="deliver-doc" />} title={t("交付文件")} running={state === 'running'} open={open} expandable={Boolean(part.summary)} onToggle={() => setOpen(!open)} keepContentWhenOpen
        collapsedContent={<>
          <span className={tool.sep} aria-hidden="true" />
          <span className={clsx(tool.summary, present.summary, state === 'error' && tool.errorSummary)}><TextShimmer>{label}</TextShimmer><span className={present.paths}>{paths.map(basename).join('、')}</span></span>
        </>}>
        <pre className={present.output}>{toolPreview(part.summary, part.name, language)}</pre>
      </DisclosureRow>
    </div>
  )
})

function CompactionRow({ part }) {
  const t = useTranslation()
  const detail = part.tokensBefore ? `${part.tokensBefore.toLocaleString()} → ${(part.tokensAfter ?? 0).toLocaleString()} tokens` : ''
  return (
    <div className={item.compactionRow}>
      <div className={item.compactionButton}>
        <span className={item.compactionLeading} aria-hidden="true"><span className={item.compactionContextIcon}><Icon name="api-outline" /></span></span>
        <span className={item.compactionTitle}>{part.status === 'running' ? t("正在整理上下文") : t("已整理较早的上下文")}</span>
        {detail && <><span className={item.compactionSep} aria-hidden="true" /><span className={item.compactionSummary}>{detail}</span></>}
      </div>
    </div>
  )
}

/** One assistant message as flow items: text and think rows group into steps, and each tool call is its own row. */
function assistantItems(message) {
  const items = []
  let step = []
  const flush = () => { if (step.length) { items.push({ kind: 'assistant-step', key: `${message.id}:${step[0].id}`, node: <AssistantStep parts={step} /> }); step = [] } }
  for (const part of message.parts) {
    if (part.type === 'text' || part.type === 'reasoning') { if (part.text) step.push(part); continue }
    flush()
    if (part.type === 'tool') items.push({ kind: 'tool-call', key: `${message.id}:${part.id}`, node: <div className={chat.callRow}>{part.name === 'artifact' ? <PresentRow part={part} /> : <ToolRow part={part} />}</div> })
    else if (part.type === 'context-compaction') items.push({ kind: 'compaction', key: `${message.id}:${part.id}`, node: <CompactionRow part={part} /> })
  }
  flush()
  return items
}

/** The tail closing a finished turn: every file it delivered, then copy for its last reply and the turn's token usage. */
function turnTail(turn, workspace, conversationId, t) {
  const delivered = turn.flatMap(message => message.parts.filter(part => part.type === 'tool' && part.name === 'artifact' && part.status === 'completed').flatMap(part => parse(part.input)?.paths ?? []))
  const replies = turn.map(message => message.parts.filter(part => part.type === 'text').map(part => part.text).join('\n\n')).filter(Boolean)
  const text = replies.at(-1) ?? ''
  if (!text && !delivered.length) return []
  const input = turn.reduce((sum, message) => sum + (message.usage?.inputTokens ?? 0), 0)
  const output = turn.reduce((sum, message) => sum + (message.usage?.outputTokens ?? 0), 0)
  const usage = input + output > 0 && <span className={actionsCss.timeEnd}>{t("输入 §0 · 输出 §1 tokens", input.toLocaleString(), output.toLocaleString())}</span>
  return [{ kind: 'turn-tail', key: `${turn.at(-1).id}:tail`, node: (
    <div className={tail.root}>
      {delivered.length > 0 && <DeliverableCards paths={delivered} workspace={workspace} conversationId={conversationId} />}
      {text && <MessageActions text={text} side="end" className={tail.actions} extra={usage} />}
    </div>
  ) }]
}

/** Flow items for the transcript: user rows, then each turn's assistant steps and tool rows, closed by its tail once the turn ended. */
function flowItems(messages, libraryTurns, workspace, conversationId, running, t) {
  const items = []
  let turn = []
  const byPos = new Map()
  for (const lt of libraryTurns || []) {
    const pos = Math.min(lt.after ?? messages.length, messages.length)
    if (!byPos.has(pos)) byPos.set(pos, [])
    byPos.get(pos).push(lt)
  }
  const emitLibraryAt = pos => {
    for (const lt of byPos.get(pos) || []) {
      items.push({ kind: 'library', key: `kb:${lt.id}`, node: <LibraryTurn turn={lt} /> })
    }
  }
  const close = () => { if (turn.length) items.push(...turnTail(turn, workspace, conversationId, t)); turn = [] }
  emitLibraryAt(0)
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i]
    // A message steered into a running turn belongs to that turn: it does not close it.
    if (message.role === 'user') { if (!message.steered) close(); items.push({ kind: 'user', key: message.id, node: <UserMessage message={message} /> }); emitLibraryAt(i + 1); continue }
    turn.push(message)
    items.push(...assistantItems(message))
    emitLibraryAt(i + 1)
  }
  if (!running) close()
  return items
}

const AssistantStep = memo(function AssistantStep({ parts }) {
  return (
    <div className={assistant.root} data-streaming={parts.some(part => part.status === 'running') || undefined}>
      <div className={assistant.body}>
        {parts.map(part => part.type === 'reasoning' ? <ReasoningRow key={part.id} part={part} /> : <Markdown key={part.id} text={part.text} streaming={part.status === 'running'} />)}
      </div>
    </div>
  )
})

function RunningStatus({ run }) {
  const t = useTranslation(), notice = useNotice()
  const label = `${t(PHASES[run.phase] ?? '正在执行')}${run.phase === 'python' && run.detail ? ` · ${notice(run.detail)}` : ''}`
  return (
    <div className={chat.running} data-chat-running="">
      <span className={chat.runningDivider} aria-hidden="true" />
      <span className={chat.runningContent} role="status">
        <span className={chat.runningIcon}><StateDot state="ongoing" size={14} /></span>
        <TextShimmer active className={chat.runningText}>{label}</TextShimmer>
      </span>
    </div>
  )
}

function TurnError({ error }) {
  const t = useTranslation(), notice = useNotice()
  return (
    <div className={item.turnErrorRow} role="status">
      <StateDot state={error.stopped ? 'warning' : 'error'} className={item.turnErrorDot} />
      <div className={item.turnErrorCopy}>
        <span className={error.stopped ? item.maxTokensTitle : item.turnErrorTitle}>{error.stopped ? t("任务已停止") : t("任务未完成")}</span>
        <span className={item.turnErrorMessage}>{error.stopped ? t("你停止了这次执行，可以补充要求后继续") : notice(error.message)}</span>
      </div>
    </div>
  )
}

/** The transcript column: every message flattened into deepseek-harness chat flow items. */
export function ChatFlow({ conversation }) {
  const t = useTranslation()
  const { id, messages, libraryTurns, run, error, workspace } = conversation
  const kbPending = useStore(state => state.libraryPending[id])
  const running = Boolean(run)
  const flow = useMemo(() => flowItems(messages, libraryTurns, workspace, id, running, t), [messages, libraryTurns, workspace, id, running, t])
  return (
    <div className={chat.frame}>
      <div className={chat.root}>
        <div className={chat.scroll}>
          <div className={chat.column} data-chat-flow="">
            {flow.map(entry => <div key={entry.key} className={chat.flowItem} data-chat-flow-kind={entry.kind} data-chat-group-part={entry.kind === 'turn-tail' ? 'response' : undefined}>{entry.node}</div>)}
            {kbPending && <div className={chat.flowItem} data-chat-flow-kind="library"><LibraryPending conversationId={id} pending={kbPending} /></div>}
            {run && <RunningStatus run={run} />}
            {error && !run && <div className={chat.flowItem}><TurnError error={error} /></div>}
          </div>
        </div>
      </div>
    </div>
  )
}
