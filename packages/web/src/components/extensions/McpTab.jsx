import { useNotice, useTranslation } from '../../i18n.js'
import { useCallback, useEffect, useState } from 'react'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { Button } from '../../ui/primitives.jsx'
import { Field, MoreActions, Switch, inputClass } from '../forms.jsx'
import { DetailHead, Dot, Empty, Group, ItemRow, List, Toggle } from './parts.jsx'
import models from '../../ui/ModelsSection.module.css'
import css from './extensions.module.css'

export const NEW_SERVER = '+new', IMPORT_SERVERS = '+import'

const EXPOSURES = [
  { value: 'direct', label: '直接提供给模型（推荐）' },
  { value: 'deferred', label: '按需搜索后提供' },
  { value: 'codemode', label: '只在代码模式脚本中调用' },
  { value: 'hidden', label: '隐藏' },
]

// Multi-line fields: one argument per line; KEY=VALUE (env) or Name: value (headers).
const lines = text => text.split('\n').map(line => line.trim()).filter(Boolean)
function pairs(text, separator, field, t) {
  return Object.fromEntries(lines(text).map(line => {
    const index = line.indexOf(separator)
    if (index < 1) throw new Error(t("§0格式应为 名称§1值：§2", field, separator, line))
    return [line.slice(0, index).trim(), line.slice(index + 1).trim()]
  }))
}
const unpairs = (value = {}, separator) => Object.entries(value).map(([key, item]) => `${key}${separator}${item}`).join('\n')
// The kernel's own default for an entry without `exposure`; servers added here are written as direct.
const KERNEL_EXPOSURE = 'codemode', NEW_EXPOSURE = 'direct'
const exposureOf = server => server?.exposure ?? KERNEL_EXPOSURE
const transport = server => server.url ?? [server.command, ...(server.args ?? [])].join(' ')

function toForm(server) {
  return {
    name: server?.name ?? '', kind: server?.url ? 'http' : 'stdio', command: server?.command ?? '', args: (server?.args ?? []).join('\n'),
    env: unpairs(server?.env, '='), url: server?.url ?? '', headers: unpairs(server?.headers, ': '), description: server?.description ?? '', exposure: server ? exposureOf(server) : NEW_EXPOSURE,
  }
}

function toEntry(form, previous, t) {
  const common = { description: form.description.trim() || undefined, exposure: form.exposure, ...(previous?.enabled === false ? { enabled: false } : {}), ...(previous?.timeout ? { timeout: previous.timeout } : {}), ...(previous?.toolExposure ? { toolExposure: previous.toolExposure } : {}) }
  return form.kind === 'stdio'
    ? { command: form.command.trim(), args: lines(form.args), env: form.env.trim() ? pairs(form.env, '=', t('环境变量'), t) : undefined, ...(previous?.cwd ? { cwd: previous.cwd } : {}), ...common }
    : { url: form.url.trim(), headers: form.headers.trim() ? pairs(form.headers, ':', t('请求头'), t) : undefined, ...(previous?.oauth ? { oauth: previous.oauth } : {}), ...common }
}

/** Servers from mcp.json and the kernel's status of each; status connects to every server, so it loads after the list. */
function useServers() {
  const { api, guard } = useStore.getState()
  const [servers, setServers] = useState(null), [statuses, setStatuses] = useState({}), [checking, setChecking] = useState(false)
  const check = useCallback(async () => {
    setChecking(true)
    try { setStatuses(Object.fromEntries((await api('mcpStatus')).map(item => [item.name, item]))) } finally { setChecking(false) }
  }, [])
  const reload = useCallback(() => guard(async () => { setServers(await api('mcpServers')); await check() }), [check])
  useEffect(() => { void reload() }, [reload])
  return { servers, statuses, checking, reload, check: () => guard(check) }
}

function stateOf(server, status, checking, t) {
  if (server.enabled === false) return { tone: undefined, text: t("已停用") }
  if (!status) return { tone: undefined, text: checking ? t("连接中…") : t("未检查") }
  if (status.state === 'connected') return { tone: 'ok', text: t("§0 个工具", status.tools.length) }
  return { tone: 'error', text: status.state === 'failed' ? t("连接失败") : status.state }
}

const enabledSwitch = (server, reload, t) => (
  <Switch label={`${server.enabled === false ? t("启用") : t("停用")} ${server.name}`} checked={server.enabled !== false}
    onChange={value => useStore.getState().guard(async () => { await useStore.getState().api('setMcpServerEnabled', server.name, value); await reload() })} />
)

export function McpList() {
  const t = useTranslation()
  const { openExtensions } = useStore.getState()
  const { servers, statuses, checking, reload, check } = useServers()
  if (!servers) return null
  return (
    <Group label={t("已配置")} count={servers.length || undefined}
      actions={<>
        {servers.length > 0 && <Button variant="ghost" size="sm" disabled={checking} onClick={check}>{checking ? t("检查中…") : t("检查连接")}</Button>}
        <Button variant="ghost" size="sm" onClick={() => openExtensions('mcp', IMPORT_SERVERS)} icon={<Icon name="download-outline" size={14} />}>{t("导入配置")}</Button>
        <Button variant="ghost" size="sm" onClick={() => openExtensions('mcp', NEW_SERVER)} icon={<Icon name="plus-outline" size={14} />}>{t("添加服务")}</Button>
      </>}>
      {servers.length ? (
        <List>
          {servers.map(server => {
            const state = stateOf(server, statuses[server.name], checking, t)
            return <ItemRow key={server.name} icon="plugin-pinwheel-outline" name={server.name} description={server.description || transport(server)} off={server.enabled === false}
              meta={<Dot tone={state.tone}>{state.text}</Dot>} onOpen={() => openExtensions('mcp', server.name)} />
          })}
        </List>
      ) : (
        <Empty text={t("还没有 MCP 服务")} />
      )}
    </Group>
  )
}

function ServerForm({ server, onDone }) {
  const t = useTranslation()
  const [form, setForm] = useState(() => toForm(server))
  const { api, guard } = useStore.getState()
  const set = key => event => setForm({ ...form, [key]: event.target.value })
  const save = () => guard(async () => { const name = form.name.trim(); await api('saveMcpServer', name, toEntry(form, server, t), server?.name ?? name); onDone(name) })
  return (
    <div className={css.form}>
      <div className={css.pair}>
        <Field label={t("名称")}><input className={inputClass} value={form.name} onChange={set('name')} placeholder="filesystem" spellCheck={false} /></Field>
        <Field label={t("连接方式")}>
          <select className={`${inputClass} ${models.selectInput}`} value={form.kind} onChange={set('kind')}>
            <option value="stdio">{t("本机进程")}</option>
            <option value="http">{t("远程服务（HTTP）")}</option>
          </select>
        </Field>
      </div>
      {form.kind === 'stdio' ? <>
        <Field label={t("启动命令")}><input className={`${inputClass} ${css.code}`} value={form.command} onChange={set('command')} placeholder="npx" spellCheck={false} /></Field>
        <Field label={t("参数（每行一个）")}><textarea className={`${inputClass} ${css.textarea} ${css.code}`} rows={3} value={form.args} onChange={set('args')} placeholder={'-y\n@modelcontextprotocol/server-filesystem\n/Users/me/Documents'} spellCheck={false} /></Field>
        <Field label={t("环境变量（每行 KEY=VALUE）")}><textarea className={`${inputClass} ${css.textarea} ${css.code}`} rows={2} value={form.env} onChange={set('env')} spellCheck={false} /></Field>
      </> : <>
        <Field label={t("服务地址")}><input className={`${inputClass} ${css.code}`} value={form.url} onChange={set('url')} placeholder="https://example.com/mcp" spellCheck={false} /></Field>
        <Field label={t("请求头（每行 名称: 值）")}><textarea className={`${inputClass} ${css.textarea} ${css.code}`} rows={2} value={form.headers} onChange={set('headers')} placeholder="Authorization: Bearer …" spellCheck={false} /></Field>
      </>}
      <Field label={t("说明")}><input className={inputClass} value={form.description} onChange={set('description')} /></Field>
      <Field label={t("工具提供方式")}>
        <select className={`${inputClass} ${models.selectInput}`} value={form.exposure} onChange={set('exposure')}>
          {EXPOSURES.map(item => <option key={item.value} value={item.value}>{t(item.label)}</option>)}
        </select>
      </Field>
      <div className={css.formActions}>
        <Button variant="outline" onClick={() => onDone(server?.name ?? null)}>{t("取消")}</Button>
        <Button variant="primary" onClick={save}>{t("保存")}</Button>
      </div>
    </div>
  )
}

/** Pastes an `mcpServers` object copied from Claude Desktop, Claude Code, Cursor or another client. */
function ImportServers() {
  const t = useTranslation()
  const [text, setText] = useState('')
  const { api, guard, openExtensions } = useStore.getState()
  const save = () => guard(async () => {
    const value = JSON.parse(text)
    const servers = value.mcpServers ?? value
    if (!servers || typeof servers !== 'object' || Array.isArray(servers)) throw new Error(t("需要 { \"mcpServers\": { 名称: 配置 } } 格式"))
    for (const [name, entry] of Object.entries(servers)) await api('saveMcpServer', name, entry, name)
    openExtensions('mcp')
  })
  return <>
    <DetailHead icon="plugin-pinwheel-outline" title={t("导入 MCP 配置")} meta={t("粘贴 mcpServers 配置")} />
    <div className={css.form}>
      <textarea className={`${inputClass} ${css.textarea} ${css.code}`} rows={12} value={text} onChange={event => setText(event.target.value)} spellCheck={false} aria-label={t("mcpServers 配置")}
        placeholder={'{\n  "mcpServers": {\n    "filesystem": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/Documents"] }\n  }\n}'} />
      <div className={css.formActions}>
        <Button variant="outline" onClick={() => openExtensions('mcp')}>{t("取消")}</Button>
        <Button variant="primary" disabled={!text.trim()} onClick={save}>{t("导入")}</Button>
      </div>
    </div>
  </>
}

export function McpDetail({ name }) {
  const t = useTranslation(), notice = useNotice()
  const { api, guard, openExtensions } = useStore.getState()
  const { servers, statuses, checking, reload, check } = useServers()
  const [editing, setEditing] = useState(false)
  if (name === IMPORT_SERVERS) return <ImportServers />
  if (name === NEW_SERVER) return <>
    <DetailHead icon="plugin-pinwheel-outline" title={t("添加 MCP 服务")} />
    <ServerForm onDone={saved => openExtensions('mcp', saved)} />
  </>
  if (!servers) return null
  const server = servers.find(item => item.name === name)
  if (!server) return <Empty text={t("没有找到 MCP 服务 §0。", name)}><Button variant="outline" size="sm" onClick={() => openExtensions('mcp')}>{t("返回列表")}</Button></Empty>
  const status = statuses[server.name], state = stateOf(server, status, checking, t)
  const meta = [server.url ? t("远程服务") : t("本机进程"), t(EXPOSURES.find(item => item.value === exposureOf(server))?.label ?? '').replace(t('（推荐）'), '')].join(' · ')
  return <>
    <DetailHead icon="plugin-pinwheel-outline" title={server.name} meta={meta}
      actions={!editing && <>
        <Toggle on={server.enabled !== false}>{enabledSwitch(server, reload, t)}</Toggle>
        <Button variant="outline" size="sm" onClick={() => setEditing(true)}>{t("编辑")}</Button>
        <MoreActions label={t("更多操作")} actions={[
          ...(server.url ? [{ label: t("OAuth 登录"), icon: 'user-outline', onSelect: () => guard(async () => { await api('mcpLogin', server.name); await reload() }) }] : []),
          { label: t("删除"), icon: 'trash-outline', danger: { title: t("删除 MCP 服务 §0？", server.name), description: t("只删除配置，已保存的登录凭据保留。") },
            onSelect: () => guard(async () => { await api('removeMcpServer', server.name); openExtensions('mcp') }) },
        ]} />
      </>} />
    {editing ? <ServerForm server={server} onDone={saved => { setEditing(false); if (saved && saved !== server.name) openExtensions('mcp', saved); else void reload() }} /> : <>
      {server.description && <p className={css.prose}>{server.description}</p>}
      <dl className={css.defs}>
        <dt>{t("状态")}</dt>
        <dd className={css.status}><Dot tone={state.tone}>{state.tone === 'ok' ? t("已连接 · §0", state.text) : state.text}</Dot>
          <Button variant="ghost" size="sm" disabled={checking} onClick={check} icon={<Icon name="refresh-outline" size={14} />}>{checking ? t("检查中") : t("重新检查")}</Button></dd>
        <dt>{server.url ? t("地址") : t("命令")}</dt>
        <dd className={css.code}>{transport(server)}</dd>
      </dl>
      {status?.error && <p className={css.notice} data-tone="error">{notice(status.error)}</p>}
      {status?.tools.length > 0 && (
        <section className={css.section}>
          <h2 className={css.sectionTitle}>{t("工具")}{status.resources ? t("（另提供资源读取）") : ''}</h2>
          <div className={css.chips}>{status.tools.map(tool => <span key={tool} className={css.chip}>{tool}</span>)}</div>
        </section>
      )}
    </>}
  </>
}
