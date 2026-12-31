import { useEffect, useState } from 'react'
import clsx from 'clsx'
import { useLanguage } from '../../i18n.js'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import css from './LibrarySwitch.module.css'

export function displaySourceName(source, zh) {
  if (!source) return ''
  const name = typeof source === 'string' ? source : source.name
  const isDefault = typeof source === 'object' ? source.kind === 'default' : name === '默认知识目录'
  if (!zh && isDefault && name === '默认知识目录') return 'Default Library Folder'
  return name
}

export function LibrarySwitch({ enabled, sourceId = '', docId = '', locked, onToggle, onScopeChange }) {
  const zh = useLanguage().startsWith('zh')
  const { api } = useStore.getState()
  const [sources, setSources] = useState([])
  const [docs, setDocs] = useState([])

  useEffect(() => {
    if (!enabled) return
    void Promise.all([api('kbOverview'), api('kbDocuments', { limit: 100 })])
      .then(([ov, list]) => {
        setSources((ov?.sources || []).filter(s => s.enabled))
        setDocs((list || []).filter(d => d.sourceEnabled))
      })
      .catch(() => {})
  }, [enabled])

  const value = docId ? `doc:${docId}` : sourceId ? `src:${sourceId}` : ''
  const handleChange = raw => {
    if (raw.startsWith('doc:')) onScopeChange({ sourceId: '', docId: raw.slice(4) })
    else if (raw.startsWith('src:')) onScopeChange({ sourceId: raw.slice(4), docId: '' })
    else onScopeChange({ sourceId: '', docId: '' })
  }

  return (
    <div className={css.wrap}>
      <button type="button" className={clsx(css.toggle, enabled && css.toggleOn)} aria-pressed={enabled}
        disabled={locked} title={zh ? '开启后本次提问检索本地知识库并附带原文引用（不干扰普通 Agent 对话）' : 'Query your local knowledge library with citations'}
        onClick={() => onToggle(!enabled)}>
        <Icon name="database-outline" size={14} />
        <span>{zh ? '知识库' : 'Library'}</span>
      </button>
      {enabled && (sources.length > 0 || docs.length > 0) && (
        <select className={css.scope} value={value} disabled={locked}
          aria-label={zh ? '知识库范围' : 'Library scope'}
          onChange={e => handleChange(e.target.value)}>
          <option value="">{zh ? '全部来源' : 'All sources'}</option>
          {sources.length > 0 && (
            <optgroup label={zh ? '按来源' : 'Sources'}>
              {sources.map(s => <option key={s.id} value={`src:${s.id}`}>{displaySourceName(s, zh)}</option>)}
            </optgroup>
          )}
          {docs.length > 0 && (
            <optgroup label={zh ? '指定文件' : 'Specific file'}>
              {docs.map(d => <option key={d.id} value={`doc:${d.id}`}>{d.title}</option>)}
            </optgroup>
          )}
        </select>
      )}
    </div>
  )
}
