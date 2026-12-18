import { useTranslation } from '../../i18n.js'
import { useState } from 'react'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { Menu, MenuItem } from '../../ui/primitives.jsx'
import css from '../../ui/ModelSelect.module.css'

/** The models a conversation can run on: every installed local model, plus the custom service when one is configured. */
function modelChoices(settings, models) {
  const local = models.models.filter(model => model.settings).map(model => ({ key: `local:${model.id}`, label: model.name, value: { source: 'local', id: model.id } }))
  const custom = settings.model.source === 'custom' ? [{ key: 'custom', label: settings.model.modelId, value: settings.model }] : []
  return [...local, ...custom]
}

export function ModelSelect({ locked }) {
  const t = useTranslation()
  const settings = useStore(state => state.settings), models = useStore(state => state.models)
  const { updateSettings, guard, openSettings } = useStore.getState()
  const [open, setOpen] = useState(false)
  const choices = modelChoices(settings, models)
  const currentKey = settings.model.source === 'custom' ? 'custom' : `local:${settings.model.id}`
  const current = choices.find(choice => choice.key === currentKey)
  return (
    <div className={css.root}>
      <Menu open={open} onClose={() => setOpen(false)} side="top" align="end"
        anchor={
          <button type="button" className={css.trigger} aria-label={t("模型：§0", current?.label ?? t("未选择"))} aria-haspopup="menu" aria-expanded={open} disabled={locked} onClick={() => setOpen(!open)}>
            <span className={css.triggerLabel}>{current?.label ?? t("选择模型")}</span>
            <span className={clsx(css.chevron, open && css.chevronOpen)} aria-hidden="true"><Icon name="chevron-down-outline" /></span>
          </button>
        }
        footer={<MenuItem icon={<Icon name="settings-outline" />} label={t("管理模型…")} onSelect={() => { setOpen(false); openSettings('models') }} />}>
        {choices.map(choice => (
          <MenuItem key={choice.key} label={choice.label} selected={choice.key === currentKey}
            onSelect={() => { setOpen(false); if (choice.key !== currentKey) void guard(() => updateSettings({ model: choice.value })) }} />
        ))}
        {!choices.length && <div className={css.empty}>{t("还没有可用的模型")}</div>}
      </Menu>
    </div>
  )
}
