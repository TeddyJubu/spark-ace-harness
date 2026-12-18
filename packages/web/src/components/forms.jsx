import { useTranslation } from '../i18n.js'
import { useState } from 'react'
import { Button, Menu, MenuItem, Modal } from '../ui/primitives.jsx'
import { Icon } from '../ui/Icon.jsx'
import css from './forms.module.css'
import models from '../ui/ModelsSection.module.css'
import switchCss from '../ui/Switch.module.css'

// Form controls shared by the settings dialog and the extensions page, in the deepseek-harness settings style.

/** deepseek-harness Switch: the on/off state is aria-checked. */
export function Switch({ checked, onChange, label, disabled = false }) {
  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={label} title={label} disabled={disabled} className={switchCss.switch} onClick={() => onChange(!checked)}>
      <span className={switchCss.thumb} />
    </button>
  )
}

export function Field({ label, children }) {
  return <label className={models.field}><span className={models.fieldLabel}>{label}</span>{children}</label>
}


export const button = kind => models[kind]
export const inputClass = models.input

/** A destructive action that asks first in a deepseek-harness Modal. */
/** Asks before a destructive action, in a deepseek-harness Modal whose confirm button is red. */
export function ConfirmDialog({ open, onClose, title, description, confirmLabel, onConfirm }) {
  const t = useTranslation()
  const [busy, setBusy] = useState(false)
  const run = async () => { setBusy(true); try { await onConfirm() } finally { setBusy(false); onClose() } }
  return (
    <Modal open={open} onClose={onClose} title={title} description={description}
      footer={<>
        <Button variant="outline" onClick={onClose}>{t("取消")}</Button>
        <Button variant="primary" className={css.danger} disabled={busy} onClick={run}>{confirmLabel ?? t('删除')}</Button>
      </>} />
  )
}

/**
 * The secondary actions of an item behind one "…" button; a `danger` entry asks first through ConfirmDialog.
 * actions: [{ label, icon, onSelect } | { label, icon, danger: { title, description }, onSelect }]
 */
export function MoreActions({ label, actions }) {
  const [open, setOpen] = useState(false), [confirming, setConfirming] = useState(null)
  return (
    <>
      <Menu open={open} onClose={() => setOpen(false)} align="end"
        anchor={<Button variant="outline" size="sm" aria-label={label} title={label} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)} icon={<Icon name="ellipsis-outline" size={14} />} />}>
        {actions.map(action => (
          <MenuItem key={action.label} icon={<Icon name={action.icon} />} label={action.label} danger={Boolean(action.danger)}
            onSelect={() => { setOpen(false); if (action.danger) setConfirming(action); else action.onSelect() }} />
        ))}
      </Menu>
      <ConfirmDialog open={confirming !== null} onClose={() => setConfirming(null)} title={confirming?.danger.title} description={confirming?.danger.description}
        confirmLabel={confirming?.label} onConfirm={() => confirming.onSelect()} />
    </>
  )
}
