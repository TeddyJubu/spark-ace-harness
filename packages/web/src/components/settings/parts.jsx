import { useState } from 'react'
import clsx from 'clsx'
import { Icon } from '../../ui/Icon.jsx'
import { Menu, MenuItem } from '../../ui/primitives.jsx'
import pref from '../../ui/PreferenceRow.module.css'
import models from '../../ui/ModelsSection.module.css'

/** A settings section: title, one-line introduction, content. */
export function Section({ title, intro, actions, children }) {
  return (
    <div className={models.section}>
      <div className={models.sectionHeader}>
        <h2 className={models.title}>{title}</h2>
        {intro && <p className={models.intro}>{intro}</p>}
      </div>
      {actions}
      {children}
    </div>
  )
}

/** Title and description on the left, a control on the right. */
export function Row({ title, description, children }) {
  return (
    <div className={pref.row}>
      <div className={pref.rowText}>
        <div className={pref.title}>{title}</div>
        {description && <div className={pref.desc}>{description}</div>}
      </div>
      {children}
    </div>
  )
}

/** deepseek-harness PreferenceRow: a value selector that opens a menu. */
export function PreferenceRow({ title, description, value, options, onSelect }) {
  const [open, setOpen] = useState(false)
  const current = options.find(option => option.value === value)
  return (
    <Row title={title} description={description}>
      <Menu open={open} onClose={() => setOpen(false)} align="end"
        anchor={
          <button type="button" className={pref.selector} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
            {current.label}
            <Icon name="chevron-down-outline" className={pref.chevron} />
          </button>
        }>
        {options.map(option => <MenuItem key={option.value} icon={option.icon} label={option.label} selected={option.value === value} onSelect={() => { setOpen(false); onSelect(option.value) }} />)}
      </Menu>
    </Row>
  )
}

/** A card in a settings list (deepseek-harness provider card): identity on the left, actions on the right, body below. */
export function Card({ name, tags = [], status, actions, open = false, children }) {
  return (
    <li className={clsx(models.rowCard, open && models.rowCardOpen)}>
      <div className={models.rowHead}>
        <span className={models.rowIdentity}>
          <span className={models.rowName}>{name}</span>
          {tags.filter(Boolean).map(tag => <span key={tag} className={models.rowTag}>{tag}</span>)}
          {status}
        </span>
        {actions && <span className={models.rowActions}>{actions}</span>}
      </div>
      {children}
    </li>
  )
}

/** A state in words, with a dot for ok (green) or warn (amber); a plain state has no dot. */
export function Status({ tone, children }) {
  return (
    <span className={clsx(models.accountStatus, tone === 'ok' && models.accountStatusOk)}>
      {tone && <span className={clsx(models.credentialDot, tone === 'ok' ? models.credentialDotConfigured : models.credentialDotMissing)} aria-hidden="true" />}{children}
    </span>
  )
}

/** A titled block that opens on demand (deepseek-harness FoldSection). */
export function Fold({ title, meta, open, onToggle, children }) {
  return (
    <section className={models.fold} aria-label={title}>
      <div className={models.foldHead}>
        <button type="button" className={models.foldToggle} aria-expanded={open} onClick={() => onToggle(!open)}>
          {title}<Icon name={open ? 'chevron-down-outline' : 'chevron-right-outline'} />
        </button>
        {meta && <span className={models.foldMeta}>{meta}</span>}
      </div>
      {open && <div className={models.foldBody}>{children}</div>}
    </section>
  )
}
