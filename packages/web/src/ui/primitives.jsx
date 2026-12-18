// Slim shared primitives: the same public surface as before, without the large design-system layer.
import { useEffect, useRef } from 'react'
import clsx from 'clsx'
import { Icon } from './Icon.jsx'
import css from './slim.module.css'

export function Button({ variant = 'outline', size = 'md', icon, className, children, ...rest }) {
  return (
    <button type="button" className={clsx(css.button, css[variant], css[size], className)} {...rest}>
      {icon != null && <span className={css.buttonIcon}>{icon}</span>}
      {children}
    </button>
  )
}

export function TextShimmer({ children, active = false, className }) {
  return <span className={clsx(css.shimmer, className)} data-shimmer={active || undefined}>{children}</span>
}

export function DisclosureRow({ icon, title, open, expandable, onToggle, running = false, collapsedContent, keepContentWhenOpen = false, children, className, rowClassName, leadingClassName, titleClassName }) {
  const leading = open && expandable ? <Icon name="chevron-up-outline" /> : expandable ? <Icon name="chevron-down-outline" /> : icon
  return (
    <div className={clsx(css.disclosure, className)} data-open={open || undefined}>
      <div className={css.disclosureHeader} data-disclosure-header="">
        <div className={clsx(css.disclosureRow, rowClassName)} role={expandable ? 'button' : undefined} tabIndex={expandable ? 0 : undefined}
          aria-expanded={expandable ? open : undefined} onClick={expandable ? onToggle : undefined}
          onKeyDown={expandable ? event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onToggle() } } : undefined}>
          <span className={clsx(css.disclosureLeading, leadingClassName)}>{leading}</span>
          <TextShimmer active={running}><span className={clsx(css.disclosureTitle, titleClassName)}>{title}</span></TextShimmer>
          {(keepContentWhenOpen || !open) && collapsedContent}
        </div>
      </div>
      {open && children}
    </div>
  )
}

export function StateDot({ state, size, className }) {
  const edge = size ?? (state === 'ongoing' ? 14 : 10)
  return <span className={clsx(css.dot, className)} data-state={state} style={{ width: edge, height: edge }} aria-hidden="true" />
}

export function Menu({ open, onClose, onKeyDown, anchor, footer, children, className, role = 'menu', label }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!open) return
    const close = event => { if (ref.current && !ref.current.contains(event.target)) onClose?.() }
    const key = event => { if (event.key === 'Escape') onClose?.(); onKeyDown?.(event) }
    document.addEventListener('pointerdown', close)
    document.addEventListener('keydown', key)
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', key) }
  }, [open, onClose, onKeyDown])
  if (!open) return null
  return (
    <div ref={ref} className={clsx(css.menu, className)} role={role} aria-label={label}>
      {anchor}
      <div className={css.menuList}>{children}</div>
      {footer}
    </div>
  )
}

export function MenuItem({ icon, label, checked, autoFocus, selected = false, danger = false, onSelect }) {
  return (
    <button type="button" className={clsx(css.menuItem, selected && css.menuItemSelected, danger && css.menuItemDanger)} autoFocus={autoFocus} role="menuitemradio" aria-checked={checked} onClick={onSelect}>
      {icon && <span className={css.menuItemIcon}>{icon}</span>}
      <span className={css.menuItemLabel}>{label}</span>
    </button>
  )
}

export function MenuSeparator() { return <div className={css.menuSeparator} role="separator" /> }

export function Toast({ text, tone, onClose }) {
  return (
    <div className={clsx(css.toast, tone === 'error' && css.toastError)} role="status">
      <span>{text}</span>
      <button type="button" className={css.toastClose} onClick={onClose} aria-label="关闭"><Icon name="close-outline" size={14} /></button>
    </div>
  )
}

export function Modal({ open, onClose, title, description, children, footer, className, contentClassName }) {
  useEffect(() => {
    if (!open) return
    const key = event => { if (event.key === 'Escape') onClose?.() }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  }, [open, onClose])
  if (!open) return null
  return (
    <div className={css.modalBackdrop} role="dialog" aria-modal="true" aria-label={typeof title === 'string' ? title : undefined} onPointerDown={event => { if (event.target === event.currentTarget) onClose?.() }}>
      <div className={clsx(css.modal, className)}>
        <div className={css.modalHeader}><h2 className={css.modalTitle}>{title}</h2><button type="button" className={css.modalClose} onClick={onClose} aria-label="关闭"><Icon name="close-outline" size={16} /></button></div>
        {description && <p className={css.modalDescription}>{description}</p>}
        <div className={clsx(css.modalContent, contentClassName)}>{children}</div>
        {footer && <div className={css.modalFooter}>{footer}</div>}
      </div>
    </div>
  )
}
