import { useTranslation } from '../i18n.js'
import { useEffect, useId, useRef } from 'react'
import { createPortal } from 'react-dom'
import clsx from 'clsx'
import { Icon } from './Icon.jsx'
import buttonCss from './Button.module.css'
import disclosureCss from './DisclosureRow.module.css'
import shimmerCss from './TextShimmer.module.css'
import dotCss from './StateDot.module.css'
import menuCss from './Menu.module.css'
import surfaceCss from './MenuSurface.module.css'
import toastCss from './Toast.module.css'
import modalCss from './Modal.module.css'

export function Button({ variant = 'outline', size = 'md', icon, className, children, ...rest }) {
  return (
    <button type="button" className={clsx(buttonCss.button, buttonCss[variant], buttonCss[size], className)} {...rest}>
      {icon != null && <span className={buttonCss.icon}>{icon}</span>}
      {children}
    </button>
  )
}

/** Text that sweeps a highlight across itself while `active`. */
export function TextShimmer({ children, active = false, className }) {
  const content = typeof children === 'string' ? <span className={shimmerCss.text}>{children}</span> : children
  return (
    <span className={clsx(shimmerCss.root, className)} data-shimmer={active || undefined}>
      <span className={shimmerCss.content}>{content}</span>
      {active && (
        <span className={shimmerCss.decoration} aria-hidden="true" inert="">
          <span className={shimmerCss.sweep}><span className={clsx(shimmerCss.content, shimmerCss.highlight)}>{content}</span></span>
        </span>
      )}
    </span>
  )
}

/** A header row that discloses its children; the icon turns into a chevron on hover. */
export function DisclosureRow({ icon, title, open, expandable, onToggle, running = false, collapsedContent, keepContentWhenOpen = false, children, className, rowClassName, leadingClassName, titleClassName }) {
  const leading = open && expandable
    ? <Icon name="chevron-up-outline" />
    : expandable ? <><span className={disclosureCss.iconIdle}>{icon}</span><Icon name="chevron-down-outline" className={disclosureCss.chevronHover} /></> : icon
  return (
    <div className={clsx(disclosureCss.root, className)} data-open={open || undefined}>
      <div className={disclosureCss.header} data-disclosure-header="">
        <div className={clsx(disclosureCss.row, rowClassName)} data-disclosure-row="" data-expandable={expandable || undefined}
          role={expandable ? 'button' : undefined} tabIndex={expandable ? 0 : undefined} aria-expanded={expandable ? open : undefined}
          onClick={expandable ? onToggle : undefined}
          onKeyDown={expandable ? event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onToggle() } } : undefined}>
          <span className={clsx(disclosureCss.leading, leadingClassName)}>{leading}</span>
          <TextShimmer active={running}>
            <TextShimmer className={clsx(disclosureCss.title, titleClassName)}>{title}</TextShimmer>
            {(keepContentWhenOpen || !open) && collapsedContent}
          </TextShimmer>
        </div>
      </div>
      {open && children}
    </div>
  )
}

export function StateDot({ state, size, className }) {
  const edge = size ?? (state === 'ongoing' ? 14 : 10)
  if (state === 'ongoing') {
    return (
      <span className={clsx(dotCss.spinner, className)} data-state="ongoing" aria-hidden="true"
        style={{ width: edge, height: edge, '--dsh-state-dot-stroke': `${edge / 12}px`, '--dsh-state-dot-inset': `${edge / 16}px` }}>
        <span className={dotCss.spinnerTrack} />
        <span className={dotCss.spinnerRotor}>
          <span className={dotCss.spinnerClip} data-side="left"><span className={dotCss.spinnerArc} /></span>
          <span className={dotCss.spinnerClip} data-side="right"><span className={dotCss.spinnerArc} /></span>
        </span>
      </span>
    )
  }
  return <span className={clsx(dotCss.dot, className)} data-state={state} style={{ width: edge, height: edge }} aria-hidden="true" />
}

/**
 * A dropdown anchored to `anchor` through CSS anchor positioning, rendered into document.body.
 * Closes on Escape and on a pointer press outside both the anchor and the list.
 */
export function Menu({ open, onClose, onKeyDown, anchor, side = 'bottom', align = 'start', footer, children, className, listClassName, role = 'menu', label }) {
  const name = `--menu-${useId().replace(/[^a-zA-Z0-9]/g, '')}`
  const root = useRef(null), list = useRef(null)
  useEffect(() => {
    if (!open) return
    const press = event => { if (!root.current?.contains(event.target) && !list.current?.contains(event.target)) onClose(event) }
    const key = event => { if (event.key === 'Escape') { event.stopPropagation(); onClose(event) } }
    addEventListener('pointerdown', press, true)
    addEventListener('keydown', key, true)
    return () => { removeEventListener('pointerdown', press, true); removeEventListener('keydown', key, true) }
  }, [open, onClose])
  return (
    <span ref={root} className={clsx(menuCss.root, className)} style={{ anchorName: name }}>
      {anchor}
      {open && createPortal(
        <div ref={list} className={clsx(surfaceCss.surface, menuCss.list, menuCss.scrollable, menuCss.portal, listClassName)} role={role} aria-label={label}
          data-menu-material="translucent" data-anchor-side={side} data-anchor-align={align} style={{ positionAnchor: name }}
          onKeyDown={onKeyDown} onClick={event => event.stopPropagation()}>
          <div aria-hidden="true" className={surfaceCss.material} />
          <div className={menuCss.viewport} role="presentation">{children}</div>
          {footer && <div className={menuCss.footer} role="presentation">{footer}</div>}
        </div>,
        document.body,
      )}
    </span>
  )
}

export function MenuItem({ icon, label, checked, autoFocus, selected = false, danger = false, onSelect }) {
  return (
    <div className={menuCss.itemWrap}>
      <button type="button" role={checked === undefined ? 'menuitem' : 'menuitemradio'} aria-checked={checked} autoFocus={autoFocus}
        className={clsx(menuCss.item, (checked ?? selected) && menuCss.selected, danger && menuCss.danger)} onClick={onSelect}>
        {icon && <span className={menuCss.itemIcon}>{icon}</span>}
        <span className={menuCss.itemLabel}>{label}</span>
        {(checked ?? selected) && <Icon name="check-outline" className={menuCss.check} />}
      </button>
    </div>
  )
}

export function MenuSeparator() {
  return <div className={menuCss.separator} role="separator" />
}

export function Toast({ text, tone, onClose }) {
  const t = useTranslation()
  return createPortal(
    <div className={toastCss.toast} role={tone === 'error' ? 'alert' : 'status'} onAnimationEnd={event => { if (event.animationName.includes('fade')) onClose() }}>
      {tone === 'success'
        ? <span className={clsx(toastCss.icon, toastCss.success)} aria-hidden="true"><Icon name="check-circle-outline" /></span>
        : <span className={toastCss.icon} aria-hidden="true"><Icon name="warning-outline" /></span>}
      <span className={toastCss.text}>{text}</span>
      <button type="button" className={toastCss.action} onClick={onClose}>{t("知道了")}</button>
    </div>,
    document.body,
  )
}

export function Modal({ open, onClose, title, description, children, footer, className, contentClassName }) {
  const t = useTranslation()
  useEffect(() => {
    if (!open) return
    const key = event => { if (event.key === 'Escape') onClose() }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [open, onClose])
  if (!open) return null
  return createPortal(
    <div className={modalCss.root} role="presentation">
      <div className={modalCss.mask} aria-hidden="true" onClick={onClose} />
      <div className={clsx(modalCss.dialog, className)} role="dialog" aria-modal="true" aria-label={title}>
        <div className={clsx(modalCss.content, contentClassName)}>
          <div className={modalCss.header}>
            <h2 className={modalCss.title}>{title}</h2>
            <button type="button" className={modalCss.close} aria-label={t("关闭")} onClick={onClose}><Icon name="close-outline" size={14} /></button>
          </div>
          {description && <p className={modalCss.description}>{description}</p>}
          {children !== undefined && <div className={modalCss.body}>{children}</div>}
        </div>
        {footer !== undefined && <div className={modalCss.footer}>{footer}</div>}
      </div>
    </div>,
    document.body,
  )
}
