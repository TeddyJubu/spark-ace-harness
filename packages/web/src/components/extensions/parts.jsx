import { useTranslation } from '../../i18n.js'
import clsx from 'clsx'
import { Icon } from '../../ui/Icon.jsx'
import css from '../../ui/slim.module.css'

/** One titled group of rows, with an item count and optional actions on the right. */
export function Group({ label, count, actions, children }) {
  return (
    <section className={css.group} aria-label={label}>
      <div className={css.groupHead}>
        <h2 className={css.groupLabel}>{label}</h2>
        {count !== undefined && <span className={css.count}>{count}</span>}
        {actions && <div className={css.groupActions}>{actions}</div>}
      </div>
      {children}
    </section>
  )
}

/**
 * One item on a single line: icon, name, one-line description, a short meta and an optional control.
 * The whole row opens the detail; the control keeps its clicks to itself.
 */
export function ItemRow({ icon, name, description, meta, control, off = false, onOpen }) {
  return (
    <li>
      <div className={clsx(css.row, off && css.off)} role="button" tabIndex={0} onClick={onOpen}
        onKeyDown={event => { if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); onOpen() } }}>
        <span className={css.rowIcon} aria-hidden="true"><Icon name={icon} size={16} /></span>
        <span className={css.rowText}>
          <span className={css.rowName}>{name}</span>
          {description && <span className={css.rowDesc}>{description}</span>}
        </span>
        {meta && <span className={css.rowMeta}>{meta}</span>}
        {control && <span onClick={event => event.stopPropagation()} onKeyDown={event => event.stopPropagation()}>{control}</span>}
        <Icon name="chevron-right-outline" size={14} className={css.chevron} />
      </div>
    </li>
  )
}

export const List = ({ children }) => <ul className={css.list}>{children}</ul>

/** A state dot with its words: ok (green), error (red) or neutral. */
export const Dot = ({ tone, children }) => <><span className={css.dot} data-tone={tone} aria-hidden="true" />{children}</>

/** The head of a detail view: icon, title, one meta line, and the item's actions. */
export function DetailHead({ icon, title, meta, actions }) {
  return (
    <div className={css.detailHead}>
      <span className={css.rowIcon} aria-hidden="true"><Icon name={icon} size={20} /></span>
      <div className={css.detailTitles}>
        <h1 className={css.detailTitle}>{title}</h1>
        {meta && <p className={css.detailMeta}>{meta}</p>}
      </div>
      {actions && <div className={css.detailActions}>{actions}</div>}
    </div>
  )
}

/** What an empty group teaches: one sentence and the action that fills it. */
export function Empty({ text, children }) {
  return <div className={css.empty}><p>{text}</p>{children}</div>
}

/** A detail view's on/off switch with its state in words beside it. */
export const Toggle = ({ on, children }) => {
  const t = useTranslation()
  return <span className={css.toggle}>{on ? t("已启用") : t("已停用")}{children}</span>
}
