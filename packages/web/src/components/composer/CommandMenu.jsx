import { useTranslation } from '../../i18n.js'
import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import clsx from 'clsx'
import menuCss from '../../ui/Menu.module.css'
import surfaceCss from '../../ui/MenuSurface.module.css'
import css from './composer.module.css'

/** Commands a message can start with: prompt templates (`/name`) and enabled skills (`/skill:id`). */
export function slashCommands({ text, templates, skills, language }) {
  const query = /^\/(\S*)$/.exec(text)?.[1]
  if (query === undefined) return []
  const all = [
    ...templates.map(template => ({ command: template.name, hint: [template.argumentHint, template.description].filter(Boolean).join(' · ') })),
    ...skills.filter(skill => skill.enabled).map(skill => ({ command: `skill:${skill.id}`, hint: language === 'zh-CN' && skill.chinese ? skill.chinese.name : skill.name === skill.id ? skill.description : skill.name })),
  ]
  const needle = query.toLowerCase()
  return all.filter(item => item.command.toLowerCase().includes(needle))
}

/** The slash command list above the composer card (`anchor` is the card's CSS anchor name). */
export function CommandMenu({ anchor, items, active, onPick, onHover }) {
  const t = useTranslation()
  useEffect(() => { document.getElementById(`slash-${active}`)?.scrollIntoView({ block: 'nearest' }) }, [active])
  return createPortal(
    <div className={clsx(surfaceCss.surface, menuCss.list, menuCss.scrollable, menuCss.portal)} role="listbox" aria-label={t("命令")}
      data-anchor-side="top" data-anchor-align="start" style={{ positionAnchor: anchor, maxWidth: 'min(560px, calc(100vw - 24px))' }}>
      <div aria-hidden="true" className={surfaceCss.material} />
      <div className={menuCss.viewport} role="presentation" style={{ maxHeight: 320 }}>
        {items.map((item, index) => (
          <div key={item.command} className={menuCss.itemWrap}>
            <button type="button" id={`slash-${index}`} role="option" aria-selected={index === active} className={clsx(menuCss.item, index === active && menuCss.selected)}
              onMouseDown={event => event.preventDefault()} onMouseEnter={() => onHover(index)} onClick={() => onPick(item)}>
              <span className={menuCss.itemLabel}><span className={css.commandName}>/{item.command}</span>{item.hint && <span className={css.commandHint}>{item.hint}</span>}</span>
            </button>
          </div>
        ))}
      </div>
    </div>,
    document.body,
  )
}
