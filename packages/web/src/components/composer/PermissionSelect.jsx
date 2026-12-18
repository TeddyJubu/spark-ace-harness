import { useTranslation } from '../../i18n.js'
import { useState } from 'react'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { Menu, MenuItem } from '../../ui/primitives.jsx'
import css from '../../ui/PermissionSelect.module.css'

const SHIELD = 'M6.59624 2.14853C7.50155 1.80917 8.49914 1.80919 9.40444 2.14859L14 4V7.11961C14 11.6089 10.5565 13.5975 8.00035 14.5779C5.44423 13.5975 2 11.6089 2 7.11961V4L6.59624 2.14853Z'

export const TOOL_MODES = [
  { value: 'confirm', label: '逐步确认', description: '读文件、写文件、执行命令，每一步都先问你' },
  { value: 'auto', label: '命令前确认', description: '工作目录里的普通文件直接读写，执行命令或碰到目录外的文件先问你' },
  { value: 'full', label: '完全放行', description: '不再询问，适合放心交给它的目录' },
]

/** Glyph for a tool-permission mode: deepseek-harness's read-only / workspace-write / full-access shields. */
export function PermissionGlyph({ mode, weight = 'regular' }) {
  return (
    <svg width={16} height={16} viewBox="0 0 16 16" fill="none" aria-hidden="true" strokeWidth={weight === 'medium' ? 1.3 : 1}>
      {mode === 'auto'
        ? <>
            <path vectorEffect="non-scaling-stroke" d="M14 6.68994V4L9.40444 2.14859C8.49914 1.80919 7.50155 1.80917 6.59624 2.14853L2 4V7.11961C2 11.6089 5.44423 13.5975 8.00035 14.5779C8.404 14.4231 8.8303 14.2432 9.264 14.035" stroke="currentColor" strokeLinejoin="round" />
            <path vectorEffect="non-scaling-stroke" d="M5.5 6.5H10.5M5.5 10H8.5" stroke="currentColor" />
            <path vectorEffect="non-scaling-stroke" d="M10.37865 13.47795L14.23015 8.23882M12.5 13H15.5" stroke="currentColor" />
          </>
        : <>
            <path vectorEffect="non-scaling-stroke" d={SHIELD} stroke="currentColor" strokeLinejoin="round" />
            {mode === 'confirm'
              ? <path vectorEffect="non-scaling-stroke" d="M5.08545 8.13775L7.18455 10.2368C7.26636 10.3187 7.4003 10.3142 7.47649 10.2271L11.5148 5.61194" stroke="currentColor" />
              : <path vectorEffect="non-scaling-stroke" d="M8 4.5V10M8 11V12" stroke="currentColor" />}
          </>}
    </svg>
  )
}

export function PermissionSelect({ locked }) {
  const t = useTranslation()
  const toolMode = useStore(state => state.settings.toolMode)
  const { updateSettings, guard } = useStore.getState()
  const [open, setOpen] = useState(false)
  const current = TOOL_MODES.find(mode => mode.value === toolMode)
  return (
    <Menu open={open} onClose={() => setOpen(false)} side="top"
      anchor={
        <button type="button" className={css.trigger} aria-label={t('工具权限：§0', t(current.label))} title={t(current.description)} disabled={locked} onClick={() => setOpen(!open)}>
          <span className={css.triggerIcon} aria-hidden="true"><PermissionGlyph mode={current.value} weight="medium" /></span>
          <span className={css.triggerLabel}>{t(current.label)}</span>
          <span className={clsx(css.chevron, open && css.chevronOpen)} aria-hidden="true"><Icon name="chevron-down-outline" /></span>
        </button>
      }>
      {TOOL_MODES.map(mode => (
        <MenuItem key={mode.value} icon={<PermissionGlyph mode={mode.value} />} label={t(mode.label)} selected={mode.value === toolMode}
          onSelect={() => { setOpen(false); void guard(() => updateSettings({ toolMode: mode.value })) }} />
      ))}
    </Menu>
  )
}
