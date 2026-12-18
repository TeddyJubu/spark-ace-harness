import { useTranslation } from '../../i18n.js'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { PermissionGlyph, TOOL_MODES } from '../composer/PermissionSelect.jsx'
import { PreferenceRow, Row, Section } from './parts.jsx'
import pref from '../../ui/PreferenceRow.module.css'

const THEMES = [
  { value: 'system', label: '跟随系统', icon: 'followsystem-outline' },
  { value: 'light', label: '浅色', icon: 'light-outline' },
  { value: 'dark', label: '深色', icon: 'dark-outline' },
]

export function GeneralSection() {
  const t = useTranslation()
  const settings = useStore(state => state.settings), theme = useStore(state => state.theme)
  const { updateSettings, guard, pick, setTheme } = useStore.getState()
  const mode = TOOL_MODES.find(item => item.value === settings.toolMode)
  return (
    <Section title={t("通用")}>
      <PreferenceRow title={t("工具权限")} description={t(mode.description)} value={settings.toolMode}
        options={TOOL_MODES.map(item => ({ ...item, label: t(item.label), icon: <PermissionGlyph mode={item.value} /> }))}
        onSelect={value => guard(() => updateSettings({ toolMode: value }))} />
      <Row title={t("默认工作区")} description={settings.workspace}>
        <button type="button" className={pref.selector} onClick={() => guard(async () => {
          const folder = await pick({ mode: 'directory', title: t("默认工作区"), start: settings.workspace })
          if (folder) await updateSettings({ workspace: folder })
        })}>{t("更换")}</button>
      </Row>
      <PreferenceRow title={t("外观")} description={t("界面使用浅色或深色主题")} value={theme}
        options={THEMES.map(item => ({ ...item, label: t(item.label), icon: <Icon name={item.icon} /> }))} onSelect={setTheme} />
    </Section>
  )
}
