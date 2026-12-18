import { useLanguage, useNotice, useTranslation } from '../../i18n.js'
import { useEffect, useState } from 'react'
import { useStore } from '../../store.js'
import { Button } from '../../ui/primitives.jsx'
import { Field, MoreActions, Switch, inputClass } from '../forms.jsx'
import { Icon } from '../../ui/Icon.jsx'
import { DetailHead, Empty, Group, ItemRow, List, Toggle } from './parts.jsx'
import css from '../../ui/slim.module.css'

export const NEW_SKILL = '+new'

/** Only a runtime that is not ready says anything: preparing, or failed with its reason. */
function RuntimeNotice() {
  const t = useTranslation(), notice = useNotice()
  const [runtime, setRuntime] = useState(null)
  const { api } = useStore.getState()
  useEffect(() => {
    let timer, alive = true
    const poll = async () => {
      const state = await api('skillRuntime')
      if (!alive) return
      setRuntime(state)
      if (state?.state === 'preparing') timer = setTimeout(poll, 1500)
    }
    void poll()
    return () => { alive = false; clearTimeout(timer) }
  }, [])
  if (runtime?.state === 'preparing') return <p className={css.notice}>{t("正在准备技能运行环境：")}{notice(runtime.detail) || t("启动中")}</p>
  if (runtime?.state === 'failed') return <p className={css.notice} data-tone="error">{t("技能运行环境准备失败，下次执行任务时会重试：")}{notice(runtime.detail)}</p>
  return null
}

const toggle = (skill, t) => (
  <Switch label={`${skill.enabled ? t("停用") : t("启用")} ${skill.name}`} checked={skill.enabled}
    onChange={enabled => useStore.getState().guard(async () => { await useStore.getState().api('setSkillEnabled', skill.id, enabled); await useStore.getState().refreshSkills() })} />
)

/** The user's own skills as one-line rows. Built-in skills are not listed: there is nothing to do with them here. */
export function SkillsList() {
  const t = useTranslation()
  const skills = useStore(state => state.skills)
  const { openExtensions, api, guard, pick, refreshSkills } = useStore.getState()
  const mine = skills.filter(skill => skill.source === 'user')
  const install = () => guard(async () => {
    const folder = await pick({ mode: 'directory', title: t("选择技能文件夹") })
    if (folder) { const id = await api('installSkill', folder); await refreshSkills(); openExtensions('skills', id) }
  })
  return <>
    <RuntimeNotice />
    <Group label={t("已安装")} count={mine.length || undefined}
      actions={<>
        <Button variant="ghost" size="sm" onClick={install} icon={<Icon name="folder-open-outline" size={14} />}>{t("从文件夹安装")}</Button>
        <Button variant="ghost" size="sm" onClick={() => openExtensions('skills', NEW_SKILL)} icon={<Icon name="plus-outline" size={14} />}>{t("新建技能")}</Button>
      </>}>
      {mine.length ? <List>{mine.map(skill => (
        <ItemRow key={skill.id} icon="skill-outline" name={skill.name} description={skill.description} off={!skill.enabled}
          meta={!skill.enabled && t("已停用")} onOpen={() => openExtensions('skills', skill.id)} />
      ))}</List> : <Empty text={t("还没有技能")} />}
    </Group>
  </>
}

function NewSkill() {
  const t = useTranslation()
  const [form, setForm] = useState({ name: '', description: '', instructions: '' })
  const { api, guard, refreshSkills, openExtensions } = useStore.getState()
  const set = key => event => setForm({ ...form, [key]: event.target.value })
  return <>
    <DetailHead icon="skill-outline" title={t("新建技能")} />
    <div className={css.form}>
      <Field label={t("技能名")}><input className={inputClass} value={form.name} onChange={set('name')} placeholder="weekly-report" spellCheck={false} /></Field>
      <Field label={t("什么时候用、做什么")}><input className={inputClass} value={form.description} onChange={set('description')} placeholder={t("整理本周工作记录，生成周报 Word。用户要写周报时使用。")} /></Field>
      <Field label={t("步骤和要求")}><textarea className={`${inputClass} ${css.textarea}`} rows={10} value={form.instructions} onChange={set('instructions')} /></Field>
      <div className={css.formActions}>
        <Button variant="outline" onClick={() => openExtensions('skills')}>{t("取消")}</Button>
        <Button variant="primary" onClick={() => guard(async () => { const id = await api('createSkill', form); await refreshSkills(); openExtensions('skills', id) })}>{t("创建")}</Button>
      </div>
    </div>
  </>
}

export function SkillDetail({ id }) {
  const t = useTranslation(), language = useLanguage()
  const skill = useStore(state => state.skills.find(item => item.id === id))
  const { api, guard, refreshSkills, openExtensions } = useStore.getState()
  if (id === NEW_SKILL) return <NewSkill />
  if (!skill) return <Empty text={t("没有找到技能 §0。", id)}><Button variant="outline" size="sm" onClick={() => openExtensions('skills')}>{t("返回技能列表")}</Button></Empty>
  const meta = [skill.id !== skill.name && skill.id, skill.source === 'builtin' ? t("内置") : t("我的"), t("版本 §0", skill.version), !skill.enabled && t("已停用")].filter(Boolean).join(' · ')
  return <>
    <DetailHead icon="skill-outline" title={language === 'zh-CN' && skill.chinese ? skill.chinese.name : skill.name} meta={meta}
      actions={<>
        <Toggle on={skill.enabled}>{toggle(skill, t)}</Toggle>
        {skill.source === 'user' && <MoreActions label={t("更多操作")} actions={[
          { label: t("打开文件夹"), icon: 'folder-open-outline', onSelect: () => guard(() => api('openPath', skill.directory)) },
          { label: t("删除"), icon: 'trash-outline', danger: { title: t("删除技能 §0？", skill.id), description: t("技能文件夹会一并删除，无法恢复。") },
            onSelect: () => guard(async () => { await api('removeSkill', skill.id); await refreshSkills(); openExtensions('skills') }) },
        ]} />}
      </>} />
    <p className={css.prose}>{language === 'zh-CN' && skill.chinese ? skill.chinese.description : skill.description}</p>
    {skill.operations.length > 0 && (
      <section className={css.section}>
        <h2 className={css.sectionTitle}>{t("操作")}</h2>
        <ul className={css.operations}>
          {skill.operations.map(operation => <li key={operation.name}><span className={css.code}>{operation.name}</span><span>{operation.description}</span></li>)}
        </ul>
      </section>
    )}
    <p className={css.hint}>{t("输入")}<span className={css.code}>/skill:{skill.id}</span>{t("指定使用")}</p>
  </>
}
