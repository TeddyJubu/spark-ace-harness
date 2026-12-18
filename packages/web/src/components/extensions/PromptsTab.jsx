import { useTranslation } from '../../i18n.js'
import { useEffect, useState } from 'react'
import { useStore } from '../../store.js'
import { Button } from '../../ui/primitives.jsx'
import { Field, MoreActions, inputClass } from '../forms.jsx'
import { Icon } from '../../ui/Icon.jsx'
import { DetailHead, Empty, Group, ItemRow, List } from './parts.jsx'
import css from '../../ui/slim.module.css'

export const INSTRUCTIONS = '+instructions', NEW_TEMPLATE = '+new'

function useInstructions() {
  const [text, setText] = useState(null)
  useEffect(() => { void useStore.getState().guard(async () => setText(await useStore.getState().api('instructions'))) }, [])
  return [text, setText]
}

const firstLine = text => text.split('\n').map(line => line.replace(/^[-*#>\s]+/, '').trim()).find(Boolean)

/** Standing instructions as one row, then the prompt templates. */
export function PromptsList() {
  const t = useTranslation()
  const templates = useStore(state => state.templates)
  const { openExtensions } = useStore.getState()
  const [instructions] = useInstructions()
  return <>
    <Group label={t("常驻指令")}>
      <List>
        <ItemRow icon="list-pen-outline" name={t("每次对话都遵守")} description={instructions === null ? '' : firstLine(instructions) ?? t("未设置")}
          onOpen={() => openExtensions('prompts', INSTRUCTIONS)} />
      </List>
    </Group>
    <Group label={t("提示模板")} count={templates.length || undefined}
      actions={<Button variant="ghost" size="sm" onClick={() => openExtensions('prompts', NEW_TEMPLATE)} icon={<Icon name="plus-outline" size={14} />}>{t("新建模板")}</Button>}>
      {templates.length ? (
        <List>
          {templates.map(template => <ItemRow key={template.name} icon="edit-outline" name={`/${template.name}`} description={template.description}
            meta={template.argumentHint} onOpen={() => openExtensions('prompts', template.name)} />)}
        </List>
      ) : (
        <Empty text={t("还没有模板")} />
      )}
    </Group>
  </>
}

function InstructionsEditor() {
  const t = useTranslation()
  const [saved, setSaved] = useInstructions()
  const [text, setText] = useState(null)
  const { api, guard } = useStore.getState()
  if (saved === null) return null
  const value = text ?? saved
  return <>
    <DetailHead icon="list-pen-outline" title={t("常驻指令")} meta={t("工作目录里的 AGENTS.md、CLAUDE.md 同样生效")} />
    <div className={css.form}>
      <textarea className={`${inputClass} ${css.textarea}`} rows={14} value={value} onChange={event => setText(event.target.value)} aria-label={t("常驻指令")}
        placeholder={t("例如：\n- 金额统一保留两位小数，单位写在表头\n- 交付的 Excel 第一张表放汇总，第二张表写口径")} />
      <div className={css.formActions}>
        <Button variant="primary" disabled={value === saved} onClick={() => guard(async () => { setSaved(await api('saveInstructions', value)); setText(null) })}>{value === saved ? t("已保存") : t("保存")}</Button>
      </div>
    </div>
  </>
}

function TemplateEditor({ template }) {
  const t = useTranslation()
  const [form, setForm] = useState({ name: template?.name ?? '', description: template?.description ?? '', argumentHint: template?.argumentHint ?? '', body: template?.body ?? '' })
  const { api, guard, refreshTemplates, openExtensions } = useStore.getState()
  const set = key => event => setForm({ ...form, [key]: event.target.value })
  return (
    <div className={css.form}>
      <div className={css.pair}>
        <Field label={t("命令名")}><input className={inputClass} value={form.name} onChange={set('name')} placeholder="weekly-report" spellCheck={false} /></Field>
        <Field label={t("参数提示")}><input className={inputClass} value={form.argumentHint} onChange={set('argumentHint')} placeholder={t("[文件名]")} /></Field>
      </div>
      <Field label={t("说明")}><input className={inputClass} value={form.description} onChange={set('description')} placeholder={t("把本周记录整理成周报")} /></Field>
      <Field label={t("内容")}><textarea className={`${inputClass} ${css.textarea}`} rows={8} value={form.body} onChange={set('body')} placeholder={t("读取 ${1:-本周记录.xlsx}，按项目汇总工时，生成 周报.docx。")} /></Field>
      <p className={css.hint}>{t("$1、$2 是第几个参数，$@ 是全部参数，")}{t("${1:-默认值}")}{t("带默认值。")}</p>
      <div className={css.formActions}>
        <Button variant="outline" onClick={() => openExtensions('prompts')}>{t("取消")}</Button>
        <Button variant="primary" onClick={() => guard(async () => { await api('saveTemplate', form, template?.name ?? form.name); await refreshTemplates(); openExtensions('prompts', form.name) })}>{t("保存")}</Button>
      </div>
    </div>
  )
}

export function PromptDetail({ name }) {
  const t = useTranslation()
  const template = useStore(state => state.templates.find(item => item.name === name))
  const { api, guard, refreshTemplates, openExtensions } = useStore.getState()
  if (name === INSTRUCTIONS) return <InstructionsEditor />
  if (name === NEW_TEMPLATE) return <><DetailHead icon="edit-outline" title={t("新建提示模板")} meta={t("输入 /命令名 使用")} /><TemplateEditor /></>
  if (!template) return <Empty text={t("没有找到模板 /§0。", name)}><Button variant="outline" size="sm" onClick={() => openExtensions('prompts')}>{t("返回列表")}</Button></Empty>
  return <>
    <DetailHead icon="edit-outline" title={`/${template.name}`} meta={template.description}
      actions={<MoreActions label={t("更多操作")} actions={[
        { label: t("删除"), icon: 'trash-outline', danger: { title: t("删除模板 /§0？", template.name) }, onSelect: () => guard(async () => { await api('removeTemplate', template.name); await refreshTemplates(); openExtensions('prompts') }) },
      ]} />} />
    <TemplateEditor key={template.name} template={template} />
  </>
}
