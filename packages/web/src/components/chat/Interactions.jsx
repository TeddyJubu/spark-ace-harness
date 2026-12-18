import { useNotice, useTranslation } from '../../i18n.js'
import { useState } from 'react'
import clsx from 'clsx'
import { useStore } from '../../store.js'
import { Icon } from '../../ui/Icon.jsx'
import { Button, StateDot } from '../../ui/primitives.jsx'
import approval from '../../ui/ApprovalPanel.module.css'
import css from '../../ui/QuestionComposer.module.css'

/** deepseek-harness ApprovalCard: waiting strip, what the tool wants to do, reject / allow. */
export function ApprovalPanel({ interaction }) {
  const t = useTranslation(), notice = useNotice()
  const { respond, guard, stop } = useStore.getState()
  const [answered, setAnswered] = useState(false)
  const answer = async value => { setAnswered(true); if (!await guard(async () => { await respond(interaction.id, value); return true })) setAnswered(false) }
  return (
    <div className={approval.root} aria-busy={answered}>
      <div className={approval.card}>
        <div className={approval.strip}><StateDot state={answered ? 'ongoing' : 'warning'} />{t("等待确认")}</div>
        <div className={approval.body} tabIndex={0} role="group" aria-label={t("确认详情")}>
          <div className={approval.heading}><div className={approval.headline}>{notice(interaction.title)}</div></div>
          {interaction.details && <div className={approval.command}>{interaction.details}</div>}
        </div>
        <div className={approval.actionRow}>
          <Button variant="ghost" disabled={answered} onClick={() => guard(stop)} style={{ marginRight: 'auto' }}>{t("停止任务")}</Button>
          <Button variant="outline" className={approval.reject} disabled={answered} onClick={() => answer('deny')}>{t("拒绝")}</Button>
          <Button variant="primary" disabled={answered} onClick={() => answer('allow')}>{t("允许")}</Button>
        </div>
      </div>
    </div>
  )
}

/** Textarea that grows with its text through a hidden mirror, as in deepseek-harness's AnswerField. */
function AnswerField({ value, onChange, onEnter, disabled }) {
  const t = useTranslation()
  return (
    <div className={clsx(css.field, css.customInline)}>
      <div aria-hidden="true" className={css.fieldMirror}>{`${value}\n`}</div>
      <textarea className={css.fieldInput} value={value} rows={1} disabled={disabled} placeholder={t("输入你的答案")} onChange={event => onChange(event.target.value)}
        onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); onEnter() } }} />
    </div>
  )
}

/** deepseek-harness QuestionComposer: one question at a time with numbered options, a custom answer row, skip / next / submit. */
export function QuestionPanel({ interaction }) {
  const t = useTranslation(), notice = useNotice()
  const { questions } = JSON.parse(interaction.details)
  const { respond, guard } = useStore.getState()
  const [index, setIndex] = useState(0), [busy, setBusy] = useState(false), [error, setError] = useState(null)
  const [drafts, setDrafts] = useState(() => questions.map(() => ({ selected: [], custom: '' })))
  const question = questions[index], draft = drafts[index]
  const last = index === questions.length - 1
  const update = change => { setError(null); setDrafts(drafts.map((value, i) => (i === index ? { ...value, ...change(value) } : value))) }
  const choose = label => update(value => question.multiple
    ? { selected: value.selected.includes(label) ? value.selected.filter(item => item !== label) : [...value.selected, label] }
    : { selected: [label], custom: '' })
  const submit = values => {
    setBusy(true)
    const answers = values.map((value, i) => {
      const custom = value.custom.trim()
      return custom ? [...(questions[i].multiple ? value.selected : []), custom] : value.selected
    })
    void guard(async () => { await respond(interaction.id, answers); return true }).then(ok => { if (!ok) setBusy(false) })
  }
  const next = values => (last ? submit(values) : setIndex(index + 1))
  const proceed = () => {
    if (!draft.selected.length && !draft.custom.trim()) { setError(t("请选择一个选项或填写自定义答案。")); return }
    next(drafts)
  }
  const skip = () => { const values = drafts.map((value, i) => (i === index ? { selected: [], custom: '' } : value)); setDrafts(values); next(values) }
  return (
    <div className={css.frame}>
      <section className={css.card} aria-label={notice(interaction.title)}>
        <header className={css.header}>
          <div className={css.headingBlock}><div className={css.eyebrow}>{notice(interaction.title)}</div></div>
          <div className={css.headerActions}>
            <button type="button" className={css.iconButton} aria-label={t("放弃整组问题")} title={t("放弃整组问题")} disabled={busy} onClick={() => { setBusy(true); void guard(async () => { await respond(interaction.id, null); return true }).then(ok => { if (!ok) setBusy(false) }) }}>
              <Icon name="close-outline" />
            </button>
          </div>
        </header>
        <div className={css.body}>
          <div className={css.questionTitle}><h2 className={clsx(css.title, css.titlePreview)}>{question.question}</h2></div>
          <div className={css.options} role={question.multiple ? 'group' : 'radiogroup'}>
            {question.options.map((option, optionIndex) => {
              const selected = draft.selected.includes(option.label)
              return (
                <div key={option.label} className={clsx(css.optionRow, css.optionRowInteractive, selected && css.optionSelected)}>
                  <button type="button" className={css.option} role={question.multiple ? 'checkbox' : 'radio'} aria-checked={selected} disabled={busy} onClick={() => choose(option.label)}>
                    {question.multiple
                      ? <span className={clsx(css.checkbox, selected && css.checkboxChecked)} aria-hidden="true">{selected && <Icon name="check-outline" size={12} />}</span>
                      : <span className={css.number}>{optionIndex + 1}</span>}
                    <span className={css.optionCopy}>
                      <span className={css.optionLine}><span className={css.optionLabel}>{option.label}</span></span>
                      {option.description && <span className={css.description}>{option.description}</span>}
                    </span>
                  </button>
                </div>
              )
            })}
            {question.custom && (
              <div className={clsx(css.customRow, draft.custom && css.customRowActive)}>
                {question.multiple
                  ? <span className={clsx(css.checkbox, draft.custom && css.checkboxChecked)} aria-hidden="true">{draft.custom && <Icon name="check-outline" size={12} />}</span>
                  : <span className={css.number} aria-hidden="true"><Icon name="edit-outline" size={12} /></span>}
                <AnswerField value={draft.custom} disabled={busy} onEnter={proceed}
                  onChange={value => update(current => ({ custom: value, selected: question.multiple ? current.selected : [] }))} />
              </div>
            )}
          </div>
        </div>
        <footer className={css.footer}>
          <div className={css.pager}>
            {questions.length > 1 && <>
              <button type="button" className={css.iconButton} aria-label={t("上一题")} disabled={index === 0 || busy} onClick={() => setIndex(index - 1)}><Icon name="chevron-left-outline" /></button>
              <span className={css.progress}>{index + 1} / {questions.length}</span>
              <button type="button" className={css.iconButton} aria-label={t("下一题")} disabled={last || busy} onClick={proceed}><Icon name="chevron-right-outline" /></button>
            </>}
          </div>
          <div className={css.feedback} role="status">{error}</div>
          <div className={css.footerActions}>
            <Button variant="outline" disabled={busy} onClick={skip}>{t("跳过")}</Button>
            <Button variant="primary" disabled={busy} onClick={proceed}>{last ? t("提交") : t("下一题")}</Button>
          </div>
        </footer>
      </section>
    </div>
  )
}
