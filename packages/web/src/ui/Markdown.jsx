import { useTranslation } from '../i18n.js'
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { Streamdown } from 'streamdown'
import { cjk } from '@streamdown/cjk'
import clsx from 'clsx'
import codeCss from './CodeBlock.module.css'
import css from './MarkdownText.module.css'

const SHIKI_PRE = { className: 'shiki css-variables', style: { backgroundColor: 'var(--shiki-background)', color: 'var(--shiki-foreground)' }, tabIndex: 0 }

/** A fenced code block: language banner with a copy action over shiki-highlighted code (plain while streaming). */
export function CodeBlock({ code, lang, streaming = false }) {
  const t = useTranslation()
  const trimmed = code.endsWith('\n') ? code.slice(0, -1) : code
  const [highlight, setHighlight] = useState(null)
  const shouldHighlight = !streaming && Boolean(lang)
  useEffect(() => {
    if (!shouldHighlight) return
    let active = true
    void import('./highlight.js').then(({ highlightToHtml }) => {
      if (active) setHighlight(() => highlightToHtml)
    }, () => {
      // Keep the plain block readable and copyable if the optional chunk fails to load.
    })
    return () => { active = false }
  }, [shouldHighlight])
  const html = useMemo(() => (shouldHighlight ? highlight?.(trimmed, lang) : undefined), [shouldHighlight, highlight, trimmed, lang])
  const [copied, setCopied] = useState(false)
  const root = useRef(null)
  const copy = () => {
    if (copied) return
    void navigator.clipboard.writeText(root.current.querySelector('pre').textContent).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1000) })
  }
  return (
    <div ref={root} className={clsx(codeCss.block, 'md-code-block')}>
      <div className={codeCss.bannerWrap}>
        <div className={codeCss.banner} data-code-block-banner="">
          <div className={codeCss.infostring}>{lang ?? ''}</div>
          <div className={codeCss.action}><button type="button" className={codeCss.copyButton} onClick={copy}>{copied ? t("已复制") : t("复制")}</button></div>
        </div>
      </div>
      <div className={codeCss.content} data-code-block-content="">
        {html === undefined ? <pre {...SHIKI_PRE} className={codeCss.plain}><code>{trimmed}</code></pre> : <div dangerouslySetInnerHTML={{ __html: html }} />}
      </div>
    </div>
  )
}

const plugins = { cjk }

function components(streaming) {
  return {
    inlineCode: ({ children }) => <code>{children}</code>,
    code: ({ className, children }) => <CodeBlock code={String(children)} lang={/language-(\S+)/.exec(className ?? '')?.[1]} streaming={streaming} />,
    table: ({ children }) => <div className={css.tableScroll} tabIndex={0}><table>{children}</table></div>,
    a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>,
  }
}
const STATIC = components(false), STREAMING = components(true)

/** Assistant markdown in deepseek-harness's MarkdownText typography, rendered incrementally by Streamdown while streaming. */
export const Markdown = memo(function Markdown({ text, streaming = false, compact = false }) {
  return (
    <div className={clsx(css.markdown, compact && css.compact)}>
      <Streamdown mode={streaming ? 'streaming' : 'static'} isAnimating={streaming} plugins={plugins} controls={false} linkSafety={{ enabled: false }}
        components={streaming ? STREAMING : STATIC}>{text}</Streamdown>
    </div>
  )
})
