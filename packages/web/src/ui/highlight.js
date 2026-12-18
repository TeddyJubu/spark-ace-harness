// Syntax highlighting with shiki's synchronous core and JavaScript regex engine; colors come from the
// --shiki-* custom properties in theme/shiki.css (css-variables theme), following deepseek-harness.
import { createCssVariablesTheme, createHighlighterCoreSync } from 'shiki/core'
import { createJavaScriptRegexEngine } from 'shiki/engine/javascript'
import python from 'shiki/langs/python.mjs'
import typescript from 'shiki/langs/typescript.mjs'
import javascript from 'shiki/langs/javascript.mjs'
import tsx from 'shiki/langs/tsx.mjs'
import jsx from 'shiki/langs/jsx.mjs'
import shellscript from 'shiki/langs/shellscript.mjs'
import json from 'shiki/langs/json.mjs'
import yaml from 'shiki/langs/yaml.mjs'
import html from 'shiki/langs/html.mjs'
import css from 'shiki/langs/css.mjs'
import sql from 'shiki/langs/sql.mjs'
import markdown from 'shiki/langs/markdown.mjs'

const theme = createCssVariablesTheme({ name: 'css-variables', variablePrefix: '--shiki-', fontStyle: true })
const highlighter = createHighlighterCoreSync({
  themes: [theme],
  langs: [python, typescript, javascript, tsx, jsx, shellscript, json, yaml, html, css, sql, markdown],
  engine: createJavaScriptRegexEngine(),
})
const loaded = new Set(highlighter.getLoadedLanguages())

/** Highlighted HTML for `code`, or undefined when no bundled grammar matches the fence's language. */
export function highlightToHtml(code, lang) {
  const id = lang?.toLowerCase()
  if (!id || !loaded.has(id)) return undefined
  return highlighter.codeToHtml(code, { lang: id, theme: 'css-variables', tokenizeMaxLineLength: 2000 })
}
