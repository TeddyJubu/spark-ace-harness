import { useMemo } from 'react'
import { languageFrom, noticeText, translator } from '@sparkaceharness/core/locale'
import { useStore } from './store.js'
import { messages } from './messages.js'

const browserLanguage = languageFrom(navigator.language)
export const selectLanguage = state => state.settings?.language ?? browserLanguage
export const useLanguage = () => useStore(selectLanguage)

export function useNotice() {
  const language = useLanguage()
  return value => noticeText(value, language)
}

export function useTranslation() {
  const language = useLanguage()
  return useMemo(() => translator(messages, language), [language])
}
