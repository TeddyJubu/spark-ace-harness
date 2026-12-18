import { create } from 'zustand'
import { applyEvent } from '@sparkaceharness/core/transcript'

async function api(method, ...args) {
  const response = await fetch(`/api/call/${method}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ args }) })
  const body = await response.json()
  if (!response.ok) throw new Error(body.error)
  return body.result
}

/** Sends browser files to the server's staging area; the returned paths go out with the next message. */
async function upload(files) {
  const form = new FormData()
  for (const file of files) form.append('files', file)
  const response = await fetch('/api/uploads', { method: 'POST', body: form })
  if (!response.ok) throw new Error(`上传失败：${response.status} ${await response.text()}`)
  return (await response.json()).paths
}

// applyEvent mutates; copy exactly what a batch touches so memoized messages re-render only when theirs changed.
function applyBatch(conversation, events) {
  const next = { ...conversation, messages: [...conversation.messages] }
  const copied = new Set()
  const copy = index => { if (index >= 0 && !copied.has(index)) { copied.add(index); next.messages[index] = { ...next.messages[index], parts: next.messages[index].parts.map(part => ({ ...part })) } } }
  for (const event of events) {
    if (event.type === 'run.finished') next.messages.forEach((_, index) => copy(index))
    else if (event.messageId) copy(next.messages.findIndex(message => message.id === event.messageId))
    applyEvent(next, event)
  }
  return next
}

const routeId = () => /^#\/c\/(.+)$/.exec(location.hash)?.[1] ?? null

const stored = (key, initial) => localStorage.getItem(`sparkaceharness:${key}`) ?? initial
const store = (key, value) => localStorage.setItem(`sparkaceharness:${key}`, value)

/** Workspaces in sidebar order: the default first, then each folder by its latest conversation. */
export function workspaces(settings, conversations) {
  const order = [settings.workspace]
  for (const item of conversations) if (!order.includes(item.workspace)) order.push(item.workspace)
  return order
}

export const folderName = folder => folder.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || folder

export const useStore = create((set, get) => ({
  ready: false, connected: false, settings: null, skills: [], templates: [], models: null, conversations: [], currentId: null, open: {}, error: null,
  draftWorkspace: null, settingsTab: null, drawerOpen: false, extensions: null, sidebarCollapsed: stored('sidebar-collapsed', 'false') === 'true', theme: stored('theme', 'system'),

  /**
   * Subscribes to the server's events and to route changes; returns the unsubscribe function. One
   * subscription per mounted app, so every event is applied once.
   */
  connect() {
    const events = new EventSource('/api/events')
    events.addEventListener('connected', () => set({ connected: true }))
    events.addEventListener('error', () => set({ connected: false }))
    events.addEventListener('run-events', message => {
      const { conversationId, events: batch } = JSON.parse(message.data)
      const conversation = get().open[conversationId]
      if (!conversation) return
      const next = applyBatch(conversation, batch)
      set({ open: { ...get().open, [conversationId]: next } })
      if (batch.some(event => event.type === 'conversation.title')) set({ conversations: get().conversations.map(item => (item.id === conversationId ? { ...item, title: next.title } : item)) })
      if (batch.some(event => event.type === 'run.finished' || event.type === 'message.user')) void get().refreshList()
    })
    events.addEventListener('run-error', message => set({ error: JSON.parse(message.data).message }))
    events.addEventListener('models', message => set({ models: JSON.parse(message.data) }))
    const route = () => {
      const id = routeId()
      if (id && id !== get().currentId) void get().guard(() => get().select(id))
    }
    addEventListener('hashchange', route)
    return () => { events.close(); removeEventListener('hashchange', route) }
  },
  async load() {
    const state = await api('bootstrap')
    const usable = state.models.models.some(model => model.settings) || state.settings.model.source === 'custom'
    set({ ...state, ready: true, draftWorkspace: state.settings.workspace, settingsTab: usable ? null : 'models' })
    const id = routeId()
    if (id) await get().select(id)
  },
  async refreshSkills() { set({ skills: await api('skills') }) },
  async refreshTemplates() { set({ templates: await api('templates') }) },
  toggleSidebar() { const next = !get().sidebarCollapsed; store('sidebar-collapsed', String(next)); set({ sidebarCollapsed: next }) },
  setTheme(theme) { store('theme', theme); set({ theme }) },
  openSettings: tab => set({ settingsTab: tab }),
  dismissError: () => set({ error: null }),
  async guard(work) { try { return await work() } catch (error) { set({ error: error.message }) } },
  /** Opens the folder or file picker; resolves with the chosen path, or null when dismissed. */
  pick: options => api('pickPath', options),
  async refreshList() { set({ conversations: await api('conversations') }) },
  /** Shows the start page for a new conversation in `workspace`; the conversation is created by its first message. */
  /** Opens the extensions dialog on one tab, and on the detail of `item` when given; null closes it. */
  openExtensions(tab = 'skills', item = null) { set({ extensions: tab === null ? null : { tab, item }, drawerOpen: false }) },
  newConversation(workspace = get().draftWorkspace ?? get().settings.workspace) {
    set({ currentId: null, draftWorkspace: workspace, drawerOpen: false })
    if (location.hash) history.pushState(null, '', location.pathname)
  },
  async select(id) {
    const conversation = get().open[id] || await api('conversation', id)
    // Keep at most 5 opened transcripts in memory (leak #11).
    const open = { ...get().open, [id]: conversation }
    for (const key of Object.keys(open)) { if (Object.keys(open).length <= 5) break; if (key !== id) delete open[key] }
    set({ currentId: id, drawerOpen: false, open })
    if (routeId() !== id) location.hash = `/c/${id}`
  },
  async rename(id, title) {
    await api('renameConversation', id, title)
    const open = get().open[id]
    if (open) set({ open: { ...get().open, [id]: { ...open, title } } })
    await get().refreshList()
  },
  async remove(id) {
    await api('removeConversation', id)
    const open = { ...get().open }; delete open[id]
    const current = get().currentId === id
    set({ open, currentId: current ? null : get().currentId })
    if (current) history.replaceState(null, '', location.pathname)
    await get().refreshList()
  },
  async send(text, files) {
    let id = get().currentId
    if (!id) {
      const conversation = await api('createConversation', get().draftWorkspace)
      set({ open: { ...get().open, [conversation.id]: conversation } })
      await get().select(conversation.id)
      id = conversation.id
    }
    if (get().open[id].run) return api('steer', id, text)
    return api('send', id, text, files)
  },
  respond: (id, value) => api('respond', id, value),
  stop: () => api('stop', get().currentId),
  async updateSettings(patch) { set({ settings: await api('updateSettings', patch) }) },
  async refreshModels() { set({ models: await api('models') }) },
  async installModel(id, from) { set({ settings: await api('installModel', id, from) }); await get().refreshModels() },
  api, upload,
}))
