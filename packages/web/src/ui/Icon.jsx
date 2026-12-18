import { ICON_ARTWORK, ICON_MEDIUM_STROKE, ICON_REGULAR_STROKE } from './icon-artwork.js'

const STROKES = { regular: ICON_REGULAR_STROKE, medium: ICON_MEDIUM_STROKE }
const parsed = new Map()

function artwork(name, weight) {
  const key = `${name}:${weight}`
  if (!parsed.has(key)) {
    const entry = ICON_ARTWORK[name]
    if (!entry) throw new Error(`unknown icon: ${name}`)
    const svg = entry.svg(STROKES[weight])
    const open = /^<svg([^>]*)>/.exec(svg)
    const attributes = Object.fromEntries([...open[1].matchAll(/([a-z-]+)="([^"]*)"/g)].filter(([, name]) => name !== 'xmlns').map(([, name, value]) => [name.replace(/-([a-z])/g, (_, c) => c.toUpperCase()), value]))
    parsed.set(key, { size: entry.size, aspect: entry.aspect ?? [1, 1], attributes, inner: svg.slice(open[0].length, -'</svg>'.length) })
  }
  return parsed.get(key)
}

/** One glyph of the product icon set; `size` is the rendered height. */
export function Icon({ name, weight = 'regular', size, className }) {
  const { size: base, aspect: [width, height], attributes, inner } = artwork(name, weight)
  const rendered = size ?? base
  return <svg {...attributes} width={(rendered * width) / height} height={rendered} className={className} aria-hidden="true" dangerouslySetInnerHTML={{ __html: inner }} />
}
