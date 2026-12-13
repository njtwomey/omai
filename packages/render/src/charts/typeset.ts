/**
 * TeX in a chart's text: every `$…$` in the titles, legend and series names, axis names and labels, mark and point
 * labels of a finished ECharts option. It is set where a chart is drawn, so builders and hand-written options alike may
 * use TeX in any string: {@link typesetOption} writes it as rich text for a live chart (the React `Chart`), and
 * {@link typesetSvg} as `tspan`s in an exported SVG (`chartToSvg`).
 */

import { hasMaths, type MathMacros, type MathRun, mathRuns, mathTspans, SCRIPT_SIZE } from '../maths/inline.ts'

type Dict = Readonly<Record<string, unknown>>

const SCRIPT_CHAINS = ['', 'sub', 'sup', 'sub.sub', 'sub.sup', 'sup.sub', 'sup.sup']

const styleName = (run: MathRun): string =>
  `m${run.italic ? 'i' : ''}${run.bold ? 'b' : ''}${(run.script ?? [])
    .slice(0, 2)
    .map((s) => (s === 'sub' ? '_d' : '_u'))
    .join('')}`

/** The rich text styles {@link richText} names, at a type size. */
function richStyles(size: number): Record<string, Dict> {
  const styles: Record<string, Dict> = {}
  for (const italic of [false, true])
    for (const bold of [false, true])
      for (const chain of SCRIPT_CHAINS) {
        const script = chain === '' ? [] : (chain.split('.') as ('sub' | 'sup')[])
        const last = script[script.length - 1]
        styles[styleName({ text: '', italic, bold, script })] = {
          ...(italic ? { fontStyle: 'italic' } : {}),
          ...(bold ? { fontWeight: 'bold' } : {}),
          fontSize: Math.max(6, Math.round(size * SCRIPT_SIZE ** script.length)),
          // A small fragment at the foot of the line reads as a subscript, at its head as a superscript.
          ...(last === undefined ? {} : { verticalAlign: last === 'sub' ? 'bottom' : 'top' }),
        }
      }
  return styles
}

// Braces end a rich fragment, so braces of the text itself are drawn with their look-alikes.
const unbraced = (text: string): string => text.replaceAll('{', '❴').replaceAll('}', '❵')

/** A string with maths as ECharts rich text, over the styles of {@link richStyles}. */
function richText(text: string, macros: MathMacros | undefined): string {
  return mathRuns(text, macros)
    .map((run) =>
      run.italic || run.bold || run.script ? `{${styleName(run)}|${unbraced(run.text)}}` : unbraced(run.text),
    )
    .join('')
}

const ESCAPES: Readonly<Record<string, string>> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }
const escapeHtml = (text: string): string => text.replace(/[&<>"]/g, (c) => ESCAPES[c] as string)

/** A string with maths as HTML: italics, bold, `sub` and `sup` elements, everything escaped. */
function mathsHtml(text: string, macros: MathMacros | undefined): string {
  return mathRuns(text, macros)
    .map((run) => {
      let html = escapeHtml(run.text)
      if (run.italic) html = `<i>${html}</i>`
      if (run.bold) html = `<b>${html}</b>`
      for (const kind of [...(run.script ?? [])].reverse()) html = `<${kind}>${html}</${kind}>`
      return html
    })
    .join('')
}

const isDict = (v: unknown): v is Dict => typeof v === 'object' && v !== null && !Array.isArray(v)
const maths = (v: unknown): v is string => typeof v === 'string' && hasMaths(v)
const list = (v: unknown): readonly unknown[] => (Array.isArray(v) ? v : v === undefined ? [] : [v])
// The array itself when every entry comes back as it was, so an option without maths is not copied.
function mapped(entries: readonly unknown[], change: (entry: unknown) => unknown): readonly unknown[] {
  const out = entries.map(change)
  return out.every((v, i) => v === entries[i]) ? entries : out
}

// The object itself when the patch changes nothing in it.
const patched = (spec: Dict, patch: Dict): Dict =>
  Object.entries(patch).every(([key, value]) => spec[key] === value) ? spec : { ...spec, ...patch }

/** One entry or each entry of an array, as ECharts accepts both, mapped through `change`. */
const each = (v: unknown, change: (entry: Dict) => Dict): unknown =>
  Array.isArray(v) ? mapped(v, (e) => (isDict(e) ? change(e) : e)) : isDict(v) ? change(v) : v

/** How the strings with maths are written into the option. */
interface Setter {
  /** What such a string becomes. */
  readonly set: (text: string) => string
  /** The same string as HTML, for a tooltip. */
  readonly html: (text: string) => string
  /** The text style that draws it, at its own size or the fallback. */
  readonly style: (style: unknown, size: number) => unknown
}

interface Context {
  /** The option's own type size. */
  readonly size: number
  readonly setter: Setter
  /** Whether names of series or items hold maths, so that legends, labels and tooltips that show them must set it. */
  readonly named: boolean
}

const sizeOf = (style: unknown, fallback: number): number =>
  isDict(style) && typeof style['fontSize'] === 'number' ? style['fontSize'] : fallback

/** A text style that knows the rich fragments, at its own size or the fallback. */
const withRich = (style: unknown, fallback: number): Dict => {
  const own = isDict(style) ? style : {}
  return { ...own, rich: { ...richStyles(sizeOf(own, fallback)), ...(isDict(own['rich']) ? own['rich'] : {}) } }
}

// ECharts' placeholders in a label template: the series' name, the item's name, its value and its share.
const fill = (template: string, p: unknown): string => {
  const item = (isDict(p) ? p : {}) as Dict
  const fields: Readonly<Record<string, unknown>> = {
    a: item['seriesName'],
    b: item['name'],
    c: item['value'],
    d: item['percent'],
  }
  return template.replace(/\{([abcd])\}/g, (all, k: string) => (fields[k] === undefined ? all : String(fields[k])))
}

/**
 * A label (of an axis, a series, a mark) whose text may hold maths: a fixed string with maths, a template filled with
 * names that do, or a formatter's result. A formatter function is always wrapped, since what it returns is not known
 * until it runs. `named` says the option's names hold maths.
 */
function label(spec: unknown, size: number, ctx: Context): unknown {
  if (!isDict(spec)) return spec
  const { set, style } = ctx.setter
  const f = spec['formatter']
  const convert = (text: unknown): unknown => (maths(text) ? set(text) : text)
  const styled = (): Dict => style(spec, size) as Dict
  if (typeof f === 'function') return { ...styled(), formatter: (...args: unknown[]) => convert(f(...args)) }
  // A string with maths is the label itself: ECharts would read the braces of its TeX as placeholders.
  if (maths(f)) return { ...styled(), formatter: () => set(f) }
  if (ctx.named && typeof f === 'string') return { ...styled(), formatter: (p: unknown) => convert(fill(f, p)) }
  return spec
}

// The names a legend and a tooltip can show: of series and of their data items.
function namesWithMaths(option: Dict): boolean {
  for (const s of list(option['series'])) {
    if (!isDict(s)) continue
    if (maths(s['name'])) return true
    const data = s['data']
    if (Array.isArray(data) && data.some((d) => isDict(d) && maths(d['name']))) return true
  }
  return list(option['legend']).some((l) => isDict(l) && list(l['data']).some((d) => maths(isDict(d) ? d['name'] : d)))
}

function axis(spec: Dict, ctx: Context): Dict {
  const { set, style } = ctx.setter
  const categories = list(spec['data']).some((d) => maths(isDict(d) ? d['value'] : d))
  const labels = isDict(spec['axisLabel']) ? spec['axisLabel'] : {}
  const size = sizeOf(labels, ctx.size)
  const template = labels['formatter']
  const axisLabel =
    categories && typeof template !== 'function'
      ? {
          ...(style(labels, size) as Dict),
          formatter: (v: unknown) => {
            const text = typeof template === 'string' ? template.replaceAll('{value}', String(v)) : String(v)
            return maths(text) ? set(text) : text
          },
        }
      : label(spec['axisLabel'], size, ctx)
  const name = spec['name']
  return patched(spec, {
    ...(axisLabel === undefined ? {} : { axisLabel }),
    ...(maths(name) ? { name: set(name), nameTextStyle: style(spec['nameTextStyle'], ctx.size) } : {}),
  })
}

// An item of a series or a mark with its own label set (a mark's line is a pair of items).
function labelled(item: unknown, size: number, ctx: Context): unknown {
  if (Array.isArray(item)) return mapped(item, (i) => labelled(i, size, ctx))
  if (!isDict(item) || item['label'] === undefined) return item
  return patched(item, { label: label(item['label'], size, ctx) })
}

// The labels of a series or a mark: its own and those of its data items.
function parts(spec: Dict, size: number, ctx: Context): Dict {
  const data = spec['data']
  return {
    ...(spec['label'] === undefined ? {} : { label: label(spec['label'], size, ctx) }),
    ...(Array.isArray(data) ? { data: mapped(data, (item) => labelled(item, size, ctx)) } : {}),
  }
}

const mark = (spec: unknown, ctx: Context): unknown => (isDict(spec) ? patched(spec, parts(spec, ctx.size, ctx)) : spec)

// Series whose labels are the items' names unless a formatter says otherwise.
const NAMED_LABELS = new Set(['pie', 'funnel', 'sankey', 'graph', 'tree', 'treemap', 'sunburst'])

function series(spec: Dict, ctx: Context): Dict {
  const written = isDict(spec['label']) ? spec['label'] : {}
  const byName = ctx.named && NAMED_LABELS.has(String(spec['type'])) && written['formatter'] === undefined
  const own = byName ? { ...spec, label: { ...written, formatter: '{b}' } } : spec
  return patched(spec, {
    ...parts(own, sizeOf(own['label'], ctx.size), ctx),
    ...(spec['markLine'] === undefined ? {} : { markLine: mark(spec['markLine'], ctx) }),
    ...(spec['markPoint'] === undefined ? {} : { markPoint: mark(spec['markPoint'], ctx) }),
    ...(spec['markArea'] === undefined ? {} : { markArea: mark(spec['markArea'], ctx) }),
  })
}

// The numbers a tooltip row shows: as ECharts does for a point on a plane, the one along the value axis (x, or the
// axis pointer's own, is left out).
function valuesOf(p: Dict): readonly unknown[] {
  const value = p['value']
  const encode = p['encode']
  if (Array.isArray(value) && isDict(encode)) {
    const across = list(encode[p['axisDim'] === 'y' ? 'x' : 'y'])
    if (across.length > 0) return across.map((i) => value[i as number])
  }
  return list(value)
}

// The tooltip of a chart whose names hold maths: ECharts would print their TeX, so the rows are written here.
function tooltip(spec: Dict, html: (text: string) => string): Dict {
  if (spec['formatter'] !== undefined) return spec
  const value = spec['valueFormatter'] as ((v: unknown) => string) | undefined
  const shown = (v: unknown): string =>
    v === null || (typeof v === 'number' && Number.isNaN(v))
      ? '-'
      : escapeHtml(value === undefined ? String(v) : value(v))
  return {
    ...spec,
    formatter: (params: unknown): string => {
      const items = list(params) as readonly Dict[]
      const grouped = Array.isArray(params)
      const head = grouped ? html(String(items[0]?.['axisValueLabel'] ?? items[0]?.['name'] ?? '')) : ''
      const rows = items.map((p) => {
        // ECharts names an unnamed series with a NUL in it; names beginning `__` are the builders' own.
        const names = [String(p['seriesName'] ?? ''), grouped ? '' : String(p['name'] ?? '')]
          .filter((n) => n !== '' && !n.startsWith('__') && !n.includes(String.fromCharCode(0)))
          .map((n) => html(n))
          .join('<br/>')
        const values = valuesOf(p).map(shown).join(', ')
        const name = `<span>${String(p['marker'] ?? '')}${names}</span>`
        return `<div style="display:flex;justify-content:space-between;gap:16px">${name}<b>${values}</b></div>`
      })
      return (head === '' ? '' : `<div>${head}</div>`) + rows.join('')
    },
  }
}

function setMaths<T extends object>(option: T, setter: Setter): T {
  const o = option as Dict
  const ctx: Context = { size: sizeOf(o['textStyle'], 12), setter, named: namesWithMaths(o) }
  const { set, style } = setter
  const titles = list(o['title']).some((t) => isDict(t) && (maths(t['text']) || maths(t['subtext'])))
  const out: Record<string, unknown> = { ...o }
  let changed = false
  const put = (key: string, value: unknown): void => {
    if (value === o[key]) return
    out[key] = value
    changed = true
  }
  if (titles)
    put(
      'title',
      each(o['title'], (t) =>
        patched(t, {
          ...(maths(t['text']) ? { text: set(t['text']), textStyle: style(t['textStyle'], 13) } : {}),
          ...(maths(t['subtext'])
            ? { subtext: set(t['subtext']), subtextStyle: style(t['subtextStyle'], ctx.size) }
            : {}),
        }),
      ),
    )
  if (ctx.named) {
    put(
      'legend',
      each(o['legend'], (l) => {
        const template = l['formatter']
        const name = (n: string): string => {
          const text =
            typeof template === 'function'
              ? (template(n) as string)
              : typeof template === 'string'
                ? template.replaceAll('{name}', n)
                : n
          return maths(text) ? set(text) : text
        }
        return { ...l, formatter: name, textStyle: style(l['textStyle'], ctx.size) }
      }),
    )
    if (isDict(o['tooltip'])) put('tooltip', tooltip(o['tooltip'], setter.html))
  }
  for (const key of ['xAxis', 'yAxis', 'angleAxis', 'radiusAxis', 'parallelAxis', 'singleAxis'])
    put(
      key,
      each(o[key], (a) => axis(a, ctx)),
    )
  put(
    'series',
    each(o['series'], (s) => series(s, ctx)),
  )
  put(
    'radar',
    each(o['radar'], (r) =>
      list(r['indicator']).some((i) => isDict(i) && maths(i['name']))
        ? {
            ...r,
            axisName: {
              ...(style(r['axisName'], ctx.size) as Dict),
              formatter: (n: string) => (maths(n) ? set(n) : n),
            },
          }
        : r,
    ),
  )
  put(
    'visualMap',
    each(o['visualMap'], (v) =>
      list(v['text']).some(maths)
        ? {
            ...v,
            text: list(v['text']).map((t) => (maths(t) ? set(t) : t)),
            textStyle: style(v['textStyle'], ctx.size),
          }
        : v,
    ),
  )
  put(
    'graphic',
    each(o['graphic'], (g) => {
      const own = g['style']
      if (!isDict(own) || !maths(own['text'])) return g
      return { ...g, style: { ...(style(own, ctx.size) as Dict), text: set(own['text']) } }
    }),
  )
  return (changed ? out : option) as T
}

/** Options of {@link typesetOption} and {@link typesetSvg}. */
export interface TypesetOptions {
  /** Extra TeX macros, over the shared registry. */
  readonly macros?: MathMacros
}

/**
 * A chart option with the TeX in its text set as rich text: titles, legend and series names (a tooltip shows them as
 * HTML), axis names, category and formatted tick labels, series, point and mark labels. Names themselves are left as
 * written, so legend selections and events still match them. Strings without `$` are unchanged.
 *
 * @param option - An ECharts option, as a builder returns it or written by hand.
 * @param options - Extra TeX macros, over the shared registry.
 * @returns The option with its TeX set: the same object when it has no string with maths and no label formatter (a
 *   formatter is wrapped, since what it returns is not known until it runs).
 * @index function Set TeX in a live chart's text: `typesetOption(option)`, done by `Chart`.
 * @example
 * ```ts
 * import { typesetOption } from 'omai-render/charts'
 * const set = typesetOption({ title: { text: 'weight $\\gamma_I$' } })
 * set.title.text // => 'weight {mi|γ}{mi_d|I}'
 * typesetOption({ title: { text: 'loss' } }).title.text // => 'loss'
 * ```
 */
export function typesetOption<T extends object>(option: T, options: TypesetOptions = {}): T {
  const { macros } = options
  return setMaths(option, {
    set: (text) => richText(text, macros),
    html: (text) => mathsHtml(text, macros),
    style: withRich,
  })
}

// A plain ASCII stand-in of about the width of a line with maths, for ECharts to lay out: it measures each character it
// does not know as a full em.
function standIn(runs: readonly MathRun[]): string {
  return runs
    .map((run) => {
      const text = run.text
        .replace(/\p{M}/gu, '')
        .replace(/\s/gu, ' ')
        .replaceAll('−', '-')
        .replace(/[^ -~]/gu, 'o')
      return run.script === undefined ? text : text.slice(0, Math.ceil(text.length * SCRIPT_SIZE))
    })
    .join('')
}

const UNESCAPES: Readonly<Record<string, string>> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", '#39': "'" }
const unescapeXml = (text: string): string =>
  text.replace(/&(amp|lt|gt|quot|apos|#39);/g, (_, name: string) => UNESCAPES[name] as string)

/**
 * The SVG of an option whose text may hold TeX: each line with maths is drawn as one `text` with `tspan`s, so the SVG
 * itself lays out its italics, subscripts and superscripts (without a canvas ECharts cannot measure them).
 *
 * @param option - An ECharts option.
 * @param render - Renders an option to SVG with ECharts.
 * @param options - Extra TeX macros, over the shared registry.
 * @returns The SVG text.
 * @example
 * ```ts
 * import { typesetSvg } from 'omai-render/charts'
 * const svg = typesetSvg({ title: { text: '$x_i$' } }, (o) => `<text style="font-size:10px">${o.title.text}</text>`)
 * svg.includes('<tspan font-style="italic" style="font-size:7.4px" dy="2.2">i</tspan>') // => true
 * ```
 */
export function typesetSvg<T extends object>(
  option: T,
  render: (option: T) => string,
  options: TypesetOptions = {},
): string {
  const { macros } = options
  const lines = new Map<string, string>()
  const marks = new Map<string, string>()
  const mark = (line: string): string => {
    const known = marks.get(line)
    if (known !== undefined) return known
    // The trailing space tells a stand-in apart from the same letters written plainly.
    let stand = `${standIn(mathRuns(line, macros))} `
    while (lines.has(stand)) stand += ' '
    lines.set(stand, line)
    marks.set(line, stand)
    return stand
  }
  const svg = render(
    setMaths(option, {
      set: (text) => text.split('\n').map(mark).join('\n'),
      html: (text) => mathsHtml(text, macros),
      style: (style) => style ?? {},
    }),
  )
  if (lines.size === 0) return svg
  return svg.replace(/<text\b([^>]*)>([^<]*)<\/text>/g, (all, attributes: string, content: string) => {
    const line = lines.get(unescapeXml(content))
    if (line === undefined) return all
    const size = Number(/font-size:\s*([\d.]+)px/.exec(attributes)?.[1] ?? 12)
    const preserve = attributes.includes('xml:space') ? '' : ' xml:space="preserve"'
    return `<text${attributes}${preserve}>${mathTspans(line, size, macros)}</text>`
  })
}
