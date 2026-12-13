/**
 * Inline maths in the strings a figure draws: `$…$` TeX in a title, a series name or a label, as runs of styled text
 * (italic letters, subscripts, superscripts) that a chart, an SVG label or an HTML label can each draw. KaTeX reads the
 * TeX; its MathML is walked into one line of text.
 *
 * @index function Open for TeX in chart and control labels: `mathRuns`, `plainText`, `hasMaths`.
 */

import katex from 'katex'
import { macros as sharedMacros } from './macros.ts'

/** TeX macros by name (`{ '\\loss': '\\mathcal{L}' }`), taken over the shared registry ({@link macros}). */
export type MathMacros = Readonly<Record<string, string>>

/** A stretch of text drawn in one style. */
export interface MathRun {
  readonly text: string
  readonly italic?: boolean
  readonly bold?: boolean
  /** The subscript and superscript steps that lead to it, outermost first (absent on the line). */
  readonly script?: readonly ('sub' | 'sup')[]
}

interface Node {
  readonly tag: string
  readonly attrs: Readonly<Record<string, string>>
  readonly children: readonly (Node | string)[]
}

interface Style {
  readonly italic?: boolean
  readonly bold?: boolean
  readonly script: readonly ('sub' | 'sup')[]
}

const ENTITIES: Readonly<Record<string, string>> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }

function decode(text: string): string {
  return text.replace(/&(#x[0-9a-f]+|#\d+|\w+);/gi, (all, name: string) => {
    if (name.startsWith('#x')) return String.fromCodePoint(Number.parseInt(name.slice(2), 16))
    if (name.startsWith('#')) return String.fromCodePoint(Number(name.slice(1)))
    return ENTITIES[name] ?? all
  })
}

// The MathML KaTeX writes is well formed: tags, quoted attributes and text.
function parse(xml: string): Node {
  const root: { tag: string; attrs: Record<string, string>; children: (Node | string)[] } = {
    tag: '',
    attrs: {},
    children: [],
  }
  const stack = [root]
  for (const m of xml.matchAll(/<(\/?)([a-z]+)((?:\s+[\w:-]+="[^"]*")*)\s*(\/?)>|([^<]+)/g)) {
    const [, closing, tag, attributes, selfClosing, text] = m
    const top = stack[stack.length - 1] as typeof root
    if (text !== undefined) top.children.push(decode(text))
    else if (closing === '/') stack.pop()
    else {
      const attrs = Object.fromEntries(
        [...(attributes ?? '').matchAll(/([\w:-]+)="([^"]*)"/g)].map((a) => [a[1], decode(a[2] as string)]),
      )
      const node = { tag: tag as string, attrs, children: [] as (Node | string)[] }
      top.children.push(node)
      if (selfClosing !== '/') stack.push(node)
    }
  }
  return root
}

// Letters that Unicode has in a mathematical alphabet: blackboard bold (\mathbb) and script (\mathcal).
const ALPHABETS: Readonly<
  Record<string, { readonly upper: number; readonly holes: Readonly<Record<string, string>> }>
> = {
  'double-struck': { upper: 0x1d538, holes: { C: 'ℂ', H: 'ℍ', N: 'ℕ', P: 'ℙ', Q: 'ℚ', R: 'ℝ', Z: 'ℤ' } },
  script: { upper: 0x1d49c, holes: { B: 'ℬ', E: 'ℰ', F: 'ℱ', H: 'ℋ', I: 'ℐ', L: 'ℒ', M: 'ℳ', R: 'ℛ' } },
}

function inAlphabet(written: string, variant: string): string {
  // TeX's bars are the signs for 'divides' and 'parallel to'. Text fonts lack them or draw a stub (Geist's U+2223 stops
  // at the height of an x), so they are written with the keyboard's bar and the double line.
  const text = written.replaceAll('∣', '|').replaceAll('∥', '‖')
  const alphabet = ALPHABETS[variant]
  if (alphabet === undefined) return text
  return text.replace(/[A-Z]/g, (c) => alphabet.holes[c] ?? String.fromCodePoint(alphabet.upper + c.charCodeAt(0) - 65))
}

// The combining mark that sits over a letter, by the accent KaTeX writes over it.
const ACCENTS: Readonly<Record<string, string>> = {
  '^': '\u{302}',
  ˆ: '\u{302}',
  ˉ: '\u{304}',
  '¯': '\u{304}',
  '‾': '\u{305}',
  '~': '\u{303}',
  '˜': '\u{303}',
  '→': '\u{20d7}',
  '\u{20d7}': '\u{20d7}',
  '˙': '\u{307}',
  '¨': '\u{308}',
}

/** MathML's invisible operators: function application (between a name and its argument) and invisible times. */
const APPLY = '\u{2061}'
const TIMES = '\u{2062}'
const THIN = '\u{2009}'

// Operators that TeX sets with space around them (not in scripts). The signs among them have none where they open
// something: at the start, after a bracket or after another operator.
const SPACED = new Set([...'=≤≥<>≠≈≃≡∼∝∈∉⊂⊆⊃⊇∪∩→←↦⇒⇔+−±∓×÷|‖≪≫≜'])
const SIGNS = new Set([...'+−±∓'])
const CLOSING = new Set([...')]}⟩⌋⌉'])
const BARS = new Set([...'|‖∣∥'])
const LARGE = new Set([...'∑∏∫∮⋃⋂'])
const textOf = (node: Node | string): string => (typeof node === 'string' ? node : node.children.map(textOf).join(''))
const isNode = (n: Node | string): n is Node => typeof n !== 'string'

// A bar of a pair round something (|x|, ‖x‖). A bare operator one is a relation (\mid, \parallel).
const isDelimiterBar = (node: Node): boolean =>
  BARS.has(textOf(node)) &&
  (node.tag === 'mi' || node.attrs['fence'] !== undefined || node.attrs['stretchy'] !== undefined)

// Whether a part of a fraction or root needs brackets to be read on one line.
const compound = (node: Node): boolean =>
  !['mi', 'mn', 'mtext', 'msub', 'msup', 'msubsup', 'mover'].includes(node.tag) &&
  !(node.tag === 'mrow' && node.children.length === 1)

/** Walk a node into runs. `opening` says that a sign here has nothing before it to be subtracted from. */
function walk(node: Node, style: Style, out: MathRun[], opening: boolean): void {
  const push = (text: string, more: Partial<Style> = {}): void => {
    const s = { ...style, ...more }
    out.push({
      text,
      ...(s.italic ? { italic: true } : {}),
      ...(s.bold ? { bold: true } : {}),
      ...(s.script.length > 0 ? { script: s.script } : {}),
    })
  }
  const kids = node.children.filter(isNode)
  const child = (i: number, script?: 'sub' | 'sup'): void => {
    const c = kids[i]
    if (c !== undefined)
      walk(c, script === undefined ? style : { ...style, script: [...style.script, script] }, out, true)
  }
  const bracketed = (i: number): void => {
    const c = kids[i] as Node
    if (compound(c)) push('(')
    child(i)
    if (compound(c)) push(')')
  }
  switch (node.tag) {
    case 'mi':
    case 'mn':
    case 'mtext': {
      const variant = node.attrs['mathvariant'] ?? ''
      const text = inAlphabet(textOf(node), variant)
      const letter = node.tag === 'mi' && variant === '' && [...text].length === 1 && /\p{L}/u.test(text)
      push(text, {
        italic: letter || variant === 'italic' || variant === 'bold-italic',
        bold: variant.startsWith('bold'),
      })
      return
    }
    case 'mo': {
      // Composed, so that a negation (\not=) is the one sign.
      const text = inAlphabet(textOf(node).normalize('NFC'), '')
      // A thin space keeps 'log p' apart.
      if (text === APPLY || style.script.length > 0 || text === ',') {
        push(text === APPLY ? THIN : style.script.length > 0 ? text : ', ')
        return
      }
      if (text === TIMES) return
      const spaced = SPACED.has(text) && !isDelimiterBar(node) && !(SIGNS.has(text) && opening)
      push(spaced ? ` ${text} ` : text)
      return
    }
    case 'mspace': {
      const width = Number.parseFloat(node.attrs['width'] ?? '0')
      if (width > 0) push(width >= 0.6 ? ' ' : THIN)
      return
    }
    case 'msub':
    case 'munder':
    case 'msup':
    case 'msubsup':
    case 'munderover': {
      child(0)
      // The space after a name such as 'max' belongs after its scripts.
      const base = out[out.length - 1]
      const spaced = base?.text.endsWith(THIN) === true
      if (base !== undefined && spaced) out[out.length - 1] = { ...base, text: base.text.slice(0, -1) }
      if (node.tag === 'msup') child(1, 'sup')
      else child(1, 'sub')
      if (node.tag === 'msubsup' || node.tag === 'munderover') child(2, 'sup')
      if (spaced || LARGE.has(textOf(kids[0] ?? ''))) push(THIN)
      return
    }
    case 'mover': {
      const mark = ACCENTS[textOf(kids[1] ?? '')]
      child(0)
      if (node.attrs['accent'] === 'true' && mark !== undefined) {
        const last = out[out.length - 1]
        if (last !== undefined) out[out.length - 1] = { ...last, text: last.text + mark }
        return
      }
      child(1, 'sup')
      return
    }
    case 'mfrac':
      bracketed(0)
      push('/')
      bracketed(1)
      return
    case 'msqrt': {
      push('√')
      const many = [...textOf(node)].length > 1
      if (many) push('(')
      for (const i of kids.keys()) child(i)
      if (many) push(')')
      return
    }
    case 'mroot':
      child(1, 'sup')
      push('√')
      bracketed(0)
      return
    case 'annotation':
      return
    default: {
      // Rows, styles and tables: the children in order, cells apart.
      let previous: Node | undefined
      // Whether a pair of bars is open, which tells a sign inside one (|-x|) from a subtraction after it (|x| - 1).
      let open = false
      for (const c of kids) {
        if (node.tag === 'mtr' && previous !== undefined) push(' ')
        if (node.tag === 'mtable' && previous !== undefined) push('; ')
        const sign =
          previous !== undefined &&
          (isDelimiterBar(previous) ? open : previous.tag === 'mo' && !CLOSING.has(textOf(previous)))
        walk(c, style, out, previous === undefined ? opening : sign)
        if (isDelimiterBar(c)) open = !open
        previous = c
      }
    }
  }
}

const sameStyle = (a: MathRun, b: MathRun): boolean =>
  a.italic === b.italic && a.bold === b.bold && (a.script ?? []).join() === (b.script ?? []).join()

function merge(runs: readonly MathRun[]): MathRun[] {
  const out: MathRun[] = []
  for (const run of runs) {
    const last = out[out.length - 1]
    if (run.text === '') continue
    if (last !== undefined && sameStyle(last, run)) out[out.length - 1] = { ...last, text: last.text + run.text }
    else out.push(run)
  }
  return out
}

// A dollar opens maths when a character follows it, and closes it when one precedes it and no digit follows, so
// '$5 and $10' stays money. '\\$' is a dollar sign.
const SEGMENT = /\\\$|\$\$([^$]+)\$\$|\$(?![\s$])((?:\\.|[^$\\])*?)(?<![\s\\])\$(?!\d)/g

// Typeset once for each set of macros: the same TeX means different things under different ones.
const caches = new WeakMap<MathMacros, Map<string, readonly MathRun[]>>()

function texRuns(tex: string, source: string, extra: MathMacros): readonly MathRun[] {
  const cache = caches.get(extra) ?? new Map<string, readonly MathRun[]>()
  caches.set(extra, cache)
  const known = cache.get(tex)
  if (known !== undefined) return known
  let runs: readonly MathRun[]
  try {
    const html = katex.renderToString(tex, {
      output: 'mathml',
      throwOnError: true,
      strict: 'ignore',
      // KaTeX may add definitions to the macros object it is given, so it gets a fresh one.
      macros: { ...sharedMacros, ...extra },
    })
    const found: MathRun[] = []
    walk(parse(html.slice(html.indexOf('<math'), html.indexOf('</math>') + 7)), { script: [] }, found, true)
    runs = merge(found)
  } catch {
    // TeX that KaTeX cannot read is shown as written.
    runs = [{ text: source }]
  }
  if (cache.size >= 2000) cache.clear()
  cache.set(tex, runs)
  return runs
}

/**
 * Whether a string has inline maths (`$…$`) or an escaped dollar, so that drawing it takes {@link mathRuns}.
 *
 * @param text - The string.
 * @returns True when it has.
 * @example
 * ```ts
 * import { hasMaths } from 'omai-render/maths'
 * hasMaths('weight $\\gamma_I$') // => true
 * hasMaths('costs $5 and $10') // => false
 * ```
 */
export function hasMaths(text: string): boolean {
  if (!text.includes('$')) return false
  SEGMENT.lastIndex = 0
  return SEGMENT.test(text)
}

/**
 * A string as runs of styled text: the parts in `$…$` set as TeX on one line (italic variables, subscripts,
 * superscripts, Greek and symbols, a fraction as `a/b`), the rest as it is. The TeX has the shared macros, as `Tex`
 * does (`\\xvec`, `\\reals`), and any given here over them.
 *
 * @param text - The string.
 * @param macros - Extra macros, over the shared registry.
 * @returns The runs, in order.
 * @index function TeX in a label as styled runs: `mathRuns('$\\gamma_I$')`.
 * @example
 * ```ts
 * import { mathRuns } from 'omai-render/maths'
 * mathRuns('weight $\\gamma_I$').map((r) => r.text) // => ['weight ', 'γ', 'I']
 * mathRuns('$c_k$')[1].script // => ['sub']
 * mathRuns('$\\xvec$') // => [{ text: 'x', bold: true }]
 * ```
 */
export function mathRuns(text: string, macros: MathMacros = sharedMacros): readonly MathRun[] {
  if (!hasMaths(text)) return [{ text }]
  const runs: MathRun[] = []
  let from = 0
  SEGMENT.lastIndex = 0
  for (const m of [...text.matchAll(SEGMENT)]) {
    runs.push({ text: text.slice(from, m.index) })
    const tex = m[1] ?? m[2]
    if (tex === undefined) runs.push({ text: '$' })
    else runs.push(...texRuns(tex, m[0], macros))
    from = m.index + m[0].length
  }
  runs.push({ text: text.slice(from) })
  return merge(runs)
}

/** The size of a subscript or superscript, as a share of the size of what it hangs on. */
export const SCRIPT_SIZE = 0.74

// The characters that have a subscript or superscript form in Unicode, and those forms, in the same order.
const forms = (plain: string, raised: string): Readonly<Record<string, string>> =>
  Object.fromEntries([...plain].map((c, i) => [c, [...raised][i] as string]))
const SCRIPTS: Readonly<Record<'sub' | 'sup', Readonly<Record<string, string>>>> = {
  sub: forms('0123456789+−-=()aehijklmnoprstuvx', '₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ'),
  sup: forms('0123456789+−-=()abcdefghijklmnoprstuvwxyzT⊤∗', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻᵀᵀ*'),
}

// A line as stretches of one script level, each in Unicode where every character has a form there.
function plainStretches(text: string, macros: MathMacros): { readonly text: string; readonly exact: boolean }[] {
  // Runs that differ only in slope or weight are one stretch here.
  const stretches: { kind: 'sub' | 'sup' | undefined; text: string }[] = []
  for (const run of mathRuns(text, macros)) {
    const kind = run.script?.[run.script.length - 1]
    const last = stretches[stretches.length - 1]
    if (last !== undefined && last.kind === kind) last.text += run.text
    else stretches.push({ kind, text: run.text })
  }
  return stretches.map(({ kind, text }) => {
    if (kind === undefined) return { text, exact: true }
    const chars = [...text].map((c) => SCRIPTS[kind][c])
    if (chars.every((c) => c !== undefined)) return { text: chars.join(''), exact: true }
    const mark = kind === 'sub' ? '_' : '^'
    return { text: [...text].length > 1 ? `${mark}{${text}}` : `${mark}${text}`, exact: false }
  })
}

/**
 * A string with its maths in Unicode, for places that take no styling (an option of a native list, an accessible name)
 * and for measuring: subscripts and superscripts in their Unicode forms where every character has one, else after `_`
 * or `^`.
 *
 * @param text - The string.
 * @param macros - Extra macros, over the shared registry.
 * @returns The plain text.
 * @index function A label with TeX as plain Unicode: `plainText('$x_i^2$')`.
 * @example
 * ```ts
 * import { plainText } from 'omai-render/maths'
 * plainText('$x_i^2$') // => 'xᵢ²'
 * plainText('$\\gamma_I$') // => 'γ_I'
 * plainText('loss') // => 'loss'
 * ```
 */
export function plainText(text: string, macros: MathMacros = sharedMacros): string {
  return plainStretches(text, macros)
    .map((stretch) => stretch.text)
    .join('')
}

/**
 * Whether {@link plainText} writes a string's subscripts and superscripts in Unicode, with no `_` or `^` standing in
 * for one (Unicode has no subscript capitals or Greek, for instance).
 *
 * @param text - The string.
 * @param macros - Extra macros, over the shared registry.
 * @returns True when it does.
 * @example
 * ```ts
 * import { writesPlainly } from 'omai-render/maths'
 * writesPlainly('$x_i^2$') // => true
 * writesPlainly('$\\gamma_I$') // => false
 * ```
 */
export function writesPlainly(text: string, macros: MathMacros = sharedMacros): boolean {
  return plainStretches(text, macros).every((stretch) => stretch.exact)
}

/** A run placed for SVG text: its type size and its shift from the run before, both in pixels. */
export interface MathSpan extends MathRun {
  readonly size: number
  readonly dy: number
}

const XML: Readonly<Record<string, string>> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }

/**
 * The content of an SVG `text` element for a string that may hold TeX, as markup: escaped text, with a `tspan` for
 * each italic, bold, subscript or superscript part.
 *
 * @param text - The string.
 * @param size - The element's type size in pixels.
 * @param macros - Extra macros, over the shared registry.
 * @returns The markup to put between `<text>` and `</text>`.
 * @example
 * ```ts
 * import { mathTspans } from 'omai-render/maths'
 * mathTspans('a < b', 10) // => 'a &lt; b'
 * mathTspans('$x_1$', 10) // => '<tspan font-style="italic">x</tspan><tspan style="font-size:7.4px" dy="2.2">1</tspan>'
 * ```
 */
export function mathTspans(text: string, size: number, macros: MathMacros = sharedMacros): string {
  return mathSpans(text, size, macros)
    .map((span) => {
      const attributes = [
        span.italic ? 'font-style="italic"' : '',
        span.bold ? 'font-weight="bold"' : '',
        span.size === size ? '' : `style="font-size:${span.size}px"`,
        span.dy === 0 ? '' : `dy="${span.dy}"`,
      ].filter((a) => a !== '')
      const escaped = span.text.replace(/[&<>"]/g, (c) => XML[c] as string)
      return attributes.length === 0 ? escaped : `<tspan ${attributes.join(' ')}>${escaped}</tspan>`
    })
    .join('')
}

/**
 * A string's runs as the `tspan`s of an SVG `text`: each with its type size and the `dy` that takes the line down to a
 * subscript, up to a superscript and back.
 *
 * @param text - The string.
 * @param size - The text's type size in pixels.
 * @param macros - Extra macros, over the shared registry.
 * @returns The spans, in order.
 * @example
 * ```ts
 * import { mathSpans } from 'omai-render/maths'
 * mathSpans('$x_i$ now', 10).map((s) => s.dy) // => [0, 2.2, -2.2]
 * ```
 */
export function mathSpans(text: string, size: number, macros: MathMacros = sharedMacros): readonly MathSpan[] {
  let at = 0
  return mathRuns(text, macros).map((run) => {
    let scale = 1
    let offset = 0
    for (const kind of run.script ?? []) {
      offset += (kind === 'sub' ? 0.22 : -0.38) * size * scale
      scale *= SCRIPT_SIZE
    }
    const dy = Number((offset - at).toFixed(2))
    at = offset
    return { ...run, size: Number((size * scale).toFixed(2)), dy }
  })
}
