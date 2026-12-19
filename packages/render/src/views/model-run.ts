/**
 * The view of a `ModelRun` record: the model's plate diagram (or factor graph) at a step of the run, with what is
 * believed of each node written in it (`μ 0.56 · σ 0.83`, a small interval or bar glyph under the node scaled over the
 * whole run, observed nodes as such), the edges that carried a message at this step active and labelled with the message
 * in words, and beside it the convergence series (change, evidence or bound) with a cursor at the step and the count of
 * improper messages. The diagram is the library's one plate-diagram renderer (`diagram`): this view builds the overlay,
 * the frames that keep the layout still, and the glyphs, and a run in progress needs nothing more than a record of its
 * latest events.
 */

import type { EChartsOption } from 'echarts'
import {
  type ModelRun,
  type ModelRunSeries,
  modelRunAt,
  type NodeState,
  type SeriesQuantity,
} from 'omai-engine/exposition'
import {
  circle,
  line,
  rect,
  type Scene,
  type SceneNode,
  type StructureNode,
  type StructureOverlay,
} from 'omai-engine/scene'
import { type Panel, subplots } from '../charts/compose.ts'
import { referenceLines } from '../charts/functions.ts'
import { lines } from '../charts/lines.ts'
import { gridSpec } from '../figure/grid.ts'
import { wantsLog } from '../figure/limits.ts'
import type { LayoutBox } from '../layout/graph.ts'
import { type DiagramOptions, diagram } from '../structures/diagram.ts'
import { type ViewOptions, viewFigure } from './_view.ts'

/** Options of {@link modelRunScene}: the diagram's layout options and the mode. */
export interface ModelRunSceneOptions extends Omit<DiagramOptions, 'overlay' | 'frames' | 'decorate'> {
  /** Draw the small interval and bar glyphs under the nodes (default true). */
  readonly glyphs?: boolean
  /** Write the messages on the edges as TeX where they have a form ({@link messageTex}; default false: words). */
  readonly tex?: boolean
}

/** A number in three significant digits, as the text of a badge (the diagram sizes nodes for the text). */
const short3 = (x: number): string => String(Number(x.toPrecision(3)))

/** A number as the engine writes it in a message (`2.07`, `-1`, `1e-7`) as TeX, or `undefined` for anything else. */
function messageNumber(s: string): string | undefined {
  const m = /^(-?\d+(?:\.\d+)?)(?:e([+-]?\d+))?$/.exec(s)
  if (m === null) return undefined
  return m[2] === undefined ? (m[1] as string) : `${m[1]} \\times 10^{${Number(m[2])}}`
}

/**
 * A message as the engine writes it in words (`describeMessage`) set as TeX with the shared macros: `N(μ = 0.83, σ² = 2.1)`
 * becomes `\Gauss(\mu = 0.83, \sigma^2 = 2.1)`, and likewise a Beta, a Gamma, a Bernoulli `p = 0.7` and an improper Gaussian. A text of another shape, or with something other than numbers in it, has no TeX form.
 *
 * @param text - The message in words.
 * @returns The TeX, or `undefined` when the text is not one of the forms above.
 * @index function A message in words (`N(μ = 2, σ² = 4)`) as TeX: `messageTex(text)`.
 * @example
 * ```ts
 * import { messageTex } from 'omai-render/views'
 * messageTex('N(μ = 0.83, σ² = 2.1)') // => '\\Gauss(\\mu = 0.83, \\sigma^2 = 2.1)'
 * messageTex('Beta(2, 3)') // => '\\Beta(2, 3)'
 * messageTex('p = 0.7') // => 'p = 0.7'
 * messageTex('improper (precision -1)') // => '\\text{improper (precision } -1 \\text{)}'
 * messageTex('[0.5, 0.5]') // => undefined
 * ```
 */
export function messageTex(text: string): string | undefined {
  // The numbers of a form as TeX, or nothing when any of them is not a number.
  const numbers = (parts: readonly string[]): string[] | undefined => {
    const tex = parts.map(messageNumber)
    return tex.every((t) => t !== undefined) ? (tex as string[]) : undefined
  }
  const form = (pattern: RegExp, build: (n: string[]) => string): string | undefined => {
    const m = pattern.exec(text)
    const n = m === null ? undefined : numbers(m.slice(1))
    return n === undefined ? undefined : build(n)
  }
  return (
    form(/^N\(μ = (\S+), σ² = (\S+)\)$/, ([a, b]) => `\\Gauss(\\mu = ${a}, \\sigma^2 = ${b})`) ??
    form(/^Beta\((\S+), (\S+)\)$/, ([a, b]) => `\\Beta(${a}, ${b})`) ??
    form(/^Gamma\((\S+), rate (\S+)\)$/, ([a, b]) => `\\GammaD(${a}, \\text{rate } ${b})`) ??
    form(/^p = (\S+)$/, ([a]) => `p = ${a}`) ??
    form(/^improper \(precision (\S+)\)$/, ([a]) => `\\text{improper (precision } ${a} \\text{)}`)
  )
}

/** The overlay badges of a belief: its numbers where it has them, else what it is. */
function badgesOf(state: NodeState): Record<string, string | number> | undefined {
  if (state.improper === true) return { improper: 'yes' }
  if (state.observed !== undefined) {
    const v = state.observed
    return typeof v === 'number' || typeof v === 'string' ? { obs: v } : undefined
  }
  const out: Record<string, string | number> = {}
  if (state.mean !== undefined && state.elements === undefined && state.probs?.length !== 2) {
    out['μ'] = short3(state.mean)
    if (state.sd !== undefined) out['σ'] = short3(state.sd)
  } else if (state.probs !== undefined && state.probs.length === 2) out['p'] = short3(state.probs[1] as number)
  else if (state.probs !== undefined && state.probs.length > 2) {
    const best = state.probs.indexOf(Math.max(...state.probs))
    out['state'] = best
  } else if (state.mean !== undefined) out['μ̄'] = short3(state.mean)
  if (state.rhat !== undefined) out['R̂'] = short3(state.rhat)
  return Object.keys(out).length === 0 ? undefined : out
}

/**
 * The overlay of a run at a step: the edges that carried a message at it, active and labelled with the message in words
 * (a message between an edge's ends in either direction is on that edge as the structure draws it), their end nodes
 * active, and a badge on every node that has a belief by then. Nothing but the ids of the structure is read.
 *
 * @param record - The record.
 * @param step - The tape step (default the last recorded).
 * @param options - `tex`: write the messages that have a TeX form ({@link messageTex}) as TeX on the edges (default false: words).
 * @returns The overlay (empty for a record with no steps).
 * @example
 * ```ts
 * import { modelRun } from 'omai-engine/exposition'
 * import { structure } from 'omai-engine/scene'
 * import { modelRunOverlay } from 'omai-render/views'
 * const s = structure('model-graph', [{ id: 'a', label: 'a', role: 'latent' }, { id: 'b', label: 'b', role: 'latent' }], [{ from: 'a', to: 'b' }])
 * const r = modelRun({ structure: s, status: 'running', series: [], steps: [{ step: 1, nodes: { a: { mean: 1, sd: 2, text: '1 ± 2' } }, messages: [{ from: 'b', to: 'a', text: 'N(μ = 1, σ² = 4)' }] }] })
 * modelRunOverlay(r).edges // => [{ from: 'a', to: 'b', label: 'N(μ = 1, σ² = 4)' }]
 * ```
 */
export function modelRunOverlay(
  record: ModelRun,
  step?: number,
  options: { readonly tex?: boolean } = {},
): StructureOverlay {
  // an edge label is one line of plain text, or of TeX between dollar signs, the way the diagram reads them
  const said = (text: string): string => {
    const tex = options.tex === true ? messageTex(text) : undefined
    return tex === undefined ? text : `$${tex}$`
  }
  const at = modelRunAt(record, step)
  if (at === undefined) return {}
  const directed = new Map<string, { from: string; to: string }>()
  for (const e of record.structure.edges) {
    directed.set(`${e.from}\u0000${e.to}`, e)
    if (!directed.has(`${e.to}\u0000${e.from}`)) directed.set(`${e.to}\u0000${e.from}`, e)
  }
  const edges: { from: string; to: string; label: string }[] = []
  const active = new Set<string>()
  for (const m of at.messages) {
    active.add(m.from)
    active.add(m.to)
    const e = directed.get(`${m.from}\u0000${m.to}`)
    if (e === undefined || m.from === m.to) continue
    const key = `${e.from}\u0000${e.to}`
    const prior = edges.find((x) => `${x.from}\u0000${x.to}` === key)
    if (prior === undefined) edges.push({ from: e.from, to: e.to, label: said(m.text) })
    else if (!prior.label.includes(said(m.text)))
      edges[edges.indexOf(prior)] = { ...prior, label: `${prior.label}\n${said(m.text)}` }
  }
  const badges: Record<string, Record<string, string | number>> = {}
  for (const [id, state] of Object.entries(at.nodes)) {
    const b = badgesOf(state)
    if (b !== undefined) badges[id] = b
  }
  return { active: [...active], edges, badges }
}

/**
 * The overlay of every recorded step, in order: pass them as the diagram's `frames` so its nodes are sized for the widest
 * badge any step gives them and the layout never moves as the run goes on.
 *
 * @param record - The record.
 * @param options - `tex`, as for {@link modelRunOverlay}.
 * @returns One overlay per step.
 * @index function Play a network's recorded activations on its diagram.
 * @example
 * ```ts
 * import { modelRun } from 'omai-engine/exposition'
 * import { structure } from 'omai-engine/scene'
 * import { modelRunFrames } from 'omai-render/views'
 * const s = structure('model-graph', [{ id: 'a', label: 'a', role: 'latent' }], [])
 * modelRunFrames(modelRun({ structure: s, status: 'running', series: [], steps: [{ step: 1, nodes: {} }, { step: 2, nodes: {} }] })).length // => 2
 * ```
 */
export function modelRunFrames(record: ModelRun, options: { readonly tex?: boolean } = {}): StructureOverlay[] {
  return record.steps.map((s) => modelRunOverlay(record, s.step, options))
}

/** The span a node's belief covers over the whole run (two sd either side of its mean), so a glyph keeps its scale. */
function spans(record: ModelRun): Map<string, [number, number]> {
  const out = new Map<string, [number, number]>()
  for (const s of record.steps)
    for (const [id, n] of Object.entries(s.nodes)) {
      if (n.mean === undefined || n.probs !== undefined || n.elements !== undefined) continue
      const w = 2 * (n.sd ?? 0)
      const [lo, hi] = out.get(id) ?? [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]
      out.set(id, [Math.min(lo, n.mean - w), Math.max(hi, n.mean + w)])
    }
  return out
}

/**
 * The glyphs of a run at a step, as the diagram's `decorate` takes them: under each node with a belief a short axis with
 * the interval `mean ± sd` as a bar and the mean as a dot (on the span the node's belief covers over the run, so
 * the bar visibly narrows and moves as the run converges), and for a discrete belief small bars of the probabilities.
 *
 * @param record - The record.
 * @param step - The tape step (default the last recorded).
 * @returns The function to hand to `diagram`.
 * @example
 * ```ts
 * import { modelRun } from 'omai-engine/exposition'
 * import { structure } from 'omai-engine/scene'
 * import { modelRunDecorate } from 'omai-render/views'
 * const s = structure('model-graph', [{ id: 'a', label: 'a', role: 'latent' }], [])
 * const r = modelRun({ structure: s, status: 'running', series: [], steps: [{ step: 1, nodes: { a: { mean: 0, sd: 1, text: '0 ± 1' } } }] })
 * modelRunDecorate(r)({ id: 'a', label: 'a', role: 'latent' }, { x: 50, y: 20, width: 40, height: 40 })?.length // => 3
 * ```
 */
export function modelRunDecorate(record: ModelRun, step?: number): NonNullable<DiagramOptions['decorate']> {
  const at = modelRunAt(record, step)
  const span = spans(record)
  return (node: StructureNode, box: LayoutBox): readonly SceneNode[] | undefined => {
    const n = at?.nodes[node.id]
    if (n === undefined || box.width < 24 || n.observed !== undefined || n.improper === true) return undefined
    const w = Math.min(72, Math.max(40, box.width * 0.8))
    const x0 = box.x - w / 2
    const y = box.y + box.height / 2 + 8
    if (n.probs !== undefined) {
      const k = n.probs.length
      const bw = w / k
      return n.probs.map((p, i) =>
        rect(x0 + i * bw + 0.5, y + 5 - 11 * p, Math.max(1, bw - 1), Math.max(0.5, 11 * p), {
          fill: 'tab0',
          stroke: 'none',
        }),
      )
    }
    const range = span.get(node.id)
    if (n.mean === undefined || range === undefined) return undefined
    const [lo, hi] = range
    const scale = (v: number): number => x0 + (hi > lo ? ((v - lo) / (hi - lo)) * w : w / 2)
    const sd = n.sd ?? 0
    return [
      line(x0, y, x0 + w, y, { stroke: 'grid', strokeWidth: 1 }),
      line(scale(n.mean - sd), y, scale(n.mean + sd), y, { stroke: 'tab0', strokeWidth: 4 }),
      circle(scale(n.mean), y, 2.6, { fill: 'fg', stroke: 'bg', strokeWidth: 0.8 }),
    ]
  }
}

/**
 * The model run at a step as a scene: the diagram of its structure with the overlay and the glyphs of the step, laid out
 * for every step so nothing moves between them.
 *
 * @param record - The record.
 * @param step - The tape step (default the last recorded).
 * @param options - The diagram's layout options, and whether to draw the glyphs.
 * @returns The scene.
 * @index function A model run at a step: beliefs in the plate diagram's nodes, messages on its edges.
 * @example
 * ```ts
 * import { modelRun } from 'omai-engine/exposition'
 * import { structure } from 'omai-engine/scene'
 * import { modelRunScene } from 'omai-render/views'
 * const s = structure('model-graph', [{ id: 'a', label: 'a', role: 'latent' }], [])
 * modelRunScene(modelRun({ structure: s, status: 'running', series: [], steps: [{ step: 1, nodes: { a: { mean: 0, sd: 1, text: '0 ± 1' } } }] })).kind // => 'scene'
 * ```
 */
export function modelRunScene(record: ModelRun, step?: number, options: ModelRunSceneOptions = {}): Scene {
  const { glyphs = true, tex = false, ...layout } = options
  return diagram(record.structure, {
    ...layout,
    overlay: modelRunOverlay(record, step, { tex }),
    frames: modelRunFrames(record, { tex }),
    ...(glyphs ? { decorate: modelRunDecorate(record, step) } : {}),
  })
}

/** The latest value of a series at or before a step. */
function valueAt(series: ModelRunSeries | undefined, step: number): number | undefined {
  if (series === undefined) return undefined
  let found: number | undefined
  for (const [i, s] of series.steps.entries()) {
    if (s > step) break
    found = series.values[i]
  }
  return found
}

/**
 * The line under the picture: the step, whether the run is still going or how it ended, the improper updates counted so
 * far (and how many were skipped), and the latest change and evidence or bound (a series the run's schema tags with the
 * quantity `change` or `evidence` counts, under the name the method gave it).
 *
 * @param record - The record.
 * @param step - The tape step (default the last recorded).
 * @returns The line.
 * @example
 * ```ts
 * import { modelRun } from 'omai-engine/exposition'
 * import { structure } from 'omai-engine/scene'
 * import { modelRunStatus } from 'omai-render/views'
 * const s = structure('model-graph', [{ id: 'a', label: 'a', role: 'latent' }], [])
 * const r = modelRun({ structure: s, status: 'running', steps: [{ step: 4, nodes: {} }], series: [{ name: 'improper', label: 'improper updates', steps: [4], values: [2] }] })
 * modelRunStatus(r) // => 'step 4 · running · improper updates 2'
 * ```
 */
export function modelRunStatus(record: ModelRun, step?: number): string {
  const at = modelRunAt(record, step)
  const t = at?.step ?? 0
  const parts = [`step ${t}`, t >= (record.steps.at(-1)?.step ?? 0) ? record.status : 'running']
  for (const s of record.series) {
    const v = valueAt(s, t)
    if (v === undefined) continue
    if (s.name === 'improper' || s.name === 'skipped') {
      if (s.name === 'improper' || v > 0) parts.push(`${s.name === 'skipped' ? 'skipped' : s.label} ${v}`)
    } else if (s.name === 'change' || s.quantity === 'change') parts.push(`${s.name} ${Number(v.toPrecision(3))}`)
    else if (s.name === 'evidence' || s.name === 'elbo' || s.quantity === 'evidence')
      parts.push(`${s.name} ${Number(v.toPrecision(5))}`)
  }
  return parts.join(' · ')
}

/** The series a record is chosen by when the run's schema tags it, in the order the panels run: what is minimised, how near it is to stopping (a gradient norm, a gap, a residual), how much moved, how likely the data. */
const CONVERGENCE_QUANTITIES: readonly SeriesQuantity[] = [
  'objective',
  'stationarity',
  'gap',
  'residual',
  'change',
  'evidence',
]

/** The names drawn when a series carries no tag (a tape recorded before quantities, or a method that does not tag them). */
const CONVERGENCE_NAMES: readonly string[] = ['change', 'evidence', 'elbo', 'logEvidence', 'objective', 'divergences']

/** The most panels the figure stacks. */
const MOST_PANELS = 3

/**
 * The series the convergence figure draws. A series that the run's schema tags with the quantity `objective`,
 * `stationarity`, `gap`, `residual`, `change` or `evidence` is drawn whatever its name (`loss`, `cost`, `gradNorm`): one
 * under each quantity (a second name for the same quantity is the same curve, and is left out), in the order of
 * {@link CONVERGENCE_QUANTITIES}. A series with no tag is drawn when its name is one of {@link CONVERGENCE_NAMES}, after
 * the tagged ones and in the order of the record, so a record without tags draws exactly what it always did. At most
 * {@link MOST_PANELS}, the tagged ones first.
 */
function convergenceSeries(record: ModelRun): ModelRunSeries[] {
  const taken = new Set<SeriesQuantity>()
  const chosen: { readonly series: ModelRunSeries; readonly rank: number }[] = []
  for (const s of record.series) {
    if (s.steps.length === 0) continue
    const rank = s.quantity === undefined ? -1 : CONVERGENCE_QUANTITIES.indexOf(s.quantity)
    const named = CONVERGENCE_NAMES.includes(s.name)
    if (rank >= 0 && s.quantity !== undefined) {
      // A name the figure draws anyway keeps its panel; any other name for a quantity already drawn is its twin.
      if (!named && taken.has(s.quantity)) continue
      taken.add(s.quantity)
      chosen.push({ series: s, rank })
    } else if (named) chosen.push({ series: s, rank: CONVERGENCE_QUANTITIES.length })
  }
  return chosen
    .map((c, i) => ({ ...c, i }))
    .sort((a, b) => a.rank - b.rank || a.i - b.i)
    .slice(0, MOST_PANELS)
    .map((c) => c.series)
}

/** What a panel is called: the series' own label, with the quantity added when the label does not already say it (`loss (objective)`). */
function convergenceTitle(s: ModelRunSeries): string {
  if (s.quantity === undefined || s.label.toLowerCase().includes(s.quantity)) return s.label
  return `${s.label} (${s.quantity})`
}

/**
 * The convergence series of a run as a figure, one panel each with a cursor at the viewed step: what the run's schema
 * tags as its objective (a loss, a cost, a deviance), its stationarity (a gradient norm), its gap, its residual, its
 * change and its evidence (or bound), each titled with the name the method gave it and its quantity (`loss (objective)`); a series with no tag
 * is drawn when it is named `change`, `evidence`, `elbo`, `logEvidence`, `objective` or `divergences`, so a tape
 * recorded without tags draws as it did. The panels are stacked on one step axis and each has its own scale (a loss and a
 * gradient norm differ by orders of magnitude); the change and the stop measures are on a log axis when they span
 * decades. At most three panels, the objective first. The counters (improper, skipped, damped, reset) are in
 * {@link modelRunStatus}, not drawn.
 *
 * @param record - The record.
 * @param step - The step the cursor marks (default the last recorded).
 * @param options - Mode and figure.
 * @returns The ECharts option, or `undefined` when the run has nothing to chart.
 * @example
 * ```ts
 * import { modelRun } from 'omai-engine/exposition'
 * import { structure } from 'omai-engine/scene'
 * import { modelRunConvergence } from 'omai-render/views'
 * const s = structure('model-graph', [{ id: 'a', label: 'a', role: 'latent' }], [])
 * const r = modelRun({ structure: s, status: 'running', steps: [], series: [{ name: 'change', label: 'largest change', steps: [1, 2, 3], values: [1, 0.1, 0.01] }] })
 * modelRunConvergence(r)?.grid.length // => 1
 * const loss = modelRun({ structure: s, status: 'running', steps: [], series: [{ name: 'loss', label: 'loss', quantity: 'objective', steps: [1, 2, 3], values: [3, 2, 1] }] })
 * JSON.stringify(modelRunConvergence(loss)).includes('loss (objective)') // => true
 * ```
 */
export function modelRunConvergence(
  record: ModelRun,
  step?: number,
  options: ViewOptions = {},
): EChartsOption | undefined {
  const charted = convergenceSeries(record)
  if (charted.length === 0) return undefined
  const fig = viewFigure(options, { aspect: Math.max(1.4, 4.2 / (charted.length + 0.6)) })
  const mode = fig.mode
  const at = step ?? record.steps.at(-1)?.step
  const panels: Record<string, Panel> = {}
  for (const [i, s] of charted.entries()) {
    const decades =
      s.name === 'change' ||
      s.quantity === 'change' ||
      s.quantity === 'stationarity' ||
      s.quantity === 'gap' ||
      s.quantity === 'residual'
    const log = decades && wantsLog(s.values.filter((v) => v > 0))
    panels[`s${i}`] = {
      layers: [
        lines([{ x: [...s.steps], y: [...s.values], name: convergenceTitle(s), colour: `tab${i}`, width: 1.8 }], {
          mode,
        }),
        ...(at === undefined ? [] : [referenceLines({ x: [at] }, { mode, colour: 'accent', dash: 'solid' })]),
      ],
      options: {
        title: convergenceTitle(s),
        ...(i === charted.length - 1 ? { x: { label: 'step' } } : {}),
        ...(log ? { y: { scale: 'log' as const } } : {}),
      },
    }
  }
  const grid = gridSpec(charted.length, 1, {
    hspace: 34,
    cells: charted.map((_, i) => ({ id: `s${i}`, row: i, col: 0, ...(i > 0 ? { sharex: 's0' } : {}) })),
  })
  return subplots(grid, panels, { figure: fig, legend: false, tooltip: 'item' })
}
