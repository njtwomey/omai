/**
 * A session layout drawn headless at a step: every panel's figure built from the session alone (the tape, probes and
 * projections at the step; no React, no DOM, no cursor), as SVG, and the panels set in a page under the title and over
 * the caption. The page export draws its stills and recordings from it, so every panel of a layout exports the same
 * way: figure panels from their clocks, the tape panels from their figure specs, the rows and field panels from their
 * pure builders, the record, probe and projection panels from the record's still view, the tape panel as what the tape
 * holds (a chart per metric group, the episodes, the tensors, the frame, the records and projections at the step), and
 * an inner session as its own layout over the inner run made for the step.
 */

import type { EChartsOption } from 'echarts'
import type { Json } from 'omai-engine/base'
import { isExposition } from 'omai-engine/exposition'
import type { Scene } from 'omai-engine/scene'
import { arange, type Tensor, toFlat } from 'omai-engine/tensor'
import {
  episodes,
  frames,
  session as makeSession,
  messages,
  type Run,
  type Session,
  type TensorEvent,
} from 'omai-engine/trace'
import { lines } from '../../charts/lines.ts'
import { cartesian } from '../../charts/plot.ts'
import type { Figure } from '../../figure/figure.ts'
import type { Drawable } from '../../spec/animate.ts'
import { resolveFigure } from '../../spec/resolve.ts'
import { specToScene } from '../../spec/scene.ts'
import { chartToSvg } from '../../svg/export.ts'
import { escapeXml, sceneToSvg } from '../../svg/svg.ts'
import { tokens } from '../../theme/tokens.ts'
import { episodeCurves } from '../../trace/episodes.ts'
import { metricGroups, metricNames } from '../../trace/metrics.ts'
import { matrixMarksView } from '../../views/matrix-marks.ts'
import { stillOf } from '../../views/registry.ts'
import {
  type ChannelView,
  curvesSpec,
  type ProbedSurface,
  seriesSpec,
  sweepSpec,
  tensorSpec,
  trajectorySpec,
} from './channels.ts'
import { facetCells } from './facets.ts'
import { fieldOption } from './field.ts'
import { type PanelFigure, panelFigureClock } from './figures.ts'
import { type InnerSessionSpec, innerCursor } from './InnerPanel.tsx'
import type { Narrative, Panel } from './layout.ts'
import { readRowsProbes, rowsFigure } from './rows.ts'
import { tensorAt } from './trajectory.ts'

/** What a layout is drawn from: the sessions (one, or the variants of a comparison), their head, the figure and more. */
export interface LayoutStillContext {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly sessions: readonly { readonly session: Session<any, any>; readonly label?: string }[]
  /** The step every variant has reached. */
  readonly head: number
  /** The figure each panel is drawn at (its mode is the page's). */
  readonly figure: Figure
  readonly x?: Tensor
  readonly y?: Tensor
  /** The figures of the layout's `figure` panels, by name. */
  readonly figures?: Readonly<Record<string, PanelFigure>>
  /** The inner sessions of the layout's `inner` panels, by name (as `SessionPanels` takes them). */
  readonly inner?: Readonly<Record<string, InnerSessionSpec>>
}

/** One panel drawn: its title and its SVG at its size. */
export interface PanelPart {
  readonly title: string
  readonly svg: string
  readonly width: number
  readonly height: number
}

// A drawable or a chart option as SVG at the figure's size and mode.
function svgOf(drawn: Drawable | EChartsOption | undefined, figure: Figure): string | undefined {
  if (drawn === undefined) return undefined
  const kind = (drawn as { readonly kind?: unknown }).kind
  if (kind === 'figure-spec') return sceneToSvg(specToScene(resolveFigure(drawn as never)), { mode: figure.mode })
  if (kind === 'scene') return sceneToSvg(drawn as Scene, { mode: figure.mode })
  return chartToSvg(drawn as EChartsOption, { width: figure.width, height: figure.height, mode: figure.mode })
}

// A value probed or projected at a step, or undefined when it fails.
function attempt(read: () => unknown): unknown {
  try {
    return read()
  } catch {
    return undefined
  }
}

// The still of a record (an exposition), or nothing for anything else.
function recordStill(value: unknown, figure: Figure): Drawable | EChartsOption | undefined {
  if (value === undefined || !isExposition(value)) return undefined
  return stillOf(value, { mode: figure.mode, figure }) as Drawable | EChartsOption
}

const leafOf = (path: string): string => path.split('/').at(-1) ?? path

/**
 * What a tape holds at a step, drawn headless as the tape panel draws it live: a chart per metric group with the step
 * marked, the return per episode, each tensor (its values as cells, or its norm when only a summary was logged), the
 * last frame, the latest record of each message kind and each projection of the tape so far.
 *
 * @param session - The session.
 * @param run - Its tape.
 * @param view - The step, the colour mode and the figure.
 * @returns The parts, titled, in that order (a channel with nothing to draw yet is left out).
 */
// biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
export function tapeParts(session: Session<any, any>, run: Run, view: ChannelView): PanelPart[] {
  const { t, mode, figure } = view
  const out: PanelPart[] = []
  const part = (title: string, drawn: Drawable | EChartsOption | undefined): void => {
    const svg = svgOf(drawn, figure)
    if (svg !== undefined) out.push({ title, svg, width: figure.width, height: figure.height })
  }
  for (const [prefix, names] of metricGroups(metricNames(run)))
    part(prefix || 'metrics', curvesSpec([{ label: '', run }], names, {}, view))
  if (episodes(run).length > 0)
    part(
      'return per episode',
      cartesian(episodeCurves(run, { mode, window: 10 }), { mode, figure, x: { label: 'episode' } }),
    )
  const tensors = [...new Set(run.events.flatMap((e) => (e.type === 'tensor' ? [e.name] : [])))]
  for (const name of tensors) {
    const spec = tensorSpec(run, { kind: 'tensor', path: name }, view)
    if (spec !== undefined) {
      part(name, spec)
      continue
    }
    const events = run.events.filter((e): e is TensorEvent => e.type === 'tensor' && e.name === name && e.step <= t)
    if (events.length === 0) continue
    const norms = lines([{ x: events.map((e) => e.step), y: events.map((e) => e.summary?.norm ?? Number.NaN), name }], {
      mode,
    })
    part(`‖${name}‖`, cartesian([norms], { mode, figure, x: { label: 'step' } }))
  }
  const frame = frames(run)
    .filter((f) => f.step <= t)
    .at(-1)
  if (frame !== undefined) part(`frame at step ${frame.step}`, frame.frame as unknown as Scene)
  const kinds = [...new Set(run.events.flatMap((e) => (e.type === 'message' ? [e.kind] : [])))]
  for (const kind of kinds) {
    const latest = messages(run, kind)
      .filter((m) => m.step <= t)
      .at(-1)
    if (latest !== undefined) part(`${kind} at step ${latest.step}`, recordStill(latest.payload, figure))
  }
  for (const name of Object.keys(session.method.projections ?? {}))
    part(
      name,
      recordStill(
        attempt(() => session.project(name)),
        figure,
      ),
    )
  return out
}

// biome-ignore lint/suspicious/noExplicitAny: sessions of any method
type AnySession = Session<any, any>

// The inner session an inner panel makes from the outer one at a step, run whole.
function sessionOf(spec: InnerSessionSpec, outer: AnySession, t: number, args: Json | undefined): AnySession {
  const options = spec.options({ session: outer, t, ...(args === undefined ? {} : { args }) })
  return makeSession(spec.method, { ...options, mode: 'eager' })
}

/**
 * The panels of a layout drawn at a step, in order: one part per panel (per variant for the panels a comparison shows
 * side by side, per cell for small multiples). A panel with nothing to draw yet is left out.
 *
 * @param layout - The panels, or a narrative (its pages' panels, in order).
 * @param ctx - The sessions, the head, the figure, the rows and the figure panels' figures.
 * @param t - The step.
 * @returns The parts.
 */
export function layoutParts(layout: readonly Panel[] | Narrative, ctx: LayoutStillContext, t: number): PanelPart[] {
  const panels = Array.isArray(layout)
    ? (layout as readonly Panel[])
    : (layout as Narrative).pages.flatMap((p) => p.layout)
  const step = Math.max(0, Math.min(t, ctx.head))
  const view: ChannelView = { t: step, mode: ctx.figure.mode, figure: ctx.figure }
  const runs = ctx.sessions.map((s) => ({ label: s.label ?? '', run: s.session.run() as Run }))
  const part = (title: string, drawn: Drawable | EChartsOption | undefined): PanelPart[] => {
    const svg = svgOf(drawn, ctx.figure)
    return svg === undefined ? [] : [{ title, svg, width: ctx.figure.width, height: ctx.figure.height }]
  }
  const compared = ctx.sessions.length > 1
  const titled = (title: string, label: string | undefined): string =>
    compared && label !== undefined ? `${label} · ${title}` : title
  const one = (panel: Panel): PanelPart[] => {
    switch (panel.kind) {
      case 'curves':
        return part(panel.title ?? panel.paths.join(', '), curvesSpec(runs, panel.paths, panel, view))
      case 'sweep':
        return part(panel.title ?? leafOf(panel.path), sweepSpec(runs, panel, view))
      case 'multiples':
        return facetCells(
          panel,
          ctx.sessions.map((s) => s.label ?? ''),
        ).flatMap((cell) =>
          layoutParts(
            [cell.panel],
            cell.variant === undefined ? ctx : { ...ctx, sessions: ctx.sessions.slice(cell.variant, cell.variant + 1) },
            t,
          ),
        )
      case 'tape':
        return ctx.sessions.flatMap(({ session, label }, i) =>
          tapeParts(session, runs[i]?.run ?? session.run(), view).map((p) => ({ ...p, title: titled(p.title, label) })),
        )
      case 'inner': {
        const spec = ctx.inner?.[panel.name]
        if (spec === undefined) return []
        const follow = panel.follow ?? 'own'
        return ctx.sessions.flatMap(({ session, label }) => {
          // As the live panel: the inner run is made at the viewed step (or, following the outer cursor, at the head).
          const made = attempt(() => sessionOf(spec, session, follow === 'outer' ? ctx.head : step, panel.args)) as
            | AnySession
            | undefined
          if (made === undefined) return []
          const at = innerCursor(follow, step, made.t, null)
          const name = titled(panel.title ?? panel.name, label)
          return layoutParts(panel.layout, { ...ctx, sessions: [{ session: made }], head: made.t }, at).map((p) => ({
            ...p,
            title: `${name} · ${p.title}`,
          }))
        })
      }
      default:
        return ctx.sessions.flatMap(({ session, label }) => {
          const run = runs[ctx.sessions.findIndex((s) => s.session === session)]?.run ?? session.run()
          const title = (base: string): string => titled(base, label)
          switch (panel.kind) {
            case 'figure': {
              const entry = ctx.figures?.[panel.name]
              if (entry === undefined) return []
              const clock = panelFigureClock(entry, {
                session,
                figure: ctx.figure,
                ...(panel.args === undefined ? {} : { args: panel.args }),
                ...(ctx.x === undefined ? {} : { x: ctx.x }),
                ...(ctx.y === undefined ? {} : { y: ctx.y }),
                ...(label === undefined ? {} : { label }),
              })
              return part(title(panel.title ?? panel.name), attempt(() => clock.at(step)) as Drawable | undefined)
            }
            case 'series':
              return part(title(panel.title ?? leafOf(panel.path)), seriesSpec(run, panel, view))
            case 'trajectory': {
              const over = panel.over
              const surface =
                over === undefined
                  ? undefined
                  : (attempt(() => session.probe(step, over.path, over.args)) as ProbedSurface | undefined)
              return part(
                title(panel.title ?? panel.paths.map(leafOf).join(', ')),
                trajectorySpec(run, panel, view, surface),
              )
            }
            case 'tensor': {
              const marked =
                panel.rowLabels !== undefined ||
                panel.colLabels !== undefined ||
                panel.marks !== undefined ||
                panel.marksPath !== undefined
              if (!marked) return part(title(panel.title ?? leafOf(panel.path)), tensorSpec(run, panel, view))
              const at = tensorAt(run, panel.path, step)
              if (at?.values === undefined) return []
              const values = at.values
              const width = at.shape.length >= 2 ? (at.shape[at.shape.length - 1] ?? 1) : values.length
              const z = toFlat(arange(Math.ceil(values.length / width))).map((r) => [
                ...values.slice(r * width, (r + 1) * width),
              ])
              const marksPath = panel.marksPath
              const probed =
                marksPath === undefined ? [] : attempt(() => session.probe(step, marksPath, panel.marksArgs))
              const marks = [...(panel.marks ?? []), ...(Array.isArray(probed) ? probed : [])]
              return part(
                title(panel.title ?? leafOf(panel.path)),
                matrixMarksView(z, {
                  mode: ctx.figure.mode,
                  figure: ctx.figure,
                  marks,
                  ...(panel.rowLabels === undefined ? {} : { rowLabels: panel.rowLabels }),
                  ...(panel.colLabels === undefined ? {} : { colLabels: panel.colLabels }),
                }),
              )
            }
            case 'rows': {
              if (ctx.x === undefined) return []
              const channels = {
                ...(panel.values === undefined ? {} : { values: panel.values }),
                ...(panel.size === undefined ? {} : { size: panel.size }),
                ...(panel.marks === undefined ? {} : { marks: panel.marks }),
                ...(panel.regions === undefined ? {} : { regions: panel.regions }),
                ...(panel.focus === undefined ? {} : { focus: panel.focus }),
              }
              const drawn = rowsFigure({
                overlay: panel.overlay,
                x: ctx.x,
                ...(ctx.y === undefined ? {} : { y: ctx.y }),
                channels,
                probes: readRowsProbes(session, step, panel.overlay, channels),
                mode: ctx.figure.mode,
                figure: ctx.figure,
              })
              const name = title(panel.title ?? panel.overlay ?? 'rows')
              if ('option' in drawn) return part(name, drawn.option)
              return part(name, recordStill(drawn.surface.record, ctx.figure))
            }
            case 'field': {
              const value = attempt(() => session.probe(step, panel.path, panel.args)) as { kind?: unknown } | undefined
              if (value?.kind !== 'vectorField') return []
              return part(
                title(panel.title ?? panel.path),
                fieldOption(value as never, panel, run, step, { mode: ctx.figure.mode, figure: ctx.figure }),
              )
            }
            case 'projection': {
              const project = session.method.projections?.[panel.name]
              const record = attempt(() =>
                project === undefined
                  ? session.project(panel.name)
                  : project({ ...run, events: run.events.filter((e) => !('step' in e) || e.step <= step) }),
              )
              return part(title(panel.title ?? panel.name), recordStill(record, ctx.figure))
            }
            default: {
              // A probe panel and the record panels: the record probed at the step, drawn by its still view.
              const record = attempt(() => session.probe(step, panel.path, 'args' in panel ? panel.args : undefined))
              return part(title(panel.title ?? panel.path), recordStill(record, ctx.figure))
            }
          }
        })
    }
  }
  return panels.flatMap(one)
}

/**
 * Parts set in a page: a grid of the given number of columns, each part under its title, on the mode's background.
 *
 * @param parts - The panels drawn.
 * @param options - The colour mode and the columns (default two, or one for a single part).
 * @returns The page's SVG (no title or caption: see `pageSvg`) and its size.
 */
export function partsPage(
  parts: readonly PanelPart[],
  options: { readonly mode: 'light' | 'dark'; readonly columns?: number },
): { readonly svg: string; readonly width: number; readonly height: number } {
  const t = tokens(options.mode)
  const columns = Math.max(1, Math.min(parts.length, options.columns ?? 2))
  const gap = 16
  const head = 22
  const cellW = Math.max(1, ...parts.map((p) => p.width))
  const cellH = Math.max(1, ...parts.map((p) => p.height)) + head
  const rows = Math.max(1, Math.ceil(parts.length / columns))
  const width = gap + columns * (cellW + gap)
  const height = gap + rows * (cellH + gap)
  const cells = parts
    .map((p, i) => {
      const x = gap + (i % columns) * (cellW + gap)
      const y = gap + Math.floor(i / columns) * (cellH + gap)
      const inner = p.svg.replace(/^<\?xml[^>]*>\s*/, '').replace(/^<svg\b/, `<svg x="0" y="${head}"`)
      return (
        `<g transform="translate(${x} ${y})">` +
        `<text x="0" y="15" font-family="${escapeXml(t.font)}" font-size="13" font-weight="600" fill="${t.fg}">${escapeXml(p.title)}</text>` +
        `${inner}</g>`
      )
    })
    .join('')
  return { svg: cells, width, height }
}
