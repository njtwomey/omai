/**
 * The rows panel's figure as a pure function: the training rows (by assignment, class or target) with the overlay and
 * channels probed at a step (assignments and centres, mixture components with their ellipses, a 1-D fit with or without
 * its predictive band, a 1-D mixture of experts, values, sizes, marks, regions and a focus), as a chart option, or the
 * decision surface record to draw over the rows. The panel feeds it from its hooks; a headless export from the probes.
 */

import type { EChartsOption } from 'echarts'
import { maxOf } from 'omai-engine/base'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { type Tensor, toFlat } from 'omai-engine/tensor'
import type { Session } from 'omai-engine/trace'
import { band, lines } from '../../charts/lines.ts'
import { cartesian, type Layer } from '../../charts/plot.ts'
import { points } from '../../charts/points.ts'
import type { Figure } from '../../figure/index.ts'
import { categoricalColour } from '../../theme/index.ts'
import type { ColourMode } from '../../theme/tokens.ts'
import type { Panel } from './layout.ts'
import { channelFocus, channelLayers, channelMarks, channelNumbers, channelRegions, readChannel } from './overlays.ts'

/** The per-row channels of a rows panel: values, size, marks, regions and focus. */
export type RowChannelSpecs = Pick<Extract<Panel, { kind: 'rows' }>, 'values' | 'size' | 'marks' | 'regions' | 'focus'>

/** The overlay a rows panel draws. */
export type RowsOverlay = NonNullable<Extract<Panel, { kind: 'rows' }>['overlay']>

/** What a rows panel reads at a step: its overlay's probes and its channels. */
export interface RowsProbes {
  readonly assignments?: unknown
  readonly centres?: unknown
  readonly params?: unknown
  readonly fit?: unknown
  readonly experts?: unknown
  readonly predictive?: unknown
  readonly surface?: unknown
  readonly values?: unknown
  readonly size?: unknown
  readonly marks?: unknown
  readonly regions?: unknown
  readonly focus?: unknown
}

/**
 * The derived paths an overlay probes, by what they hold.
 *
 * @param overlay - The overlay (none draws the rows alone).
 * @returns The paths of the probes it needs.
 */
export function rowsOverlayPaths(
  overlay: RowsOverlay | undefined,
): Partial<Record<'assignments' | 'centres' | 'params' | 'fit' | 'experts' | 'predictive' | 'surface', string>> {
  const withCentres = overlay === 'assignments' || overlay === 'components'
  const byExpert = overlay === 'experts'
  return {
    ...(withCentres || byExpert ? { assignments: 'model/assignments' } : {}),
    ...(withCentres ? { centres: 'model/centres' } : {}),
    ...(overlay === 'components' ? { params: 'model/params' } : {}),
    ...(overlay === 'fit' || byExpert ? { fit: 'model/predictions' } : {}),
    ...(byExpert ? { experts: 'model/experts' } : {}),
    ...(overlay === 'band' ? { predictive: 'model/predictive' } : {}),
    ...(overlay === 'surface' ? { surface: 'model/decision-surface' } : {}),
  }
}

/**
 * Read what a rows panel draws at a step, straight from the session (a headless export): the overlay's probes and the
 * channels. A probe or channel that fails is left out.
 *
 * @param session - The session.
 * @param t - The step.
 * @param overlay - The overlay.
 * @param channels - The channels.
 * @returns The probes.
 */
export function readRowsProbes(
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  session: Session<any, any>,
  t: number,
  overlay: RowsOverlay | undefined,
  channels: RowChannelSpecs = {},
): RowsProbes {
  const safely = (read: () => unknown): unknown => {
    try {
      return read()
    } catch {
      return undefined
    }
  }
  const out: Record<string, unknown> = {}
  for (const [name, path] of Object.entries(rowsOverlayPaths(overlay)))
    if (path !== undefined) out[name] = safely(() => session.probe(t, path))
  for (const name of ['values', 'size', 'marks', 'regions', 'focus'] as const) {
    const source = channels[name]
    if (source !== undefined) out[name] = safely(() => readChannel(session, t, source))
  }
  return out
}

/** The rows panel's figure: a chart option, or the decision surface record with the rows to draw over it. */
export type RowsFigure =
  | { readonly option: EChartsOption }
  | {
      readonly surface: {
        readonly record: unknown
        readonly points: number[][]
        readonly labels?: readonly number[]
      }
    }

/**
 * The rows panel's figure from what it read at a step.
 *
 * @param input - The overlay, the rows (`x`, and `y` for a 1-D fit or classes), the channels, the probes, the colour
 *   mode and the figure.
 * @returns The chart option, or the surface to draw over the rows.
 */
export function rowsFigure(input: {
  readonly overlay: RowsOverlay | undefined
  readonly x: Tensor
  readonly y?: Tensor
  readonly channels?: RowChannelSpecs
  readonly probes: RowsProbes
  readonly mode: ColourMode
  readonly figure: Figure
}): RowsFigure {
  const { overlay, x, y, channels = {}, probes, mode, figure } = input
  const byExpert = overlay === 'experts'
  const hasChannels = Object.values(channels).some((c) => c !== undefined)
  const xs = toFlat(x)
  const ys = y === undefined ? undefined : toFlat(y)
  const d = x.shape[1] ?? 1
  const n = x.shape[0] ?? 0
  const rowX = Array.from({ length: n }, (_, i) => xs[i * d] ?? 0)
  const rowY = Array.from({ length: n }, (_, i) => (d > 1 ? (xs[i * d + 1] ?? 0) : (ys?.[i] ?? 0)))
  const labels = probes.assignments as number[] | undefined
  const classes =
    ys !== undefined && ((overlay === 'surface' && d > 1) || (hasChannels && d > 1 && looksLikeClasses(ys)))
      ? Array.from(ys)
      : undefined
  const groups = labels ?? classes
  // A decision surface is an exposition view of its own, over the rows.
  if (probes.surface !== undefined)
    return {
      surface: { record: probes.surface, points: rowsOf(xs, d), ...(groups === undefined ? {} : { labels: groups }) },
    }
  const centreRows = probes.centres as number[][] | undefined
  const covs = (probes.params as { readonly covariances?: number[][][] } | undefined)?.covariances
  const interval = probes.predictive as
    | { readonly mean: number[]; readonly lower: number[]; readonly upper: number[] }
    | undefined
  const fitted = (probes.fit as number[] | undefined) ?? interval?.mean
  const expertRows = (probes.experts as { readonly lines?: number[][] } | undefined)?.lines
  // The channels' layers: regions beneath, the rows coloured and sized, the focus and the marks over them.
  const extra = ((): ReturnType<typeof channelLayers> | undefined => {
    if (!hasChannels || d < 2 || byExpert) return undefined
    const numbers = channelNumbers(probes.values)
    const sizes = channelNumbers(probes.size)
    const categories = channelMarks(probes.marks, n)
    const focus = channelFocus(probes.focus)
    return channelLayers({
      mode,
      x: rowX,
      y: rowY,
      ...(groups === undefined ? {} : { groups }),
      ...(numbers === undefined
        ? {}
        : {
            values: {
              numbers,
              diverging: channels.values?.diverging === true,
              ...(channels.values?.range === undefined ? {} : { range: channels.values.range }),
              ...(channels.values?.label === undefined ? {} : { label: channels.values.label }),
            },
          }),
      ...(sizes === undefined
        ? {}
        : { sizes: { numbers: sizes, ...(channels.size?.range === undefined ? {} : { range: channels.size.range }) } }),
      ...(categories === undefined
        ? {}
        : { marks: { categories, ...(channels.marks?.names === undefined ? {} : { names: channels.marks.names }) } }),
      regions: channelRegions(probes.regions),
      ...(focus === undefined ? {} : { focus }),
    })
  })()
  {
    const layers: Layer[] =
      byExpert && labels !== undefined
        ? // One set per expert so that an expert keeps its colour whichever experts own rows.
          Array.from(
            { length: Math.max(expertRows?.length ?? 0, Math.max(-1, maxOf(labels)) + 1) },
            (_, k) => k,
          ).flatMap((k) => {
            const own = labels.flatMap((l, i) => (l === k ? [i] : []))
            return own.length === 0
              ? []
              : [
                  points(
                    [
                      {
                        x: own.map((i) => rowX[i] ?? 0),
                        y: own.map((i) => rowY[i] ?? 0),
                        name: `expert ${k}`,
                        colour: categoricalColour(k, mode),
                        opacity: 0.7,
                      },
                    ],
                    { mode },
                  ),
                ]
          })
        : [points([{ x: rowX, y: rowY, ...(groups === undefined ? {} : { groups }), opacity: 0.7 }], { mode })]
    if (extra !== undefined) {
      if (extra.rows !== undefined) layers.splice(0, 1, extra.rows)
      layers.unshift(...extra.under)
      layers.push(...extra.over)
    }
    if (centreRows !== undefined)
      layers.push(
        points(
          [
            {
              x: centreRows.map((c) => c[0] ?? 0),
              y: centreRows.map((c) => c[1] ?? 0),
              name: 'centres',
              size: 16,
              symbol: 'diamond',
            },
          ],
          { mode, colourOffset: 9 },
        ),
      )
    if (centreRows !== undefined && covs !== undefined && d >= 2) {
      centreRows.forEach((m, k) => {
        const c = covs[k]
        if (c === undefined) return
        const sigma = [
          [c[0]?.[0] ?? 0, c[0]?.[1] ?? 0],
          [c[1]?.[0] ?? 0, c[1]?.[1] ?? 0],
        ]
        for (const nStd of [1, 2]) {
          const flat = toFlat(covarianceEllipse([m[0] ?? 0, m[1] ?? 0], sigma, { nStd, points: 72 }).points)
          const ex = Array.from({ length: 73 }, (_, i) => flat[(2 * i) % flat.length] ?? 0)
          const ey = Array.from({ length: 73 }, (_, i) => flat[(2 * i + 1) % flat.length] ?? 0)
          layers.push(
            lines(
              [
                {
                  x: ex,
                  y: ey,
                  name: `__ring${k}-${nStd}`,
                  colour: categoricalColour(k, mode),
                  width: nStd === 1 ? 2 : 1,
                  dash: nStd === 1 ? 'solid' : 'dashed',
                },
              ],
              { mode },
            ),
          )
        }
      })
    }
    if (d === 1) {
      const order = rowX.map((_, i) => i).sort((a, b) => (rowX[a] ?? 0) - (rowX[b] ?? 0))
      const xs = order.map((i) => rowX[i] ?? 0)
      expertRows?.forEach((line, k) => {
        layers.push(
          lines(
            [
              {
                x: xs,
                y: order.map((i) => line[i] ?? 0),
                name: `__expert${k}`,
                colour: categoricalColour(k, mode),
                width: 1.5,
              },
            ],
            { mode },
          ),
        )
      })
      if (interval !== undefined)
        layers.push(
          band(
            [
              {
                x: xs,
                lower: order.map((i) => interval.lower[i] ?? 0),
                upper: order.map((i) => interval.upper[i] ?? 0),
                name: 'band',
              },
            ],
            { mode, colourOffset: 1 },
          ),
        )
      if (fitted !== undefined)
        layers.push(
          lines(
            [
              {
                x: xs,
                y: order.map((i) => fitted[i] ?? 0),
                name: byExpert ? 'mixture' : 'fit',
                ...(byExpert ? { colour: 'fg', width: 3.5 } : {}),
              },
            ],
            { mode, colourOffset: 1 },
          ),
        )
    }
    return { option: { ...cartesian(layers, { mode, figure }), animation: false } }
  }
}

// Whether a column looks like class labels: a few distinct whole numbers.
function looksLikeClasses(ys: ArrayLike<number>): boolean {
  const seen = new Set<number>()
  for (let i = 0; i < ys.length; i++) {
    const v = ys[i] as number
    if (!Number.isInteger(v)) return false
    seen.add(v)
    if (seen.size > 12) return false
  }
  return true
}

function rowsOf(flat: ArrayLike<number>, width: number): number[][] {
  const out: number[][] = []
  for (let i = 0; i + width <= flat.length; i += width)
    out.push(Array.from({ length: width }, (_, j) => flat[i + j] ?? 0))
  return out
}
