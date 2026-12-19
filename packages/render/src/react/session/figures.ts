/**
 * The generic figure panel of a session layout (R3 of the render programme): the page registers a figure by name, a
 * function from what the viewed step shows (the step, the tape so far, the state at the step, the probes there, the
 * panel's figure and arguments) to a figure spec or a scene, or a `FigureClock` of its own, and a `figure` panel
 * draws it at the page's step. The same clock serves the live panel (`SpecChart` on the page's link store) and the
 * headless export of the page, so a figure is written once and plays, scrubs, links and exports like any other.
 */

import type { Json } from 'omai-engine/base'
import type { Scene } from 'omai-engine/scene'
import type { Tensor } from 'omai-engine/tensor'
import type { Session } from 'omai-engine/trace'
import type { Figure } from '../../figure/figure.ts'
import type { Drawable } from '../../spec/animate.ts'
import { clockSteps, type FigureClock, holdStill, type StepView } from '../../spec/clock.ts'
import { type FigureSpec, figureSpec } from '../../spec/spec.ts'
import { probeAt } from './_probe.ts'

/** What a figure builder reads at the viewed step: the step, the tape and state, probes, the figure and arguments. */
export interface FigureView<S = unknown> extends StepView<S> {
  /** The panel's figure: its size, type size and colour mode (the page's). */
  readonly figure: Figure
  /** The panel's `args` (a small-multiples facet over `args` sets them per cell). */
  readonly args?: Json
  /** The page's training rows and targets, when it has them. */
  readonly x?: Tensor
  readonly y?: Tensor
  /** The variant's label in a comparison. */
  readonly label?: string
  /** A derived path of the session at the step (computed once per step and kept); throws what the probe throws. */
  probe(path: string, args?: Json): unknown
}

/** A figure built from what a step shows: a figure spec, or a scene. */
// biome-ignore lint/suspicious/noExplicitAny: a page registers builders over any method's state
export type FigureBuilder<S = any> = (view: FigureView<S>) => Drawable

/**
 * A figure a page registers for its `figure` panels: a builder (drawn over the panel's session at each step), or a
 * clock of its own (a figure of something the page holds, played at the page's step).
 */
// biome-ignore lint/suspicious/noExplicitAny: a page registers builders over any method's state
export type PanelFigure<S = any> = FigureBuilder<S> | FigureClock<Drawable>

/** What a figure panel draws over: the session, the figure, the panel's arguments, the page's rows, a label. */
export interface PanelFigureContext {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly session: Session<any, any>
  readonly figure: Figure
  readonly args?: Json
  readonly x?: Tensor
  readonly y?: Tensor
  readonly label?: string
  /** Hold the fitted scales still over the run so far (see `holdStill`; sampled at most 24 steps). */
  readonly hold?: boolean
}

/**
 * The clock of a figure panel: a builder made into a clock over the session (its steps so far, the figure at each from
 * what the step shows), or the page's own clock as it is; with `hold`, its fitted scales held over the run so far.
 *
 * @param entry - The registered figure.
 * @param ctx - The session, the panel's figure, arguments, the page's rows and the variant's label.
 * @returns The clock of drawables.
 * @index function The clock of a session layout's generic figure panel: `panelFigureClock(builder, { session, figure })`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { panelFigureClock } from 'omai-render/react'
 * import { figureSpec, ruleMark } from 'omai-render/spec'
 * const session = { t: 4, status: undefined, run: () => ({ schema: 'omai.run/1', events: [] }), stateAt: (t: number) => t } as never
 * const clock = panelFigureClock((v) => figureSpec({ figure: v.figure, panels: [{ id: 'p', marks: [ruleMark({ x: v.t })] }] }), { session, figure: figure() })
 * [clock.end(), clock.at(2).kind] // => [4, 'figure-spec']
 * ```
 */
export function panelFigureClock(entry: PanelFigure, ctx: PanelFigureContext): FigureClock<Drawable> {
  const s = ctx.session
  const clock: FigureClock<Drawable> =
    typeof entry !== 'function'
      ? entry
      : {
          start: 0,
          end: () => s.t,
          at: (t) =>
            entry({
              t,
              run: s.run(),
              state: () => s.stateAt(t),
              probe: (path, args) => probeAt(s, t, path, args),
              figure: ctx.figure,
              ...(ctx.args === undefined ? {} : { args: ctx.args }),
              ...(ctx.x === undefined ? {} : { x: ctx.x }),
              ...(ctx.y === undefined ? {} : { y: ctx.y }),
              ...(ctx.label === undefined ? {} : { label: ctx.label }),
            }),
        }
  if (ctx.hold !== true) return clock
  const span = clock.end() - clock.start + 1
  return holdStill(clock, clockSteps(clock, Math.max(1, Math.ceil(span / 24))))
}

/**
 * A drawable as a figure spec: a spec as it is, a scene as the one cell of a spec of the given figure (so a scene plays,
 * links and exports through the same backends as a chart).
 *
 * @param drawable - A figure spec or a scene.
 * @param figure - The figure a scene is set in.
 * @returns The spec.
 * @example
 * ```ts
 * import { scene } from 'omai-engine/scene'
 * import { figure } from 'omai-render/figure'
 * import { drawableSpec } from 'omai-render/react'
 * drawableSpec(scene(10, 10, []), figure()).scenes?.length // => 1
 * ```
 */
export function drawableSpec(drawable: Drawable, figure: Figure): FigureSpec {
  if (drawable.kind === 'figure-spec') return drawable
  const scene: Scene = drawable
  return figureSpec({ figure, panels: [], scenes: [{ id: 'scene', scene }] })
}
