/**
 * One clock for every figure that plays (R2): "the figure at step t" is a pure function of a source (a session, a
 * tape, precomputed data) and t, returning a figure spec. A player moves t live, scrubbing and seeking call the same
 * function at another t, an export walks it headless, and several figures read one t from a shared store. `holdStill`
 * fixes the scales to their domains over the whole run, so the axes do not move while the run plays; `seriesUpTo`
 * cuts a series at t.
 */

import { arange, toFlat } from 'omai-engine/tensor'
import type { Run } from 'omai-engine/trace'
import { implicitScales, scaleDomains } from './resolve.ts'
import type { FigureSpec, ScaleSpec } from './spec.ts'

/**
 * A figure over the steps of a run: `at(t)` is the figure at step t, a pure function of the source and t, so a player,
 * a scrubber, a seek and an export all call the same thing. `end()` is the last step there is now; a live source also
 * says whether more may come (`open`) and computes more on request (`advance`).
 */
export interface FigureClock {
  /** The first step. */
  readonly start: number
  /** The last step available now (it grows while a live run computes). */
  end(): number
  /** The figure at step t (t is clamped to the steps available by the caller). */
  at(t: number): FigureSpec
  /** Whether more steps may come (a live run that has not ended); absent for a finished source. */
  open?(): boolean
  /** Compute more steps (a live run); absent when there is nothing to compute. */
  advance?(steps?: number): void
}

/**
 * A clock over a fixed range of steps and a function from a step to a figure.
 *
 * @param end - The last step, or a function giving it (for a source that grows).
 * @param at - The figure at step t.
 * @param start - The first step (default 0).
 * @returns The clock.
 * @index function A figure as a pure function of the step: `figureClock(99, (t) => spec)`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureClock, figureSpec, ruleMark } from 'omai-render/spec'
 * const clock = figureClock(9, (t) => figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [ruleMark({ x: t })] }] }))
 * [clock.end(), clock.at(3).panels[0].marks[0].x] // => [9, 3]
 * ```
 */
export function figureClock(end: number | (() => number), at: (t: number) => FigureSpec, start = 0): FigureClock {
  return { start, end: typeof end === 'number' ? () => end : end, at }
}

/** What the figure at a step of a session reads: the step, the tape so far, and the state at that step (on demand). */
export interface StepView<S> {
  readonly t: number
  /** The tape so far (cut it at t with {@link seriesUpTo}). */
  readonly run: Run
  /** The state at step t, rebuilt from the nearest checkpoint when asked for. */
  state(): S
}

/** What a session clock needs of a session: its step, status, tape, past states and a way to compute more. */
export interface SessionSource<S> {
  readonly t: number
  readonly status: unknown
  run(): Run
  stateAt(t: number): S
  advance(budget?: { readonly steps?: number }): unknown
}

/**
 * A clock over a session of the engine: the steps it has computed, the figure at each from `build` (which reads the
 * tape, the state at the step, or both), open while the run has not ended, and advancing it computes more steps, so a
 * player can drive it live and scrub back over what was computed.
 *
 * @param s - The session (anything with `t`, `status`, `run`, `stateAt` and `advance`).
 * @param build - The figure at a step, from what the step shows.
 * @returns The clock.
 * @index function A clock over an engine session: `sessionClock(session, ({ t, run, state }) => spec)`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, ruleMark, sessionClock } from 'omai-render/spec'
 * const s = { t: 4, status: undefined, run: () => ({ schema: 'omai.run/1' as const, events: [] }), stateAt: (t: number) => t * t, advance: () => undefined }
 * const clock = sessionClock(s, (v) => figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [ruleMark({ y: v.state() })] }] }))
 * [clock.end(), clock.open?.(), clock.at(3).panels[0].marks[0].y] // => [4, true, 9]
 * ```
 */
export function sessionClock<S>(s: SessionSource<S>, build: (view: StepView<S>) => FigureSpec): FigureClock {
  return {
    start: 0,
    end: () => s.t,
    at: (t) => build({ t, run: s.run(), state: () => s.stateAt(t) }),
    open: () => s.status === undefined,
    advance: (steps = 1) => {
      if (s.status === undefined) s.advance({ steps })
    },
  }
}

/**
 * The steps of a clock from its start to its end now, every `every` steps (the last always included): what an export
 * walks.
 *
 * @param clock - The clock.
 * @param every - The stride (default 1).
 * @returns The steps.
 * @example
 * ```ts
 * import { clockSteps, figureClock } from 'omai-render/spec'
 * clockSteps(figureClock(10, () => { throw new Error('unused') }), 4) // => [0, 4, 8, 10]
 * ```
 */
export function clockSteps(clock: FigureClock, every = 1): number[] {
  const end = clock.end()
  if (end < clock.start) return []
  const steps = toFlat(arange(clock.start, end + 1, Math.max(1, Math.round(every))))
  return steps[steps.length - 1] === end ? steps : [...steps, end]
}

/**
 * A clock whose scales hold still: every scale the figures fit to their data is fixed to the union of its domains over
 * the given steps (the whole run by default), so axes and colour bars do not move or rescale while the run plays. A
 * scale the spec already fixes is left alone.
 *
 * @param clock - The clock.
 * @param steps - The steps to take the domains over (default every step from start to end now).
 * @returns The clock with the domains fixed.
 * @index function Fix a playing figure's scales to their domains over the whole run: `holdStill(clock)`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureClock, figureSpec, holdStill, lineMark } from 'omai-render/spec'
 * const grow = figureClock(4, (t) => figureSpec({ figure: figure(), scales: { y: { kind: 'linear', domain: [0, 1] } }, panels: [{ id: 'p', marks: [lineMark({ x: [0, t], y: [0, 1] })] }] }))
 * holdStill(grow).at(1).scales.x // => { kind: 'linear', domain: [-0.16, 4.16] }
 * holdStill(grow).at(1).scales.y // => { kind: 'linear', domain: [0, 1] }
 * ```
 */
export function holdStill(clock: FigureClock, steps?: readonly number[]): FigureClock {
  const union = scaleDomains((steps ?? clockSteps(clock)).map((t) => clock.at(t)))
  const fix = (spec: FigureSpec): FigureSpec => {
    const scales: Record<string, ScaleSpec> = { ...implicitScales(spec), ...spec.scales }
    for (const [name, domain] of Object.entries(union)) {
      const s = scales[name]
      if (s === undefined) continue
      // Every scale with a numeric domain is held; a band scale keeps the categories it is given or meets.
      if (s.kind !== 'band' && s.kind !== 'categorical' && s.kind !== 'shape' && s.domain === undefined)
        scales[name] = { ...s, domain }
    }
    return { ...spec, scales }
  }
  return { ...clock, at: (t) => fix(clock.at(t)) }
}

/**
 * A series cut at step t: the steps up to and including t and their values (the curve a figure at step t draws).
 *
 * @param series - Steps in increasing order and their values (`metricSeries` of the engine gives these).
 * @param t - The step.
 * @returns The series up to t.
 * @index function A metric series cut at step t, for the figure at t.
 * @example
 * ```ts
 * import { seriesUpTo } from 'omai-render/spec'
 * seriesUpTo({ steps: [0, 2, 4, 6], values: [9, 7, 5, 3] }, 4) // => { steps: [0, 2, 4], values: [9, 7, 5] }
 * ```
 */
export function seriesUpTo(
  series: { readonly steps: readonly number[]; readonly values: readonly number[] },
  t: number,
): { readonly steps: number[]; readonly values: number[] } {
  // The first step past t, by bisection: the series of a long run is cut at every frame.
  let lo = 0
  let hi = series.steps.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if ((series.steps[mid] ?? Number.POSITIVE_INFINITY) <= t) lo = mid + 1
    else hi = mid
  }
  return { steps: series.steps.slice(0, lo), values: series.values.slice(0, lo) }
}
