/**
 * One clock for every figure that plays (R2): "the figure at step t" is a pure function of a source (a session, a
 * tape, precomputed frames, a timeline) and t, returning a figure (a spec by default; a scene, a chart option or a state
 * for the sources that draw those). A player moves t live, scrubbing and seeking call the same function at another t,
 * an export walks it headless, and several figures read one t from a shared store. `clockOfClocks` puts clocks of
 * different runs (two methods, a sampler beside an optimiser) on one step axis, with a rate when their step counts
 * differ; `holdStill` fixes the scales to their domains over the whole run, so the axes do not move while the run
 * plays; `seriesUpTo` cuts a series at t.
 */

import { OmaiError } from 'omai-engine/base'
import type { Frame, Timeline } from 'omai-engine/scene'
import { arange, toFlat } from 'omai-engine/tensor'
import type { Run } from 'omai-engine/trace'
import { implicitScales, scaleDomains } from './resolve.ts'
import type { FigureSpec, ScaleSpec } from './spec.ts'

/**
 * A figure over the steps of a run: `at(t)` is the figure at step t, a pure function of the source and t, so a player,
 * a scrubber, a seek and an export all call the same thing. `end()` is the last step there is now; a live source also
 * says whether more may come (`open`) and computes more on request (`advance`), and a source that can branch makes the
 * clock of a branch from a step (`fork`). The figure is a spec by default; a clock of scenes, chart options, timeline
 * frames or states is the same contract over another kind of figure, so every player and export walks one thing.
 * Appending steps never changes the figure at a step already there.
 *
 * @index structure The figure at step t, for every player, export and linked figure: `clock.at(t)`.
 */
export interface FigureClock<F = FigureSpec> {
  /** The first step. */
  readonly start: number
  /** The last step available now (it grows while a live run computes). */
  end(): number
  /** The figure at step t (t is clamped to the steps available by the caller). */
  at(t: number): F
  /** Whether more steps may come (a live run that has not ended); absent for a finished source. */
  open?(): boolean
  /** Compute more steps (a live run); absent when there is nothing to compute. */
  advance?(steps?: number): void
  /** What a player writes for step t (default `step t`). */
  label?(t: number): string
  /** The clock of a branch of the run from step t (a session's fork); absent for a source that cannot branch. */
  fork?(t: number): FigureClock<F>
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
export function figureClock<F = FigureSpec>(
  end: number | (() => number),
  at: (t: number) => F,
  start = 0,
): FigureClock<F> {
  return { start, end: typeof end === 'number' ? () => end : end, at }
}

/**
 * A clock over `count` precomputed frames, 0 to count - 1: the frames of a view that plays, a list of scenes, a sweep.
 *
 * @param count - The number of frames.
 * @param at - The frame at an index.
 * @param label - What a player writes for a frame (default `step t`).
 * @returns The clock.
 * @index function A clock over n precomputed frames: `framesClock(n, (i) => frame)`.
 * @example
 * ```ts
 * import { framesClock } from 'omai-render/spec'
 * const clock = framesClock(3, (i) => ['a', 'b', 'c'][i], (i) => `frame ${i + 1}`)
 * [clock.end(), clock.at(1), clock.label?.(2)] // => [2, 'b', 'frame 3']
 * ```
 */
export function framesClock<F>(count: number, at: (i: number) => F, label?: (i: number) => string): FigureClock<F> {
  const last = Math.max(0, Math.round(count)) - 1
  return { start: 0, end: () => last, at, ...(label === undefined ? {} : { label }) }
}

/**
 * The frames of an animation timeline as a clock: frame i of the timeline at step i, labelled with the step it
 * records. A precomputed timeline is finished: it is not open and does not advance.
 *
 * @param timeline - The timeline.
 * @returns The clock of its frames.
 * @index function The frames of an animation timeline as a figure clock.
 * @example
 * ```ts
 * import { scene, sceneTimeline } from 'omai-engine/scene'
 * import { timelineClock } from 'omai-render/spec'
 * const clock = timelineClock(sceneTimeline([scene(1, 1, []), scene(2, 2, [])]))
 * [clock.end(), clock.at(1).kind, clock.label?.(1)] // => [1, 'scene', 'step 1']
 * ```
 */
export function timelineClock(timeline: Timeline): FigureClock<Frame> {
  const frames = timeline.frames
  return framesClock(
    frames.length,
    (i) => frames[Math.min(Math.max(0, i), frames.length - 1)] as Frame,
    (i) => `step ${frames[i]?.step ?? i}`,
  )
}

/**
 * A clock whose figures are made from another clock's: the same steps, liveness and forks, each figure passed through
 * `f` (a state into a spec, a spec into a scene, a scene with a highlight drawn on it).
 *
 * @param clock - The clock.
 * @param f - The figure from the other's figure at the step, and the step.
 * @returns The clock.
 * @index function Make a clock's figures from another clock's: `mapClock(clock, (state, t) => spec)`.
 * @example
 * ```ts
 * import { framesClock, mapClock } from 'omai-render/spec'
 * mapClock(framesClock(3, (i) => i * i), (v, t) => `${t}: ${v}`).at(2) // => '2: 4'
 * ```
 */
export function mapClock<A, B>(clock: FigureClock<A>, f: (figure: A, t: number) => B): FigureClock<B> {
  const { fork, ...rest } = clock
  return {
    ...rest,
    at: (t) => f(clock.at(t), t),
    ...(fork === undefined ? {} : { fork: (t: number) => mapClock(fork.call(clock, t), f) }),
  }
}

/** A clock of several clocks on one step axis (see {@link clockOfClocks}). */
export interface ClockOfClocks<K extends string, F> extends FigureClock<Readonly<Record<K, F>>> {
  /** The step of clock `key` shown at step t of the joint axis. */
  local(key: K, t: number): number
  /** Clock `key` on the joint axis: the joint steps, liveness and advance, its own figure at each. */
  part(key: K): FigureClock<F>
}

/** Options of {@link clockOfClocks}. */
export interface ClockOfClocksOptions<K extends string> {
  /**
   * Steps of the joint axis per step of each clock (default 1: the same step numbers). A clock at rate 10 shows its
   * step k over joint steps 10k to 10k + 9, so a run of 100 steps spans a joint axis of 1000 (see {@link spanRates}).
   */
  readonly rates?: Partial<Readonly<Record<K, number>>>
}

/**
 * Rates that make clocks of different lengths span one joint axis as long as the longest: a sampler of 1000 steps and
 * an optimiser of 100 play from start to end together.
 *
 * @param lengths - The number of steps of each run (its budget, for a live one).
 * @returns The rate of each, for {@link clockOfClocks}.
 * @example
 * ```ts
 * import { spanRates } from 'omai-render/spec'
 * spanRates({ sampler: 1000, optimiser: 100 }) // => { sampler: 1, optimiser: 10 }
 * ```
 */
export function spanRates<K extends string>(lengths: Readonly<Record<K, number>>): Record<K, number> {
  const entries = Object.entries(lengths) as [K, number][]
  const longest = Math.max(1, ...entries.map(([, n]) => n))
  return Object.fromEntries(entries.map(([k, n]) => [k, longest / Math.max(1, n)])) as Record<K, number>
}

/**
 * Several clocks on one step axis: the runs of two different methods (or a sampler beside an optimiser) under one
 * player. Step t of the joint axis shows step `start + floor(t / rate)` of each clock, held at its end when the clock is
 * shorter. While any clock is open, the joint end is the least step every open clock has reached (nothing shows a step
 * a live run has not computed), and advancing computes each open clock as far as the joint step needs; once all are
 * finished, it is the longest. `part(key)` is one clock on the joint axis, for a figure of its own on a shared store.
 *
 * @param clocks - The clocks by name.
 * @param options - The rate of each.
 * @returns The joint clock: `at(t)` gives every clock's figure at its local step.
 * @index function Put clocks of different runs on one step axis: `clockOfClocks({ a, b }, { rates })`.
 * @example
 * ```ts
 * import { clockOfClocks, framesClock } from 'omai-render/spec'
 * const joint = clockOfClocks({ fast: framesClock(100, (i) => i), slow: framesClock(10, (i) => -i) }, { rates: { slow: 10 } })
 * [joint.end(), joint.at(57), joint.local('slow', 99)] // => [99, { fast: 57, slow: -5 }, 9]
 * ```
 */
export function clockOfClocks<K extends string, F>(
  clocks: Readonly<Record<K, FigureClock<F>>>,
  options: ClockOfClocksOptions<K> = {},
): ClockOfClocks<K, F> {
  const keys = Object.keys(clocks) as K[]
  const clockOf = (k: K): FigureClock<F> => clocks[k]
  const rate = (k: K): number => {
    const r = options.rates?.[k] ?? 1
    return Number.isFinite(r) && r > 0 ? r : 1
  }
  const isOpen = (k: K): boolean => clockOf(k).open?.() === true
  // The last joint step clock k covers: its n steps take n * rate joint steps.
  const reach = (k: K): number => {
    const c = clockOf(k)
    const n = c.end() - c.start + 1
    return n <= 0 ? -1 : Math.ceil(n * rate(k) - 1e-9) - 1
  }
  const end = (): number => {
    const live = keys.filter(isOpen)
    const over = live.length > 0 ? live : keys
    const reaches = over.map(reach)
    if (reaches.length === 0) return -1
    return live.length > 0 ? Math.min(...reaches) : Math.max(...reaches)
  }
  const local = (k: K, t: number): number => {
    const c = clockOf(k)
    const s = c.start + Math.floor(Math.max(0, t) / rate(k) + 1e-9)
    return Math.min(Math.max(s, c.start), Math.max(c.start, c.end()))
  }
  const open = (): boolean => keys.some(isOpen)
  const advance = (steps = 1): void => {
    const target = end() + Math.max(1, Math.round(steps))
    for (const k of keys) {
      const c = clockOf(k)
      if (!isOpen(k)) continue
      const need = c.start + Math.ceil((target + 1) / rate(k) - 1e-9) - 1
      if (need > c.end()) c.advance?.(need - c.end())
    }
  }
  const at = (t: number): Readonly<Record<K, F>> =>
    Object.fromEntries(keys.map((k) => [k, clockOf(k).at(local(k, t))])) as Record<K, F>
  const part = (k: K): FigureClock<F> => {
    const c = clockOf(k)
    const label = c.label
    return {
      start: 0,
      end,
      open,
      advance,
      at: (t) => c.at(local(k, t)),
      ...(label === undefined ? {} : { label: (t: number) => label.call(c, local(k, t)) }),
    }
  }
  return { start: 0, end, at, open, advance, local, part }
}

/** What the figure at a step of a session reads: the step, the tape so far, and the state at that step (on demand). */
export interface StepView<S> {
  readonly t: number
  /** The tape so far (cut it at t with {@link seriesUpTo}). */
  readonly run: Run
  /** The state at step t, rebuilt from the nearest checkpoint when asked for. */
  state(): S
}

/** What a fork changes: the seed its steps draw from, the configuration, or the state it starts from. */
export interface SessionForkOptions<S> {
  readonly seed?: number
  readonly config?: Readonly<Record<string, unknown>>
  readonly edit?: (state: S) => S
}

/**
 * What a session clock needs of a session: its step, status, tape, past states, a way to compute more and, to fork,
 * a way to branch (an engine `Session` has all of them).
 */
export interface SessionSource<S> {
  readonly t: number
  readonly status: unknown
  run(): Run
  stateAt(t: number): S
  advance(budget?: { readonly steps?: number }): unknown
  fork?(t: number, options?: SessionForkOptions<S>): SessionSource<S>
}

/** A clock over a session: seeking reads `stateAt`, and `fork` branches the session at a step into a clock of its own. */
export interface SessionClock<S, F = FigureSpec> extends FigureClock<F> {
  /** The clock of the session's fork from step t (the session's own `fork`, with its seed, config or edit). */
  fork(t: number, options?: SessionForkOptions<S>): SessionClock<S, F>
}

/**
 * A clock over a session of the engine: the steps it has computed, the figure at each from `build` (which reads the
 * tape, the state at the step, or both), open while the run has not ended, and advancing it computes more steps, so a
 * player can drive it live and scrub back over what was computed.
 *
 * @param s - The session (anything with `t`, `status`, `run`, `stateAt` and `advance`).
 * @param build - The figure at a step, from what the step shows.
 * @param start - The first step (default 0; a fork's clock starts at the step it branched from).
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
export function sessionClock<S, F = FigureSpec>(
  s: SessionSource<S>,
  build: (view: StepView<S>) => F,
  start = 0,
): SessionClock<S, F> {
  return {
    start,
    end: () => s.t,
    at: (t) => build({ t, run: s.run(), state: () => s.stateAt(t) }),
    open: () => s.status === undefined,
    advance: (steps = 1) => {
      if (s.status === undefined) s.advance({ steps })
    },
    fork: (t, options) => {
      if (s.fork === undefined) throw new OmaiError('value', 'sessionClock: this session cannot fork')
      // A fork's steps go on from t: its clock starts there.
      return sessionClock(s.fork(t, options), build, t)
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
export function clockSteps(clock: FigureClock<unknown>, every = 1): number[] {
  const end = clock.end()
  if (end < clock.start) return []
  const steps = toFlat(arange(clock.start, end + 1, Math.max(1, Math.round(every))))
  return steps[steps.length - 1] === end ? steps : [...steps, end]
}

/**
 * A clock whose scales hold still: every scale the figures fit to their data is fixed to the union of its domains over
 * the given steps (the whole run by default), so axes and colour bars do not move or rescale while the run plays. A
 * scale the spec already fixes is left alone. A clock of drawables holds its specs and passes its scenes through.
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
export function holdStill<F extends { readonly kind: string } = FigureSpec>(
  clock: FigureClock<F>,
  steps?: readonly number[],
): FigureClock<F> {
  // A clock of drawables may give a scene at some steps: only the specs among the figures are held.
  const isSpec = (f: { readonly kind: string }): f is FigureSpec => f.kind === 'figure-spec'
  const union = scaleDomains(
    (steps ?? clockSteps(clock)).flatMap((t) => {
      const f = clock.at(t)
      return isSpec(f) ? [f] : []
    }),
  )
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
  return {
    ...clock,
    at: (t) => {
      const f = clock.at(t)
      return isSpec(f) ? (fix(f) as unknown as F) : f
    },
  }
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
