/**
 * The tape panels as figure specs at a step: curves (with their families: many runs and their mean, bands, a truth line,
 * reference slopes, event marks), the trials of a sweep and its interval strip, the elements of a tensor path as
 * series, trajectories in the plane over a probed surface, and a tensor as cells (labelled, with marks over it, when the
 * panel asks). Each builder is pure: the
 * tape (or the tapes of a comparison), the panel and the viewed step in, a `FigureSpec` out, so a panel plays them as a
 * figure clock on the page's step and exports them headless like any other figure. Each also says which recorded step a
 * click on its x axis seeks.
 */

import { maxOf, minOf } from 'omai-engine/base'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { arange, toFlat } from 'omai-engine/tensor'
import { metricSeries, type Run } from 'omai-engine/trace'
import type { Figure } from '../../figure/figure.ts'
import { cellMark } from '../../spec/derived.ts'
import { axisScale, plotSpec } from '../../spec/plot.ts'
import {
  bandMark,
  contourMark,
  type FigureSpec,
  type LineMark,
  lineMark,
  type Mark,
  type PositionScale,
  pointMark,
  ruleMark,
} from '../../spec/spec.ts'
import type { ColourMode } from '../../theme/tokens.ts'
import { parameterCurves, stepPositions } from '../../trace/tensors.ts'
import { type MatrixMark, matrixMarksSpec } from '../../views/matrix-marks.ts'
import { leaf, sweepTrials } from './compare.ts'
import { type FamilyOptions, hasFamily, type LabelledRun, logAxes } from './families.ts'
import type { Panel, ReferenceSlope } from './layout.ts'
import { nearestStep, recordedSteps } from './scrub.ts'
import { fullTensors, tensorAt } from './trajectory.ts'

/** What every tape panel's figure is built at: the viewed step, the colour mode and the figure. */
export interface ChannelView {
  readonly t: number
  readonly mode: ColourMode
  readonly figure: Figure
}

const DASHES = ['solid', 'dashed', 'dotted'] as const

type Series = { readonly steps: readonly number[]; readonly values: readonly number[] }

// The points of a series that a log axis can show.
function usable(s: Series, log: { readonly x: boolean; readonly y: boolean }): { x: number[]; y: number[] } {
  const keep = s.steps.flatMap((step, i) => {
    const v = s.values[i] ?? Number.NaN
    return (log.x && !(step > 0)) || (log.y && !(v > 0)) ? [] : [i]
  })
  return { x: keep.map((i) => s.steps[i] ?? 0), y: keep.map((i) => s.values[i] ?? Number.NaN) }
}

// The mean over runs at each step any run recorded (runs that lack a step are left out of that step's mean).
function meanSeries(series: readonly Series[]): { steps: number[]; values: number[] } {
  const sums = new Map<number, [number, number]>()
  for (const s of series)
    s.steps.forEach((step, i) => {
      const v = s.values[i]
      if (v === undefined || !Number.isFinite(v)) return
      const at = sums.get(step) ?? [0, 0]
      sums.set(step, [at[0] + v, at[1] + 1])
    })
  const steps = [...sums.keys()].sort((a, b) => a - b)
  return { steps, values: steps.map((s) => (sums.get(s)?.[0] ?? 0) / (sums.get(s)?.[1] ?? 1)) }
}

const extent = (xs: readonly number[]): [number, number] | undefined => {
  const finite = xs.filter(Number.isFinite)
  return finite.length === 0 ? undefined : [minOf(finite), maxOf(finite)]
}

// Reference slopes on log-log axes: y = y0 (x / x0)^slope through the first positive point of the anchor (or the
// slope's own `through`), across the x range, dotted and muted.
function slopeMarks(
  slopes: readonly ReferenceSlope[] | undefined,
  anchor: { readonly x: readonly number[]; readonly y: readonly number[] } | undefined,
  xr: readonly [number, number] | undefined,
): Mark[] {
  if (slopes === undefined || xr === undefined || !(xr[0] > 0)) return []
  const xs = anchor?.x ?? []
  const ys = anchor?.y ?? []
  const k = xs.findIndex((x, i) => x > 0 && (ys[i] ?? 0) > 0)
  return slopes.flatMap((s) => {
    const [x0, y0] = s.through ?? (k < 0 ? [undefined, undefined] : [xs[k], ys[k]])
    if (x0 === undefined || y0 === undefined) return []
    const x = [xr[0], xr[1]]
    return [
      lineMark({
        x,
        y: x.map((v) => y0 * (v / x0) ** s.slope),
        key: s.label ?? `slope ${s.slope}`,
        colour: 'muted',
        width: 1.5,
        dash: 'dotted',
      }),
    ]
  })
}

// The steps at which a scalar path was logged with a finite non-zero value (an event that fired).
function firedSteps(run: Run, path: string): number[] {
  const s = metricSeries(run, path)
  return s.steps.filter((_, i) => {
    const v = s.values[i]
    return v !== undefined && Number.isFinite(v) && v !== 0
  })
}

/**
 * The figure of a curves panel at a step: each scalar path a line (one colour per variant in a comparison, a dash per
 * path), or under `runs` every variant faint with the mean bold; bands beneath; the truth, reference slopes and event
 * marks over them; a muted rule at the viewed step. Log axes and fixed y limits as the panel asks.
 *
 * @param runs - The labelled tapes (one, or the variants of a comparison).
 * @param paths - The scalar paths.
 * @param family - The panel's family options.
 * @param view - The viewed step, the colour mode and the figure.
 * @returns The figure spec.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { curvesSpec } from 'omai-render/react'
 * const ev = (step: number, value: number) => ({ type: 'metric' as const, runId: 'r', step, name: 'loss', value })
 * const run = { schema: 'omai.run/1' as const, events: [ev(0, 2), ev(1, 1)] }
 * const spec = curvesSpec([{ label: 'a', run }], ['loss'], {}, { t: 1, mode: 'dark', figure: figure() })
 * spec.panels[0]?.marks.map((m) => m.kind) // => ['line', 'rule']
 * ```
 */
export function curvesSpec(
  runs: readonly LabelledRun[],
  paths: readonly string[],
  family: FamilyOptions,
  view: ChannelView,
): FigureSpec {
  const log = logAxes(family.log)
  const compared = runs.length > 1
  const plain = !hasFamily(family)
  const lines: LineMark[] = []
  // The numbers of each line, for the x range and the slopes' anchor.
  const drawn: { readonly x: number[]; readonly y: number[]; readonly keyed: boolean }[] = []
  const line = (data: { x: number[]; y: number[] }, style: Omit<LineMark, 'kind' | 'x' | 'y'>): void => {
    lines.push(lineMark({ ...data, ...style }))
    drawn.push({ ...data, keyed: style.key !== undefined })
  }
  if (family.runs === true && compared)
    paths.forEach((path, j) => {
      const colour = `tab${j}`
      const all = runs.map((r) => metricSeries(r.run, path))
      for (const s of all) line(usable(s, log), { colour, width: 1, opacity: 0.3 })
      const key = paths.length === 1 ? 'mean' : `mean · ${leaf(path)}`
      line(usable(meanSeries(all), log), { key, colour, width: 3 })
    })
  else
    for (const [i, r] of runs.entries())
      for (const [j, path] of paths.entries()) {
        const key = !compared
          ? plain
            ? path
            : leaf(path)
          : paths.length === 1
            ? r.label
            : `${r.label} · ${leaf(path)}`
        const dash = !compared ? 'solid' : (DASHES[(plain && paths.length === 1 ? i : j) % DASHES.length] ?? 'solid')
        line(usable(metricSeries(r.run, path), log), { key, colour: `tab${compared ? i : j}`, dash })
      }
  // Bands beneath the lines, in the colour of their path (or of their variant in a plain comparison).
  const bands: Mark[] = runs.flatMap((r, i) =>
    (family.bands ?? []).map((b, k) => {
      const centre = metricSeries(r.run, b.path)
      const byStep = (path: string): Map<number, number> => {
        const s = metricSeries(r.run, path)
        return new Map(s.steps.map((step, n) => [step, s.values[n] ?? Number.NaN]))
      }
      const lower = byStep(b.lower)
      const upper = byStep(b.upper)
      const kept = centre.steps.filter((s) => {
        const l = lower.get(s)
        return l !== undefined && upper.has(s) && !(log.x && !(s > 0)) && !(log.y && !(l > 0))
      })
      const at = paths.indexOf(b.path)
      const colour = `tab${family.runs === true || !compared ? (at < 0 ? k : at) : i}`
      return bandMark({
        x: kept,
        lower: kept.map((s) => lower.get(s) ?? Number.NaN),
        upper: kept.map((s) => upper.get(s) ?? Number.NaN),
        colour,
        opacity: 0.18,
      })
    }),
  )
  const xr = extent(drawn.flatMap((l) => l.x))
  const over: Mark[] = []
  const truth = family.truth
  if (truth !== undefined) {
    const key = truth.label ?? 'truth'
    if (truth.value !== undefined)
      over.push(ruleMark({ y: truth.value, key, colour: 'fg', width: 1.5, dash: 'dashed' }))
    else if (truth.path !== undefined && runs[0] !== undefined)
      over.push(
        lineMark({
          ...usable(metricSeries(runs[0].run, truth.path), log),
          key,
          colour: 'fg',
          width: 1.5,
          dash: 'dashed',
        }),
      )
  }
  over.push(...slopeMarks(family.slopes, drawn.find((l) => l.keyed) ?? drawn[0], xr))
  for (const e of family.events ?? []) {
    const key = e.label ?? leaf(e.path)
    const fired = runs[0] === undefined ? [] : firedSteps(runs[0].run, e.path)
    for (const s of fired) over.push(ruleMark({ x: s, key, colour: 'danger', width: 1.2, dash: 'dashed' }))
  }
  const marker = log.x && !(view.t > 0) ? [] : [ruleMark({ x: view.t, colour: 'muted', width: 1, dash: 'solid' })]
  return plotSpec([...bands, ...lines, ...over, ...marker], {
    mode: view.mode,
    figure: view.figure,
    x: { label: 'step', ...(log.x ? { scale: 'log' as const } : {}) },
    y: {
      ...(log.y ? { scale: 'log' as const } : {}),
      ...(family.yLimits === undefined ? {} : { limits: [...family.yLimits] as [number, number] }),
    },
    legend: true,
  })
}

/**
 * The step a click at `x` on a curves panel seeks: the nearest step any of its paths recorded.
 *
 * @param runs - The labelled tapes.
 * @param paths - The scalar paths.
 * @returns The step for a clicked x (undefined when nothing is recorded).
 */
export function curvesSeek(runs: readonly LabelledRun[], paths: readonly string[]): (x: number) => number | undefined {
  const steps = [...new Set(runs.flatMap((r) => recordedSteps(r.run, paths)))].sort((a, b) => a - b)
  return (x) => nearestStep(steps, x)
}

type SweepPanel = Extract<Panel, { kind: 'sweep' }>

// The trials of a sweep as drawn: on log axes only the positive.
function trialsOf(run: Run, panel: SweepPanel): { steps: number[]; x: number[]; y: number[] } {
  const log = logAxes(panel.log)
  const all = sweepTrials(run, panel.path, panel.over)
  const keep = all.steps.flatMap((_, k) =>
    (!log.x || (all.x[k] ?? 0) > 0) && (!log.y || (all.y[k] ?? 0) > 0) ? [k] : [],
  )
  return {
    steps: keep.map((k) => all.steps[k] ?? 0),
    x: keep.map((k) => all.x[k] ?? 0),
    y: keep.map((k) => all.y[k] ?? 0),
  }
}

/**
 * The figure of a sweep panel at a step: the trials so far as points (one colour per variant), the later ones faint,
 * the viewed one ringed, with the truth and reference slopes; or, with `intervals`, the interval strip (a trial per
 * row, its interval a bar and its estimate a dot, the misses red, the later trials faint, the truth dashed).
 *
 * @param runs - The labelled tapes.
 * @param panel - The sweep panel.
 * @param view - The viewed step, the colour mode and the figure.
 * @returns The figure spec.
 */
export function sweepSpec(runs: readonly LabelledRun[], panel: SweepPanel, view: ChannelView): FigureSpec {
  const { t } = view
  if (panel.intervals !== undefined) {
    const run = runs[0]?.run ?? { schema: 'omai.run/1' as const, events: [] }
    const centre = sweepTrials(run, panel.path, panel.over)
    const lower = sweepTrials(run, panel.intervals.lower, panel.over).y
    const upper = sweepTrials(run, panel.intervals.upper, panel.over).y
    const truth =
      panel.truth?.value ?? (panel.truth?.path === undefined ? undefined : sweepTrials(run, panel.truth.path).y)
    return intervalStripSpec(
      { steps: centre.steps, centre: centre.y, lower, upper, ...(truth === undefined ? {} : { truth }), t },
      view,
      leaf(panel.path),
    )
  }
  const log = logAxes(panel.log)
  const compared = runs.length > 1
  const trials = runs.map((r) => trialsOf(r.run, panel))
  const marks: Mark[] = trials.flatMap((trial, i) => {
    const colour = `tab${i}`
    const key = compared ? (runs[i]?.label ?? `${i}`) : leaf(panel.path)
    const past = trial.steps.flatMap((s, k) => (s <= t ? [k] : []))
    const ahead = trial.steps.flatMap((s, k) => (s > t ? [k] : []))
    const at = (ks: readonly number[]): { x: number[]; y: number[] } => ({
      x: ks.map((k) => trial.x[k] ?? 0),
      y: ks.map((k) => trial.y[k] ?? 0),
    })
    const last = past.at(-1)
    return [
      ...(past.length === 0 ? [] : [pointMark({ ...at(past), key, colour, size: 7 })]),
      ...(ahead.length === 0 ? [] : [pointMark({ ...at(ahead), colour, size: 6, opacity: 0.2 })]),
      ...(last === undefined ? [] : [pointMark({ ...at([last]), colour, size: 16, hollow: true, outline: false })]),
    ]
  })
  const xr = extent(trials.flatMap((trial) => trial.x))
  const extra: Mark[] = [
    ...(panel.truth?.value === undefined
      ? []
      : [
          ruleMark({
            y: panel.truth.value,
            key: panel.truth.label ?? 'truth',
            colour: 'fg',
            width: 1.5,
            dash: 'dashed',
          }),
        ]),
    ...slopeMarks(panel.slopes, { x: trials.flatMap((trial) => trial.x), y: trials.flatMap((trial) => trial.y) }, xr),
  ]
  return plotSpec([...marks, ...extra], {
    mode: view.mode,
    figure: view.figure,
    x: {
      label: panel.over === undefined ? 'trial (step)' : leaf(panel.over),
      ...(log.x ? { scale: 'log' as const } : {}),
    },
    y: { label: leaf(panel.path), ...(log.y ? { scale: 'log' as const } : {}) },
    legend: compared || extra.length > 0,
  })
}

/**
 * The step a click at `x` on a sweep seeks: the trial nearest along x (an interval strip seeks nowhere, its rows are
 * trials, not positions).
 *
 * @param runs - The labelled tapes.
 * @param panel - The sweep panel.
 * @returns The step for a clicked x.
 */
export function sweepSeek(runs: readonly LabelledRun[], panel: SweepPanel): (x: number) => number | undefined {
  if (panel.intervals !== undefined) return () => undefined
  const trials = runs.map((r) => trialsOf(r.run, panel))
  const steps = trials.flatMap((trial) => trial.steps)
  const xs = trials.flatMap((trial) => trial.x)
  return (x) => nearestStep(steps, x, xs)
}

/** The trials of an interval strip: their steps, estimates and bounds, the truth (one, or one per trial), the step. */
export interface IntervalTrials {
  readonly steps: readonly number[]
  readonly centre: readonly number[]
  readonly lower: readonly number[]
  readonly upper: readonly number[]
  readonly truth?: number | readonly number[]
  readonly t: number
}

/**
 * The interval strip as a figure spec: trial k is row k (the first at the top), its interval a bar and its estimate a
 * dot, the truth a dashed rule (or a diamond per trial); bars that miss the truth are red and trials after the viewed
 * step faint. The covered and the missed are counted in their legend entries.
 *
 * @param input - The trials and the viewed step.
 * @param view - The colour mode and the figure (its step is the input's).
 * @param label - The x axis's label (default `estimate`).
 * @returns The figure spec.
 */
export function intervalStripSpec(input: IntervalTrials, view: Omit<ChannelView, 't'>, label = 'estimate'): FigureSpec {
  const n = input.steps.length
  const rows = input.steps.map((_, k) => k)
  const truthAt = (k: number): number | undefined => (typeof input.truth === 'number' ? input.truth : input.truth?.[k])
  const missed = (k: number): boolean => {
    const v = truthAt(k)
    return v !== undefined && ((input.lower[k] ?? 0) > v || (input.upper[k] ?? 0) < v)
  }
  const seen = (k: number): boolean => (input.steps[k] ?? 0) <= input.t
  // A bar per row as one line broken between rows.
  const bars = (ks: readonly number[], colour: string, opacity: number, key?: string): LineMark =>
    lineMark({
      x: ks.flatMap((k) => [input.lower[k] ?? 0, input.upper[k] ?? 0, Number.NaN]),
      y: ks.flatMap((k) => [k, k, Number.NaN]),
      colour,
      width: 2.5,
      opacity,
      ...(key === undefined ? {} : { key }),
    })
  const covered = rows.filter((k) => seen(k) && !missed(k))
  const misses = rows.filter((k) => seen(k) && missed(k))
  const ahead = rows.filter((k) => !seen(k))
  const truths = rows.flatMap((k) => {
    const v = truthAt(k)
    return v === undefined ? [] : [[v, k] as const]
  })
  const shown = rows.filter(seen)
  const marks: Mark[] = [
    bars(covered, 'tab0', 0.9, `covered ${covered.length}`),
    bars(misses, 'tab3', 0.95, `missed ${misses.length}`),
    bars(ahead, 'tab0', 0.2),
    ...(typeof input.truth === 'number'
      ? [ruleMark({ x: input.truth, key: 'truth', colour: 'fg', width: 1.5, dash: 'dashed' })]
      : truths.length > 0
        ? [
            pointMark({
              x: truths.map((p) => p[0]),
              y: truths.map((p) => p[1]),
              key: 'truth',
              colour: 'tab1',
              shape: 'diamond',
              size: 7,
              outline: false,
            }),
          ]
        : []),
    pointMark({ x: shown.map((k) => input.centre[k] ?? 0), y: shown, colour: 'tab0', size: 4, outline: false }),
  ]
  return plotSpec(marks, {
    mode: view.mode,
    figure: view.figure,
    x: { label },
    y: { label: 'trial', inverse: true, limits: [-1, Math.max(n, 1)] },
    legend: true,
  })
}

type SeriesPanel = Extract<Panel, { kind: 'series' }>

/**
 * The figure of a series panel at a step: each followed element of a tensor path a line against the step (or a scalar
 * path's value), a muted rule at the viewed step's position; a legend for eight lines or fewer.
 *
 * @param run - The tape.
 * @param panel - The series panel.
 * @param view - The viewed step, the colour mode and the figure.
 * @returns The figure spec.
 */
export function seriesSpec(run: Run, panel: SeriesPanel, view: ChannelView): FigureSpec {
  const curves = parameterCurves(run, panel.path, {
    max: panel.max ?? 32,
    ...(panel.x === undefined ? {} : { x: panel.x }),
    ...(panel.names === undefined ? {} : { names: panel.names }),
  })
  const { steps, xs } = stepPositions(run, panel.path, panel.x)
  const i = steps.findIndex((s) => s >= view.t)
  const xAt = xs[i < 0 ? xs.length - 1 : i] ?? view.t
  const marks: Mark[] = [
    ...curves.map((c, k) =>
      lineMark({
        x: c.x,
        y: c.y,
        key: c.name,
        colour: `tab${k % 10}`,
        ...(c.width === undefined ? {} : { width: c.width }),
        ...(c.opacity === undefined ? {} : { opacity: c.opacity }),
      }),
    ),
    ...(Number.isFinite(xAt) ? [ruleMark({ x: xAt, colour: 'muted', width: 1, dash: 'solid' })] : []),
  ]
  return plotSpec(marks, {
    mode: view.mode,
    figure: view.figure,
    x: { label: panel.x === undefined ? 'step' : leaf(panel.x) },
    legend: curves.length <= 8,
  })
}

/**
 * The step a click at `x` on a series panel seeks: the nearest recorded step, by its position along x.
 *
 * @param run - The tape.
 * @param panel - The series panel.
 * @returns The step for a clicked x.
 */
export function seriesSeek(run: Run, panel: SeriesPanel): (x: number) => number | undefined {
  const { steps, xs } = stepPositions(run, panel.path, panel.x)
  return (x) => nearestStep(steps, x, panel.x === undefined ? undefined : xs)
}

type TrajectoryPanel = Extract<Panel, { kind: 'trajectory' }>

/** A surface probed for a trajectory panel: values on a grid, with the grid's x and y. */
export interface ProbedSurface {
  readonly x?: readonly number[]
  readonly y?: readonly number[]
  readonly values?: readonly (readonly number[])[]
}

/**
 * The figure of a trajectory panel at a step: two elements of each tensor path as a path in the plane up to the step
 * (or its last `trail` points), a dot at each current point, the 1σ ellipse of a covariance path at the first, over the
 * contours of a probed surface.
 *
 * @param run - The tape.
 * @param panel - The trajectory panel.
 * @param view - The viewed step, the colour mode and the figure.
 * @param surface - The probed surface at the step, if the panel asks for one.
 * @returns The figure spec.
 */
export function trajectorySpec(
  run: Run,
  panel: TrajectoryPanel,
  view: ChannelView,
  surface?: ProbedSurface,
): FigureSpec {
  const [i, j] = panel.dims ?? [0, 1]
  const marks: Mark[] = []
  const values = surface?.values
  if (values !== undefined && values.length > 0) {
    const width = values[0]?.length ?? 0
    marks.push(
      contourMark({
        x: extent(surface?.x ?? []) ?? [0, Math.max(1, width - 1)],
        y: extent(surface?.y ?? []) ?? [0, Math.max(1, values.length - 1)],
        values: values.map((row) => [...row]),
        opacity: 0.6,
      }),
    )
  }
  const heads: { x: number; y: number; k: number }[] = []
  panel.paths.forEach((path, k) => {
    const events = fullTensors(run, path).filter((e) => e.step <= view.t)
    const trail = panel.trail === undefined ? events : events.slice(-panel.trail)
    const x = trail.map((e) => e.values?.[i] ?? Number.NaN)
    const y = trail.map((e) => e.values?.[j] ?? Number.NaN)
    if (x.length === 0) return
    const colour = `tab${k % 10}`
    marks.push(
      panel.points === true
        ? pointMark({ x, y, key: leaf(path), colour, opacity: 0.6, size: 5 })
        : lineMark({ x, y, key: leaf(path), colour, width: 1.5, opacity: 0.9 }),
    )
    heads.push({ x: x.at(-1) ?? Number.NaN, y: y.at(-1) ?? Number.NaN, k })
  })
  for (const h of heads) marks.push(pointMark({ x: [h.x], y: [h.y], colour: `tab${h.k % 10}`, size: 12 }))
  const first = heads[0]
  if (panel.ellipse !== undefined && first !== undefined) {
    const cov = tensorAt(run, panel.ellipse, view.t)
    const d = cov?.shape[0] ?? 0
    if (cov?.values !== undefined && d > Math.max(i, j)) {
      const sigma = [
        [cov.values[i * d + i] ?? 0, cov.values[i * d + j] ?? 0],
        [cov.values[j * d + i] ?? 0, cov.values[j * d + j] ?? 0],
      ]
      const flat = toFlat(covarianceEllipse([first.x, first.y], sigma, { nStd: 1, points: 72 }).points)
      const xs = flat.filter((_, k) => k % 2 === 0)
      const ys = flat.filter((_, k) => k % 2 === 1)
      marks.push(
        lineMark({ x: [...xs, xs[0] ?? 0], y: [...ys, ys[0] ?? 0], colour: 'muted', width: 1, dash: 'dashed' }),
      )
    }
  }
  return plotSpec(marks, { mode: view.mode, figure: view.figure, legend: panel.paths.length > 1 })
}

type TensorPanel = Extract<Panel, { kind: 'tensor' }>

/**
 * The figure of a tensor panel at a step: the tensor's values as cells (a vector one row, a matrix as it is, a deeper
 * tensor by its last axis), row 0 at the top. Unmarked, the cells are written in when there are 36 or fewer; with
 * labels or marks (the panel's own, and `probed`, those its marks probe gave at the step), labelled cells with the
 * marks over them. Undefined while nothing is recorded.
 *
 * @param run - The tape.
 * @param panel - The tensor panel.
 * @param view - The viewed step, the colour mode and the figure.
 * @param probed - The marks probed at the step (default none).
 * @returns The figure spec, or undefined.
 */
export function tensorSpec(
  run: Run,
  panel: TensorPanel,
  view: ChannelView,
  probed: readonly MatrixMark[] = [],
): FigureSpec | undefined {
  const at = tensorAt(run, panel.path, view.t)
  if (at?.values === undefined) return undefined
  const values = at.values
  const width = at.shape.length >= 2 ? (at.shape[at.shape.length - 1] ?? 1) : values.length
  const rows = Math.max(1, Math.ceil(values.length / width))
  const z = toFlat(arange(rows)).map((r) => values.slice(r * width, (r + 1) * width))
  if (tensorMarked(panel))
    return matrixMarksSpec(z, {
      mode: view.mode,
      figure: view.figure,
      marks: [...(panel.marks ?? []), ...probed],
      ...(panel.rowLabels === undefined ? {} : { rowLabels: panel.rowLabels }),
      ...(panel.colLabels === undefined ? {} : { colLabels: panel.colLabels }),
    })
  const names = (n: number): string[] => toFlat(arange(n)).map(String)
  return plotSpec(
    [cellMark(z, { labels: values.length <= 36 })],
    { mode: view.mode, figure: view.figure, tooltip: 'item' },
    {
      x: { ...axisScale({ scale: 'category' }), domain: names(width) } as PositionScale,
      y: { ...axisScale({ scale: 'category', inverse: true }), domain: names(rows) } as PositionScale,
      colour: { kind: 'sequential' },
    },
  )
}

/**
 * Whether a tensor panel draws labelled cells with marks: it names its rows or columns, or gives or probes marks.
 *
 * @param panel - The tensor panel.
 * @returns Whether it is marked.
 */
export function tensorMarked(panel: TensorPanel): boolean {
  return (
    panel.rowLabels !== undefined ||
    panel.colLabels !== undefined ||
    panel.marks !== undefined ||
    panel.marksPath !== undefined
  )
}
