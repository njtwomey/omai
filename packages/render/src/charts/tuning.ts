/**
 * Figures of a hyperparameter study, after Optuna's visualisations: the optimisation history with the running best,
 * parameter importances, slice plots of the objective against each parameter, a contour plot of a Gaussian-process
 * surrogate over two parameters, and the intermediate values of every trial with pruned trials greyed.
 */

import type { EChartsOption } from 'echarts'
import { maxOf } from 'omai-engine/base'
import {
  contourData,
  intermediateValues,
  optimisationHistory,
  type ParamImportances,
  type Study,
  sliceData,
  parallelCoordinates as studyAxes,
} from 'omai-engine/tune'
import type { Range } from '../figure/aspect.ts'
import { type Figure, figure as makeFigure } from '../figure/figure.ts'
import { extentOf } from '../figure/limits.ts'
import { specToECharts } from '../spec/echarts.ts'
import { axisScale, plotChart } from '../spec/plot.ts'
import {
  barMark,
  contourMark,
  fieldMark,
  figureSpec,
  lineMark,
  pointMark,
  type ScaleSpec,
  textMark,
} from '../spec/spec.ts'
import { formatNumber, formatPercent } from '../theme/format.ts'
import type { ColourMode } from '../theme/tokens.ts'
import { defaultMode } from '../theme/tokens.ts'
import { deferModes, isModeless } from './_mode.ts'
import { lines } from './lines.ts'
import type { AxisSpec, Layer, PlotOptions } from './plot.ts'
import { points } from './points.ts'

/** Options shared by the study charts. */
export interface StudyChartOptions {
  readonly mode?: ColourMode
  readonly figure?: Figure
  readonly title?: string
  /** Which objective of a multi-objective study (default 0). */
  readonly objective?: number
  /** The objective's name on the axes (default the study's metric name, else `objective`). */
  readonly label?: string
  /** A log-scaled objective axis (default false). */
  readonly log?: boolean
}

const objectiveLabel = (study: Study, options: StudyChartOptions): string =>
  options.label ?? study.metricNames?.[options.objective ?? 0] ?? 'objective'

/**
 * The optimisation history of a study as layers: each complete trial's value as a point, and the best value so far as a
 * step line (Optuna's `plot_optimization_history`).
 *
 * @param study - The study.
 * @param options - Objective and colour mode.
 * @returns The layers: the trials, then the running best.
 * @index function Optimisation history of a study.
 * @example
 * ```ts
 * import { createStudy } from 'omai-engine/tune'
 * import { real } from 'omai-engine/space'
 * import { historyLayers } from 'omai-render/charts'
 * const trial = (number: number, value: number) => ({ number, params: value, state: 'complete', values: [value], intermediate: [], source: 'x' }) as const
 * historyLayers(createStudy(real(0, 9), { trials: [trial(0, 3), trial(1, 5), trial(2, 1)] })).length // => 2
 * ```
 */
export function historyLayers(study: Study, options: Pick<StudyChartOptions, 'objective' | 'mode'> = {}): Layer[] {
  if (isModeless(options)) return deferModes((mode) => historyLayers(study, { ...options, mode }))
  const mode = options.mode ?? defaultMode
  const h = optimisationHistory(study, options.objective)
  const done = h.number.flatMap((n, i) => (Number.isNaN(h.value[i] ?? Number.NaN) ? [] : [[n, h.value[i] as number]]))
  const best = h.number.flatMap((n, i) => (Number.isNaN(h.best[i] ?? Number.NaN) ? [] : [[n, h.best[i] as number]]))
  return [
    points([{ x: done.map((p) => p[0] ?? 0), y: done.map((p) => p[1] ?? 0), name: 'trial', size: 6, opacity: 0.75 }], {
      mode,
    }),
    lines([{ x: best.map((p) => p[0] ?? 0), y: best.map((p) => p[1] ?? 0), name: 'best so far', step: 'end' }], {
      mode,
      colourOffset: 3,
    }),
  ]
}

/**
 * A study's optimisation history: trial values against trial number with the running best (see
 * {@link historyLayers}).
 *
 * @param study - The study.
 * @param options - Figure, title, objective, label and log axis.
 * @returns The ECharts option.
 * @index function Objective per trial of a hyperparameter study: `historyChart(study)`.
 * @example
 * ```ts
 * import { createStudy } from 'omai-engine/tune'
 * import { real } from 'omai-engine/space'
 * import { historyChart } from 'omai-render/charts'
 * const trial = (number: number, value: number) => ({ number, params: value, state: 'complete', values: [value], intermediate: [], source: 'x' }) as const
 * historyChart(createStudy(real(0, 9), { trials: [trial(0, 3), trial(1, 1)] })).series.length // => 2
 * ```
 */
export function historyChart(study: Study, options: StudyChartOptions = {}): EChartsOption {
  // Drawn through the figure spec: the trials as points, the running best as a step line.
  const h = optimisationHistory(study, options.objective)
  const done = h.number.flatMap((_n, i) => (Number.isNaN(h.value[i] ?? Number.NaN) ? [] : [i]))
  const best = h.number.flatMap((_n, i) => (Number.isNaN(h.best[i] ?? Number.NaN) ? [] : [i]))
  return plotChart(
    [
      pointMark({
        x: done.map((i) => h.number[i] ?? 0),
        y: done.map((i) => h.value[i] ?? 0),
        key: 'trial',
        size: 6,
        opacity: 0.75,
      }),
      lineMark({
        x: best.map((i) => h.number[i] ?? 0),
        y: best.map((i) => h.best[i] ?? 0),
        key: 'best so far',
        step: 'end',
        colour: 'tab3',
      }),
    ],
    {
      ...plotFrame(options),
      x: { label: 'trial' },
      y: { label: objectiveLabel(study, options), ...(options.log === true ? { scale: 'log' as const } : {}) },
      legend: true,
    },
  )
}

// The figure, mode and title of a study chart, as plot options.
function plotFrame(options: Pick<StudyChartOptions, 'mode' | 'figure' | 'title'>): PlotOptions {
  return {
    ...(options.mode === undefined ? {} : { mode: options.mode }),
    ...(options.figure === undefined ? {} : { figure: options.figure }),
    ...(options.title === undefined ? {} : { title: options.title }),
  }
}

/**
 * Parameter importances as horizontal bars, the most important at the top, each labelled with its share (Optuna's
 * `plot_param_importances`; the importances come from `correlationImportance` or `permutationImportance` in
 * omai-engine's `tune`).
 *
 * @param importances - Importance by parameter.
 * @param options - Figure, title, colour mode and how many parameters to show (default all).
 * @returns The ECharts option.
 * @index function Hyperparameter-importance bars of a study.
 * @example
 * ```ts
 * import { importanceChart } from 'omai-render/charts'
 * importanceChart({ lr: 0.7, depth: 0.2, dropout: 0.1 }).yAxis[0].data // => ['dropout', 'depth', 'lr']
 * ```
 */
export function importanceChart(
  importances: ParamImportances,
  options: Pick<StudyChartOptions, 'mode' | 'figure' | 'title'> & { readonly top?: number } = {},
): EChartsOption {
  const ranked = Object.entries(importances)
    .sort((a, b) => b[1] - a[1])
    .slice(0, options.top ?? Number.POSITIVE_INFINITY)
    .reverse()
  const names = ranked.map(([name]) => name)
  const shares = ranked.map(([, v]) => v)
  // Drawn through the figure spec: horizontal bars, the most important at the top, each share written at its end.
  return plotChart(
    [
      barMark({ at: names, value: shares, key: 'importance', horizontal: true }),
      textMark({ x: shares, y: names, text: shares.map((v) => formatPercent(v, 0)), anchor: 'start', offset: [4, 0] }),
    ],
    {
      ...plotFrame(options),
      x: { label: 'importance', limits: [0, Math.max(0.05, maxOf(shares)) * 1.18], format: 'percent' },
      y: { scale: 'category' },
      legend: false,
    },
  )
}

/** The axis of a parameter: log for log-scaled parameters, option names for choices. */
function parameterAxis(study: Study, path: string): AxisSpec {
  const axis = studyAxes(study).axes.find((a) => a.path === path)
  if (axis?.labels !== undefined) {
    const labels = axis.labels
    return {
      label: path,
      limits: [-0.5, labels.length - 0.5],
      format: (v) => (Number.isInteger(v) ? (labels[v] ?? '') : ''),
    }
  }
  return { label: path, ...(axis?.log === true ? { scale: 'log' as const, limits: axis.range } : {}) }
}

/**
 * Slice plots of a study (Optuna's `plot_slice`): for each parameter, the complete trials' objective values against the
 * parameter's value, coloured by trial number (later trials yellower), the objective axis shared across the panels.
 * Log-scaled parameters get log axes; choices show their option names.
 *
 * @param study - The study.
 * @param options - Figure, title, objective, label, log axis and which parameters (default all).
 * @returns The ECharts option, one panel per parameter.
 * @index function Slice plots of a study's trials.
 * @example
 * ```ts
 * import { createStudy } from 'omai-engine/tune'
 * import { dict, real } from 'omai-engine/space'
 * import { sliceChart } from 'omai-render/charts'
 * const t = (number: number, a: number, b: number) => ({ number, params: { a, b }, state: 'complete', values: [a + b], intermediate: [], source: 'x' }) as const
 * sliceChart(createStudy(dict({ a: real(0, 1), b: real(0, 1) }), { trials: [t(0, 0.1, 0.5), t(1, 0.7, 0.2)] })).grid.length // => 2
 * ```
 */
export function sliceChart(
  study: Study,
  options: StudyChartOptions & { readonly params?: readonly string[] } = {},
): EChartsOption {
  const mode = options.mode ?? options.figure?.mode ?? defaultMode
  const fig = options.figure ?? makeFigure({ mode, aspect: 2.6 })
  const slices = sliceData(study, options.objective).filter(
    (s) => options.params === undefined || options.params.includes(s.path),
  )
  // Drawn through the figure spec: a panel per parameter, each with its own x scale, all sharing the objective's scale
  // and the trial-number colour scale (no colour bar: later trials are yellower).
  const scales: Record<string, ScaleSpec> = {
    y: {
      ...axisScale({
        label: objectiveLabel(study, options),
        ...(options.log === true ? { scale: 'log' as const } : { limits: { kind: 'auto' as const, pad: 0.06 } }),
      }),
    },
    colour: { kind: 'sequential', ramp: 'viridis', bar: 'none' },
  }
  slices.forEach((s, i) => {
    scales[`x${i}`] = axisScale({ ...parameterAxis(study, s.path), splitLine: false })
  })
  return specToECharts(
    figureSpec({
      figure: { ...fig, mode },
      ...(options.title === undefined ? {} : { title: options.title }),
      cols: Math.max(1, slices.length),
      wspace: 28,
      scales,
      panels: slices.map((s, i) => ({
        id: `r0c${i}`,
        col: i,
        x: `x${i}`,
        marks: [pointMark({ x: s.x, y: s.y, values: s.numbers, size: 6, opacity: 0.85 })],
      })),
      legend: false,
      interaction: { tooltip: false },
    }),
  )
}

/**
 * A contour plot of a study over two parameters (Optuna's `plot_contour`): the objective predicted by a
 * Gaussian-process surrogate (`contourData` in omai-engine's `tune`) as a smooth field with contour lines, and the
 * trials on top.
 * Log-scaled parameters are drawn on log-10 axes (ticks show the parameter's own values).
 *
 * @param study - The study.
 * @param xPath - The parameter across.
 * @param yPath - The parameter up.
 * @param options - Figure, title, objective, label, the surrogate's grid size (default 24) and contour levels (default 8).
 * @returns The ECharts option.
 * @throws OmaiError with code `value` for unknown parameters or fewer than two trials with both.
 * @index function Contour of a study's objective over two parameters.
 * @example
 * ```ts
 * import { createStudy } from 'omai-engine/tune'
 * import { dict, real } from 'omai-engine/space'
 * import { contourChart } from 'omai-render/charts'
 * const trials = [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]].map(([a = 0, b = 0], number) => ({ number, params: { a, b }, state: 'complete', values: [a + b], intermediate: [], source: 'x' }) as const)
 * contourChart(createStudy(dict({ a: real(0, 1), b: real(0, 1) }), { trials }), 'a', 'b', { gridSize: 5 }).series.at(-1).type // => 'scatter'
 * ```
 */
export function contourChart(
  study: Study,
  xPath: string,
  yPath: string,
  options: StudyChartOptions & { readonly gridSize?: number; readonly levels?: number } = {},
): EChartsOption {
  const mode = options.mode ?? options.figure?.mode ?? defaultMode
  const c = contourData(study, xPath, yPath, {
    gridSize: options.gridSize ?? 24,
    ...(options.objective === undefined ? {} : { objective: options.objective }),
  })
  const tx = (v: number): number => (c.x.log ? Math.log10(v) : v)
  const ty = (v: number): number => (c.y.log ? Math.log10(v) : v)
  const power = (v: number): string => formatNumber(10 ** v, { digits: 2 })
  const xs = c.x.ticks.map(tx)
  const ys = c.y.ticks.map(ty)
  const grid = c.z.map((row) => [...row])
  const xr = extentOf(xs) ?? [0, 1]
  const yr = extentOf(ys) ?? [0, 1]
  const axis = (path: string, log: boolean, r: Range): AxisSpec => {
    if (log) return { label: path, limits: r, format: power }
    const spec = parameterAxis(study, path)
    return { ...spec, limits: spec.limits ?? r }
  }
  // Drawn through the figure spec: the surrogate as a field with its colour bar, contour lines over it, the trials on top.
  return plotChart(
    [
      fieldMark({ x: xr, y: yr, values: grid }),
      contourMark({ x: xr, y: yr, values: grid, levels: options.levels ?? 8, colour: 'fg', opacity: 0.35, width: 0.8 }),
      pointMark({
        x: c.points.map((p) => tx(p.x)),
        y: c.points.map((p) => ty(p.y)),
        colour: 'fg',
        size: 5,
        opacity: 0.85,
      }),
    ],
    {
      ...plotFrame(options),
      ...(options.mode === undefined ? { mode } : {}),
      x: axis(xPath, c.x.log, xr),
      y: axis(yPath, c.y.log, yr),
      legend: false,
      tooltip: false,
    },
    { colour: { kind: 'sequential', label: objectiveLabel(study, options) } },
  )
}

/**
 * The intermediate values every trial reported (Optuna's `plot_intermediate_values`): one curve per trial against its
 * steps, complete trials coloured and pruned trials grey, ending where the pruner stopped them.
 *
 * @param study - The study.
 * @param options - Figure, title, label, log axis and the step axis's name (default `step`).
 * @returns The ECharts option.
 * @index function Intermediate values of every trial.
 * @example
 * ```ts
 * import { createStudy } from 'omai-engine/tune'
 * import { real } from 'omai-engine/space'
 * import { intermediateChart } from 'omai-render/charts'
 * const t = { number: 0, params: 0, state: 'pruned', values: [], intermediate: [{ step: 0, value: 2 }, { step: 1, value: 1.5 }], source: 'x' } as const
 * intermediateChart(createStudy(real(0, 1), { trials: [t] })).series[0].name // => 'pruned'
 * ```
 */
export function intermediateChart(
  study: Study,
  options: StudyChartOptions & { readonly step?: string } = {},
): EChartsOption {
  const curves = intermediateValues(study)
  // Drawn through the figure spec: one line per trial, pruned ones muted and complete ones blue, a legend entry each.
  const pruned = curves.filter((c) => c.state === 'pruned')
  const complete = curves.filter((c) => c.state !== 'pruned')
  return plotChart(
    [
      ...pruned.map((c) =>
        lineMark({ x: c.steps, y: c.values, key: 'pruned', colour: 'muted', width: 1, opacity: 0.55 }),
      ),
      ...complete.map((c) =>
        lineMark({ x: c.steps, y: c.values, key: 'complete', colour: 'tab0', width: 1.4, opacity: 0.85 }),
      ),
    ],
    {
      ...plotFrame(options),
      x: { label: options.step ?? 'step' },
      y: { label: objectiveLabel(study, options), ...(options.log === true ? { scale: 'log' as const } : {}) },
      legend: true,
      tooltip: false,
    },
  )
}
