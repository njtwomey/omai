/**
 * Bayesian optimisation with a cheap and an expensive version of the objective, as a steppable algorithm. The surrogate
 * is the autoregressive two-fidelity Gaussian process of `omai-engine/gp` (the expensive function is a multiple of the
 * cheap one plus a correction); each step chooses where to look by the expected improvement of the expensive function
 * on a grid, then whether to look there with the cheap function or the expensive one, by which removes more of the
 * expensive function's variance for its cost. Every state holds both posteriors on the grid, the acquisition, the next
 * point and fidelity, and the cost spent, so a player can show the cheap function being explored first and the
 * expensive one spent where it matters.
 */

import { argmaxOf, argminOf, OmaiError } from '../base/index.ts'
import { multiFidelityGp } from '../gp/index.ts'
import { foldIn, type Key, scrambledSobol, uniform } from '../random/index.ts'
import { add, asTensor, div, maximum, mul, sub, toArray, toFlat, type Value, zeros } from '../tensor/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tallyOf,
} from '../trace/index.ts'
import { checkBox, DEFAULT_POINTS, defaultSide, regularGrid, sobolCandidates } from './_grid.ts'
import { expectedImprovement } from './bayesian.ts'
import type { SearchBox } from './bayesian-loop.ts'

const WHO = 'multiFidelityBayesianOptimisationAlgorithm'

/** The two versions of the objective. */
export type Fidelity = 'low' | 'high'

/** Options of {@link multiFidelityBayesianOptimisationAlgorithm}. */
export interface MultiFidelityBayesianOptimisationOptions {
  /** What one evaluation costs at the cheap and at the expensive fidelity (default `[1, 10]`). */
  readonly costs?: readonly [number, number]
  /**
   * The initial design: scrambled Sobol' points of the box, evaluated cheaply, and the first of them also expensively
   * (default `3 (d + 1)` cheap and `d + 2` expensive; at least 2 of each, and no more expensive than cheap).
   */
  readonly init?: { readonly low?: number; readonly high?: number }
  /**
   * The cost the run may spend. It ends, `completed`, when the next evaluation would pass it; without a budget it runs
   * until its step budget is spent.
   */
  readonly budget?: number
  /** Points per side of the regular grid the posterior and the acquisition are given on (default as {@link bayesianOptimisationAlgorithm}). */
  readonly grid?: number
  /** The margin of expected improvement (default 0). */
  readonly xi?: number
  /** The noise variance of both functions, in the units of the objective (default 1e-6: nearly deterministic). */
  readonly noise?: number
  /** Extra optimiser starts of each hyperparameter fit (default 0). */
  readonly restarts?: number
  /** The most L-BFGS-B iterations of each hyperparameter fit (default 100). */
  readonly maxIterations?: number
}

/** A state of {@link multiFidelityBayesianOptimisationAlgorithm}. */
export interface MultiFidelityBayesianOptimisationState {
  /** Evaluations taken after the initial design. */
  readonly t: number
  /** The points evaluated cheaply, and their values (NaN where the cheap function gave none). */
  readonly lowX: readonly (readonly number[])[]
  readonly lowY: readonly number[]
  /** The points evaluated expensively, and their values. */
  readonly highX: readonly (readonly number[])[]
  readonly highY: readonly number[]
  /** The grid the posteriors and the acquisition are given on (the same array in every state). */
  readonly grid: readonly (readonly number[])[]
  /** The posterior mean and standard deviation of the expensive function on the grid. */
  readonly mean: readonly number[]
  readonly sd: readonly number[]
  /** The posterior mean and standard deviation of the cheap function on the grid. */
  readonly lowMean: readonly number[]
  readonly lowSd: readonly number[]
  /** The expected improvement of the expensive function on the grid. */
  readonly acquisition: readonly number[]
  /** Where to evaluate next, its index in the grid, and at which fidelity. */
  readonly next: readonly number[]
  readonly nextIndex: number
  readonly fidelity: Fidelity
  /** At `next`: the variance of the expensive function removed per unit cost by a cheap and by an expensive evaluation. */
  readonly gain: readonly [number, number]
  /** The smallest expensive value observed, and where (Infinity and empty before any). */
  readonly best: number
  readonly bestX: readonly number[]
  /** The cost spent so far. */
  readonly cost: number
  /** The fitted multiplier of the cheap function in the expensive one. */
  readonly rho: number
  /** Evaluations so far, at both fidelities. */
  readonly evaluations: number
  /** The last evaluation: its fidelity and value, and the points tried at this step (the cheap design at step 0). */
  readonly last: {
    readonly fidelity: Fidelity
    readonly value: number
    readonly points: readonly (readonly number[])[]
  }
  /** Evaluations by whether their value was a number. */
  readonly tally: CandidateTally
}

/** What {@link multiFidelityBayesianOptimisationAlgorithm} writes. */
export interface MultiFidelityBayesianOptimisationChannels {
  readonly best: RealSteps
  readonly value: RealSteps
  readonly cost: RealSteps
  readonly rho: RealSteps
  readonly fidelity: RealSteps
  readonly evaluations: RealSteps
  readonly mean: TensorSteps<'float64'>
  readonly sd: TensorSteps<'float64'>
  readonly lowMean: TensorSteps<'float64'>
  readonly lowSd: TensorSteps<'float64'>
  readonly acquisition: TensorSteps<'float64'>
  readonly point: TensorSteps<'float64'>
}

/**
 * The channels of {@link multiFidelityBayesianOptimisationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { multiFidelityBayesianOptimisationChannels } from 'omai-engine/tune'
 * Object.keys(multiFidelityBayesianOptimisationChannels).length // => 12
 * ```
 */
export const multiFidelityBayesianOptimisationChannels: ChannelTable<MultiFidelityBayesianOptimisationChannels> = {
  best: stepChannels.real('the smallest expensive value observed', 'lower'),
  value: stepChannels.real('the value of the last evaluation, at its own fidelity', 'lower'),
  cost: stepChannels.real('the cost spent so far'),
  rho: stepChannels.real('the fitted multiplier of the cheap function in the expensive one'),
  fidelity: stepChannels.real('the fidelity of the last evaluation: 0 cheap, 1 expensive'),
  evaluations: stepChannels.real('evaluations so far, at both fidelities'),
  mean: stepChannels.float64('the posterior mean of the expensive function on the grid', 'grid'),
  sd: stepChannels.float64('the posterior standard deviation of the expensive function on the grid', 'grid'),
  lowMean: stepChannels.float64('the posterior mean of the cheap function on the grid', 'grid'),
  lowSd: stepChannels.float64('the posterior standard deviation of the cheap function on the grid', 'grid'),
  acquisition: stepChannels.float64('the expected improvement of the expensive function on the grid', 'grid'),
  point: stepChannels.float64(
    'the points tried at this step, one in each row (the cheap design at step 0)',
    'points',
    'dimensions',
  ),
}

/**
 * Bayesian optimisation of a minimised objective over a box when a cheap version of it exists, as an `Algorithm`. The
 * initial state evaluates a nested design (cheap at every point, expensive at the first few); each state then fits the
 * autoregressive two-fidelity process `f_high = rho f_low + delta` ({@link multiFidelityGp}) to both sets of
 * evaluations, gives both posteriors on a regular grid, picks the grid point of the largest expected improvement of the
 * expensive function over the best expensive value, and the fidelity to look there with: the cheap one when
 * `(rho sd_low)^2 / cost_low` exceeds `sd_high^2 / cost_high`, that is when a cheap evaluation removes more of the
 * expensive function's variance per unit cost than an expensive one would. A step evaluates the point chosen, and
 * the cost of each evaluation is added to the cost spent. A value that is NaN is passed over: it is counted in `tally`,
 * the surrogate is fitted without it, and its grid point is not proposed again; until each fidelity has two values the
 * next point is drawn from the grid points not yet tried. Keys: the design comes from `foldIn(key, 0)` and its
 * evaluations from `foldIn(key, 1)`; step t evaluates with `foldIn(stepKey, 0)` and fits with `foldIn(stepKey, 1)`.
 *
 * @param objective - The objective, minimised: the point, the fidelity and a key (for a noisy objective).
 * @param box - The bounds of the search.
 * @param options - Costs, initial design, budget, grid, margin and the fitting of the surrogate.
 * @returns The algorithm.
 * @throws OmaiError with code `shape` or `value` for a malformed box, design, costs or grid, or an objective that
 *   returns an infinite value.
 * @concept bayesian-optimisation
 * @reference Kennedy and O'Hagan (2000); Huang, Allen, Notz and Miller (2006), Sequential kriging optimization using
 *   multiple-fidelity evaluations; Kandasamy et al. (2016), Gaussian process bandit optimisation with multi-fidelity
 *   evaluations.
 * @index algorithm Bayesian optimisation with a cheap and an expensive objective, the fidelity chosen by cost.
 * @example
 * ```ts
 * import { multiFidelityBayesianOptimisationAlgorithm } from 'omai-engine/tune'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // Forrester's function and its cheap version.
 * const fine = (v: number) => (6 * v - 2) ** 2 * Math.sin(12 * v - 4)
 * const objective = (x: readonly number[], fidelity: 'low' | 'high') => {
 *   const v = x[0] ?? 0
 *   return fidelity === 'high' ? fine(v) : 0.5 * fine(v) + 10 * (v - 0.5) - 5
 * }
 * const bo = multiFidelityBayesianOptimisationAlgorithm(objective, { lo: [0], hi: [1] }, { budget: 100, grid: 101 })
 * const { state } = runAlgorithm(bo, { maxSteps: 40, seed: 0 })
 * state.cost <= 100 // => true
 * state.best < -5 // => true
 * ```
 */
export function multiFidelityBayesianOptimisationAlgorithm(
  objective: (x: readonly number[], fidelity: Fidelity, key: Key) => number,
  box: SearchBox,
  options: MultiFidelityBayesianOptimisationOptions = {},
): Algorithm<MultiFidelityBayesianOptimisationState, keyof MultiFidelityBayesianOptimisationChannels> {
  checkBox(box, WHO)
  const refuse = (when: boolean, why: string): void => {
    if (when) throw new OmaiError('value', `${WHO}: ${why}`)
  }
  const d = box.lo.length
  const lo = asTensor(box.lo)
  const width = sub(asTensor(box.hi), lo)
  const costs = options.costs ?? [1, 10]
  refuse(
    !(costs[0] > 0 && costs[1] > 0 && Number.isFinite(costs[0]) && Number.isFinite(costs[1])),
    'costs are positive',
  )
  const nLow = options.init?.low ?? 3 * (d + 1)
  const nHigh = options.init?.high ?? d + 2
  refuse(
    !(Number.isInteger(nLow) && Number.isInteger(nHigh) && nHigh >= 2 && nLow >= nHigh),
    'the design needs at least 2 expensive points, and no more of them than cheap ones',
  )
  const budget = options.budget
  refuse(budget !== undefined && !(budget > 0), 'the budget is positive')
  const xi = options.xi ?? 0
  const noise = options.noise ?? 1e-6
  const given = options.grid
  const side = given ?? defaultSide(d, 100_000)
  const grid = side === undefined ? sobolCandidates(box, DEFAULT_POINTS) : regularGrid(box, side)
  const toUnit = (rows: readonly (readonly number[])[]): number[][] =>
    toArray(div(sub(asTensor(rows as number[][]), lo), width)) as number[][]
  const gridUnit = toUnit(grid)
  const widths = toFlat(width)
  const costOf = (f: Fidelity): number => (f === 'low' ? costs[0] : costs[1])

  const evaluate = (point: readonly number[], fidelity: Fidelity, key: Key): number => {
    const v = objective(point, fidelity, key)
    refuse(
      v === Number.POSITIVE_INFINITY || v === Number.NEGATIVE_INFINITY,
      `the ${fidelity} objective returned ${v} at [${point.join(', ')}]`,
    )
    return v
  }

  /** Whether a point is one of those already tried that gave no value. */
  const among = (lost: readonly (readonly number[])[], point: readonly number[]): boolean =>
    lost.some((p) => p.every((v, j) => Math.abs(v - (point[j] as number)) <= 1e-9 * (widths[j] ?? 1)))

  const known = (y: readonly number[]): number[] => [...y.keys()].filter((i) => !Number.isNaN(y[i]))

  /** The state after some evaluations: the surrogate fitted, both posteriors on the grid and the next evaluation. */
  const propose = (
    t: number,
    lowX: readonly (readonly number[])[],
    lowY: readonly number[],
    highX: readonly (readonly number[])[],
    highY: readonly number[],
    cost: number,
    last: MultiFidelityBayesianOptimisationState['last'],
    key: Key,
    rhoStart = 1,
  ): MultiFidelityBayesianOptimisationState => {
    const lowAt = known(lowY)
    const highAt = known(highY)
    const lost = [...lowX.filter((_, i) => Number.isNaN(lowY[i])), ...highX.filter((_, i) => Number.isNaN(highY[i]))]
    const bestIndex =
      highAt.length === 0 ? undefined : (highAt[argminOf(highAt.map((i) => highY[i] as number))] as number)
    const best = bestIndex === undefined ? Number.POSITIVE_INFINITY : (highY[bestIndex] as number)
    const common = {
      t,
      lowX,
      lowY,
      highX,
      highY,
      grid,
      best,
      bestX: bestIndex === undefined ? [] : (highX[bestIndex] as number[]),
      cost,
      last,
      evaluations: lowY.length + highY.length,
      tally: tallyOf([...lowY, ...highY]),
    }
    if (lowAt.length < 2 || highAt.length < 2) {
      // Nothing to fit yet: draw an untried grid point for the fidelity that lacks values.
      const tried = [...lowX, ...highX]
      const open = [...grid.keys()].filter((i) => !among(tried, grid[i] as number[]))
      const pool = open.length === 0 ? [...grid.keys()] : open
      const index = pool[Math.floor((toFlat(uniform(key, [1]))[0] ?? 0) * pool.length)] as number
      const none = toFlat(zeros([grid.length]))
      return {
        ...common,
        mean: none,
        sd: none,
        lowMean: none,
        lowSd: none,
        acquisition: none,
        next: grid[index] as number[],
        nextIndex: index,
        fidelity: lowAt.length < 2 ? 'low' : 'high',
        gain: [0, 0],
        rho: Number.NaN,
      }
    }
    const fitted = multiFidelityGp
      .with({
        low: { x: toUnit(lowAt.map((i) => lowX[i] as number[])), y: lowAt.map((i) => lowY[i] as number) },
        alpha: noise,
        rho: rhoStart,
        restarts: options.restarts ?? 0,
        maxIter: options.maxIterations ?? 100,
      })
      .fit(
        { x: toUnit(highAt.map((i) => highX[i] as number[])), y: highAt.map((i) => highY[i] as number) },
        { key: foldIn(key, 1) },
      )
    const high = fitted.predictWithStd(gridUnit)
    const cheap = fitted.predictLow(gridUnit)
    const mean = toFlat(high.mean)
    const sd = toFlat(high.std)
    // A posterior of exactly zero spread would make the improvement NaN.
    const floor = 1e-9 * (Math.max(...sd) || 1)
    const score = toFlat(expectedImprovement(asTensor(mean), maximum(high.std as Value, floor), best, xi))
    const spent = new Set(lost.length === 0 ? [] : [...grid.keys()].filter((i) => among(lost, grid[i] as number[])))
    const index = argmaxOf(score.map((v, i) => (spent.has(i) ? Number.NEGATIVE_INFINITY : v)))
    const lowSd = toFlat(cheap.std)
    const rho = fitted.rho
    const gain: [number, number] = [(rho * (lowSd[index] ?? 0)) ** 2 / costs[0], (sd[index] ?? 0) ** 2 / costs[1]]
    return {
      ...common,
      mean,
      sd,
      lowMean: toFlat(cheap.mean),
      lowSd,
      acquisition: score,
      next: grid[index] as number[],
      nextIndex: index,
      fidelity: gain[0] > gain[1] ? 'low' : 'high',
      gain,
      rho,
    }
  }

  const design = (key: Key): number[][] => toArray(add(lo, mul(scrambledSobol(key, nLow, d), width))) as number[][]

  return {
    name: 'multi-fidelity-bayesian-optimisation',
    config: {
      dimensions: d,
      costs: [...costs],
      budget: budget ?? null,
      grid: grid.length,
      xi,
      noise,
      init: [nLow, nHigh],
    },
    schema: channels({
      metrics: {
        best: { description: multiFidelityBayesianOptimisationChannels.best.description, direction: 'lower' },
        value: {
          description: multiFidelityBayesianOptimisationChannels.value.description,
          direction: 'lower',
          quantity: 'objective',
        },
        cost: { description: multiFidelityBayesianOptimisationChannels.cost.description, quantity: 'progress' },
        rho: { description: multiFidelityBayesianOptimisationChannels.rho.description },
        fidelity: { description: multiFidelityBayesianOptimisationChannels.fidelity.description },
        evaluations: {
          description: multiFidelityBayesianOptimisationChannels.evaluations.description,
          quantity: 'evaluations',
        },
      },
      tensors: {
        mean: {
          role: 'state',
          description: multiFidelityBayesianOptimisationChannels.mean.description,
          shape: [grid.length],
        },
        sd: {
          role: 'state',
          description: multiFidelityBayesianOptimisationChannels.sd.description,
          shape: [grid.length],
        },
        lowMean: {
          role: 'state',
          description: multiFidelityBayesianOptimisationChannels.lowMean.description,
          shape: [grid.length],
        },
        lowSd: {
          role: 'state',
          description: multiFidelityBayesianOptimisationChannels.lowSd.description,
          shape: [grid.length],
        },
        acquisition: {
          role: 'state',
          description: multiFidelityBayesianOptimisationChannels.acquisition.description,
          shape: [grid.length],
        },
        point: {
          role: 'state',
          description: multiFidelityBayesianOptimisationChannels.point.description,
          shape: ['points', d],
        },
      },
    }),
    init: (key) => {
      const lowX = design(foldIn(key, 0))
      const lowY = lowX.map((p, i) => evaluate(p, 'low', foldIn(foldIn(key, 1), i)))
      const highX = lowX.slice(0, nHigh)
      const highY = highX.map((p, i) => evaluate(p, 'high', foldIn(foldIn(key, 2), i)))
      const last = { fidelity: 'high' as const, value: highY.at(-1) as number, points: lowX }
      return propose(0, lowX, lowY, highX, highY, nLow * costs[0] + nHigh * costs[1], last, foldIn(key, 3))
    },
    step: (s, ctx) => {
      const value = evaluate(s.next, s.fidelity, foldIn(ctx.key, 0))
      const cost = s.cost + costOf(s.fidelity)
      const last = { fidelity: s.fidelity, value, points: [s.next] }
      // The fit starts from the multiplier of the last one.
      const start = Number.isFinite(s.rho) ? s.rho : 1
      return s.fidelity === 'low'
        ? propose(s.t + 1, [...s.lowX, s.next], [...s.lowY, value], s.highX, s.highY, cost, last, ctx.key, start)
        : propose(s.t + 1, s.lowX, s.lowY, [...s.highX, s.next], [...s.highY, value], cost, last, ctx.key, start)
    },
    done: (s) => (budget !== undefined && s.cost + costOf(s.fidelity) > budget ? 'completed' : undefined),
    reason: () => `the budget of ${budget} cannot pay for the next evaluation`,
    tally: (s) => s.tally,
    observe: (s): ObservationOf<MultiFidelityBayesianOptimisationChannels> => ({
      metrics: {
        best: s.best,
        value: s.last.value,
        cost: s.cost,
        rho: s.rho,
        fidelity: s.last.fidelity === 'low' ? 0 : 1,
        evaluations: s.evaluations,
      },
      tensors: {
        mean: { role: 'state', value: s.mean },
        sd: { role: 'state', value: s.sd },
        lowMean: { role: 'state', value: s.lowMean },
        lowSd: { role: 'state', value: s.lowSd },
        acquisition: { role: 'state', value: s.acquisition },
        point: { role: 'state', value: asTensor(s.last.points as number[][]) },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as MultiFidelityBayesianOptimisationState,
  }
}
