/**
 * Bayesian optimisation as a steppable algorithm with its posterior in every state: an objective over a box, an initial
 * design, a Gaussian-process surrogate (the Matern-5/2 surrogate of `surrogate.ts`, fitted with the noise fitted or
 * fixed, or a kernel given by hand), and an acquisition (expected improvement, probability of improvement, the lower
 * confidence bound on Srinivas et al.'s schedule, Thompson sampling, max-value entropy search) maximised on a grid or
 * from it by L-BFGS-B. Each state holds the observations, the posterior mean and standard deviation on the grid, the
 * acquisition there, the next point and the best so far, so a player can step through a run and show why each point
 * was chosen.
 */

import { argmaxOf, argminOf, OmaiError } from '../base/index.ts'
import { choleskyJitter } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal, scrambledSobol } from '../random/index.ts'
import {
  add,
  asTensor,
  diagonal,
  div,
  linspace,
  matmul,
  meshgrid,
  mul,
  neg,
  reshape,
  stack,
  sub,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { type Algorithm, channels, stateFromJson, stateToJson } from '../trace/index.ts'
import { maxValueEntropySearch, maxValueSamples, ucbBeta } from './acquisitions.ts'
import {
  type Acquisition,
  expectedImprovement,
  lowerConfidenceBound,
  maximizeAcquisition,
  probabilityOfImprovement,
} from './bayesian.ts'
import { fitGpSurrogate, type GpHyperparameters, type GpSurrogate, gpSurrogate } from './surrogate.ts'

/** A box: the lower and upper bound of every coordinate. */
export interface Box {
  readonly lo: readonly number[]
  readonly hi: readonly number[]
}

/** The acquisitions of {@link bayesianOptimisationAlgorithm}. */
export type LoopAcquisition = 'ei' | 'pi' | 'ucb' | 'thompson' | 'mes'

/** Options of {@link bayesianOptimisationAlgorithm}. */
export interface BayesianOptimisationOptions {
  /** The initial design: how many scrambled Sobol' points in the box (default 2 (d + 1)), or the points themselves. */
  readonly init?: number | readonly (readonly number[])[]
  /**
   * Where the posterior and the acquisition are shown: points per side of a regular grid over the box (default 201 in
   * one dimension, 41 in two, fewer above), or the points themselves.
   */
  readonly grid?: number | readonly (readonly number[])[]
  /** How the next point is chosen: the best grid point (default), or L-BFGS-B started from the best grid points. */
  readonly search?: 'grid' | 'lbfgsb'
  /** The acquisition (default `'ei'`). */
  readonly acquisition?: LoopAcquisition
  /** The margin of expected improvement and probability of improvement (default 0). */
  readonly xi?: number
  /**
   * The confidence parameter of the bound mu - sqrt(beta) sigma (default 4: two standard deviations), or `'srinivas'`
   * for {@link ucbBeta} over the grid at each iteration.
   */
  readonly beta?: number | 'srinivas'
  /** The confidence delta of the Srinivas schedule (default 0.1). */
  readonly delta?: number
  /** How many samples of the minimum max-value entropy search draws per iteration (default 10). */
  readonly maxValues?: number
  /** The observation noise variance in the units of the objective, or `'fit'` (default) to fit it with the kernel. */
  readonly noise?: number | 'fit'
  /**
   * A kernel given by hand instead of a fit (length scales in the units of the box, kernel scale and noise in those of
   * the objective): the zero-mean process of the textbook, conditioned on the observations as they are.
   */
  readonly kernel?: GpHyperparameters
  /** L-BFGS-B iterations of each hyperparameter fit (default 50). */
  readonly maxIterations?: number
}

/** A state of {@link bayesianOptimisationAlgorithm}: what has been seen and what the surrogate makes of it. */
export interface BayesianOptimisationState {
  /** Iterations taken after the initial design. */
  readonly t: number
  /** The points evaluated so far, in order (the initial design first). */
  readonly x: readonly (readonly number[])[]
  /** Their objective values. */
  readonly y: readonly number[]
  /** The grid the posterior and the acquisition are given on (the same array in every state). */
  readonly grid: readonly (readonly number[])[]
  /** The posterior mean of the objective at the grid points. */
  readonly mean: readonly number[]
  /** The posterior standard deviation of the latent objective at the grid points. */
  readonly sd: readonly number[]
  /** The acquisition at the grid points (larger is more promising). */
  readonly acquisition: readonly number[]
  /** The point to evaluate next. */
  readonly next: readonly number[]
  /** Its index in the grid, or -1 when L-BFGS-B moved it off the grid. */
  readonly nextIndex: number
  /** The smallest value observed, and where. */
  readonly best: number
  readonly bestX: readonly number[]
  /**
   * The surrogate's hyperparameters: length scales in the units of the box; kernel scale and noise in the units of
   * the standardised objective when fitted, of the objective when given.
   */
  readonly hyper: GpHyperparameters
  /** Evaluations so far. */
  readonly evaluations: number
  /** The confidence parameter used for this proposal (lower confidence bound only). */
  readonly beta?: number
  /** The posterior draw on the grid whose minimiser is the next point (Thompson sampling only). */
  readonly draw?: readonly number[]
  /** The samples of the minimum the acquisition used (max-value entropy search only). */
  readonly maxValues?: readonly number[]
}

/** The largest grid Thompson sampling draws on jointly (its covariance is [m, m]: 2048 points are 33 MB). */
const MAX_THOMPSON_GRID = 2048
/** The largest grid of any acquisition (its predictions are [observations, m]). */
const MAX_GRID = 100_000

function defaultSide(d: number): number {
  if (d === 1) return 201
  if (d === 2) return 41
  return Math.max(3, Math.floor(4096 ** (1 / d)))
}

/** A regular grid over the box with `side` points per coordinate, the first coordinate varying slowest. */
function regularGrid(box: Box, side: number): number[][] {
  const axes = box.lo.map((lo, j) => linspace(lo, box.hi[j] as number, side))
  const mesh = meshgrid(axes, 'ij').map((g) => reshape(g, [-1]))
  return toArray(stack(mesh, 1)) as number[][]
}

function checkBox(box: Box): void {
  if (box.lo.length === 0 || box.lo.length !== box.hi.length)
    throw new OmaiError('shape', 'bayesianOptimisationAlgorithm: lo and hi need one bound per coordinate')
  for (const [j, lo] of box.lo.entries()) {
    const hi = box.hi[j] as number
    if (!(Number.isFinite(lo) && Number.isFinite(hi) && hi > lo))
      throw new OmaiError('value', `bayesianOptimisationAlgorithm: coordinate ${j} needs finite lo < hi`)
  }
}

/**
 * Bayesian optimisation of a minimised objective over a box as an `Algorithm`: the initial state evaluates the initial
 * design, and each step evaluates the proposed point; every state then refits the surrogate (Matern 5/2 with one
 * length scale per coordinate and Optuna's priors, on the box mapped to the unit cube, values standardised; or a
 * kernel given by hand), gives its posterior mean and standard deviation on a grid, scores the acquisition there and
 * proposes the next point: the grid point with the largest acquisition, refined by L-BFGS-B when `search` is
 * `'lbfgsb'` (Thompson sampling draws one function from the posterior on the grid and proposes its minimiser, so it
 * stays on the grid). The lower confidence bound uses mu - sqrt(beta) sigma with a fixed beta or Srinivas et al.'s
 * beta_t over the grid; max-value entropy search draws Gumbel samples of the minimum from the posterior on the grid.
 * Keys: the design and its evaluations come from the initial key, and step t evaluates with `foldIn(stepKey, 0)` and
 * proposes with `foldIn(stepKey, 1)`, so a run resumed at step t continues as an uninterrupted one would. It runs until
 * its step budget is spent.
 *
 * @param objective - The objective, minimised: the point and a key (for a noisy objective).
 * @param box - The bounds of the search.
 * @param options - Initial design, grid, search, acquisition and its parameters, noise or a fixed kernel.
 * @returns The algorithm.
 * @throws OmaiError with code `shape` or `value` for a malformed box, design or grid, a grid too large (over 100,000
 *   points, or 2048 for Thompson sampling), Thompson sampling with L-BFGS-B, or an objective that returns a value that is
 *   not finite.
 * @concept bayesian-optimisation
 * @reference Jones, Schonlau and Welch (1998); Srinivas et al. (2010); Wang and Jegelka (2017); Shahriari et al.
 *   (2016), Taking the human out of the loop: a review of Bayesian optimization.
 * @index algorithm Bayesian optimisation over a box with the posterior and acquisition in every state.
 * @example
 * ```ts
 * import { bayesianOptimisationAlgorithm } from 'omai-engine/tune'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const f = (x: readonly number[]) => ((x[0] ?? 0) - 0.3) ** 2
 * const bo = bayesianOptimisationAlgorithm(f, { lo: [0], hi: [1] }, { init: 3, grid: 51 })
 * const { state } = runAlgorithm(bo, { maxSteps: 6, seed: 0 })
 * state.evaluations // => 9
 * state.best < 1e-3 // => true
 * ```
 */
export function bayesianOptimisationAlgorithm(
  objective: (x: readonly number[], key: Key) => number,
  box: Box,
  options: BayesianOptimisationOptions = {},
): Algorithm<BayesianOptimisationState> {
  checkBox(box)
  const d = box.lo.length
  const lo = asTensor(box.lo)
  const width = sub(asTensor(box.hi), lo)
  const widths = toFlat(width)
  const kind = options.acquisition ?? 'ei'
  const search = options.search ?? 'grid'
  if (kind === 'thompson' && search === 'lbfgsb')
    throw new OmaiError('value', 'bayesianOptimisationAlgorithm: Thompson sampling proposes on the grid only')
  const given = options.grid
  const grid = typeof given === 'object' ? given.map((p) => [...p]) : regularGrid(box, given ?? defaultSide(d))
  if (grid.length === 0 || grid.some((p) => p.length !== d))
    throw new OmaiError('shape', `bayesianOptimisationAlgorithm: the grid needs points of ${d} coordinates`)
  const limit = kind === 'thompson' ? MAX_THOMPSON_GRID : MAX_GRID
  if (grid.length > limit)
    throw new OmaiError('value', `bayesianOptimisationAlgorithm: a grid of ${grid.length} points is over ${limit}`)
  const toUnit = (rows: readonly (readonly number[])[]): number[][] =>
    toArray(div(sub(asTensor(rows as number[][]), lo), width)) as number[][]
  const gridUnit = toUnit(grid)
  const xi = options.xi ?? 0
  const kernel = options.kernel
  const unitKernel: GpHyperparameters | undefined =
    kernel === undefined
      ? undefined
      : { ...kernel, lengthScales: kernel.lengthScales.map((l, j) => l / (widths[j] ?? 1)) }
  const noise = options.noise ?? 'fit'

  const surrogateOf = (x: readonly (readonly number[])[], y: readonly number[]): GpSurrogate =>
    unitKernel === undefined
      ? fitGpSurrogate(toUnit(x), y, {
          ...(options.maxIterations === undefined ? {} : { maxIterations: options.maxIterations }),
          ...(noise === 'fit' ? {} : { noise }),
        })
      : gpSurrogate(toUnit(x), y, unitKernel)

  const evaluate = (point: readonly number[], key: Key): number => {
    const v = objective(point, key)
    if (!Number.isFinite(v))
      throw new OmaiError(
        'value',
        `bayesianOptimisationAlgorithm: the objective returned ${v} at [${point.join(', ')}]`,
      )
    return v
  }

  /** The posterior given the observations, the acquisition and the next point. */
  const propose = (
    t: number,
    x: readonly (readonly number[])[],
    y: readonly number[],
    key: Key,
  ): BayesianOptimisationState => {
    const surrogate = surrogateOf(x, y)
    const { mean, std } = surrogate.predict(gridUnit)
    const bestIndex = argminOf(y)
    const best = y[bestIndex] as number
    let beta: number | undefined
    let draw: number[] | undefined
    let minima: number[] | undefined
    let acquire: Acquisition | undefined
    let acquisition: number[]
    if (kind === 'thompson') {
      const cov = surrogate.covariance(gridUnit)
      const scale = Math.max(...toFlat(diagonal(cov)), 1e-300)
      const l = choleskyJitter(div(cov, scale)).l
      const z = normal(foldIn(key, 0), [grid.length, 1])
      draw = toFlat(add(asTensor(mean), mul(reshape(matmul(l, z), [-1]), Math.sqrt(scale))))
      acquisition = toFlat(neg(asTensor(draw)))
    } else {
      if (kind === 'ucb') {
        const b = options.beta ?? 4
        beta = b === 'srinivas' ? ucbBeta(t + 1, { candidates: grid.length, delta: options.delta ?? 0.1 }) : b
        const width = Math.sqrt(beta)
        acquire = (m, s) => neg(lowerConfidenceBound(m, s, width))
      } else if (kind === 'mes') {
        minima = maxValueSamples(mean, std, { count: options.maxValues ?? 10, key: foldIn(key, 0), best })
        const samples = minima
        acquire = (m, s) => maxValueEntropySearch(m, s, { samples })
      } else if (kind === 'pi') acquire = (m, s, f) => probabilityOfImprovement(m, s, f, xi)
      else acquire = (m, s, f) => expectedImprovement(m, s, f, xi)
      acquisition = toFlat(acquire(asTensor(mean), asTensor(std), best))
    }
    let nextIndex = argmaxOf(acquisition)
    let next = grid[nextIndex] as number[]
    if (search === 'lbfgsb' && acquire !== undefined) {
      const order = acquisition.map((_, i) => i).sort((a, b) => (acquisition[b] ?? 0) - (acquisition[a] ?? 0) || a - b)
      const seeds = order.slice(0, 3).map((i) => gridUnit[i] as number[])
      const found = maximizeAcquisition(surrogate, acquire, best, foldIn(key, 1), { seeds, nCandidates: 64 })
      if (found.value > (acquisition[nextIndex] ?? Number.NEGATIVE_INFINITY)) {
        next = toFlat(add(lo, mul(asTensor(found.point), width)))
        nextIndex = -1
      }
    }
    const h = surrogate.hyper
    return {
      t,
      x,
      y,
      grid,
      mean,
      sd: std,
      acquisition,
      next,
      nextIndex,
      best,
      bestX: x[bestIndex] as number[],
      hyper: { ...h, lengthScales: h.lengthScales.map((l, j) => l * (widths[j] ?? 1)) },
      evaluations: y.length,
      ...(beta === undefined ? {} : { beta }),
      ...(draw === undefined ? {} : { draw }),
      ...(minima === undefined ? {} : { maxValues: minima }),
    }
  }

  const design = (key: Key): number[][] => {
    const init = options.init ?? 2 * (d + 1)
    if (typeof init === 'object') {
      if (init.length === 0 || init.some((p) => p.length !== d))
        throw new OmaiError('shape', `bayesianOptimisationAlgorithm: the design needs points of ${d} coordinates`)
      return init.map((p) => [...p])
    }
    if (!(Number.isInteger(init) && init >= 1))
      throw new OmaiError('value', 'bayesianOptimisationAlgorithm: the initial design needs at least one point')
    return toArray(add(lo, mul(scrambledSobol(key, init, d), width))) as number[][]
  }

  return {
    name: 'bayesian-optimisation',
    config: {
      dimensions: d,
      acquisition: kind,
      search,
      grid: grid.length,
      noise: kernel === undefined ? noise : 'kernel',
      xi,
      beta: options.beta ?? 4,
    },
    schema: channels({
      metrics: {
        best: { description: 'the smallest value observed', direction: 'lower' },
        value: { description: 'the value of the last evaluation' },
        evaluations: { description: 'evaluations of the objective so far' },
        beta: { description: 'the confidence parameter of the last proposal (lower confidence bound)' },
      },
      tensors: {
        mean: { role: 'state', description: 'the posterior mean on the grid', shape: [grid.length] },
        sd: { role: 'state', description: 'the posterior standard deviation on the grid', shape: [grid.length] },
        acquisition: { role: 'state', description: 'the acquisition on the grid', shape: [grid.length] },
      },
    }),
    init: (key) => {
      const x = design(foldIn(key, 0))
      const y = x.map((p, i) => evaluate(p, foldIn(foldIn(key, 1), i)))
      return propose(0, x, y, foldIn(key, 2))
    },
    step: (s, ctx) => {
      const value = evaluate(s.next, foldIn(ctx.key, 0))
      return propose(s.t + 1, [...s.x, s.next], [...s.y, value], foldIn(ctx.key, 1))
    },
    observe: (s) => ({
      metrics: {
        best: s.best,
        value: s.y.at(-1) ?? Number.NaN,
        evaluations: s.evaluations,
        ...(s.beta === undefined ? {} : { beta: s.beta }),
      },
      tensors: {
        mean: { role: 'state', value: s.mean },
        sd: { role: 'state', value: s.sd },
        acquisition: { role: 'state', value: s.acquisition },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as BayesianOptimisationState,
  }
}
