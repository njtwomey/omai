/**
 * Bayesian optimisation as a steppable algorithm with its posterior in every state: an objective over a box, an initial
 * design, a Gaussian-process surrogate (the Matern-5/2 surrogate of `surrogate.ts`, fitted with the noise fitted or
 * fixed, or a kernel given by hand), and an acquisition (expected improvement, probability of improvement, the lower
 * confidence bound on Srinivas et al.'s schedule, Thompson sampling, max-value entropy search) maximised on a grid or
 * from it by L-BFGS-B, one point per step or a batch (the kriging believer, constant liars, Thompson draws, greedy
 * q-EI). The surrogate may be a random forest; there may be constraints, modelled like the objective; a positive
 * objective may be modelled on the log scale; and random points may be mixed in. Each state holds the observations,
 * the posterior mean and standard deviation on the grid, the acquisition there, the next point (or batch) and the best
 * so far, so a player can step through a run and show why each point was chosen.
 */

import { argmaxOf, argminOf, argTopKOf, meanOf, OmaiError, varianceOf } from '../base/index.ts'
import { choleskyJitter } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal, scrambledSobol, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  diagonal,
  div,
  matmul,
  mul,
  neg,
  ones,
  reshape,
  sub,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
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
import { checkBox, DEFAULT_POINTS, defaultSide, regularGrid, type SearchBox, sobolCandidates } from './_grid.ts'
import {
  batchExpectedImprovement,
  expectedImprovementLogNormal,
  maxValueEntropySearch,
  maxValueSamples,
  ucbBeta,
} from './acquisitions.ts'
import {
  type Acquisition,
  expectedImprovement,
  lowerConfidenceBound,
  maximizeAcquisition,
  probabilityOfImprovement,
} from './bayesian.ts'
import { type ForestSurrogateOptions, fitForestSurrogate, treePredictions } from './forest-surrogate.ts'
import { fitGpSurrogate, type GpHyperparameters, type GpSurrogate, gpSurrogate } from './surrogate.ts'

export type { SearchBox } from './_grid.ts'

/** The acquisitions of {@link bayesianOptimisationAlgorithm}. */
export type LoopAcquisition = 'ei' | 'pi' | 'ucb' | 'thompson' | 'mes'

/** Options of {@link bayesianOptimisationAlgorithm}. */
export interface BayesianOptimisationOptions {
  /** The initial design: how many scrambled Sobol' points in the box (default 2 (d + 1)), or the points themselves. */
  readonly init?: number | readonly (readonly number[])[]
  /**
   * Where the posterior and the acquisition are shown: points per side of a regular grid over the box, or the points
   * themselves. The default is a regular grid of 201 points in one dimension, 41 a side in two and about 4096 points
   * above (at least 3 a side); when that grid is over the acquisition's limit (2048 points for Thompson sampling,
   * 100,000 for the others) the largest side whose grid is within it; and when not even 3 a side fit (Thompson sampling
   * from 7 dimensions, the others from 11), scrambled Sobol' points over the box instead, 2048 for Thompson sampling and
   * 4096 for the others, drawn with a fixed key so that every run has the same ones.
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
   * for {@link ucbBeta} over the grid at each iteration. This is Srinivas et al.'s beta; the width given to
   * {@link lowerConfidenceBound} is its square root, `kappa`.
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
  /**
   * Propose several points per step: `size` of them, the first as above and the rest on the grid by a strategy (see
   * {@link BatchStrategy}; default the kriging believer, or independent draws for Thompson sampling).
   */
  readonly batch?: { readonly size: number; readonly strategy?: BatchStrategy }
  /**
   * The surrogate: a Gaussian process (default), or a random forest ({@link fitForestSurrogate}) with its settings. A
   * forest has no gradient (so no L-BFGS-B), no kernel and no joint covariance (so no q-EI); its Thompson draw is one
   * of its trees, and ties of its piecewise constant acquisition are broken at random.
   */
  readonly surrogate?: 'gp' | 'forest' | ForestSurrogateOptions
  /**
   * Constraints, each satisfied where its value is at most 0. They are evaluated with the objective and each is modelled
   * like it; the acquisition (expected or probability of improvement over the best point that satisfies them all) is
   * multiplied by the probability that they are all satisfied, and until such a point is known that probability is the
   * acquisition (Gardner et al. 2014). Proposals are on the grid.
   */
  readonly constraints?: readonly ((x: readonly number[], key: Key) => number)[]
  /**
   * The objective is positive and spans orders of magnitude, like a run time: the surrogate models its logarithm and
   * the acquisition is the expected improvement of the log-normal prediction ({@link expectedImprovementLogNormal}).
   * The posterior mean and standard deviation of a state are then those of the logarithm.
   */
  readonly logCost?: boolean
  /**
   * Every `interleaveRandom`-th proposal is drawn at random from the grid points not yet tried, as SMAC does, so that
   * no region is left out for good (0: never). Default 0, and 4 for a forest.
   */
  readonly interleaveRandom?: number
}

/**
 * How a batch is filled after its first point. The kriging believer and the constant liars pretend the points chosen so
 * far were observed (at the posterior mean, or at the smallest, mean or largest value observed), condition the
 * surrogate on those fantasies with its hyperparameters kept, and maximise the acquisition again (Ginsbourger et al.
 * 2010); `'thompson'` takes the minimisers of independent posterior draws; `'qei'` adds the grid point that gives the
 * batch the largest multi-point expected improvement, estimated over common draws ({@link batchExpectedImprovement}).
 */
export type BatchStrategy =
  | 'kriging-believer'
  | 'constant-liar-min'
  | 'constant-liar-mean'
  | 'constant-liar-max'
  | 'thompson'
  | 'qei'

/** A state of {@link bayesianOptimisationAlgorithm}: what has been seen and what the surrogate makes of it. */
export interface BayesianOptimisationState {
  /** Iterations taken after the initial design. */
  readonly t: number
  /** The points evaluated so far, in order (the initial design first). */
  readonly x: readonly (readonly number[])[]
  /** Their objective values. */
  readonly y: readonly number[]
  /**
   * The grid the posterior and the acquisition are given on (the same array in every state): a regular grid, the points
   * given, or the default Sobol' points where no regular grid fits.
   */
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
  /** The smallest value observed, and where (Infinity and empty before any value that is a number). */
  readonly best: number
  readonly bestX: readonly number[]
  /** The evaluations, by whether their value was a number: a NaN one is passed over. */
  readonly tally: CandidateTally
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
  /** A batch: the points to evaluate next (`next` is the first), their grid indices (-1 off the grid), the acquisition on the grid before each pick, [q, m], and the values pretended for the points already picked. */
  readonly batch?: readonly (readonly number[])[]
  readonly batchIndices?: readonly number[]
  readonly batchAcquisition?: readonly (readonly number[])[]
  readonly fantasies?: readonly number[]
  /** With constraints: their values at each evaluated point, `[n, constraints]`. */
  readonly constraintValues?: readonly (readonly number[])[]
  /** With constraints: the probability that all are satisfied, at the grid points. */
  readonly probabilityFeasible?: readonly number[]
  /** With constraints: how many evaluated points satisfy them all; `best` is over these. */
  readonly feasible?: number
  /** With `interleaveRandom`: whether this proposal was drawn at random. */
  readonly random?: boolean
}

/** The largest grid Thompson sampling draws on jointly (its covariance is [m, m]: 2048 points are 33 MB). */
const MAX_THOMPSON_GRID = 2048
/** The draws of a q-EI batch. */
const QEI_SAMPLES = 512
/** The largest grid of any acquisition (its predictions are [observations, m]). */
const MAX_GRID = 100_000
/** What {@link bayesianOptimisationAlgorithm} writes. */
export interface BayesianOptimisationChannels {
  readonly best: RealSteps
  readonly value: RealSteps
  readonly evaluations: RealSteps
  readonly mean: TensorSteps<'float64'>
  readonly sd: TensorSteps<'float64'>
  readonly acquisition: TensorSteps<'float64'>
  readonly beta: RealSteps
  readonly point: TensorSteps<'float64'>
  readonly probabilityFeasible: TensorSteps<'float64'>
  readonly feasible: RealSteps
  readonly random: RealSteps
}

/**
 * The channels of {@link bayesianOptimisationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { bayesianOptimisationChannels } from 'omai-engine/tune'
 * Object.keys(bayesianOptimisationChannels).length // => 11
 * ```
 */
export const bayesianOptimisationChannels: ChannelTable<BayesianOptimisationChannels> = {
  best: stepChannels.real('the smallest value observed', 'lower'),
  value: stepChannels.real('the value of the last evaluation', 'lower'),
  evaluations: stepChannels.real('evaluations of the objective so far'),
  mean: stepChannels.float64('the posterior mean on the grid', 'grid'),
  sd: stepChannels.float64('the posterior standard deviation on the grid', 'grid'),
  acquisition: stepChannels.float64('the acquisition on the grid', 'grid'),
  beta: stepChannels.real('the confidence parameter of the last proposal (lower confidence bound)'),
  point: stepChannels.float64(
    'the points tried at this step, one in each row (the initial design at step 0)',
    'points',
    'dimensions',
  ),
  probabilityFeasible: stepChannels.float64('the probability on the grid that every constraint is satisfied', 'grid'),
  feasible: stepChannels.real('evaluated points that satisfy every constraint'),
  random: stepChannels.real('1 when the proposal was drawn at random, else 0'),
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
 * proposes with `foldIn(stepKey, 1)`, so a run resumed at step t continues as an uninterrupted one would. A point
 * where the objective returns NaN is counted in `tally` and is never the best; the surrogate is fitted without it and
 * believes its posterior mean there, so the search does not come back to it. Until some value is a number the next
 * point is drawn from the grid points not yet tried. It runs until its step budget is spent.
 *
 * With a forest, constraints, a log-scale objective or random interleaving (see {@link BayesianOptimisationOptions})
 * the loop is the same and only the model and the score on the grid change.
 *
 * @param objective - The objective, minimised: the point and a key (for a noisy objective).
 * @param box - The bounds of the search.
 * @param options - Initial design, grid, search, acquisition and its parameters, noise or a fixed kernel.
 * @returns The algorithm.
 * @throws OmaiError with code `shape` or `value` for a malformed box, design or grid, a grid given that is too large
 *   (over 100,000 points, or 2048 for Thompson sampling and q-EI), Thompson sampling with L-BFGS-B, options that do
 *   not go together (a forest with a kernel, L-BFGS-B or q-EI; constraints or a log-scale objective with an
 *   acquisition they do not have), or an objective that returns an infinite value, or one that is not positive when
 *   `logCost` is set.
 * @concept bayesian-optimisation
 * @reference Jones, Schonlau and Welch (1998); Srinivas et al. (2010); Wang and Jegelka (2017); Hutter, Hoos and
 *   Leyton-Brown (2011); Gardner et al. (2014), Bayesian optimization with inequality constraints; Shahriari et al.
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
  box: SearchBox,
  options: BayesianOptimisationOptions = {},
): Algorithm<BayesianOptimisationState, keyof BayesianOptimisationChannels> {
  checkBox(box, 'bayesianOptimisationAlgorithm')
  const d = box.lo.length
  const lo = asTensor(box.lo)
  const width = sub(asTensor(box.hi), lo)
  const widths = toFlat(width)
  const kind = options.acquisition ?? 'ei'
  const search = options.search ?? 'grid'
  if (kind === 'thompson' && search === 'lbfgsb')
    throw new OmaiError('value', 'bayesianOptimisationAlgorithm: Thompson sampling proposes on the grid only')
  const q = options.batch?.size ?? 1
  const strategy: BatchStrategy = options.batch?.strategy ?? (kind === 'thompson' ? 'thompson' : 'kriging-believer')
  if (!(Number.isInteger(q) && q >= 1))
    throw new OmaiError('value', 'bayesianOptimisationAlgorithm: a batch needs a positive integer size')
  if (strategy === 'thompson' && kind !== 'thompson')
    throw new OmaiError('value', 'bayesianOptimisationAlgorithm: the thompson batch strategy needs Thompson sampling')
  const forest =
    options.surrogate === undefined || options.surrogate === 'gp'
      ? undefined
      : options.surrogate === 'forest'
        ? {}
        : options.surrogate
  const constraints = options.constraints ?? []
  const logCost = options.logCost === true
  const interleave = options.interleaveRandom ?? (forest === undefined ? 0 : 4)
  const refuse = (when: boolean, why: string): void => {
    if (when) throw new OmaiError('value', `bayesianOptimisationAlgorithm: ${why}`)
  }
  refuse(!(Number.isInteger(interleave) && interleave >= 0), 'interleaveRandom is a whole number, 0 or more')
  refuse(forest !== undefined && options.kernel !== undefined, 'a forest has no kernel')
  refuse(forest !== undefined && search === 'lbfgsb', 'a forest has no gradient: it proposes on the grid')
  refuse(forest !== undefined && strategy === 'qei', 'a forest has no joint covariance for q-EI')
  refuse(
    constraints.length > 0 && kind !== 'ei' && kind !== 'pi',
    'constraints go with expected or probability of improvement',
  )
  refuse(constraints.length > 0 && search === 'lbfgsb', 'with constraints the proposals are on the grid')
  refuse(logCost && kind !== 'ei', 'a log-scale objective goes with expected improvement')
  refuse(
    strategy === 'qei' && (kind !== 'ei' || search !== 'grid' || logCost || constraints.length > 0),
    'q-EI batches are of expected improvement on the grid, without constraints or a log scale',
  )
  const limit = kind === 'thompson' || (q > 1 && strategy === 'qei') ? MAX_THOMPSON_GRID : MAX_GRID
  const given = options.grid
  const side = typeof given === 'object' ? undefined : (given ?? defaultSide(d, limit))
  const grid =
    typeof given === 'object'
      ? given.map((p) => [...p])
      : side === undefined
        ? sobolCandidates(box, Math.min(DEFAULT_POINTS, limit))
        : regularGrid(box, side)
  if (grid.length === 0 || grid.some((p) => p.length !== d))
    throw new OmaiError('shape', `bayesianOptimisationAlgorithm: the grid needs points of ${d} coordinates`)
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
    if (v === Number.POSITIVE_INFINITY || v === Number.NEGATIVE_INFINITY)
      throw new OmaiError(
        'value',
        `bayesianOptimisationAlgorithm: the objective returned ${v} at [${point.join(', ')}]`,
      )
    refuse(logCost && v <= 0, `with logCost the objective is positive: it returned ${v} at [${point.join(', ')}]`)
    return v
  }

  /** The constraints' values at each of several points, each evaluation with a key of its own. */
  const constrain = (points: readonly (readonly number[])[], key: Key): number[][] =>
    points.map((p, i) => constraints.map((g, j) => g(p, foldIn(foldIn(key, i), j))))

  /**
   * Joint draws of the posterior on the grid, one for each key: mean + L z with L the Cholesky factor of the posterior
   * covariance, which is built and factored once for all of them. Column j of z is `normal(keys[j], [m, 1])`, so each
   * draw is the one a draw of its key alone gives.
   */
  const drawsOn = (surrogate: GpSurrogate, mean: readonly number[], keys: readonly Key[]): number[][] => {
    const cov = surrogate.covariance(gridUnit)
    const scale = Math.max(...toFlat(diagonal(cov)), 1e-300)
    const l = choleskyJitter(div(cov, scale)).l
    const z = concat(
      keys.map((k) => normal(k, [grid.length, 1])),
      1,
    )
    const draws = add(reshape(asTensor(mean), [-1, 1]), mul(matmul(l, z), Math.sqrt(scale)))
    return toArray(transpose(draws)) as number[][]
  }

  /**
   * The surrogate conditioned on more points with its hyperparameters kept: a fitted one in the units of the objective
   * (its scale and noise times the variance it standardised by, its mean added back), a given kernel as it is.
   */
  const conditioned = (
    fitted: GpSurrogate,
    y0: readonly number[],
    x: readonly (readonly number[])[],
    y: readonly number[],
  ): { readonly surrogate: GpSurrogate; readonly offset: number } => {
    if (unitKernel !== undefined) return { surrogate: gpSurrogate(toUnit(x), y, unitKernel), offset: 0 }
    const mu = meanOf(y0)
    const v = varianceOf(y0) || 1
    const h = fitted.hyper
    const hyper = { lengthScales: h.lengthScales, kernelScale: h.kernelScale * v, noise: h.noise * v }
    return {
      surrogate: gpSurrogate(
        toUnit(x),
        y.map((value) => value - mu),
        hyper,
      ),
      offset: mu,
    }
  }

  /** A surrogate of either kind, in unit coordinates and the units of the values it was fitted to. */
  interface LoopModel {
    readonly predict: (unit: readonly (readonly number[])[]) => { readonly mean: number[]; readonly std: number[] }
    /** Posterior draws on the grid, one for each key. */
    readonly draws: (mean: readonly number[], keys: readonly Key[]) => number[][]
    /** The model with more points (given whole), its hyperparameters kept where it has any. */
    readonly conditionedOn: (x: readonly (readonly number[])[], y: readonly number[]) => LoopModel
    /** The Gaussian process behind it, with what its mean is offset by; none for a forest. */
    readonly gp?: { readonly surrogate: GpSurrogate; readonly offset: number }
    readonly hyper: GpHyperparameters
  }

  const gpModel = (
    fitted: GpSurrogate,
    y0: readonly number[],
    model: { readonly surrogate: GpSurrogate; readonly offset: number },
  ): LoopModel => ({
    predict: (unit) => {
      const p = model.surrogate.predict(unit)
      return { mean: model.offset === 0 ? p.mean : p.mean.map((v) => v + model.offset), std: p.std }
    },
    draws: (mean, keys) => drawsOn(model.surrogate, mean, keys),
    conditionedOn: (x, y) => gpModel(fitted, y0, conditioned(fitted, y0, x, y)),
    gp: model,
    hyper: {
      ...fitted.hyper,
      lengthScales: fitted.hyper.lengthScales.map((l, j) => l * (widths[j] ?? 1)),
    },
  })

  const forestModel = (x: readonly (readonly number[])[], y: readonly number[], key: Key): LoopModel => {
    const fitted = fitForestSurrogate(toUnit(x), y, key, forest ?? {})
    let onGrid: number[][] | undefined
    return {
      predict: (unit) => fitted.predict(unit),
      // A draw from a forest is one of its trees.
      draws: (_, keys) => {
        onGrid ??= toArray(treePredictions(fitted.trees, gridUnit)) as number[][]
        const trees = onGrid
        return keys.map((k) => trees[Math.floor((toFlat(uniform(k, [1]))[0] ?? 0) * trees.length)] as number[])
      },
      conditionedOn: (more, values) => forestModel(more, values, key),
      // A forest has no kernel: the widths of the box stand in its place.
      hyper: { lengthScales: widths, kernelScale: 1, noise: 0 },
    }
  }

  const modelOf = (x: readonly (readonly number[])[], y: readonly number[], key: Key): LoopModel => {
    if (forest !== undefined) return forestModel(x, y, key)
    const fitted = surrogateOf(x, y)
    return gpModel(fitted, y, { surrogate: fitted, offset: 0 })
  }

  /** Whether a point is one of those already tried that gave no value. */
  const among = (lost: readonly (readonly number[])[], point: readonly number[]): boolean =>
    lost.some((p) => p.every((v, j) => Math.abs(v - (point[j] as number)) <= 1e-9 * (widths[j] ?? 1)))

  /** Grid points drawn at random without repeats from those not tried (from all of them once none is left). */
  const drawUntried = (tried: readonly (readonly number[])[], count: number, key: Key): number[] => {
    let open = [...grid.keys()].filter((i) => !among(tried, grid[i] as number[]))
    return toFlat(uniform(key, [count])).map((u) => {
      if (open.length === 0) open = [...grid.keys()]
      const index = open[Math.floor(u * open.length)] as number
      open = open.filter((i) => i !== index)
      return index
    })
  }

  /** The state while no value is a number: there is nothing to fit, so untried grid points are drawn. */
  const blind = (
    t: number,
    x: readonly (readonly number[])[],
    y: readonly number[],
    c: readonly (readonly number[])[],
    key: Key,
  ): BayesianOptimisationState => {
    const picks = drawUntried(x, q, key)
    const batch = picks.map((i) => grid[i] as number[])
    const none = toFlat(zeros([grid.length]))
    return {
      ...(q > 1 ? { batch, batchIndices: picks, batchAcquisition: picks.map(() => none), fantasies: [] } : {}),
      ...(constraints.length === 0 ? {} : { constraintValues: c, probabilityFeasible: none, feasible: 0 }),
      ...(interleave === 0 ? {} : { random: true }),
      t,
      x,
      y,
      grid,
      mean: none,
      sd: none,
      acquisition: none,
      next: batch[0] as number[],
      nextIndex: picks[0] as number,
      best: Number.POSITIVE_INFINITY,
      bestX: [],
      hyper: kernel ?? { lengthScales: widths, kernelScale: 1, noise: 0 },
      evaluations: y.length,
      tally: tallyOf(y),
    }
  }

  /** The probability on the grid that every constraint is satisfied, one model for each. */
  const feasibility = (x: readonly (readonly number[])[], c: readonly (readonly number[])[], key: Key) => {
    const models = constraints.map((_, j) => {
      const has = [...c.keys()].filter((i) => !Number.isNaN(c[i]?.[j] ?? Number.NaN))
      if (has.length === 0) return undefined
      const model = modelOf(
        has.map((i) => x[i] as number[]),
        has.map((i) => c[i]?.[j] as number),
        foldIn(key, j),
      )
      return { model, x: has.map((i) => x[i] as number[]), values: has.map((i) => c[i]?.[j] as number) }
    })
    const on = (ofModels: readonly (LoopModel | undefined)[]): number[] => {
      let p: Value = ones([grid.length])
      for (const model of ofModels) {
        if (model === undefined) continue
        const { mean, std } = model.predict(gridUnit)
        p = mul(p, probabilityOfImprovement(mean, std, 0))
      }
      return toFlat(p)
    }
    return { models, on }
  }

  /** The posterior given the observations, the acquisition and the next point (or batch). */
  const propose = (
    t: number,
    x: readonly (readonly number[])[],
    y: readonly number[],
    c: readonly (readonly number[])[],
    key: Key,
  ): BayesianOptimisationState => {
    // The surrogate is fitted to the points with a value; the others are only remembered, so as not to be tried again.
    const known = [...y.keys()].filter((i) => !Number.isNaN(y[i]))
    if (known.length === 0) return blind(t, x, y, c, key)
    const seenX = known.map((i) => x[i] as number[])
    const seenY = known.map((i) => y[i] as number)
    // What the model is fitted to, and the way back to the objective's own units.
    const modelY = logCost ? seenY.map(Math.log) : seenY
    const natural = (v: number): number => (logCost ? Math.exp(v) : v)
    const lost = x.filter((_, i) => Number.isNaN(y[i]))
    const surrogate = modelOf(seenX, modelY, foldIn(key, 3))
    // A point with no value is believed to have the posterior mean there (the kriging believer's fantasy).
    const baseX = lost.length === 0 ? seenX : [...seenX, ...lost]
    const baseY = lost.length === 0 ? modelY : [...modelY, ...surrogate.predict(toUnit(lost)).mean]
    const model = lost.length === 0 ? surrogate : surrogate.conditionedOn(baseX, baseY)
    const { mean, std } = model.predict(gridUnit)
    const spent = new Set(lost.length === 0 ? [] : [...grid.keys()].filter((i) => among(lost, grid[i] as number[])))
    /** The scores with those of the grid points that gave no value out of the running. */
    const open = (scores: number[]): number[] =>
      spent.size === 0 ? scores : scores.map((v, i) => (spent.has(i) ? Number.NEGATIVE_INFINITY : v))
    // The best is over the points that satisfy the constraints.
    const satisfies = (i: number): boolean => constraints.length === 0 || (c[i]?.every((v) => v <= 0) ?? false)
    const feasible = known.filter(satisfies)
    const bestAt =
      feasible.length === 0 ? undefined : (feasible[argminOf(feasible.map((i) => y[i] as number))] as number)
    const best = bestAt === undefined ? Number.POSITIVE_INFINITY : (y[bestAt] as number)
    const limits = constraints.length === 0 ? undefined : feasibility(x, c, foldIn(key, 6))
    const probability = limits?.on(limits.models.map((m) => m?.model))
    let beta: number | undefined
    let draw: number[] | undefined
    let minima: number[] | undefined
    let acquire: Acquisition | undefined
    let acquisition: number[]
    // Batch member j of the thompson strategy draws with foldIn(foldIn(key, 2), j) from the same surrogate as the first
    // point, so all of them come from one factor of its covariance.
    let batchDraws: number[][] = []
    if (kind === 'thompson') {
      const memberKeys =
        strategy === 'thompson' ? Array.from({ length: q - 1 }, (_, i) => foldIn(foldIn(key, 2), i + 1)) : []
      batchDraws = model.draws(mean, [foldIn(key, 0), ...memberKeys])
      draw = batchDraws[0] as number[]
      acquisition = toFlat(neg(asTensor(draw)))
    } else {
      if (kind === 'ucb') {
        const b = options.beta ?? 4
        beta = b === 'srinivas' ? ucbBeta(t + 1, { candidates: grid.length, delta: options.delta ?? 0.1 }) : b
        const kappa = Math.sqrt(beta)
        acquire = (m, s) => neg(lowerConfidenceBound(m, s, kappa))
      } else if (kind === 'mes') {
        minima = maxValueSamples(mean, std, { count: options.maxValues ?? 10, key: foldIn(key, 0), best })
        const samples = minima
        acquire = (m, s) => maxValueEntropySearch(m, s, { samples })
      } else if (kind === 'pi') acquire = (m, s, f) => probabilityOfImprovement(m, s, f, xi)
      else if (logCost) acquire = (m, s, f) => expectedImprovementLogNormal(m, s, f)
      else acquire = (m, s, f) => expectedImprovement(m, s, f, xi)
      // With no point yet that satisfies the constraints there is nothing to improve on: find one.
      if (bestAt === undefined && probability !== undefined) acquisition = probability
      else {
        const score = acquire(asTensor(mean), asTensor(std), best)
        acquisition = toFlat(probability === undefined ? score : mul(score, asTensor(probability)))
      }
    }
    const scores = open(acquisition)
    let nextIndex = argmaxOf(scores)
    // A forest's acquisition is flat between its splits: take one of the equal maximisers, not always the first.
    if (forest !== undefined) {
      const top = scores[nextIndex] as number
      const equal = [...scores.keys()].filter((i) => (scores[i] as number) >= top - 1e-12 * Math.abs(top))
      const u = toFlat(uniform(foldIn(key, 4), [1]))[0] ?? 0
      nextIndex = equal[Math.floor(u * equal.length)] ?? nextIndex
    }
    let next = grid[nextIndex] as number[]
    const random = interleave > 0 && (t + 1) % interleave === 0
    if (random) {
      nextIndex = drawUntried(x, 1, foldIn(key, 4))[0] as number
      next = grid[nextIndex] as number[]
    } else if (search === 'lbfgsb' && acquire !== undefined && model.gp !== undefined) {
      const seeds = argTopKOf(open(acquisition), 3).map((i) => gridUnit[i] as number[])
      const plain = acquire
      const { surrogate: gp, offset } = model.gp
      const shifted: Acquisition = offset === 0 ? plain : (m, s, f) => plain(add(m as Value, offset), s, f)
      const found = maximizeAcquisition(gp, shifted, best, foldIn(key, 1), { seeds, nCandidates: 64 })
      if (found.value > (acquisition[nextIndex] ?? Number.NEGATIVE_INFINITY)) {
        const point = toFlat(add(lo, mul(asTensor(found.point), width)))
        if (!among(lost, point)) {
          next = point
          nextIndex = -1
        }
      }
    }
    let extra: Pick<BayesianOptimisationState, 'batch' | 'batchIndices' | 'batchAcquisition' | 'fantasies'> = {}
    if (q > 1) {
      const batch = [next]
      const batchIndices = [nextIndex]
      const batchAcquisition = [acquisition]
      const fantasies: number[] = []
      const xs = [...baseX]
      const ys = [...baseY]
      let current = model
      let constraintModels = limits?.models
      const joint = strategy === 'qei' ? (model.gp?.surrogate.covariance(gridUnit) as Value) : undefined
      for (let j = 1; j < q; j++) {
        let scores: number[]
        if (strategy === 'thompson') {
          scores = toFlat(neg(asTensor(batchDraws[j] as number[])))
        } else if (joint !== undefined) {
          const draws = normal(foldIn(foldIn(key, 5), j), [QEI_SAMPLES, j + 1])
          scores = toFlat(batchExpectedImprovement(mean, joint, batchIndices, best, draws))
          // A point twice in a batch adds nothing.
          for (const i of batchIndices) scores[i] = Number.NEGATIVE_INFINITY
        } else {
          const last = batch.at(-1) as number[]
          const believed = current.predict(toUnit([last])).mean[0] ?? 0
          const lie =
            strategy === 'kriging-believer'
              ? believed
              : strategy === 'constant-liar-min'
                ? Math.min(...modelY)
                : strategy === 'constant-liar-max'
                  ? Math.max(...modelY)
                  : meanOf(modelY)
          xs.push(last)
          ys.push(lie)
          fantasies.push(natural(lie))
          current = surrogate.conditionedOn(xs, ys)
          const p = current.predict(gridUnit)
          if (kind === 'thompson') {
            scores = toFlat(neg(asTensor(current.draws(p.mean, [foldIn(foldIn(key, 2), j)])[0] as number[])))
          } else {
            const improved = Math.min(best, ...(constraints.length === 0 ? fantasies : []))
            // The constraint models believe their own means at the points already picked.
            constraintModels = constraintModels?.map((m) => {
              if (m === undefined) return m
              const at = m.model.predict(toUnit([last])).mean[0] ?? 0
              const more = { x: [...m.x, last], values: [...m.values, at] }
              return { model: m.model.conditionedOn(more.x, more.values), ...more }
            })
            const chance =
              constraintModels === undefined ? undefined : limits?.on(constraintModels.map((m) => m?.model))
            if (bestAt === undefined && chance !== undefined) scores = chance
            else {
              const score = (acquire as Acquisition)(asTensor(p.mean), asTensor(p.std), improved)
              scores = toFlat(chance === undefined ? score : mul(score, asTensor(chance)))
            }
          }
        }
        const index = argmaxOf(open(scores))
        batch.push(grid[index] as number[])
        batchIndices.push(index)
        batchAcquisition.push(scores)
      }
      extra = { batch, batchIndices, batchAcquisition, fantasies }
    }
    return {
      ...extra,
      ...(probability === undefined
        ? {}
        : { constraintValues: c, probabilityFeasible: probability, feasible: feasible.length }),
      ...(interleave === 0 ? {} : { random }),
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
      bestX: bestAt === undefined ? [] : (x[bestAt] as number[]),
      hyper: surrogate.hyper,
      evaluations: y.length,
      tally: tallyOf(y),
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
      batch: q,
      batchStrategy: q > 1 ? strategy : null,
      surrogate: forest === undefined ? 'gp' : 'forest',
      constraints: constraints.length,
      logCost,
      interleaveRandom: interleave,
    },
    schema: channels({
      metrics: {
        best: { description: bayesianOptimisationChannels.best.description, direction: 'lower' },
        value: {
          description: bayesianOptimisationChannels.value.description,
          direction: 'lower',
          quantity: 'objective',
        },
        evaluations: { description: bayesianOptimisationChannels.evaluations.description, quantity: 'evaluations' },
        ...(kind === 'ucb' ? { beta: { description: bayesianOptimisationChannels.beta.description } } : {}),
        ...(constraints.length === 0
          ? {}
          : { feasible: { description: bayesianOptimisationChannels.feasible.description } }),
        ...(interleave === 0 ? {} : { random: { description: bayesianOptimisationChannels.random.description } }),
      },
      tensors: {
        mean: { role: 'state', description: bayesianOptimisationChannels.mean.description, shape: [grid.length] },
        sd: { role: 'state', description: bayesianOptimisationChannels.sd.description, shape: [grid.length] },
        acquisition: {
          role: 'state',
          description: bayesianOptimisationChannels.acquisition.description,
          shape: [grid.length],
        },
        point: { role: 'state', description: bayesianOptimisationChannels.point.description, shape: ['points', d] },
        ...(constraints.length === 0
          ? {}
          : {
              probabilityFeasible: {
                role: 'state',
                description: bayesianOptimisationChannels.probabilityFeasible.description,
                shape: [grid.length],
              },
            }),
      },
    }),
    init: (key) => {
      const x = design(foldIn(key, 0))
      const y = x.map((p, i) => evaluate(p, foldIn(foldIn(key, 1), i)))
      return propose(0, x, y, constraints.length === 0 ? [] : constrain(x, foldIn(key, 3)), foldIn(key, 2))
    },
    step: (s, ctx) => {
      const points = s.batch ?? [s.next]
      const values = points.map((p, j) => evaluate(p, j === 0 ? foldIn(ctx.key, 0) : foldIn(foldIn(ctx.key, 0), j)))
      const c =
        constraints.length === 0 ? [] : [...(s.constraintValues ?? []), ...constrain(points, foldIn(ctx.key, 2))]
      return propose(s.t + 1, [...s.x, ...points], [...s.y, ...values], c, foldIn(ctx.key, 1))
    },
    tally: (s) => s.tally,
    observe: (s): ObservationOf<BayesianOptimisationChannels> => ({
      metrics: {
        best: s.best,
        value: s.y.at(-1) ?? Number.NaN,
        evaluations: s.evaluations,
        ...(s.beta === undefined ? {} : { beta: s.beta }),
        ...(s.feasible === undefined ? {} : { feasible: s.feasible }),
        ...(s.random === undefined ? {} : { random: s.random ? 1 : 0 }),
      },
      tensors: {
        mean: { role: 'state', value: s.mean },
        sd: { role: 'state', value: s.sd },
        acquisition: { role: 'state', value: s.acquisition },
        // Every step after the first adds a batch of q points to those seen.
        point: { role: 'state', value: asTensor((s.t === 0 ? s.x : s.x.slice(-q)) as number[][]) },
        ...(s.probabilityFeasible === undefined
          ? {}
          : { probabilityFeasible: { role: 'state' as const, value: s.probabilityFeasible } }),
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as BayesianOptimisationState,
  }
}
