/**
 * Soft decision trees: a full binary tree of fixed depth whose every internal node is a smooth gate, the probability of
 * sending a row right, σ((w.x - t) / T) for a unit direction w, a threshold t and a temperature T, and whose leaves hold a
 * constant (class logits or a mean). The prediction is the leaf values weighted by the probability of reaching each leaf, so
 * the whole tree, gates and leaves together, is one differentiable function of its parameters, a hierarchical mixture of
 * experts with constant experts (Jordan and Jacobs 1994; Frosst and Hinton 2017). It is fitted jointly by any solver of
 * `smoothSolvers` on the log loss (or squared error) plus a ridge on the leaves, from the greedy oblique tree of
 * `oblique.ts` or from random gates, optionally cooling the temperature through a schedule. As T falls the gates harden
 * and the tree becomes an ordinary oblique tree: `harden` returns it.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type FittedFacts,
  type LearnData,
  matrixView,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
  type Verbs,
  withDefaultScore,
} from '../estimator/index.ts'
import { checkOptions as checkFactoryOptions } from '../estimator/options.ts'
import { type SlotState, type SmoothProblem, slotAlgorithm, smoothSolverConfig, smoothSolvers } from '../optim/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  asTensor,
  div,
  eye,
  fromStorage,
  full,
  greater,
  item,
  log,
  matmul,
  mean,
  mul,
  oneHot,
  ones,
  reshape,
  sigmoid,
  sliceAxis,
  softmax,
  sqrt,
  square,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSchema,
  type RealSteps,
  stepChannels,
  steps,
  type TensorSteps,
} from '../trace/index.ts'
import {
  SOFT_TREE_FIT,
  SOFT_TREE_PREDICT,
  type SoftTreeFitChannels,
  type SoftTreePredictChannels,
  softTreeIterateChannels,
} from './channels.ts'
import { type TreeData, treeData } from './grow.ts'
import { type ObliqueTree, obliqueTreeClassifier, obliqueTreeDefaults, obliqueTreeRegressor } from './oblique.ts'

/** The hyperparameters of the soft tree estimators. */
export interface SoftTreeHyper {
  /** The depth of the full tree: 2^depth leaves and 2^depth - 1 gates (default 2). */
  readonly depth: number
  /**
   * The temperature of the gates in units of the mean standard deviation of the features (default 0.25): a row one
   * temperature from a hyperplane is sent right with probability 0.73. A list is a schedule: each value is fitted in turn,
   * warm-started from the last, and the final one is the tree's own; the stages before it run when the fit starts.
   */
  readonly temperature: number | readonly number[]
  /** The ridge penalty on the leaf values, as half the penalty times their squared norm (default 1e-3). */
  readonly ridge: number
  /** The starting gates: the greedy `'oblique'` tree of the same depth, or `'random'` directions through the data's centre. */
  readonly init: 'oblique' | 'random'
  /** How the loss is minimised: a value of `smoothSolvers.space` (default L-BFGS at `tol`). */
  readonly solver?: SpaceValue
  /** The most steps of each stage (default 200). */
  readonly maxIterations: number
  /** The gradient tolerance, on the largest entry (default 1e-6). */
  readonly tol: number
}

/** The fitted parameters of a soft tree: gates and leaves in heap order, as plain JSON. */
export type SoftTreeParams = {
  readonly task: 'classification' | 'regression'
  readonly classes: number[]
  readonly nFeatures: number
  readonly depth: number
  /** The unit normal of each gate, `[2^depth - 1][d]`, level by level (the root first). */
  readonly direction: number[][]
  readonly threshold: number[]
  /** The leaves left to right: class logits `[k]`, or the mean in a one-entry list. */
  readonly leaves: number[][]
  /** The temperature, in units of `scale`, the tree was fitted at (the last of a schedule). */
  readonly temperature: number
  /** The mean standard deviation of the training features, the unit of the temperature. */
  readonly scale: number
  /** The loss at the fit. */
  readonly objective: number
}

/** What the soft tree reads of its data, prepared once: features, targets, weights. */
interface Prepared {
  readonly data: TreeData
  readonly x: Tensor
  /** One-hot labels for a classifier, the targets `[n]` for a regressor. */
  readonly target: Tensor
  /** The weights, normalised to sum to one. */
  readonly w: Tensor
  readonly n: number
  readonly d: number
  /** Values per leaf: the classes, or one. */
  readonly outputs: number
  readonly scale: number
}

function prepareData(learn: LearnData, classifier: boolean, who: string): Prepared {
  const data = treeData(learn, classifier, who)
  const { n, d } = data.x
  if (data.x.data.some(Number.isNaN)) throw new OmaiError('value', `${who}: soft trees do not take missing values`)
  const x = fromStorage(data.x.data, [n, d], 'float64')
  const total = data.w.reduce((a, b) => a + b, 0)
  if (!(total > 0)) throw new OmaiError('value', `${who}: the sample weights sum to zero`)
  const w = div(fromStorage(data.w, [n], 'float64'), total) as Tensor
  const target = classifier
    ? (oneHot(fromStorage(data.y, [n], 'float64'), data.classes.length) as Tensor)
    : fromStorage(data.y, [n], 'float64')
  const deviation = item(mean(sqrt(mean(square(sub(x, mean(x, 0))), 0)))) as number
  return {
    data,
    x,
    target,
    w,
    n,
    d,
    outputs: classifier ? data.classes.length : 1,
    scale: deviation > 0 ? deviation : 1,
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The tree as a function of its parameters

const gateCount = (depth: number): number => 2 ** depth - 1

/** Split a packed parameter vector into the gate directions `[m, d]`, thresholds `[m]` and leaf values `[L, outputs]`. */
function unpack(theta: Value, depth: number, d: number, outputs: number): { w: Value; t: Value; leaves: Value } {
  const m = gateCount(depth)
  const leaves = 2 ** depth
  return {
    w: reshape(sliceAxis(theta, 0, 0, m * d), [m, d]),
    t: sliceAxis(theta, 0, m * d, m * d + m),
    leaves: reshape(sliceAxis(theta, 0, m * d + m, m * d + m + leaves * outputs), [leaves, outputs]),
  }
}

/** The probability of going right at every gate for every row, `[n, m]`; at temperature 0 the hard 0 or 1. */
function gatesOf(x: Value, w: Value, t: Value, temperature: number): Value {
  const unit = div(w, add(sqrt(sum(square(w), 1, true)), 1e-12))
  const z = sub(matmul(x, swapaxes(unit, 0, 1)), t)
  return temperature > 0 ? sigmoid(div(z, temperature)) : where(greater(z, 0), 1, 0)
}

/** The probability of reaching each leaf, `[n, 2^depth]`, leaves left to right: the gates multiplied down the tree. */
function reachOf(g: Value, depth: number, n: number): Value {
  let reach: Value = ones([n, 1])
  for (let level = 0; level < depth; level++) {
    const first = 2 ** level - 1
    const right = sliceAxis(g, 1, first, first + 2 ** level)
    reach = reshape(stack([mul(reach, sub(1, right)), mul(reach, right)], 2), [n, 2 ** (level + 1)])
  }
  return reach
}

/**
 * The prediction of a soft tree: the class probabilities `[n, k]` of a classifier, the means `[n]` of a regressor.
 */
function outputsOf(
  x: Value,
  theta: Value,
  depth: number,
  d: number,
  outputs: number,
  classifier: boolean,
  temperature: number,
  n: number,
): { prediction: Value; reach: Value } {
  const { w, t, leaves } = unpack(theta, depth, d, outputs)
  const reach = reachOf(gatesOf(x, w, t, temperature), depth, n)
  const values = classifier ? softmax(leaves, -1) : leaves
  const mixed = matmul(reach, values)
  return { prediction: classifier ? mixed : reshape(mixed, [n]), reach }
}

/**
 * The loss of the tree as a function of the packed parameters, optionally over a batch of rows (for the stochastic
 * solvers): the weighted mean negative log probability of the right class (or half the squared error), plus the ridge on
 * the leaf values.
 */
function lossOf(
  p: Prepared,
  classifier: boolean,
  depth: number,
  temperature: number,
  ridge: number,
): (theta: Value, batch?: readonly number[]) => Value {
  return (theta, batch) => {
    const x = batch === undefined ? p.x : (take(p.x, batch, 0) as Tensor)
    const target = batch === undefined ? p.target : (take(p.target, batch, 0) as Tensor)
    const weights = batch === undefined ? p.w : (take(p.w, batch, 0) as Tensor)
    const wb = batch === undefined ? weights : div(weights, sum(weights))
    const n = batch === undefined ? p.n : batch.length
    const { prediction } = outputsOf(x, theta, depth, p.d, p.outputs, classifier, temperature, n)
    const penalty = mul(sum(square(unpack(theta, depth, p.d, p.outputs).leaves)), ridge / 2)
    const fit = classifier
      ? mul(sum(mul(wb, log(add(sum(mul(prediction, target), 1), 1e-12)))), -1)
      : mul(sum(mul(wb, square(sub(prediction, target)))), 0.5)
    return add(fit, penalty)
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The start

/** The gates of the greedy oblique tree, laid out in heap order; a node the tree did not split gets a median split of its rows. */
function gatesFromOblique(
  tree: ObliqueTree,
  p: Prepared,
  depth: number,
): { direction: number[][]; threshold: number[] } {
  const m = gateCount(depth)
  const direction: number[][] = Array.from({ length: m }, () => [])
  const threshold = toArray(zeros([m])) as number[]
  const fallback =
    (tree.direction[0] as number[]).length > 0
      ? (tree.direction[0] as number[])
      : ((toArray(eye(p.d)) as number[][])[0] as number[])
  // The loops below, and in leavesFrom, are one pass over the rows to place a start: raw buffers cost less than tensor calls here.
  const project = (row: number, w: readonly number[]): number =>
    w.reduce((a, wj, j) => a + wj * (p.data.x.data[row * p.d + j] as number), 0)
  const fill = (heap: number, level: number, node: number, rows: number[]): void => {
    if (level === depth) return
    const split = node >= 0 && (tree.left[node] as number) >= 0
    const w = split ? (tree.direction[node] as number[]) : fallback
    let t = split ? (tree.threshold[node] as number) : 0
    if (!split && rows.length > 0) {
      const sorted = rows.map((row) => project(row, w)).sort((a, b) => a - b)
      t =
        ((sorted[Math.floor((sorted.length - 1) / 2)] as number) +
          (sorted[Math.ceil((sorted.length - 1) / 2)] as number)) /
        2
    }
    direction[heap] = [...w]
    threshold[heap] = t
    const lows = rows.filter((row) => project(row, w) <= t)
    const highs = rows.filter((row) => project(row, w) > t)
    fill(2 * heap + 1, level + 1, split ? (tree.left[node] as number) : -1, lows)
    fill(2 * heap + 2, level + 1, split ? (tree.right[node] as number) : -1, highs)
  }
  fill(
    0,
    0,
    0,
    Array.from({ length: p.n }, (_, i) => i),
  )
  return { direction, threshold }
}

/** The leaves a set of gates gives: class log-proportions (smoothed by one) or means of the rows each leaf receives by hard routing. */
function leavesFrom(
  direction: number[][],
  threshold: number[],
  p: Prepared,
  classifier: boolean,
  depth: number,
): number[][] {
  const leaves = 2 ** depth
  const m = gateCount(depth)
  const stats = Array.from({ length: leaves }, () => new Float64Array(p.outputs + 1))
  for (let row = 0; row < p.n; row++) {
    let heap = 0
    for (let level = 0; level < depth; level++) {
      const w = direction[heap] as number[]
      const z =
        w.reduce((a, wj, j) => a + wj * (p.data.x.data[row * p.d + j] as number), 0) - (threshold[heap] as number)
      heap = 2 * heap + (z > 0 ? 2 : 1)
    }
    const s = stats[heap - m] as Float64Array
    const weight = p.data.w[row] as number
    if (classifier) s[p.data.y[row] as number] = (s[p.data.y[row] as number] as number) + weight
    else {
      s[0] = (s[0] as number) + weight * (p.data.y[row] as number)
      s[1] = (s[1] as number) + weight
    }
  }
  const overall = p.data.y.reduce((a, v, i) => a + v * (p.data.w[i] as number), 0) / p.data.w.reduce((a, b) => a + b, 0)
  return stats.map((s) => {
    if (!classifier) return [(s[1] as number) > 0 ? (s[0] as number) / (s[1] as number) : overall]
    const total = Array.from(s.subarray(0, p.outputs)).reduce((a, b) => a + b, 0)
    return Array.from(s.subarray(0, p.outputs), (c) => Math.log((c + 1) / (total + p.outputs)))
  })
}

/** The packed starting parameters. */
function startOf(p: Prepared, classifier: boolean, h: SoftTreeHyper, key: Key): number[] {
  const m = gateCount(h.depth)
  let direction: number[][]
  let threshold: number[]
  if (h.init === 'oblique') {
    const labels = classifier ? Float64Array.from(p.data.y, (c) => p.data.classes[c] as number) : p.data.y
    const grown = (classifier ? obliqueTreeClassifier : obliqueTreeRegressor)({
      ...obliqueTreeDefaults,
      maxDepth: h.depth,
      splitter: 'logistic',
      criterion: classifier ? 'gini' : 'squared_error',
    }).fit(
      { x: p.x, y: fromStorage(labels, [p.n], 'float64'), weights: fromStorage(p.data.w, [p.n], 'float64') },
      { key: foldIn(key, 12) },
    )
    ;({ direction, threshold } = gatesFromOblique(grown.params, p, h.depth))
  } else {
    const draws = normal(foldIn(key, 11), [m, p.d])
    const unit = div(draws, sqrt(sum(square(draws), 1, true)))
    direction = toArray(unit) as number[][]
    // Each gate passes through the centre of the data.
    threshold = Array.from(toFlat(matmul(unit, reshape(mean(p.x, 0), [p.d, 1]))))
  }
  const leaves = leavesFrom(direction, threshold, p, classifier, h.depth)
  return [...direction.flat(), ...threshold, ...leaves.flat()]
}

// ---------------------------------------------------------------------------------------------------------------
// The fit as an algorithm over the solver slot

/**
 * The state of {@link softTreeAlgorithm}: the packed parameters, the loss and the solver's state, and, under a cooling
 * schedule, the stage of the schedule, the steps taken in it and where it started.
 */
export interface SoftTreeState extends SlotState {
  /** The gate directions, the thresholds, then the leaves, row-major. */
  readonly x: number[]
  readonly value: number
  readonly evaluations: number
  readonly stalled: boolean
  /** The stage of a schedule of temperatures (absent with one temperature). */
  readonly stage?: number
  /** The steps taken in the stage. */
  readonly stageStep?: number
  /** The parameters the stage started from. */
  readonly start?: number[]
}

/** The options of {@link softTreeAlgorithm}: the hyperparameters of the estimators and the task. */
export interface SoftTreeOptions extends SoftTreeHyper {
  readonly classifier: boolean
}

const soft = (h: Partial<SoftTreeHyper>): SoftTreeHyper => ({
  depth: h.depth ?? 2,
  temperature: h.temperature ?? 0.25,
  ridge: h.ridge ?? 1e-3,
  init: h.init ?? 'oblique',
  maxIterations: h.maxIterations ?? 200,
  tol: h.tol ?? 1e-6,
  solver: h.solver ?? smoothSolverConfig({ kind: 'lbfgs', gradTol: h.tol ?? 1e-6 }),
})

const stagesOf = (h: SoftTreeHyper): number[] =>
  typeof h.temperature === 'number' ? [h.temperature] : [...h.temperature]

function checkOptions(h: SoftTreeHyper, who: string): void {
  if (!(Number.isInteger(h.depth) && h.depth >= 1 && h.depth <= 10))
    throw new OmaiError('value', `${who}: depth must be an integer from 1 to 10, got ${h.depth}`)
  const stages = stagesOf(h)
  if (stages.length === 0 || stages.some((t) => !(t > 0 && Number.isFinite(t))))
    throw new OmaiError(
      'value',
      `${who}: temperatures must be positive and finite, got ${JSON.stringify(h.temperature)}`,
    )
  if (!(h.ridge >= 0)) throw new OmaiError('value', `${who}: ridge must be non-negative, got ${h.ridge}`)
}

/**
 * The soft tree's loss as a smooth problem for the solver slot: the unknowns are the gate directions (a row per gate, level
 * by level), the thresholds and the leaves, packed in that order; the objective is the weighted mean log loss (or half the
 * mean squared error) plus a ridge on the leaves, and it sums over rows, so the stochastic solvers can draw batches.
 *
 * @param data - Features, targets and optional weights.
 * @param options - `classifier`, `depth`, `temperature` (one value; the last of a schedule), `ridge`, `init`.
 * @param key - Draws the random start.
 * @returns The problem, started at the oblique tree's gates or at random ones.
 * @throws OmaiError with code `value` for a depth outside 1 to 10, a non-positive temperature or missing values.
 * @index function Soft decision tree loss as a smooth problem.
 * @example
 * ```ts
 * import { softTreeProblem } from 'omai-engine/trees'
 * import { key } from 'omai-engine/random'
 * const data = { x: [[0, 0], [2, 0], [0, 2], [1, 1.5], [3, 3], [4, 1], [1, 4], [3.5, 2]], y: [0, 0, 0, 0, 1, 1, 1, 1] }
 * softTreeProblem(data, { classifier: true, depth: 2, temperature: 0.25, ridge: 1e-3, init: 'oblique', maxIterations: 10, tol: 1e-6 }, key(0)).x0.length // => 17
 * ```
 */
export function softTreeProblem(
  data: LearnData,
  options: SoftTreeOptions,
  key: Key,
): SmoothProblem & { readonly x0: number[] } {
  const h = soft(options)
  checkOptions(h, 'softTree')
  const p = prepareData(data, options.classifier, 'softTree')
  const temperature = (stagesOf(h).at(-1) as number) * p.scale
  const loss = lossOf(p, options.classifier, h.depth, temperature, h.ridge)
  return {
    objective: ((theta: unknown, batch?: readonly number[]) =>
      loss(theta as Value, batch)) as SmoothProblem['objective'],
    x0: startOf(p, options.classifier, h, key),
    batches: { n: p.n },
  }
}

const schema = {
  metrics: {
    objective: {
      description: 'the loss: mean log loss or half squared error, plus the leaf ridge',
      direction: 'lower' as const,
      quantity: 'objective' as const,
    },
  },
  tensors: {},
}

function stageAlgorithm(
  p: Prepared,
  h: SoftTreeHyper,
  classifier: boolean,
  temperature: number,
  start: number[],
  key: Key,
): Algorithm<SoftTreeState> {
  const m = gateCount(h.depth)
  const leaves = 2 ** h.depth
  const loss = lossOf(p, classifier, h.depth, temperature * p.scale, h.ridge)
  const problem: SmoothProblem = {
    objective: ((theta: unknown, batch?: readonly number[]) =>
      loss(theta as Value, batch)) as SmoothProblem['objective'],
    x0: start,
    batches: { n: p.n },
  }
  const solver = h.solver ?? smoothSolverConfig({ kind: 'lbfgs', gradTol: h.tol })
  return slotAlgorithm<SoftTreeState>({
    name: 'soft-tree',
    config: { depth: h.depth, temperature, ridge: h.ridge, solver } as never,
    schema: {
      metrics: schema.metrics,
      tensors: channelSchema(softTreeIterateChannels).tensors,
    },
    problem,
    solver,
    key,
    tol: h.tol,
    view: (r, evaluations, stalled) => ({ x: Array.from(r.x), value: r.value, evaluations, stalled }),
    observe: (s) => ({
      metrics: { objective: s.value },
      tensors: {
        gates: {
          role: 'param',
          value: Array.from({ length: m }, (_, g) => [
            ...s.x.slice(g * p.d, (g + 1) * p.d),
            s.x[m * p.d + g] as number,
          ]).flat(),
          shape: [m, p.d + 1],
        },
        leaves: { role: 'param', value: s.x.slice(m * p.d + m), shape: [leaves, p.outputs] },
      },
    }),
  })
}

function softTreeAlgorithmOf(p: Prepared, h: SoftTreeHyper, classifier: boolean, key: Key): Algorithm<SoftTreeState> {
  checkOptions(h, 'softTree')
  const stages = stagesOf(h)
  const first = startOf(p, classifier, h, key)
  if (stages.length === 1) return stageAlgorithm(p, h, classifier, stages[0] as number, first, key)
  // A cooling schedule is one algorithm in phases: each stage runs to its own stop or its budget of iterations, and the
  // next starts where it ended, so the session steps through every stage. A stage's solver is made when it starts.
  const last = stages.length - 1
  const made = new Map<number, Algorithm<SoftTreeState>>()
  const stageOf = (stage: number, start: number[]): Algorithm<SoftTreeState> => {
    let algorithm = made.get(stage)
    if (algorithm === undefined) {
      algorithm = stageAlgorithm(p, h, classifier, stages[stage] as number, start, foldIn(key, 100 + stage))
      made.set(stage, algorithm)
    }
    return algorithm
  }
  const of = (s: SoftTreeState): Algorithm<SoftTreeState> => stageOf(s.stage ?? 0, s.start ?? first)
  const begin = (stage: number, start: number[], k: Key): SoftTreeState => ({
    ...stageOf(stage, start).init(k),
    stage,
    stageStep: 0,
    start,
  })
  const base = stageOf(0, first)
  return {
    ...base,
    config: { depth: h.depth, temperature: stages, ridge: h.ridge, solver: h.solver ?? null } as never,
    init: (k) => begin(0, first, k),
    step: (s, ctx) => {
      const stage = s.stage ?? 0
      const algorithm = of(s)
      const stageStep = (s.stageStep ?? 0) + 1
      const next: SoftTreeState = { ...algorithm.step(s, ctx), stage, stageStep, start: s.start ?? first }
      const ended = algorithm.done?.(next, stageStep) !== undefined || stageStep >= h.maxIterations
      if (stage === last || !ended || !Number.isFinite(next.value)) return next
      return begin(stage + 1, next.x, foldIn(key, 200 + stage))
    },
    done: (s) => {
      const stage = s.stage ?? 0
      const stageStep = s.stageStep ?? 0
      if (!Number.isFinite(s.value)) return 'diverged'
      if (stage < last) return undefined
      // The last stage ends by its own test, or by its budget of iterations as every stage does.
      return of(s).done?.(s, stageStep) ?? (stageStep >= h.maxIterations ? 'completed' : undefined)
    },
    reason: (s, _t, status) => {
      const stageStep = s.stageStep ?? 0
      const own = of(s).reason?.(s, stageStep, status)
      if (own !== undefined) return own
      return status === 'completed'
        ? `the last stage of the schedule took its ${h.maxIterations} iterations`
        : status === 'diverged'
          ? 'the loss is not finite'
          : undefined
    },
    observe: (s, t) => of(s).observe?.(s, s.stageStep ?? t) ?? {},
  }
}

/** What {@link softTreeAlgorithm} writes. */
export interface SoftTreeChannels {
  readonly objective: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly gates: TensorSteps<'float64'>
  readonly leaves: TensorSteps<'float64'>
}

/**
 * The channels of {@link softTreeAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { softTreeChannels } from 'omai-engine/trees'
 * Object.keys(softTreeChannels) // => ['objective', 'gradNorm', 'step', 'gates', 'leaves']
 * ```
 */
export const softTreeChannels: ChannelTable<SoftTreeChannels> = {
  objective: stepChannels.real('the loss: mean log loss or half squared error, plus the leaf ridge', 'lower'),
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
  ),
  step: stepChannels.real('the length of the last step'),
  ...softTreeIterateChannels,
}

/**
 * The soft tree fit as an algorithm over the solver slot: any solver of `smoothSolvers` (L-BFGS by default) minimises the loss
 * from the starting gates, one iteration per step. A schedule of temperatures is fitted in phases of the one algorithm: each
 * stage runs to its own stop or `maxIterations`, the next starts where it ended, and the state carries the stage. It logs the loss, the gradient norm and step, and the tensors `gates` (each gate's unit direction
 * then threshold, `[2^depth - 1, d + 1]`) and `leaves`.
 *
 * @param data - Features, targets and optional weights.
 * @param options - The task and the hyperparameters of {@link softTreeClassifier}.
 * @param key - Draws the random start.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a depth outside 1 to 10, a non-positive temperature or missing values.
 * @index algorithm Fit a soft decision tree.
 * @example
 * ```ts
 * import { softTreeAlgorithm } from 'omai-engine/trees'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const data = { x: [[0, 0], [2, 0], [0, 2], [1, 1.5], [3, 3], [4, 1], [1, 4], [3.5, 2]], y: [0, 0, 0, 0, 1, 1, 1, 1] }
 * const algorithm = softTreeAlgorithm(data, { classifier: true, depth: 1, temperature: 0.25, ridge: 1e-3, init: 'oblique', maxIterations: 50, tol: 1e-6 }, key(0))
 * runAlgorithm(algorithm, { maxSteps: 50, key: key(0) }).state.value < 0.3 // => true
 * ```
 */
export function softTreeAlgorithm(
  data: LearnData,
  options: SoftTreeOptions,
  key: Key,
): Algorithm<SoftTreeState, keyof SoftTreeChannels> {
  const h = soft(options)
  return softTreeAlgorithmOf(prepareData(data, options.classifier, 'softTree'), h, options.classifier, key)
}

// ---------------------------------------------------------------------------------------------------------------
// The fitted tree

/** The verbs of a fitted soft tree. */
export interface SoftTreeVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike, temperature?: number) => Tensor
  readonly predictProba?: (x: TensorLike, temperature?: number) => Tensor
  /** The probability of going right at each gate, `[m, gates]`, at the fitted temperature or another (0: hard). */
  readonly gates: (x: TensorLike, temperature?: number) => Tensor
  /** The probability of reaching each leaf, `[m, leaves]`, leaves left to right; rows sum to one. */
  readonly reach: (x: TensorLike, temperature?: number) => Tensor
  /** The tree as T goes to zero: an oblique tree (gates hard, leaf values as fitted; an inner node holds the mean of its leaves). */
  readonly harden: () => ObliqueTree
  readonly depth: number
  readonly nFeaturesIn: number
}

function hardened(p: SoftTreeParams): ObliqueTree {
  const m = gateCount(p.depth)
  const leafCount = 2 ** p.depth
  const total = m + leafCount
  const classifier = p.task === 'classification'
  const leafValue = (row: readonly number[]): number[] =>
    classifier ? (toArray(softmax(asTensor(row))) as number[]) : [row[0] as number]
  const value: number[][] = Array.from({ length: total }, () => [])
  p.leaves.forEach((row, i) => {
    value[m + i] = leafValue(row)
  })
  // An inner node holds the mean of its two children, bottom up.
  for (let node = m - 1; node >= 0; node--) {
    const [a, b] = [value[2 * node + 1] as number[], value[2 * node + 2] as number[]]
    value[node] = a.map((v, k) => (v + (b[k] as number)) / 2)
  }
  const inner = (offset: number): number[] => toArray(add(mul(arange(m), 2), offset)) as number[]
  const none = toArray(full([leafCount], -1)) as number[]
  return {
    task: p.task,
    classes: [...p.classes],
    nFeatures: p.nFeatures,
    direction: [...p.direction.map((w) => [...w]), ...Array.from({ length: leafCount }, () => [])],
    threshold: [...p.threshold, ...(toArray(zeros([leafCount])) as number[])],
    left: [...inner(1), ...none],
    right: [...inner(2), ...none],
    value,
    impurity: value.map((v, i) => (i >= m && classifier ? 1 - v.reduce((a, c) => a + c * c, 0) : 0)),
    nSamples: toArray(zeros([total])) as number[],
  }
}

/** The steps of a soft tree's prediction: one pass through the gates, then the answers. */
function softChain<A>(p: SoftTreeParams): Chain<A, SoftTreePredictChannels, number> {
  const classifier = p.task === 'classification'
  const outputs = classifier ? p.classes.length : 1
  const theta = asTensor([...p.direction.flat(), ...p.threshold, ...p.leaves.flat()]) as Tensor
  return (x, step, temperature) => {
    const pass = step('gates', () => {
      const view = matrixView(x, 'softTree', { nFeatures: p.nFeatures })
      const xs = fromStorage(view.data, [view.n, view.d], 'float64')
      const { w, t } = unpack(theta, p.depth, p.nFeatures, outputs)
      const T = (temperature ?? p.temperature) * p.scale
      const out = outputsOf(xs, theta, p.depth, p.nFeatures, outputs, classifier, T, view.n)
      return { ...out, g: gatesOf(xs, w, t, T) }
    })
    const predicted = step('predicted', () =>
      classifier ? (take(asTensor(p.classes), argmax(pass().prediction, 1)) as Tensor) : (pass().prediction as Tensor),
    )
    const answers = classifier ? { predicted, proba: step('proba', () => pass().prediction as Tensor) } : { predicted }
    return {
      answers: answers as unknown as PredictChain<A, SoftTreePredictChannels>['answers'],
      channels: {
        'query/gates': step('query/gates', () => pass().g as Tensor<'float64'>),
        'query/reach': step('query/reach', () => pass().reach as Tensor<'float64'>),
      },
    }
  }
}

/** A soft tree's chain with timing off, for verbs made outside an estimator. */
function chainOfSoft(
  p: SoftTreeParams,
): (x: TensorLike, temperature?: number) => PredictChain<ClassifierAnswers, SoftTreePredictChannels> {
  const chain = softChain<ClassifierAnswers>(p)
  return (x, temperature) => chain(x, steps(), temperature)
}

/**
 * The verbs of a soft tree from its parameters.
 *
 * @param p - The parameters.
 * @returns Predictions, probabilities, gates, leaf reach probabilities and the hardened tree.
 * @example
 * ```ts
 * import { softTreeVerbs } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const p = { task: 'regression' as const, classes: [], nFeatures: 1, depth: 1, direction: [[1]], threshold: [0], leaves: [[-1], [1]], temperature: 0.1, scale: 1, objective: 0 }
 * Array.from(toFlat(softTreeVerbs(p).predict([[-5], [5]])), Math.round) // => [-1, 1]
 * ```
 */
export function softTreeVerbs(
  p: SoftTreeParams,
  chain: (
    x: TensorLike,
    temperature?: number,
  ) => PredictChain<ClassifierAnswers, SoftTreePredictChannels> = chainOfSoft(p),
): SoftTreeVerbs {
  const classifier = p.task === 'classification'
  return {
    predict: (x, temperature) => chain(x, temperature).answers.predicted(),
    ...(classifier
      ? {
          predictProba: (x: TensorLike, temperature?: number) => chain(x, temperature).answers.proba(),
          classes: p.classes,
        }
      : {}),
    gates: (x, temperature) => chain(x, temperature).channels['query/gates'](),
    reach: (x, temperature) => chain(x, temperature).channels['query/reach'](),
    harden: () => hardened(p),
    depth: p.depth,
    nFeaturesIn: p.nFeatures,
  }
}

/** A soft tree estimator over its answers `A`; its queries take a temperature. */
type ObservableSoft<A> = ObservableEstimator<
  SoftTreeHyper,
  SoftTreeState,
  SoftTreeParams,
  SoftTreeVerbs,
  never,
  A,
  SoftTreeFitChannels,
  SoftTreePredictChannels,
  NoChannels,
  NoChannels,
  number
>

/** The soft classification tree's type. */
export type SoftClassifierEstimator = ObservableSoft<ClassifierAnswers>

/** The soft regression tree's type. */
export type SoftRegressorEstimator = ObservableSoft<RegressorAnswers>

/** Either soft tree estimator. */
export type SoftTreeEstimator = SoftClassifierEstimator | SoftRegressorEstimator

function softEstimator<A>(name: string, classifier: boolean, hyper: Partial<SoftTreeHyper>): ObservableSoft<A> {
  const prepared = new WeakMap<LearnData, Prepared>()
  const prepare = (learn: LearnData): Prepared => {
    const cached = prepared.get(learn)
    if (cached !== undefined) return cached
    const p = prepareData(learn, classifier, name)
    prepared.set(learn, p)
    return p
  }
  const defaults = soft(hyper)
  return observable<
    SoftTreeHyper,
    SoftTreeState,
    SoftTreeParams,
    SoftTreeVerbs,
    never,
    A,
    SoftTreeFitChannels,
    SoftTreePredictChannels,
    NoChannels,
    NoChannels,
    number
  >({
    name,
    kind: classifier ? 'classifier' : 'regressor',
    defaults,
    hyperSpace: (h) =>
      dict({
        depth: int(1, 6, { default: h.depth, label: 'depth' }),
        ...(typeof h.temperature === 'number'
          ? { temperature: real(1e-3, 10, { default: h.temperature, log: true, label: 'gate temperature' }) }
          : {}),
        ridge: real(1e-8, 10, { default: h.ridge, log: true, label: 'leaf ridge' }),
        init: choice(['oblique', 'random'] as const, { default: h.init, label: 'start' }),
        solver: smoothSolvers.space,
      }),
    algorithm: (learn, h, key) => softTreeAlgorithmOf(prepare(learn), soft(h), classifier, key),
    // Each stage of a schedule has its own budget of iterations.
    maxSteps: (h) => h.maxIterations * stagesOf(soft(h)).length,
    params: (s, learn, h) => {
      const p = prepare(learn)
      const m = gateCount(h.depth)
      const stages = stagesOf(soft(h))
      const gates = s.x.slice(0, m * p.d)
      const unit = Array.from({ length: m }, (_, g) => {
        const row = gates.slice(g * p.d, (g + 1) * p.d)
        const length = Math.sqrt(row.reduce((a, v) => a + v * v, 0)) + 1e-12
        return row.map((v) => v / length)
      })
      const outputs = p.outputs
      return {
        task: classifier ? 'classification' : 'regression',
        classes: [...p.data.classes],
        nFeatures: p.d,
        depth: h.depth,
        direction: unit,
        threshold: s.x.slice(m * p.d, m * p.d + m),
        leaves: Array.from({ length: 2 ** h.depth }, (_, l) =>
          s.x.slice(m * p.d + m + l * outputs, m * p.d + m + (l + 1) * outputs),
        ),
        temperature: stages.at(-1) as number,
        scale: p.scale,
        objective: s.value,
      }
    },
    channels: { fit: SOFT_TREE_FIT, predict: SOFT_TREE_PREDICT },
    chain: (params) => softChain<A>(params),
    verbs: (params, _h, chain) =>
      withDefaultScore(
        classifier ? 'classifier' : 'regressor',
        softTreeVerbs(
          params,
          chain as unknown as (
            x: TensorLike,
            temperature?: number,
          ) => PredictChain<ClassifierAnswers, SoftTreePredictChannels>,
        ),
      ),
  })
}

/**
 * A soft decision tree classifier: a full tree of gates (each a logistic function of a hyperplane) over constant leaves of
 * class logits, fitted jointly, gates and leaves, by a solver of `smoothSolvers` on the log loss. It starts from the greedy
 * oblique tree, so it can only improve on it as a smooth model, and it solves problems no greedy tree starts well on (the
 * exclusive-or needs a first split with no gain of its own). `predict`, `predictProba`, `gates` and `reach` take a
 * temperature to evaluate the same tree sharper or softer, down to 0, and `harden` returns the oblique tree of the hard gates.
 *
 * Nothing is logged unless switched on with `withObservables`. A fit can report the solver's `solver/objective`,
 * `solver/gradNorm`, `solver/step` and `solver/lr`, and the `solver/gates` and `solver/leaves` of each iterate; a query
 * `query/gates` and `query/reach`. `query(x, temperature)` takes the temperature the verbs take.
 *
 * @param hyper - `depth` (2), `temperature` (0.25, a number or a cooling schedule), `ridge`, `init`, `solver`, `maxIterations`, `tol`.
 * @returns The estimator, with `.method(data)` and `.session(data)` beside `.fit`.
 * @throws OmaiError with code `value` for a depth outside 1 to 10, a non-positive temperature, missing values or no targets.
 * @reference M. I. Jordan and R. A. Jacobs, Hierarchical mixtures of experts and the EM algorithm, Neural Computation 6 (1994); N. Frosst and G. Hinton, Distilling a neural network into a soft decision tree (2017).
 * @index estimator Soft decision tree classifier: gates and leaves fitted jointly, hardens to an oblique tree.
 * @example
 * ```ts
 * import { softTreeClassifier } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [2, 0], [0, 2], [1, 1.5], [1.5, 1], [3, 3], [4, 1], [1, 4], [3.5, 2], [2, 3.5]]
 * const fitted = softTreeClassifier({ depth: 1 }).fit({ x, y: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] })
 * toFlat(fitted.predict([[0.5, 0.5], [3, 3], [0.5, 3.5]])) // => [0, 1, 1]
 * ```
 */
export function softTreeClassifier(hyper: Partial<SoftTreeHyper> = {}): SoftClassifierEstimator {
  checkFactoryOptions('soft-tree-classifier', hyper, {
    depth: 'number',
    temperature: 'any',
    ridge: 'number',
    init: ['random', 'oblique'],
    solver: 'any',
    maxIterations: 'number',
    tol: 'number',
  })
  return softEstimator<ClassifierAnswers>('soft-tree-classifier', true, hyper)
}

/**
 * A soft decision tree regressor: as {@link softTreeClassifier} with leaves holding means and the squared error as the loss.
 *
 * @param hyper - As {@link softTreeClassifier}.
 * @returns The estimator.
 * @throws OmaiError with code `value` for a depth outside 1 to 10, a non-positive temperature, missing values or no targets.
 * @index estimator Soft decision tree regressor: smooth gates over constant leaves, fitted jointly.
 * @example
 * ```ts
 * import { softTreeRegressor } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [2, 0], [0, 2], [1, 1.5], [1.5, 1], [3, 3], [4, 1], [1, 4], [3.5, 2], [2, 3.5]]
 * const fitted = softTreeRegressor({ depth: 1 }).fit({ x, y: [0, 0, 0, 0, 0, 5, 5, 5, 5, 5] })
 * Array.from(toFlat(fitted.predict([[0.5, 0.5], [3, 3]])), Math.round) // => [0, 5]
 * ```
 */
export function softTreeRegressor(hyper: Partial<SoftTreeHyper> = {}): SoftRegressorEstimator {
  checkFactoryOptions('soft-tree-regressor', hyper, {
    depth: 'number',
    temperature: 'any',
    ridge: 'number',
    init: ['random', 'oblique'],
    solver: 'any',
    maxIterations: 'number',
    tol: 'number',
  })
  return softEstimator<RegressorAnswers>('soft-tree-regressor', false, hyper)
}
