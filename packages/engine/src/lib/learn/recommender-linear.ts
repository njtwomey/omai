/**
 * Linear item to item recommenders. Both learn a matrix `B` of weights between items with nothing on its diagonal, and
 * score a user by the row of what they took times `B`: `easeRecommender` (EASE) finds `B` in closed form from a
 * ridge penalty, and `slimRecommender` (SLIM) keeps the weights non-negative and sparse, one elastic net per item
 * solved by coordinate descent (`slimAlgorithm`).
 */

import { type Json, OmaiError } from '../base/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import { type LassoCoordinateDescentGramState, lassoCoordinateDescentGramAlgorithm } from '../optim/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  asTensor,
  diagonal,
  div,
  eye,
  fromStorage,
  matmul,
  mul,
  neg,
  reshape,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  onceChannel,
  type RealSteps,
  type Run,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  toleranceStop,
  valueTypes,
} from '../trace/index.ts'
import { type History, indices, logOf, noRows, takenMatrix, userOf, verbsOf } from './_recommender.ts'
import {
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from './bases/observable.ts'
import { type ObservableDirectEstimator, observableEstimator } from './bases/observable-direct.ts'
import type { Fitted, LearnData } from './estimator.ts'
import type { RecommenderVerbs } from './recommender.ts'

/** The fitted parameters of {@link easeRecommender} and {@link slimRecommender}. */
export type ItemWeightParams = {
  readonly nItems: number
  readonly history: number[][]
  /** `[items, items]`, flat: entry (i, j) is what having taken i adds to the score of j. */
  readonly weights: number[]
}

/** A user's scores are the row of what they took times the weights. */
function weightVerbs(p: ItemWeightParams, who: string): RecommenderVerbs {
  const weights = reshape(asTensor(p.weights, 'float64'), [p.nItems, p.nItems])
  const taken = takenMatrix(p as History)
  return verbsOf(p, who, (user) => {
    userOf(p, user, who)
    return reshape(matmul(take(taken, indices([user]), 0), weights), [p.nItems]) as Tensor<'float64'>
  })
}

/** The hyperparameters of {@link easeRecommender}. */
export interface EaseHyper {
  /** The ridge penalty on the weights (default 100). Larger for more data: it is weighed against counts of users. */
  readonly lambda: number
}

/** What the fit of {@link easeRecommender} can report. */
export interface EaseFitChannels {
  /** How many users took both of two items `[items, items]`. */
  readonly 'solver/gram': Tensor<'float64'>
  /** The diagonal of `(X'X + lambda I)^-1`, one over how much of each item the others leave unexplained. */
  readonly 'solver/inverseDiagonal': Tensor<'float64'>
  /** The item to item weights `[items, items]`, zero on the diagonal. */
  readonly 'solver/weights': Tensor<'float64'>
}

/**
 * The fit channels of {@link easeRecommender}.
 *
 * @example
 * ```ts
 * import { EASE_FIT } from 'omai-engine/learn'
 * Object.keys(EASE_FIT) // => ['solver/gram', 'solver/inverseDiagonal', 'solver/weights']
 * ```
 */
export const EASE_FIT: ChannelTable<EaseFitChannels> = {
  'solver/gram': onceChannel('the users who took both of two items', valueTypes.float64(['items', 'items'])),
  'solver/inverseDiagonal': onceChannel('the diagonal of the inverse', valueTypes.float64(['items'])),
  'solver/weights': onceChannel('the item to item weights', valueTypes.float64(['items', 'items'])),
}

/** The type of {@link easeRecommender}. */
export type EaseRecommender = ObservableDirectEstimator<
  EaseHyper,
  Fitted<ItemWeightParams> & RecommenderVerbs & { readonly run: Run },
  NoAnswers,
  EaseFitChannels,
  NoChannels
>

/**
 * EASE (Steck 2019, "Embarrassingly shallow autoencoders"): the weights `B` with a zero diagonal that best rebuild
 * the user by item matrix `X` as `X B` under a ridge penalty. With `P = (X'X + lambda I)^-1` the answer is
 * `B_ij = -P_ij / P_jj`: one matrix inversion, no iterations, and often hard to beat.
 *
 * @param hyper - The penalty.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator EASE recommender, item weights in closed form.
 * @example
 * ```ts
 * import { easeRecommender } from 'omai-engine/learn'
 * const fitted = easeRecommender({ lambda: 1 }).fit({ x: [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2]] })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function easeRecommender(hyper: Partial<EaseHyper> = {}): EaseRecommender {
  const defaults: EaseHyper = { lambda: 100 }
  return observableEstimator<EaseHyper, ItemWeightParams, RecommenderVerbs, NoAnswers, EaseFitChannels, NoChannels>(
    {
      name: 'learn/ease-recommender',
      kind: 'other',
      defaults,
      hyperSpace: (h) => dict({ lambda: real(1e-3, 1e4, { default: h.lambda, log: true, label: 'penalty' }) }),
      channels: { fit: EASE_FIT, predict: NO_CHANNELS },
      fit: (data, { lambda }, _options, report) => {
        if (!(lambda > 0)) throw new OmaiError('value', 'easeRecommender: lambda must be positive')
        const log = logOf(data, 'easeRecommender')
        const taken = takenMatrix(log)
        const n = log.nItems
        const gram = matmul(transpose(taken), taken) as Tensor<'float64'>
        const inverse = inv(add(gram, mul(lambda, eye(n))), { assume: 'spd' })
        const own = diagonal(inverse) as Tensor<'float64'>
        // Column j is divided by P_jj, and the diagonal is put to zero.
        const weights = mul(neg(div(inverse, own)), sub(1, eye(n))) as Tensor<'float64'>
        report.at(0)('solver/gram', () => gram)
        report.at(0)('solver/inverseDiagonal', () => own)
        report.at(0)('solver/weights', () => weights)
        return { nItems: n, history: log.history, weights: Array.from(toFlat(weights)) }
      },
      chain: () => noRows,
      verbs: (p) => weightVerbs(p, 'easeRecommender'),
    },
    { ...defaults, ...hyper },
  )
}

/** The penalties and the stopping tolerance of {@link slimAlgorithm}. */
export interface SlimOptions {
  /** The L1 penalty, which sets weights to exactly zero (default 0.5). */
  readonly l1?: number
  /** The ridge penalty (default 300). */
  readonly l2?: number
  /** An item is solved when its duality gap is below this times the number of users who took it (default 1e-4). */
  readonly tol?: number
}

/** The state of {@link slimAlgorithm}: one elastic net per item, each at the same number of sweeps unless solved. */
export interface SlimState {
  /** The coordinate descent of each item's column of weights. */
  readonly columns: readonly LassoCoordinateDescentGramState[]
  /** Which items are solved. */
  readonly solved: readonly boolean[]
  /** The sum of the items' objectives. */
  readonly objective: number
  /** The largest change of any weight in the last sweep. */
  readonly maxUpdate: number
}

/** What {@link slimAlgorithm} writes. */
export interface SlimChannels {
  readonly objective: RealSteps
  readonly maxUpdate: RealSteps
  readonly solvedItems: CountSteps
  readonly nonZeros: CountSteps
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of {@link slimAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { slimChannels } from 'omai-engine/learn'
 * Object.keys(slimChannels) // => ['objective', 'maxUpdate', 'solvedItems', 'nonZeros', 'weights']
 * ```
 */
export const slimChannels: ChannelTable<SlimChannels> = {
  objective: stepChannels.real('half the squared error plus both penalties, summed over items', 'lower'),
  maxUpdate: stepChannels.real('the largest change of a weight in the sweep', 'lower'),
  solvedItems: stepChannels.integer('items whose duality gap is below the tolerance'),
  nonZeros: stepChannels.integer('weights that are not zero'),
  weights: stepChannels.float64('the item to item weights', 'items', 'items'),
}

/** The weights of a state `[items, items]`: each item's coefficients are its column. */
const slimWeights = (s: SlimState): Tensor<'float64'> =>
  stack(
    s.columns.map((c) => fromStorage(c.x, [c.x.length], 'float64')),
    1,
  ) as Tensor<'float64'>

/**
 * SLIM (Ning and Karypis 2011): for every item `j`, the non-negative weights `w` with `w_j = 0` minimising
 * `|X_j - X w|^2 / 2 + l1 |w|_1 + l2 |w|^2 / 2`. The items are separate elastic nets that share `X'X`; one step is
 * one sweep of the library's Gram coordinate descent (`lassoCoordinateDescentGramAlgorithm`) on every item not yet
 * solved.
 *
 * @param taken - The user by item matrix `[users, items]`, non-negative.
 * @param options - The penalties and the tolerance.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a negative entry or penalty, which would let an item weigh on itself.
 * @index algorithm SLIM item weights by non-negative elastic nets.
 * @example
 * ```ts
 * import { slimAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(slimAlgorithm([[1, 1], [1, 1], [1, 0]], { l1: 0, l2: 1 }), { maxSteps: 50 })
 * run.state.columns.map((c) => Array.from(c.x)) // => [[0, 0.6666666666666666], [0.5, 0]]
 * ```
 */
export function slimAlgorithm(taken: TensorLike, options: SlimOptions = {}): Algorithm<SlimState, keyof SlimChannels> {
  const x = asTensor(taken, 'float64') as Tensor<'float64'>
  if (x.shape.length !== 2) throw new OmaiError('shape', 'slimAlgorithm: the matrix must be [users, items]')
  if (toFlat(x).some((v) => !(v >= 0))) throw new OmaiError('value', 'slimAlgorithm: entries must be non-negative')
  const l1 = options.l1 ?? 0.5
  const l2 = options.l2 ?? 300
  const tol = options.tol ?? 1e-4
  if (!(l1 >= 0 && l2 >= 0)) throw new OmaiError('value', 'slimAlgorithm: the penalties must be zero or more')
  const [users, n] = x.shape as [number, number]
  const gram = matmul(transpose(x), x) as Tensor<'float64'>
  const own = toFlat(diagonal(gram) as Tensor)
  // What item j is regressed on: X'X_j with its own entry taken out. With X'X and w non-negative that keeps w_j at zero.
  const targets = mul(gram, sub(1, eye(n))) as Tensor<'float64'>
  const column = (j: number) =>
    lassoCoordinateDescentGramAlgorithm(gram, reshape(take(targets, indices([j]), 1), [n]), own[j] ?? 0, l1, {
      l2,
      positive: true,
      tol,
    })
  const summary = (columns: readonly LassoCoordinateDescentGramState[]) =>
    columns.reduce((total, c) => total + c.objective, 0)
  return {
    name: 'slim',
    config: { l1, l2, tol, shape: [users, n] } as Json,
    schema: channels({
      metrics: {
        objective: {
          description: slimChannels.objective.description,
          quantity: 'objective',
          direction: 'lower',
        },
        maxUpdate: { description: slimChannels.maxUpdate.description, quantity: 'change', direction: 'lower' },
        solvedItems: { description: slimChannels.solvedItems.description },
        nonZeros: { description: slimChannels.nonZeros.description },
      },
      tensors: { weights: { role: 'param', description: slimChannels.weights.description, shape: [n, n] } },
    }),
    init: (key) => {
      const columns = Array.from({ length: n }, (_, j) => column(j).init(key))
      return { columns, solved: columns.map(() => false), objective: summary(columns), maxUpdate: 0 }
    },
    step: (s, ctx) => {
      const solved = [...s.solved]
      let maxUpdate = 0
      const columns = s.columns.map((c, j) => {
        if (solved[j]) return c
        const problem = column(j)
        // The inner sweep reads nothing of the context (no key, no logs), so the outer one serves.
        const next = problem.step(c, ctx as never)
        solved[j] = problem.done?.(next, 1) === 'converged'
        maxUpdate = Math.max(maxUpdate, next.maxUpdate)
        return next
      })
      return { columns, solved, objective: summary(columns), maxUpdate }
    },
    done: (s) => divergedIfNotFinite(s.objective) ?? (s.solved.every(Boolean) ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop(
            "every item's duality gap below tolerance",
            Math.max(0, ...s.columns.map((c, j) => c.gap / Math.max(own[j] ?? 0, 1))),
            tol,
          )
        : undefined,
    observe: (s): ObservationOf<SlimChannels> => {
      const weights = slimWeights(s)
      return {
        metrics: {
          objective: s.objective,
          maxUpdate: s.maxUpdate,
          solvedItems: s.solved.filter(Boolean).length,
          nonZeros: toFlat(weights).filter((w) => w !== 0).length,
        },
        tensors: { weights: { role: 'param' as const, value: toFlat(weights), shape: [n, n] } },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SlimState,
  }
}

/** The hyperparameters of {@link slimRecommender}. */
export interface SlimHyper {
  /** The L1 penalty (default 0.5). */
  readonly l1: number
  /** The ridge penalty (default 300), weighed against counts of users. */
  readonly l2: number
  /** The most sweeps over the items (default 100). */
  readonly maxSweeps: number
  /** The duality gap at which an item is solved, relative to its count of users (default 1e-4). */
  readonly tol: number
}

/** The type of {@link slimRecommender}. */
export type SlimRecommender = ObservableEstimator<
  SlimHyper,
  SlimState,
  ItemWeightParams,
  RecommenderVerbs,
  string,
  NoAnswers,
  SlimChannels,
  NoChannels
>

/**
 * SLIM as a recommender: sparse, non-negative weights between items, so each recommendation is a short sum over things
 * the user took. `session` steps through the sweeps of coordinate descent, and the objective, the items solved, the
 * count of non-zero weights and the weights themselves can be recorded (`slimChannels`).
 *
 * @param hyper - The penalties, the sweeps and the tolerance.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator SLIM recommender, sparse item weights.
 * @example
 * ```ts
 * import { slimRecommender } from 'omai-engine/learn'
 * const x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2]]
 * const fitted = slimRecommender({ l1: 0.1, l2: 1 }).fit({ x })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function slimRecommender(hyper: Partial<SlimHyper> = {}): SlimRecommender {
  const defaults: SlimHyper = { l1: 0.5, l2: 300, maxSweeps: 100, tol: 1e-4 }
  const problem = (data: LearnData) => logOf(data, 'slimRecommender')
  return observable<
    SlimHyper,
    SlimState,
    ItemWeightParams,
    RecommenderVerbs,
    string,
    NoAnswers,
    SlimChannels,
    NoChannels
  >(
    {
      name: 'learn/slim-recommender',
      kind: 'other',
      channels: { fit: slimChannels, predict: NO_CHANNELS },
      defaults,
      hyperSpace: (h) =>
        dict({
          l1: real(0, 1000, { default: h.l1, label: 'L1 penalty' }),
          l2: real(0, 1000, { default: h.l2, label: 'ridge penalty' }),
          maxSweeps: int(1, 10_000, { default: h.maxSweeps, label: 'sweeps' }),
          tol: real(1e-15, 0.1, { default: h.tol, log: true, label: 'tolerance' }),
        }),
      algorithm: (data, h) => slimAlgorithm(takenMatrix(problem(data)), h),
      maxSteps: (h) => h.maxSweeps,
      params: (s, data) => {
        const { history, nItems } = problem(data)
        return { nItems, history, weights: Array.from(toFlat(slimWeights(s))) }
      },
      chain: () => noRows,
      verbs: (p) => weightVerbs(p, 'slimRecommender'),
      records: () => [],
    },
    { ...defaults, ...hyper },
  )
}
