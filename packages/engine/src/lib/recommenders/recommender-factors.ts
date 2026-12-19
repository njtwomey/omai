/**
 * Recommenders with latent factors: `svdppRecommender`, the SVD++ of Koren, in which a user's vector is their own
 * factor plus a part made from which items they took at all. The model is its objective (`svdppProblem`, the
 * regularised squared error over the entries) and the solver is a slot (`svdppSolvers`): SVD++'s own SGD, one entry
 * at a time as `svdppAlgorithm` of `numerics/linalg` does it, beside every solver of `smoothSolvers`.
 * Implicit-feedback ALS is in `recommender.ts`.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import {
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  type ObservedEntries,
  type SvdppChannels,
  type SvdppOptions,
  type SvdppState,
  svdppAlgorithm,
  svdppChannels,
} from '../numerics/linalg/index.ts'
import {
  familySolvers,
  type SlotChannels,
  type SlotState,
  type SmoothProblem,
  type SolverReached,
  slotAlgorithm,
  slotChannels,
  solverConfigOf,
  type VectorParams,
} from '../optim/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { bool, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  concat,
  div,
  full,
  item,
  matmul,
  maximum,
  mul,
  norm,
  reshape,
  segmentSum,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  take,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import type { Algorithm, ChannelTable, ModeSpec, ModeTable } from '../trace/index.ts'
import { indices, logOf, noRows, pairsTaken, userOf, verbsOf } from './_recommender.ts'
import type { RecommenderVerbs } from './recommender.ts'

/** SVD++'s objective over fixed entries, for any solver: what {@link svdppProblem} gives. */
export interface SvdppProblem extends SmoothProblem {
  /** The observed entries, which SVD++'s own SGD reads, drawing its negatives afresh each epoch. */
  readonly observed: ObservedEntries
  /** The options of SVD++'s own SGD. */
  readonly options: SvdppOptions
  /** The passes of SVD++'s own SGD. */
  readonly epochs: number
  /** The global mean, fixed: the observed values with the negatives counted as zeros. */
  readonly mean: number
  readonly shape: readonly [number, number]
  readonly rank: number
  /** The penalty over the number of entries, the weight of `|x|^2` in the mean objective. */
  readonly penalty: number
  /** The entries the objective is the mean over: the observed ones, then the negatives drawn once. */
  readonly size: number
}

/**
 * The objective of SVD++ (Koren 2008) as a smooth problem: the mean over the entries of the squared error of
 * `mean + b_i + c_j + v_j . (u_i + |N_i|^-1/2 sum_{l in N_i} y_l)`, plus `lambda / size` times the squared norm of
 * every factor and bias, so its minimiser is that of the summed objective `svdppAlgorithm` reports. The parameter
 * vector is `u` `[m, rank]`, `v` `[n, rank]`, `y` `[n, rank]`, the row biases and the column biases, flat. The
 * negatives (unobserved cells of a row fitted to 0) are drawn once from the key; the objective can be taken over a
 * batch of entries, for the stochastic `gradient` solver.
 *
 * @param observed - The observed entries.
 * @param options - As `svdppAlgorithm` (rank, penalty, step size, negatives, starting scale), and the epochs of its SGD.
 * @param key - The draw of the negatives and of the starting point of the generic solvers.
 * @returns The problem.
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * import { svdppProblem } from 'omai-engine/recommenders'
 * const observed = { shape: [2, 2] as const, rows: [0, 1], cols: [0, 1], values: [5, 3] }
 * svdppProblem(observed, { rank: 1, epochs: 10 }, key(0)).size // => 2
 * ```
 */
export function svdppProblem(
  observed: ObservedEntries,
  options: SvdppOptions & { readonly epochs: number },
  key: Key,
): SvdppProblem {
  const [m, n] = observed.shape
  const r = options.rank
  const lambda = options.lambda ?? 0.02
  const negatives = options.negatives ?? 0
  const count = observed.values.length
  const obsRows = Array.from(observed.rows)
  const obsCols = Array.from(observed.cols)
  const obsValues = Array.from(observed.values)
  const pairs: Set<number> = new Set(obsRows.map((i, k) => i * n + (obsCols[k] ?? 0)))
  const implicitRows = [...pairs].map((p) => Math.floor(p / n))
  const implicitCols = [...pairs].map((p) => p % n)
  // |N_i|^-1/2 for each row; a row with no entries has no implicit part whatever its scale.
  const perRow = segmentSum(full([implicitRows.length], 1), implicitRows, m)
  const implicitScale = reshape(div(1, sqrt(maximum(perRow, 1))), [m, 1])
  // The negatives: for each observed entry, cells of its row it has no entry in, drawn once.
  const everyColumn = toFlat(arange(0, n))
  const unseen = toFlat(arange(0, m)).map((i) => everyColumn.filter((j) => !pairs.has(i * n + j)))
  const draws = negatives === 0 ? [] : toFlat(uniform(foldIn(key, 1), [count * negatives]))
  const extra = obsRows.flatMap((i, k) => {
    const pool = unseen[i] ?? []
    if (pool.length === 0) return []
    return draws
      .slice(k * negatives, (k + 1) * negatives)
      .map((u) => [i, pool[Math.floor(u * pool.length)] ?? 0] as const)
  })
  const rows = [...obsRows, ...extra.map(([i]) => i)]
  const cols = [...obsCols, ...extra.map(([, j]) => j)]
  const values = asTensor([...obsValues, ...extra.map(() => 0)], 'float64')
  const size = rows.length
  const mean = count === 0 ? 0 : (toFlat(sum(asTensor(obsValues, 'float64')))[0] ?? 0) / (count * (1 + negatives))
  const penalty = lambda / Math.max(1, size)
  const at = [0, m * r, (m + n) * r, (m + 2 * n) * r, (m + 2 * n) * r + m, (m + 2 * n) * r + m + n]
  const part = (x: Value, i: number): Value => sliceAxis(x, 0, at[i] as number, at[i + 1] as number)
  const objective = (params: unknown, batch?: readonly number[]): Value => {
    const x = params as Value
    const u = reshape(part(x, 0), [m, r])
    const v = reshape(part(x, 1), [n, r])
    const y = reshape(part(x, 2), [n, r])
    const z =
      implicitRows.length === 0
        ? zeros([m, r])
        : mul(segmentSum(take(y, implicitCols, 0), implicitRows, m), implicitScale)
    const pick = batch ?? null
    const i = pick === null ? rows : pick.map((k) => rows[k] ?? 0)
    const j = pick === null ? cols : pick.map((k) => cols[k] ?? 0)
    const target = pick === null ? values : take(values, [...pick], 0)
    const taste = sum(mul(take(v, j, 0), take(add(u, z), i, 0)), 1)
    const predicted = add(add(add(take(part(x, 3), i, 0), take(part(x, 4), j, 0)), taste), mean)
    const misfit = div(sum(square(sub(target, predicted))), Math.max(1, i.length))
    return add(misfit, mul(sum(square(x)), penalty))
  }
  const scale = options.initScale ?? 0.1
  const x0 = concat([mul(normal(foldIn(key, 2), [(m + 2 * n) * r]), scale), zeros([m + n])], 0) as Tensor
  return {
    objective: objective as SmoothProblem['objective'],
    x0,
    batches: { n: size },
    observed,
    options,
    epochs: options.epochs,
    mean,
    shape: [m, n],
    rank: r,
    penalty,
    size,
  }
}

/** The state of SVD++'s own SGD as a mode of the slot: `svdppAlgorithm`'s state, and the objective's value there. */
interface SvdppSgdState extends SolverReached {
  readonly inner: SvdppState
}

/** SVD++'s own SGD on a problem, with the problem's objective and gradient read at the end of each epoch. */
function svdppSgdAlgorithm(p: SvdppProblem): Algorithm<SvdppSgdState> {
  const inner = svdppAlgorithm(p.observed, p.options)
  const gradient = valueAndGrad((x: Value) => p.objective(x))
  const flat = (s: SvdppState): Tensor =>
    concat(
      [asTensor(s.u), asTensor(s.v), asTensor(s.y), asTensor(s.rowBias), asTensor(s.colBias)].map((t) =>
        asTensor(t, 'float64'),
      ),
      0,
    ) as Tensor
  const wrap = (s: SvdppState, before: Tensor | null): SvdppSgdState => {
    const x = flat(s)
    const { value, grad } = gradient(x)
    return {
      inner: s,
      x: x.data as Float64Array,
      value: item(value as Tensor),
      grad: (grad as Tensor).data as Float64Array,
      step: before === null ? 0 : item(norm(sub(x, before))),
    }
  }
  return {
    name: 'svd++-sgd',
    config: inner.config,
    init: (k) => wrap(inner.init(k), null),
    step: (s, ctx) => wrap(inner.step(s.inner, ctx), asTensor(s.x, 'float64') as Tensor),
    done: (s, t) => inner.done?.(s.inner, t) ?? (s.inner.iteration >= p.epochs ? 'completed' : undefined),
    reason: (s, t, status) =>
      inner.reason?.(s.inner, t, status) ?? (status === 'completed' ? `every epoch done (${p.epochs})` : undefined),
  }
}

/** SVD++'s own training as a mode of the slot. */
const svdppSgd: ModeSpec<SvdppProblem, SvdppSgdState, VectorParams> = {
  description:
    "SVD++'s own training (the updates of Surprise's SVDpp): one entry at a time, the negatives drawn afresh each epoch, a step an epoch",
  space: dict({}),
  make: (p) => svdppSgdAlgorithm(p),
  params: (s) => ({ x: Array.from(s.x) }),
}

/**
 * The solvers of SVD++'s objective: its own SGD (`svdppSgd`, the default) and every solver of `smoothSolvers`
 * (L-BFGS, Newton, the stochastic `gradient` mode over batches of entries, ...), which start from the problem's `x0`.
 *
 * @index table Solvers for the SVD++ objective: its own SGD and the smooth solvers.
 * @example
 * ```ts
 * import { svdppSolvers } from 'omai-engine/recommenders'
 * svdppSolvers.names.slice(0, 2) // => ['svdppSgd', 'gradientDescent']
 * ```
 */
export const svdppSolvers: ModeTable<SvdppProblem, VectorParams> = familySolvers({ svdppSgd }, (p) => p, {
  default: 'svdppSgd',
  description: "how SVD++'s objective is minimised",
})

/** The state of {@link svdppRecommender}'s fit: the factors and biases, the objective and the solver's state. */
export interface SvdppFitState extends SlotState {
  readonly u: readonly number[]
  readonly v: readonly number[]
  readonly y: readonly number[]
  readonly rowBias: readonly number[]
  readonly colBias: readonly number[]
  readonly mean: number
  /** The summed objective, as `svdppAlgorithm` reports it. */
  readonly objective: number
  readonly rmse: number
}

/** What a fit of {@link svdppRecommender} can record: SVD++'s channels and the solver's. */
export type SvdppFitChannels = SvdppChannels & SlotChannels

const SVDPP_FIT: ChannelTable<SvdppFitChannels> = slotChannels(svdppChannels)

/** The hyperparameters of {@link svdppRecommender}. */
export interface SvdppHyper {
  /** The number of latent factors (default 16). */
  readonly rank: number
  /** The penalty on the factors and biases (default 0.05). */
  readonly lambda: number
  /** The step size of SVD++'s own SGD (default 0.02). */
  readonly learningRate: number
  /** Passes over the data of SVD++'s own SGD, or iterations of another solver (default 30). */
  readonly epochs: number
  /** A value of {@link svdppSolvers}'s space (default SVD++'s own SGD). */
  readonly solver: SpaceValue
  /** Stop converged once the largest entry of the gradient of the mean objective is at most this (default 1e-8). */
  readonly tol: number
  /** Items the user did not take, drawn each epoch per item taken and fitted to 0 (default 2; 0 for ratings). */
  readonly negatives: number
  /** Fit the value of the row (a rating) and not 1 for having taken it (default false). */
  readonly useValues: boolean
}

/** The fitted parameters of {@link svdppRecommender}. */
export type SvdppParams = {
  readonly nItems: number
  readonly history: number[][]
  readonly rank: number
  readonly mean: number
  readonly userBias: number[]
  readonly itemBias: number[]
  /** `[users, rank]`, flat. */
  readonly userFactors: number[]
  /** `[items, rank]`, flat. */
  readonly itemFactors: number[]
  /** `[items, rank]`, flat. */
  readonly implicitFactors: number[]
}

/** The type of {@link svdppRecommender}. */
export type SvdppRecommender = ObservableEstimator<
  SvdppHyper,
  SvdppFitState,
  SvdppParams,
  RecommenderVerbs,
  string,
  NoAnswers,
  SvdppFitChannels,
  NoChannels
>

/**
 * SVD++ as a recommender. With the defaults it learns from who took what: the items a user took are fitted to 1 and,
 * each epoch, a few they did not take to 0. With `negatives: 0` and `useValues: true` it is the rating predictor of
 * the paper, and `scoresFor(user)` is the predicted rating of every item. `session` steps through the epochs; the
 * objective, the error, both sets of item factors and the biases can be recorded (`svdppChannels`).
 *
 * @param hyper - The size of the vectors, the penalty, the step size, the epochs, the negatives and what is fitted.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator SVD++ recommender, factors with implicit feedback.
 * @example
 * ```ts
 * import { svdppRecommender } from 'omai-engine/recommenders'
 * const x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2], [3, 3], [4, 2]]
 * const fitted = svdppRecommender({ rank: 2, epochs: 200, learningRate: 0.05 }).fit({ x })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function svdppRecommender(hyper: Partial<SvdppHyper> = {}): SvdppRecommender {
  checkOptions('recommenders/svdpp-recommender', hyper, {
    rank: 'number',
    lambda: 'number',
    learningRate: 'number',
    epochs: 'number',
    solver: 'any',
    tol: 'number',
    negatives: 'number',
    useValues: 'boolean',
  })
  const defaults: SvdppHyper = {
    rank: 16,
    lambda: 0.05,
    learningRate: 0.02,
    epochs: 30,
    solver: solverConfigOf(svdppSolvers, { kind: 'svdppSgd' }),
    tol: 1e-8,
    negatives: 2,
    useValues: false,
  }
  const complete = (h: SvdppHyper): SvdppHyper => ({ ...h, solver: solverConfigOf(svdppSolvers, h.solver) })
  const problem = (data: LearnData, h: SvdppHyper) => {
    const log = logOf(data, 'svdppRecommender')
    const taken = pairsTaken(log)
    return {
      log,
      entries: {
        shape: [log.history.length, log.nItems] as const,
        rows: taken.users,
        cols: taken.items,
        values: h.useValues ? taken.values : toFlat(full([taken.users.length], 1)),
      },
    }
  }
  return observable<
    SvdppHyper,
    SvdppFitState,
    SvdppParams,
    RecommenderVerbs,
    string,
    NoAnswers,
    SvdppFitChannels,
    NoChannels
  >(
    {
      name: 'recommenders/svdpp-recommender',
      kind: 'other',
      channels: { fit: SVDPP_FIT, predict: NO_CHANNELS },
      defaults,
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          rank: int(1, 512, { default: h.rank, label: 'factors' }),
          lambda: real(0, 10, { default: h.lambda, label: 'penalty' }),
          learningRate: real(1e-5, 1, { default: h.learningRate, log: true, label: 'step size' }),
          epochs: int(1, 100_000, { default: h.epochs, label: 'epochs or iterations' }),
          solver: svdppSolvers.space,
          tol: real(0, 1, { default: h.tol, label: 'gradient tolerance' }),
          negatives: int(0, 100, { default: h.negatives, label: 'negatives per item' }),
          useValues: bool({ default: h.useValues, label: 'fit the values' }),
        }),
      algorithm: (data, h, key) => {
        const p = svdppProblem(problem(data, h).entries, h, foldIn(key, 9))
        const [m, n] = p.shape
        const r = h.rank
        const at = [0, m * r, (m + n) * r, (m + 2 * n) * r, (m + 2 * n) * r + m, (m + 2 * n) * r + m + n]
        return slotAlgorithm<SvdppFitState, SvdppProblem, SvdppChannels>({
          name: 'svd++',
          config: { rank: r, lambda: h.lambda, negatives: h.negatives, solver: h.solver, shape: [m, n] },
          channels: svdppChannels,
          problem: p,
          table: svdppSolvers,
          solver: h.solver,
          key,
          tol: h.tol,
          view: (reached) => {
            const x = Array.from(reached.x)
            const sse = reached.value - p.penalty * x.reduce((t, v) => t + v * v, 0)
            return {
              u: x.slice(at[0], at[1]),
              v: x.slice(at[1], at[2]),
              y: x.slice(at[2], at[3]),
              rowBias: x.slice(at[3], at[4]),
              colBias: x.slice(at[4], at[5]),
              mean: p.mean,
              objective: reached.value * p.size,
              rmse: Math.sqrt(Math.max(0, sse)),
            }
          },
          observe: (s) => ({
            metrics: { objective: s.objective, rmse: s.rmse },
            tensors: {
              userFactors: { role: 'output', value: [...s.u], shape: [m, r] },
              itemFactors: { role: 'output', value: [...s.v], shape: [n, r] },
              implicitFactors: { role: 'output', value: [...s.y], shape: [n, r] },
              userBias: { role: 'output', value: [...s.rowBias], shape: [m] },
              itemBias: { role: 'output', value: [...s.colBias], shape: [n] },
            },
          }),
        })
      },
      maxSteps: (h) => h.epochs,
      params: (s, data, h) => {
        const { history, nItems } = logOf(data, 'svdppRecommender')
        return {
          nItems,
          history,
          rank: h.rank,
          mean: s.mean,
          userBias: [...s.rowBias],
          itemBias: [...s.colBias],
          userFactors: [...s.u],
          itemFactors: [...s.v],
          implicitFactors: [...s.y],
        }
      },
      chain: () => noRows,
      verbs: svdppVerbs,
      records: () => [],
    },
    complete({ ...defaults, ...hyper }),
  )
}

function svdppVerbs(p: SvdppParams): RecommenderVerbs {
  const users = reshape(asTensor(p.userFactors, 'float64'), [p.history.length, p.rank])
  const items = reshape(asTensor(p.itemFactors, 'float64'), [p.nItems, p.rank])
  const implicit = reshape(asTensor(p.implicitFactors, 'float64'), [p.nItems, p.rank])
  const userBias = asTensor(p.userBias, 'float64')
  const itemBias = asTensor(p.itemBias, 'float64')
  return verbsOf(p, 'svdppRecommender', (user) => {
    const mine = [...new Set(userOf(p, user, 'svdppRecommender'))]
    const own = reshape(take(users, indices([user]), 0), [p.rank])
    const taste =
      mine.length === 0 ? own : add(own, mul(sum(take(implicit, indices(mine), 0), 0), 1 / Math.sqrt(mine.length)))
    const base = add(add(p.mean, take(userBias, indices([user]), 0)), itemBias)
    return add(base, matmul(items, taste)) as Tensor<'float64'>
  })
}
