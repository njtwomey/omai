/**
 * Portfolios of configurations chosen on several tuning tasks (Feurer, Springenberg and Hutter 2015; Feurer et al. 2022): a
 * table of losses with one row per candidate configuration and one column per task, the portfolio loss (the mean over tasks
 * of the best member's loss), the greedy construction that adds, one at a time, the candidate that lowers it most (also as a
 * stepped algorithm, one member a step), the exhaustive search of every subset of a size, the leave-one-task-out assessment
 * that builds the portfolio on all tasks but one and scores it on the one left out, and the average-rank ordering that
 * portfolios are set against. A task no member has covered counts the largest loss in the table.
 */

import { OmaiError } from '../base/index.ts'
import { binomialExact, combinations } from '../foundations/index.ts'
import { rankdata } from '../stats/index.ts'
import {
  all,
  arange,
  argmin,
  argsort,
  asFloat,
  asTensor,
  concat,
  equal,
  full,
  greater,
  isfinite,
  item,
  max,
  mean,
  min,
  minimum,
  ones,
  reshape,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  tril,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../trace/index.ts'

/** The most subsets {@link greedyPortfolio} will enumerate with `exhaustive`. */
const MOST_SUBSETS = 250_000

/** Check a table of losses and return it as a float tensor `[candidates, tasks]`. */
function lossesOf(table: TensorLike, name: string): Tensor {
  const t = asFloat(asTensor(table)) as Tensor
  if (t.shape.length !== 2 || (t.shape[0] ?? 0) < 1 || (t.shape[1] ?? 0) < 1)
    throw new OmaiError('shape', `${name}: the table needs one row per candidate and one column per task`)
  if (item(all(isfinite(t))) === 0) throw new OmaiError('value', `${name}: every loss must be finite`)
  return t
}

function sizeOf(k: number, candidates: number, name: string): void {
  if (!(Number.isInteger(k) && k >= 1 && k <= candidates))
    throw new OmaiError(
      'value',
      `${name}: the size must be an integer from 1 to the ${candidates} candidates, got ${k}`,
    )
}

/** The mean over tasks of the best loss with each candidate added to what `best` holds, `[candidates]`. */
function candidateScores(t: Tensor, best: Value): Value {
  return mean(minimum(t, reshape(best, [1, -1])), 1)
}

/** The candidate with the lowest score that is not yet in the portfolio (the first on ties). */
function nextMember(scores: Value, order: readonly number[]): number {
  const n = scores.shape[0] ?? 0
  const inside =
    order.length === 0 ? scores : sum(equal(reshape(arange(0, n), [n, 1]), reshape(asTensor(order), [1, -1])), 1)
  const open = order.length === 0 ? scores : where(greater(inside, 0), Number.POSITIVE_INFINITY, scores)
  return item(argmin(open)) as number
}

/** The best loss on each task after each of the first s members of an order, `[members, tasks]`. */
function prefixBest(t: Tensor, order: readonly number[], worst: number): Value {
  const k = order.length
  const rows = take(t, order, 0)
  const upTo = greater(tril(ones([k, k])), 0)
  return min(where(reshape(upTo, [k, k, 1]), reshape(rows, [1, k, -1]), worst), 1)
}

/** The greedy order of k members. */
function greedyOrder(t: Tensor, k: number): number[] {
  const tasks = t.shape[1] ?? 0
  let best: Value = full([tasks], item(max(t)) as number)
  const order: number[] = []
  for (let s = 0; s < k; s++) {
    const next = nextMember(candidateScores(t, best), order)
    order.push(next)
    best = minimum(best, reshape(take(t, [next], 0), [-1]))
  }
  return order
}

/** The size-k subset with the lowest portfolio loss, by looking at every one (the first, in lexicographic order, on ties). */
function bestSubset(t: Tensor, k: number): number[] {
  const n = t.shape[0] ?? 0
  const total = Number(binomialExact(n, k))
  if (total > MOST_SUBSETS)
    throw new OmaiError(
      'value',
      `greedyPortfolio: exhaustive search would look at ${total} subsets (at most ${MOST_SUBSETS})`,
    )
  const subsets = combinations(toFlat(arange(0, n)), k)
  let bestLoss = Number.POSITIVE_INFINITY
  let bestAt: number[] = subsets[0] ?? []
  for (let from = 0; from < subsets.length; from += 4096) {
    const chunk = subsets.slice(from, from + 4096)
    const losses = mean(min(take(t, asTensor(chunk), 0), 1), 1)
    const at = item(argmin(losses)) as number
    const loss = item(min(losses)) as number
    if (loss < bestLoss) {
      bestLoss = loss
      bestAt = chunk[at] ?? bestAt
    }
  }
  return bestAt
}

/** A portfolio of candidates with what each addition did. */
export interface Portfolio {
  /** The members, as rows of the table, in the order they were added. */
  readonly order: readonly number[]
  /** The portfolio loss after each addition, `[k]`: the mean over tasks of the best member's loss. */
  readonly loss: Tensor
  /** How much each addition lowered the loss, `[k]` (the first from the largest loss in the table). */
  readonly gain: Tensor
  /** The best loss on each task after each addition, `[k, tasks]`. */
  readonly best: Tensor
}

/** Options of {@link greedyPortfolio}. */
export interface GreedyPortfolioOptions {
  /**
   * Look at every subset of k candidates and keep the best one, listed in the order greedy would add its members (default
   * false: add the best candidate k times). The number of subsets is limited to 250 000.
   */
  readonly exhaustive?: boolean
}

/**
 * A portfolio of k configurations for a set of tasks: the candidate added each time is the one that lowers the mean over
 * tasks of the best member's loss most (Feurer et al. 2015, the greedy forward selection of their portfolio). The loss of a
 * portfolio on a task is its best member's, so a portfolio of a few diverse configurations can be nearly as good on every
 * task as the best configuration for each task. A task not yet covered counts the largest loss in the table. With
 * `exhaustive` the best subset of k candidates is found by trying all of them, the optimum the greedy order is measured against.
 *
 * @param table - Losses `[candidates, tasks]`, finite: row i is configuration i, column j is task j.
 * @param k - The size of the portfolio, from 1 to the number of candidates.
 * @param options - `exhaustive`.
 * @returns The members in order, the loss after each addition, how much each lowered it and the best loss on each task.
 * @throws OmaiError with code `shape` unless the table is a matrix, and `value` for a loss that is not finite, a size outside
 *   the candidates and an exhaustive search over too many subsets.
 * @concept portfolio-selection
 * @reference Feurer, Springenberg and Hutter (2015), Initializing Bayesian hyperparameter optimization via meta-learning.
 * @index function Greedy or exhaustive portfolio of configurations for a table of losses over tasks.
 * @example
 * ```ts
 * import { greedyPortfolio } from 'omai-engine/tune'
 * import { toFlat } from 'omai-engine/tensor'
 * const table = [[0.3, 0.9, 0.5], [0.8, 0.2, 0.6], [0.4, 0.4, 0.4]]
 * const portfolio = greedyPortfolio(table, 2)
 * portfolio.order // => [2, 1]
 * toFlat(portfolio.loss) // => [0.4, 0.333333]
 * ```
 */
export function greedyPortfolio(table: TensorLike, k: number, options: GreedyPortfolioOptions = {}): Portfolio {
  const t = lossesOf(table, 'greedyPortfolio')
  sizeOf(k, t.shape[0] ?? 0, 'greedyPortfolio')
  const worst = item(max(t)) as number
  let order: number[]
  if (options.exhaustive === true) {
    const subset = bestSubset(t, k)
    order = greedyOrder(take(t, subset, 0), k).map((i) => subset[i] as number)
  } else order = greedyOrder(t, k)
  const best = prefixBest(t, order, worst)
  const loss = mean(best, 1)
  const gain = sub(concat([full([1], worst), take(loss, arange(0, k - 1), 0)], 0), loss)
  return { order, loss: loss as Tensor, gain: gain as Tensor, best: best as Tensor }
}

/** What a portfolio does on the tasks. */
export interface PortfolioLoss {
  /** The mean over tasks of the best member's loss. */
  readonly loss: number
  /** The best member's loss on each task, `[tasks]`. */
  readonly perTask: Tensor
  /** For each task, which member (its position in `members`) has that loss; the first on ties. */
  readonly cover: readonly number[]
}

/**
 * The loss of a given portfolio: the mean over tasks of its best member's loss, with the best loss on each task and which
 * member gives it.
 *
 * @param table - Losses `[candidates, tasks]`.
 * @param members - Rows of the table.
 * @returns The loss, the best loss per task and the covering member of each task.
 * @throws OmaiError with code `shape` unless the table is a matrix, and `value` for a loss that is not finite, no members
 *   and a member outside the table.
 * @concept portfolio-selection
 * @index function Loss of a portfolio on a table of losses over tasks, with the member covering each task.
 * @example
 * ```ts
 * import { portfolioLoss } from 'omai-engine/tune'
 * const table = [[0.3, 0.9, 0.5], [0.8, 0.2, 0.6], [0.4, 0.4, 0.4]]
 * portfolioLoss(table, [0, 1]).loss // => 0.333333
 * portfolioLoss(table, [0, 1]).cover // => [0, 1, 0]
 * ```
 */
export function portfolioLoss(table: TensorLike, members: readonly number[]): PortfolioLoss {
  const t = lossesOf(table, 'portfolioLoss')
  const n = t.shape[0] ?? 0
  if (members.length === 0 || members.some((m) => !(Number.isInteger(m) && m >= 0 && m < n)))
    throw new OmaiError('value', `portfolioLoss: members must be one or more rows from 0 to ${n - 1}`)
  const rows = take(t, members, 0)
  const perTask = min(rows, 0)
  return { loss: item(mean(perTask)) as number, perTask: perTask as Tensor, cover: toFlat(argmin(rows, 0)) }
}

/** The result of {@link leaveOneTaskOut}. */
export interface LeaveOneTaskOut {
  /** The portfolio built without each task, as rows of the table in the order added: one list per task. */
  readonly order: readonly (readonly number[])[]
  /** The loss on the task left out of the first s members of its portfolio, `[tasks, k]`. */
  readonly loss: Tensor
  /** That loss averaged over the tasks, `[k]`. */
  readonly mean: Tensor
}

/**
 * Leave-one-task-out assessment of greedy portfolios: for each task, the portfolio of k members built on the other tasks,
 * scored on the task left out by its best member among the first s, for each s. The mean over tasks says how well a
 * portfolio chosen on some tasks serves a new one, which the loss on the tasks it was built on does not.
 *
 * @param table - Losses `[candidates, tasks]`, with at least two tasks.
 * @param k - The size of the portfolios.
 * @param options - `exhaustive`, as for {@link greedyPortfolio}.
 * @returns The portfolio of each held-out task, its held-out loss after each member and the mean over tasks.
 * @throws OmaiError with code `shape` unless the table is a matrix with two or more tasks, and `value` as for
 *   {@link greedyPortfolio}.
 * @concept portfolio-selection
 * @index function Leave-one-task-out loss of portfolios built greedily on the other tasks.
 * @example
 * ```ts
 * import { leaveOneTaskOut } from 'omai-engine/tune'
 * import { toFlat } from 'omai-engine/tensor'
 * const table = [[0.3, 0.9, 0.5], [0.8, 0.2, 0.6], [0.4, 0.4, 0.4]]
 * toFlat(leaveOneTaskOut(table, 2).mean) // => [0.7, 0.4]
 * ```
 */
export function leaveOneTaskOut(table: TensorLike, k: number, options: GreedyPortfolioOptions = {}): LeaveOneTaskOut {
  const t = lossesOf(table, 'leaveOneTaskOut')
  const tasks = t.shape[1] ?? 0
  if (tasks < 2) throw new OmaiError('shape', 'leaveOneTaskOut: needs at least two tasks')
  sizeOf(k, t.shape[0] ?? 0, 'leaveOneTaskOut')
  const worst = item(max(t)) as number
  const orders: (readonly number[])[] = []
  const rows: Value[] = []
  for (let held = 0; held < tasks; held++) {
    const others = toFlat(arange(0, tasks)).filter((j) => j !== held)
    const { order } = greedyPortfolio(take(t, others, 1), k, options)
    orders.push(order)
    rows.push(reshape(prefixBest(take(t, [held], 1) as Tensor, order, worst), [-1]))
  }
  const loss = stack(rows, 0)
  return { order: orders, loss: loss as Tensor, mean: mean(loss, 0) as Tensor }
}

/** The result of {@link averageRank}. */
export interface AverageRank {
  /** The candidates, best first: by mean rank, the lower index first on ties. */
  readonly order: readonly number[]
  /** The mean over tasks of each candidate's rank, `[candidates]` (1 is the lowest loss; ties share their mean rank). */
  readonly rank: Tensor
  /** The rank of each candidate on each task, `[candidates, tasks]`. */
  readonly ranks: Tensor
}

/**
 * The candidates ordered by their rank averaged over the tasks: on each task the candidates are ranked by loss (ties share
 * their mean rank), and the ranks are averaged over the tasks. The ordering that needs no loss scale, against which a
 * greedy portfolio is set.
 *
 * @param table - Losses `[candidates, tasks]`.
 * @returns The order, the mean ranks and the ranks.
 * @throws OmaiError with code `shape` unless the table is a matrix, and `value` for a loss that is not finite.
 * @concept portfolio-selection
 * @index function Order the candidates of a table of losses by their rank averaged over the tasks.
 * @example
 * ```ts
 * import { averageRank } from 'omai-engine/tune'
 * import { toFlat } from 'omai-engine/tensor'
 * const table = [[0.3, 0.9, 0.5], [0.8, 0.2, 0.6], [0.4, 0.4, 0.4]]
 * averageRank(table).order // => [2, 0, 1]
 * toFlat(averageRank(table).rank) // => [2, 2.333333, 1.666667]
 * ```
 */
export function averageRank(table: TensorLike): AverageRank {
  const t = lossesOf(table, 'averageRank')
  const tasks = t.shape[1] ?? 0
  const columns = toFlat(arange(0, tasks)).map((j) => rankdata(reshape(take(t, [j], 1), [-1])))
  const ranks = stack(columns, 1)
  const rank = mean(ranks, 1)
  return { order: toFlat(argsort(rank)), rank: rank as Tensor, ranks: ranks as Tensor }
}

/** The state of {@link greedyPortfolioAlgorithm}. */
export interface GreedyPortfolioState {
  /** Members added. */
  readonly step: number
  /** The members, as rows of the table, in the order added. */
  readonly order: readonly number[]
  /** The best loss on each task so far, `[tasks]`. */
  readonly best: Tensor
  /** For each task, the row of the member that has its best loss (-1 while uncovered), `[tasks]`. */
  readonly cover: Tensor
  /** The portfolio loss: the mean of `best`. */
  readonly loss: number
}

/** Options of {@link greedyPortfolioAlgorithm}. */
export interface GreedyPortfolioAlgorithmOptions {
  /** The size of the portfolio (default 10 or the number of candidates). */
  readonly size?: number
  readonly name?: string
}

/** The paths {@link greedyPortfolioAlgorithm} logs, as a type. */
export type GreedyPortfolioPath =
  | 'portfolio/member'
  | 'portfolio/loss'
  | 'portfolio/gain'
  | 'portfolio/scores'
  | 'portfolio/best'
  | 'portfolio/cover'

/** What the greedy portfolio logs, by path: the member added, the loss and the gain, what each candidate would give and the tasks. */
export const greedyPortfolioContract: Contract<GreedyPortfolioState, GreedyPortfolioPath> = defineContract({
  'portfolio/member': scalar({ description: 'the candidate (its row of the table) added in the step' }),
  'portfolio/loss': scalar({
    description: 'the portfolio loss after the step: the mean over tasks of the best loss',
    direction: 'lower',
    quantity: 'objective',
  }),
  'portfolio/gain': scalar({ description: 'how much the addition lowered the portfolio loss', direction: 'higher' }),
  'portfolio/scores': tensor({
    role: 'output',
    shape: ['candidate'],
    description:
      'the portfolio loss each candidate would give if added at the step (a member already in gives the current loss)',
  }),
  'portfolio/best': tensor({
    role: 'state',
    shape: ['task'],
    description: 'the best loss on each task after the step',
  }),
  'portfolio/cover': tensor({
    role: 'state',
    shape: ['task'],
    description: 'for each task, the row of the member that has its best loss (-1 while the task is uncovered)',
  }),
})

/** What {@link greedyPortfolioAlgorithm} writes. */
export interface GreedyPortfolioChannels {
  readonly 'portfolio/member': RealSteps
  readonly 'portfolio/loss': RealSteps
  readonly 'portfolio/gain': RealSteps
  readonly 'portfolio/scores': TensorSteps<'float64'>
  readonly 'portfolio/best': TensorSteps<'float64'>
  readonly 'portfolio/cover': TensorSteps<'float64'>
}

/**
 * The channels of {@link greedyPortfolioAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { greedyPortfolioChannels } from 'omai-engine/tune'
 * Object.keys(greedyPortfolioChannels).length // => 6
 * ```
 */
export const greedyPortfolioChannels: ChannelTable<GreedyPortfolioChannels> = {
  'portfolio/member': stepChannels.real(greedyPortfolioContract['portfolio/member'].description),
  'portfolio/loss': stepChannels.real(greedyPortfolioContract['portfolio/loss'].description, 'lower'),
  'portfolio/gain': stepChannels.real(greedyPortfolioContract['portfolio/gain'].description, 'higher'),
  'portfolio/scores': stepChannels.float64(greedyPortfolioContract['portfolio/scores'].description, 'candidate'),
  'portfolio/best': stepChannels.float64(greedyPortfolioContract['portfolio/best'].description, 'task'),
  'portfolio/cover': stepChannels.float64(greedyPortfolioContract['portfolio/cover'].description, 'task'),
}

/**
 * The greedy portfolio as a stepped algorithm: each step scores every candidate by the portfolio loss it would give,
 * adds the best one and logs it, the new loss and gain, the scores of all the candidates, the best loss on each task and
 * the member that covers each task. Watching it shows why a portfolio of different configurations beats several good ones
 * of the same kind: the second member is chosen for the tasks the first serves badly. It takes the same steps as
 * {@link greedyPortfolio} and the state serialises and resumes.
 *
 * @param table - Losses `[candidates, tasks]`.
 * @param options - The size of the portfolio.
 * @returns The algorithm; it logs the paths of {@link greedyPortfolioContract}.
 * @throws OmaiError with code `shape` unless the table is a matrix, and `value` for a loss that is not finite or a size outside
 *   the candidates.
 * @concept portfolio-selection
 * @index algorithm Greedy portfolio of configurations for several tasks, one member added a step.
 * @example
 * ```ts
 * import { greedyPortfolioAlgorithm } from 'omai-engine/tune'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const table = [[0.3, 0.9, 0.5], [0.8, 0.2, 0.6], [0.4, 0.4, 0.4]]
 * runAlgorithm(greedyPortfolioAlgorithm(table, { size: 2 }), { maxSteps: 5 }).state.order // => [2, 1]
 * ```
 */
export function greedyPortfolioAlgorithm(
  table: TensorLike,
  options: GreedyPortfolioAlgorithmOptions = {},
): Algorithm<GreedyPortfolioState, GreedyPortfolioPath> {
  const t = lossesOf(table, 'greedyPortfolioAlgorithm')
  const candidates = t.shape[0] ?? 0
  const tasks = t.shape[1] ?? 0
  const size = options.size ?? Math.min(10, candidates)
  sizeOf(size, candidates, 'greedyPortfolioAlgorithm')
  const worst = item(max(t)) as number
  return {
    name: options.name ?? 'greedy-portfolio',
    config: { candidates, tasks, size },
    schema: withContract(channels({}), greedyPortfolioContract),
    init: () => ({
      step: 0,
      order: [],
      best: full([tasks], worst) as Tensor,
      cover: full([tasks], -1) as Tensor,
      loss: worst,
    }),
    step: (s, ctx) => {
      const scores = candidateScores(t, s.best)
      const next = nextMember(scores, s.order)
      const row = reshape(take(t, [next], 0), [-1])
      const better = sub(s.best, row)
      const best = minimum(s.best, row)
      const cover = where(greater(better, 0), next, s.cover)
      const loss = item(mean(best)) as number
      const gain = s.loss - loss
      if (ctx.wants('portfolio/member')) ctx.log('portfolio/member', next)
      if (ctx.wants('portfolio/loss')) ctx.log('portfolio/loss', loss)
      if (ctx.wants('portfolio/gain')) ctx.log('portfolio/gain', gain)
      if (ctx.wants('portfolio/scores')) ctx.log('portfolio/scores', scores)
      if (ctx.wants('portfolio/best')) ctx.log('portfolio/best', best)
      if (ctx.wants('portfolio/cover')) ctx.log('portfolio/cover', cover)
      return { step: s.step + 1, order: [...s.order, next], best: best as Tensor, cover: cover as Tensor, loss }
    },
    done: (s) => divergedIfNotFinite(s.loss) ?? (s.step >= size ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `the portfolio has its ${size} members` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as GreedyPortfolioState,
  }
}
