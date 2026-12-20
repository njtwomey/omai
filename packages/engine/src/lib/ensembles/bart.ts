/**
 * Bayesian additive regression trees (Chipman, George and McCulloch 2010): the function is a sum of many small trees,
 * each kept small and shallow by its prior, and the posterior over all of them is sampled by Bayesian backfitting. One
 * sweep takes the trees in turn: a Metropolis-Hastings move (grow, prune, change or swap, as in Chipman, George and
 * McCulloch 1998) on the residual the other trees leave, then fresh leaf values; then the noise variance. A tree is the list of its splits, each at a
 * node numbered as in a binary heap (the root is 1, the children of i are 2i and 2i + 1).
 */

import { OmaiError } from '../base/index.ts'
import { chi2 } from '../dists/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  type ObservableEstimator,
  observable,
  type RegressorAnswers,
  targetVector,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { lstsq } from '../numerics/linalg/index.ts'
import { chisquare, foldIn, type Key, normal, uniform } from '../random/index.ts'
import { ess, rhat } from '../sampling/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  bincount,
  cast,
  concat,
  div,
  equal,
  fromStorage,
  full,
  greater,
  item,
  lessEqual,
  log,
  logicalNot,
  maskedSelect,
  max,
  mean,
  min,
  mul,
  nonzero,
  ones,
  searchsorted,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  unique,
  unstack,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  onceChannel,
  type RealSteps,
  scalar,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  valueTypes,
} from '../trace/index.ts'

const WHO = 'bart'
const MAX_DEPTH = 20
type F = Tensor<'float64'>
type I = Tensor<'int32'>

/** One split of a tree: rows whose `feature` is at most `cut` go to node `2 id`, the others to `2 id + 1`. */
export type BartSplit = {
  readonly id: number
  readonly feature: number
  readonly cut: number
}

/** A tree of the sum: its splits in node order and the value of each leaf, the leaves in node order. */
export type BartTree = {
  readonly splits: readonly BartSplit[]
  readonly values: number[]
}

/** One posterior draw: the trees, in the units of the standardised target, and the noise standard deviation. */
export type BartDraw = {
  readonly trees: readonly BartTree[]
  /** The noise standard deviation in the target's units. */
  readonly sigma: number
  /** The chain the draw is from (0 when there is one). */
  readonly chain: number
}

/** The options of {@link bartAlgorithm}. */
export interface BartOptions {
  /** How many trees add up to the function (default 50). */
  readonly trees?: number
  /** The leaf prior's spread: `k` of its standard deviations cover half the range of the target (default 2). */
  readonly k?: number
  /** The degrees of freedom of the noise prior (default 3). */
  readonly nu?: number
  /** The prior probability that the noise is below the residual spread of a linear fit (default 0.9). */
  readonly q?: number
  /** The prior that a node at depth d splits is `alpha (1 + d)^-beta` (defaults 0.95 and 2). */
  readonly alpha?: number
  readonly beta?: number
  /** Sweeps thrown away before draws are kept (default 100). */
  readonly burn?: number
  /** Draws kept by each chain, one per sweep (default 200). */
  readonly draws?: number
  /**
   * Chains sampled side by side from their own keys, one sweep of each a step (default 1). Their kept draws are pooled,
   * and with two or more each step reports R-hat and the effective sample size of the noise over them.
   */
  readonly chains?: number
  /** A known noise standard deviation; `null` (default) samples it. */
  readonly sigma?: number | null
}

type Grown = BartTree & {
  /** The leaf of each training row, as a position among the leaves. */
  readonly slot: I
}

/** One chain of {@link bartAlgorithm}: its trees, their fits, its noise. */
export interface BartChain {
  readonly trees: readonly Grown[]
  /** Each tree's fit at the training rows, `[trees, n]`, and their sum `[n]`, in the units of the scaled target. */
  readonly fits: F
  readonly total: F
  /** The noise standard deviation in the units of the scaled target. */
  readonly sigma: number
  /** The share of the last sweep's tree moves that were accepted. */
  readonly acceptance: number
}

/** The state of {@link bartAlgorithm}. */
export interface BartState {
  /** Every chain, each at the same sweep. */
  readonly chains: readonly BartChain[]
  readonly iteration: number
  /** The kept draws of every chain, sweep by sweep, and within a sweep chain by chain. */
  readonly draws: readonly BartDraw[]
}

/** What every sweep of {@link bartAlgorithm} can report; with several chains, their mean (the fit) or pool (the splits). */
export interface BartChannels {
  readonly sigma: RealSteps
  readonly rmse: RealSteps
  readonly acceptance: RealSteps
  readonly leaves: RealSteps
  readonly fitted: TensorSteps
  readonly splitShare: TensorSteps
  /** R-hat of the noise over the chains' kept draws so far (two chains and four draws each at least). */
  readonly rhat: RealSteps
  /** The bulk effective sample size of the noise over the chains' kept draws so far. */
  readonly ess: RealSteps
}

/**
 * The channels of {@link bartAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { bartChannels } from 'omai-engine/ensembles'
 * Object.keys(bartChannels) // => ['sigma', 'rmse', 'acceptance', 'leaves', 'fitted', 'splitShare', 'rhat', 'ess']
 * ```
 */
export const bartChannels: ChannelTable<BartChannels> = {
  sigma: stepChannels.real('the noise standard deviation of the sweep, in the target’s units'),
  rmse: stepChannels.real('root mean squared error of the sum of trees at the training rows', 'lower'),
  acceptance: stepChannels.real('share of the sweep’s tree moves accepted'),
  leaves: stepChannels.real('mean number of leaves per tree'),
  fitted: stepChannels.float64('the sum of trees at the training rows', 'rows'),
  splitShare: stepChannels.float64('the share of all splits that use each feature', 'features'),
  rhat: stepChannels.real(
    'R-hat of the noise sd over the chains’ kept draws (rank-normalised split R-hat); above 1.01 they disagree',
    'lower',
  ),
  ess: stepChannels.real('bulk effective sample size of the noise sd over the chains’ kept draws', 'higher'),
}

const depthOf = (id: number): number => 31 - Math.clz32(id)

/** The leaves of a tree, in node order. */
function leavesOf(splits: readonly BartSplit[]): number[] {
  if (splits.length === 0) return [1]
  const inner = new Set(splits.map((s) => s.id))
  return splits
    .flatMap((s) => [2 * s.id, 2 * s.id + 1])
    .filter((id) => !inner.has(id))
    .sort((a, b) => a - b)
}

/** The leaf of each row, as a position among {@link leavesOf}. */
function slotsOf(columns: readonly F[], n: number, splits: readonly BartSplit[]): I {
  let node = full([n], 1, { dtype: 'int32' }) as I
  for (const s of splits) {
    const side = where(
      lessEqual(columns[s.feature] as F, s.cut),
      full([n], 2 * s.id, { dtype: 'int32' }),
      2 * s.id + 1,
    ) as I
    node = where(equal(node, s.id), side, node) as I
  }
  return searchsorted(tensor(leavesOf(splits), { dtype: 'int32' }), node)
}

/** The splits whose two children are both leaves. */
function prunable(splits: readonly BartSplit[]): BartSplit[] {
  const inner = new Set(splits.map((s) => s.id))
  return splits.filter((s) => !inner.has(2 * s.id) && !inner.has(2 * s.id + 1))
}

const ordered = (splits: readonly BartSplit[]): BartSplit[] => [...splits].sort((a, b) => a.id - b.id)

interface Prepared {
  readonly x: F
  readonly columns: readonly F[]
  readonly n: number
  readonly d: number
  /** The target shifted by the middle of its range and divided by the range. */
  readonly y: F
  readonly middle: number
  readonly range: number
}

/**
 * The model at a sweep, in the target's units: the noise, the mean size of a tree, the fit and the use of each feature,
 * each the mean over the chains (the splits pooled over them).
 */
function readingsOf(
  p: Prepared,
  s: BartState,
): { readonly sigma: number; readonly leaves: number; readonly fitted: F; readonly splitShare: F } {
  const trees = s.chains.flatMap((c) => c.trees)
  const used = cast(splitCounts(trees, p.d), 'float64') as F
  const chains = s.chains.length
  return {
    sigma: (s.chains.reduce((a, c) => a + c.sigma, 0) / chains) * p.range,
    leaves: trees.reduce((a, t) => a + t.splits.length + 1, 0) / Math.max(1, trees.length),
    fitted: add(mul(mean(stack(s.chains.map((c) => c.total)), 0), p.range), p.middle) as F,
    splitShare: div(used, Math.max(1, item(sum(used)))) as F,
  }
}

/**
 * The noise of the kept draws, `[chains, draws]` (the draws of each chain in the order they were kept), from draws
 * listed in any order.
 */
function sigmaByChain(draws: readonly BartDraw[], chains: number): F {
  const sigma = tensor(draws.map((d) => d.sigma)) as F
  const chain = tensor(draws.map((d) => d.chain))
  return stack(toFlat(arange(chains)).map((c) => maskedSelect(sigma, equal(chain, c)))) as F
}

/** R-hat and the bulk effective sample size of the noise over the chains, once two chains have four draws each. */
function convergenceOf(draws: readonly BartDraw[], chains: number): { readonly rhat?: number; readonly ess?: number } {
  if (chains < 2 || draws.length < 4 * chains) return {}
  const sigma = sigmaByChain(draws, chains)
  const r = rhat(sigma)
  const e = ess(sigma)
  return { ...(Number.isFinite(r) ? { rhat: r } : {}), ...(Number.isFinite(e) ? { ess: e } : {}) }
}

function prepare(data: LearnData): Prepared {
  const m = matrixView(data.x, WHO, { minSamples: 2 })
  const raw = fromStorage(Float64Array.from(targetVector(data.y ?? [], WHO, m.n)), [m.n], 'float64')
  const lo = item(min(raw))
  const hi = item(max(raw))
  const middle = (lo + hi) / 2
  const range = hi - lo || 1
  const x = fromStorage(m.data, [m.n, m.d], 'float64')
  return { x, columns: unstack(x, 1) as F[], n: m.n, d: m.d, y: div(sub(raw, middle), range) as F, middle, range }
}

/** The residual standard deviation of the least-squares fit, or of the target when there are too few rows. */
function spreadOf(p: Prepared): number {
  const flat = sqrt(mean(square(sub(p.y, mean(p.y)))))
  if (p.n <= p.d + 1) return item(flat)
  const design = concat([ones([p.n, 1]), p.x], 1) as F
  const residual = sub(p.y, sum(mul(design, lstsq(design, p.y)), 1))
  return Math.sqrt(item(sum(square(residual))) / (p.n - p.d - 1))
}

interface Priors {
  readonly alpha: number
  readonly beta: number
  /** The variance of a leaf value's prior. */
  readonly leaf: number
}

/** The log marginal likelihood of the residual under a tree, up to what every tree shares. */
function marginal(slot: I, leaves: number, residual: F, variance: number, leaf: number): number {
  const counts = cast(bincount(slot, leaves), 'float64') as F
  const sums = bincount(slot, leaves, residual) as F
  const total = add(variance, mul(counts, leaf)) as F
  const fit = div(mul(leaf / (2 * variance), square(sums)), total)
  return item(sum(add(mul(0.5, log(div(variance, total))), fit)))
}

const pick = <T>(from: readonly T[], u: number): T => from[Math.min(from.length - 1, Math.floor(u * from.length))] as T

/** The values of a feature on the rows, without the largest: where a node holding them can cut. */
const cutsOf = (p: Prepared, rows: I, feature: number): number[] =>
  toFlat(unique(take(p.columns[feature] as F, rows, 0)).values as F).slice(0, -1)

/** The features a node holding the rows can split on: those with at least two values there. */
function splittable(p: Prepared, rows: I): number[] {
  if ((rows.shape[0] ?? 0) < 2) return []
  const held = take(p.x, rows, 0)
  return toFlat(nonzero(greater(max(held, 0), min(held, 0)))[0] as I)
}

/** The rows that a split sends left and right. */
function halves(p: Prepared, rows: I, split: BartSplit): [I, I] {
  const left = lessEqual(take(p.columns[split.feature] as F, rows, 0), split.cut)
  return [maskedSelect(rows, left) as I, maskedSelect(rows, logicalNot(left)) as I]
}

/** The training rows that reach a node. */
function rowsAt(p: Prepared, splits: readonly BartSplit[], id: number): I {
  let rows = arange(p.n, undefined, undefined, { dtype: 'int32' }) as I
  for (let level = depthOf(id); level > 0; level--) {
    const child = id >> (level - 1)
    const split = splits.find((s) => s.id === child >> 1) as BartSplit
    rows = halves(p, rows, split)[child & 1] as I
  }
  return rows
}

/** The prior probability that a node at this depth splits. */
const splitProbability = (priors: Priors, depth: number): number =>
  depth >= MAX_DEPTH ? 0 : priors.alpha * (1 + depth) ** -priors.beta

/**
 * The log prior of a tree on these rows: each inner node splits, on a feature and a cut drawn uniformly from those its
 * rows allow, and each leaf that could split does not. `-Infinity` for a tree the prior cannot draw.
 */
function logPrior(p: Prepared, splits: readonly BartSplit[], priors: Priors): number {
  const byId = new Map(splits.map((s) => [s.id, s]))
  const visit = (id: number, rows: I): number => {
    const features = splittable(p, rows)
    const probability = features.length > 0 ? splitProbability(priors, depthOf(id)) : 0
    const split = byId.get(id)
    if (split === undefined) return Math.log(1 - probability)
    const cuts = features.includes(split.feature) ? cutsOf(p, rows, split.feature) : []
    if (!cuts.includes(split.cut)) return Number.NEGATIVE_INFINITY
    const [left, right] = halves(p, rows, split)
    const here = Math.log(probability) - Math.log(features.length) - Math.log(cuts.length)
    return here + visit(2 * id, left) + visit(2 * id + 1, right)
  }
  return visit(1, arange(p.n, undefined, undefined, { dtype: 'int32' }) as I)
}

/** The leaves that have something to split on. */
const growable = (p: Prepared, splits: readonly BartSplit[]): number[] =>
  leavesOf(splits).filter((id) => depthOf(id) < MAX_DEPTH && splittable(p, rowsAt(p, splits, id)).length > 0)

const withRule = (splits: readonly BartSplit[], id: number, rule: BartSplit): BartSplit[] =>
  splits.map((s) => (s.id === id ? { id, feature: rule.feature, cut: rule.cut } : s))

/**
 * Every tree a swap can give (Chipman, George and McCulloch 1998): an inner node and an inner child of it exchange their
 * rules; a node whose two children have one rule exchanges with both.
 */
function swaps(splits: readonly BartSplit[]): BartSplit[][] {
  const byId = new Map(splits.map((s) => [s.id, s]))
  return splits.flatMap((parent) => {
    const children = [byId.get(2 * parent.id), byId.get(2 * parent.id + 1)].filter((s) => s !== undefined)
    const [a, b] = children
    if (a !== undefined && b !== undefined && a.feature === b.feature && a.cut === b.cut)
      return [withRule(withRule(withRule(splits, parent.id, a), a.id, parent), b.id, parent)]
    return children.map((child) => withRule(withRule(splits, parent.id, child), child.id, parent))
  })
}

const sameTree = (a: readonly BartSplit[], b: readonly BartSplit[]): boolean =>
  a.length === b.length && a.every((s, i) => s.id === b[i]?.id && s.feature === b[i]?.feature && s.cut === b[i]?.cut)

/** The probabilities of the moves from a tree: a stump can only grow. */
const movesOf = (splits: readonly BartSplit[]) =>
  splits.length === 0 ? { grow: 1, prune: 0, change: 0, swap: 0 } : { grow: 0.25, prune: 0.25, change: 0.4, swap: 0.1 }

/**
 * A proposed tree with the log of the ratio of the probability of proposing the way back to that of proposing it, or
 * nothing when the move drawn has nowhere to go.
 */
function propose(
  p: Prepared,
  splits: readonly BartSplit[],
  u: readonly number[],
): { readonly splits: BartSplit[]; readonly back: number } | undefined {
  const [which = 0, where_ = 0, at = 0, value = 0] = u
  const own = movesOf(splits)
  if (which < own.grow) {
    const open = growable(p, splits)
    if (open.length === 0) return undefined
    const id = pick(open, where_)
    const rows = rowsAt(p, splits, id)
    const features = splittable(p, rows)
    const feature = pick(features, at)
    const cuts = cutsOf(p, rows, feature)
    const next = ordered([...splits, { id, feature, cut: pick(cuts, value) }])
    const forward = own.grow / (open.length * features.length * cuts.length)
    return { splits: next, back: Math.log(movesOf(next).prune / prunable(next).length / forward) }
  }
  if (which < own.grow + own.prune) {
    const candidates = prunable(splits)
    const gone = pick(candidates, where_)
    const next = splits.filter((s) => s.id !== gone.id)
    const rows = rowsAt(p, next, gone.id)
    const forward = own.prune / candidates.length
    const reverse =
      movesOf(next).grow /
      (growable(p, next).length * splittable(p, rows).length * cutsOf(p, rows, gone.feature).length)
    return { splits: [...next], back: Math.log(reverse / forward) }
  }
  if (which < own.grow + own.prune + own.change) {
    const node = pick(splits, where_)
    const rows = rowsAt(p, splits, node.id)
    const feature = pick(splittable(p, rows), at)
    const cuts = cutsOf(p, rows, feature)
    const next = withRule(splits, node.id, { id: node.id, feature, cut: pick(cuts, value) })
    return { splits: next, back: Math.log(cuts.length / cutsOf(p, rows, node.feature).length) }
  }
  const options = swaps(splits)
  if (options.length === 0) return undefined
  const next = pick(options, where_)
  const returning = swaps(next)
  const reverse = returning.filter((t) => sameTree(t, splits)).length / returning.length
  if (reverse === 0) return undefined
  const forward = options.filter((t) => sameTree(t, next)).length / options.length
  return { splits: next, back: Math.log(reverse / forward) }
}

/**
 * One Metropolis-Hastings move on one tree given the residual the others leave; the tree it gives back still has its old
 * leaf values.
 */
function move(p: Prepared, tree: Grown, residual: F, variance: number, priors: Priors, key: Key): Grown | undefined {
  const u = toFlat(uniform(key, [5]))
  const proposed = propose(p, tree.splits, u)
  if (proposed === undefined) return undefined
  const prior = logPrior(p, proposed.splits, priors)
  if (prior === Number.NEGATIVE_INFINITY) return undefined
  const slot = slotsOf(p.columns, p.n, proposed.splits)
  const logRatio =
    prior -
    logPrior(p, tree.splits, priors) +
    proposed.back +
    marginal(slot, leavesOf(proposed.splits).length, residual, variance, priors.leaf) -
    marginal(tree.slot, leavesOf(tree.splits).length, residual, variance, priors.leaf)
  return Math.log(u[4] as number) < logRatio ? { splits: proposed.splits, slot, values: tree.values } : undefined
}

/** Fresh leaf values from their normal posterior. */
function leafValues(slot: I, leaves: number, residual: F, variance: number, leaf: number, key: Key): F {
  const counts = cast(bincount(slot, leaves), 'float64') as F
  const total = add(variance, mul(counts, leaf)) as F
  const centre = div(mul(bincount(slot, leaves, residual) as F, leaf), total)
  const spread = sqrt(div(variance * leaf, total))
  return add(centre, mul(spread, normal(key, [leaves]))) as F
}

/** How many splits use each feature, over a set of trees. */
function splitCounts(trees: readonly BartTree[], d: number): I {
  const used = trees.flatMap((t) => t.splits.map((s) => s.feature))
  return used.length === 0
    ? (zeros([d], { dtype: 'int32' }) as I)
    : (bincount(tensor(used, { dtype: 'int32' }), d) as I)
}

/**
 * The sampler of Bayesian additive regression trees: one step is one sweep over the trees and the noise, and after
 * `burn` sweeps each step's trees are kept as a posterior draw.
 *
 * @param data - The inputs `x` `[n, d]` and the targets `y` `[n]`.
 * @param options - See {@link BartOptions}.
 * @returns The algorithm.
 * @throws OmaiError `value` for no trees or a known noise that is not positive.
 * @reference H. A. Chipman, E. I. George and R. E. McCulloch, BART: Bayesian additive regression trees, Annals of
 * Applied Statistics 4 (2010).
 * @reference A. Kapelner and J. Bleich, bartMachine: machine learning with Bayesian additive regression trees, Journal
 * of Statistical Software 70 (2016).
 * @index algorithm Bayesian additive regression trees sampled by backfitting.
 * @example
 * ```ts
 * import { bartAlgorithm } from 'omai-engine/ensembles'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [4], [5]]
 * const algorithm = bartAlgorithm({ x, y: [0, 0, 0, 1, 1, 1] }, { trees: 5, burn: 2, draws: 3 })
 * runAlgorithm(algorithm, { seed: 0, maxSteps: 10 }).state.draws.length // => 3
 * ```
 */
export function bartAlgorithm(data: LearnData, options: BartOptions = {}): Algorithm<BartState, keyof BartChannels> {
  const count = options.trees ?? 50
  const k = options.k ?? 2
  const nu = options.nu ?? 3
  const q = options.q ?? 0.9
  const alpha = options.alpha ?? 0.95
  const beta = options.beta ?? 2
  const burn = options.burn ?? 100
  const draws = options.draws ?? 200
  const chains = options.chains ?? 1
  const known = options.sigma ?? null
  if (!(Number.isInteger(count) && count >= 1)) throw new OmaiError('value', `${WHO}: trees must be at least 1`)
  if (!(Number.isInteger(chains) && chains >= 1)) throw new OmaiError('value', `${WHO}: chains must be at least 1`)
  if (known !== null && !(known > 0)) throw new OmaiError('value', `${WHO}: a known sigma must be positive`)
  const p = prepare(data)
  const priors: Priors = { alpha, beta, leaf: (0.5 / (k * Math.sqrt(count))) ** 2 }
  const rough = Math.max(spreadOf(p), 1e-6)
  const lambda = (rough ** 2 * item(chi2(nu).ppf(1 - q))) / nu

  return {
    name: 'bart',
    config: { trees: count, k, nu, q, alpha, beta, burn, draws, chains, sigma: known },
    schema: channels({
      metrics: {
        sigma: { description: bartChannels.sigma.description },
        rmse: { description: bartChannels.rmse.description, direction: 'lower' },
        acceptance: { description: bartChannels.acceptance.description },
        leaves: { description: bartChannels.leaves.description },
        rhat: { description: bartChannels.rhat.description, direction: 'lower' },
        ess: { description: bartChannels.ess.description, direction: 'higher' },
      },
      tensors: {
        fitted: { role: 'state', description: bartChannels.fitted.description, shape: ['n'] },
        splitShare: { role: 'state', description: bartChannels.splitShare.description, shape: ['d'] },
      },
    }),
    init: () => {
      const start = item(mean(p.y)) / count
      const stump: Grown = { splits: [], slot: zeros([p.n], { dtype: 'int32' }) as I, values: [start] }
      // Every chain starts from the same stumps; their keys tell them apart.
      const chain: BartChain = {
        trees: Array.from({ length: count }, () => stump),
        fits: full([count, p.n], start) as F,
        total: full([p.n], start * count) as F,
        sigma: known === null ? rough : known / p.range,
        acceptance: 0,
      }
      return { chains: toFlat(arange(chains)).map(() => chain), iteration: 0, draws: [] }
    },
    step: (s, ctx) => {
      const iteration = s.iteration + 1
      // The first chain draws from the step's key, as a single chain always has; the others from keys of their own.
      const swept = s.chains.map((c, i) => sweepOf(c, i === 0 ? ctx.key : foldIn(ctx.key, count + i)))
      const kept: BartDraw[] =
        iteration > burn && iteration <= burn + draws
          ? swept.map((c, i) => ({
              trees: c.trees.map((t) => ({ splits: t.splits, values: t.values })),
              sigma: c.sigma * p.range,
              chain: i,
            }))
          : []
      return { chains: swept, iteration, draws: kept.length > 0 ? [...s.draws, ...kept] : s.draws }
    },
    done: (s) => (s.iteration >= burn + draws ? 'completed' : undefined),
    reason: (s) => (s.iteration >= burn + draws ? 'all the draws are taken' : undefined),
    observe: (s) => {
      const r = readingsOf(p, s)
      const each = (f: (c: BartChain) => number): number => s.chains.reduce((a, c) => a + f(c), 0) / s.chains.length
      return {
        metrics: {
          sigma: r.sigma,
          rmse: each((c) => item(sqrt(mean(square(sub(p.y, c.total)))))) * p.range,
          ...(s.iteration === 0 ? {} : { acceptance: each((c) => c.acceptance) }),
          leaves: r.leaves,
          ...convergenceOf(s.draws, s.chains.length),
        },
        tensors: {
          fitted: { role: 'state', value: r.fitted },
          splitShare: { role: 'state', value: r.splitShare },
        },
      }
    },
  }

  /** One sweep of a chain: each tree moved and given fresh leaves on the residual of the others, then the noise. */
  function sweepOf(s: BartChain, sweep: Key): BartChain {
    const variance = s.sigma ** 2
    const fits = [...(unstack(s.fits, 0) as F[])]
    let total = s.total
    let accepted = 0
    const trees = s.trees.map((tree, j) => {
      const own = foldIn(sweep, j)
      const residual = add(sub(p.y, total), fits[j] as F) as F
      const moved = move(p, tree, residual, variance, priors, foldIn(own, 0))
      if (moved !== undefined) accepted++
      const next = moved ?? tree
      const leaves = leavesOf(next.splits).length
      const values = leafValues(next.slot, leaves, residual, variance, priors.leaf, foldIn(own, 1))
      const fit = take(values, next.slot, 0) as F
      total = add(sub(total, fits[j] as F), fit) as F
      fits[j] = fit
      return { splits: next.splits, slot: next.slot, values: toFlat(values) }
    })
    const sigma =
      known === null
        ? Math.sqrt(
            (nu * lambda + item(sum(square(sub(p.y, total))))) / item(chisquare(foldIn(sweep, count), [], nu + p.n)),
          )
        : known / p.range
    return { trees, fits: stack(fits) as F, total, sigma, acceptance: accepted / count }
  }
}

/** The hyperparameters of {@link bart}. */
export interface BartHyper {
  readonly trees: number
  readonly k: number
  readonly nu: number
  readonly q: number
  readonly alpha: number
  readonly beta: number
  readonly burn: number
  /** Draws kept by each chain (default 50: 200 in all over the default four chains). */
  readonly draws: number
  /**
   * Chains sampled side by side (default 4). Each burns in on its own, so four chains of 50 draws cost twice one chain
   * of 200; their draws are pooled for the prediction, and `bart/rhat` and `bart/ess` say whether they agree. Four is
   * what Vehtari et al. (2021) recommend for R-hat; one chain has no R-hat, and on Friedman's first function its 90%
   * intervals held the true function on 0.78 to 0.81 of fresh rows against 0.96 to 0.97 for four chains of 50.
   */
  readonly chains: number
  /** A known noise standard deviation; `null` samples it. */
  readonly sigma: number | null
}

/** The fitted parameters of {@link bart}: the kept draws, and what puts them back in the target's units. */
export type BartParams = {
  /** The kept draws of every chain, pooled. */
  readonly draws: readonly BartDraw[]
  readonly chains: number
  readonly middle: number
  readonly range: number
  readonly nFeatures: number
}

/** What a fitted {@link bart} offers. */
export interface BartVerbs {
  /** The posterior mean `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The function of every kept draw at each row, `[draws, m]`. */
  readonly predictDraws: (x: TensorLike) => Tensor
  /** The posterior mean and standard deviation `[m]` of the function. */
  readonly predictWithStd: (x: TensorLike) => { readonly mean: Tensor; readonly std: Tensor }
  /** The coefficient of determination of the mean on a labelled dataset. */
  readonly score: (data: LearnData) => number
  /** The noise standard deviation of every kept draw by chain, `[chains, draws]` (ready for `rhat` and `ess`). */
  readonly sigmaTrace: Tensor
  /** How many splits of each draw use each feature, `[draws, d]`. */
  readonly variableCounts: Tensor
}

/**
 * The fit channels of {@link bart}: the model's quantities under `bart/`, the sampler's (its error and acceptance)
 * under `solver/`.
 */
export interface BartFitChannels {
  readonly 'bart/sigma': RealSteps
  readonly 'solver/rmse': RealSteps
  readonly 'solver/acceptance': RealSteps
  readonly 'bart/leaves': RealSteps
  readonly 'bart/fitted': TensorSteps
  readonly 'bart/splitShare': TensorSteps
  /** R-hat of the noise sd over the chains' kept draws: above 1.01 the chains have not mixed. */
  readonly 'bart/rhat': RealSteps
  /** The bulk effective sample size of the noise sd over the chains' kept draws. */
  readonly 'bart/ess': RealSteps
}

/** The predict channels of {@link bart}. */
export interface BartPredictChannels {
  readonly 'query/draws': F
  readonly 'query/std': F
}

const FIT: ChannelTable<BartFitChannels> = {
  'bart/sigma': bartChannels.sigma,
  'solver/rmse': bartChannels.rmse,
  'solver/acceptance': bartChannels.acceptance,
  'bart/leaves': bartChannels.leaves,
  'bart/fitted': bartChannels.fitted,
  'bart/splitShare': bartChannels.splitShare,
  'bart/rhat': bartChannels.rhat,
  'bart/ess': bartChannels.ess,
}

/**
 * The model's quantities of a sweep, at their `bart/` paths: read from the sampler's own observation (its `sigma`,
 * `leaves`, `fitted` and `splitShare`), so the run event declares them as they are written.
 */
const BART_CONTRACT: Contract<BartState> = {
  'bart/sigma': scalar({ from: 'sigma', description: bartChannels.sigma.description }),
  'bart/leaves': scalar({ from: 'leaves', description: bartChannels.leaves.description }),
  'bart/fitted': tensorSource({
    from: 'fitted',
    role: 'state',
    description: bartChannels.fitted.description,
    shape: ['n'],
  }),
  'bart/splitShare': tensorSource({
    from: 'splitShare',
    role: 'state',
    description: bartChannels.splitShare.description,
    shape: ['d'],
  }),
  'bart/rhat': scalar({ from: 'rhat', description: bartChannels.rhat.description, direction: 'lower' }),
  'bart/ess': scalar({ from: 'ess', description: bartChannels.ess.description, direction: 'higher' }),
}

/** The sampler's paths of the model's quantities, which the `bart/` ones replace on the estimator's tape. */
const MOVED = ['solver/sigma', 'solver/leaves', 'solver/fitted', 'solver/splitShare', 'solver/rhat', 'solver/ess']

const PREDICT: ChannelTable<BartPredictChannels> = {
  'query/draws': onceChannel('the function of every kept draw at each query', valueTypes.float64(['draws', 'queries'])),
  'query/std': onceChannel(
    'the posterior standard deviation of the function at each query',
    valueTypes.float64(['queries']),
  ),
}

const bartChain =
  (p: BartParams): Chain<RegressorAnswers, BartPredictChannels> =>
  (x, step) => {
    const rows = step('design', () => {
      const m = matrixView(x, `${WHO}.predict`, { nFeatures: p.nFeatures })
      return fromStorage(m.data, [m.n, m.d], 'float64') as F
    })
    const draws = step('query/draws', () => {
      const columns = unstack(rows(), 1) as F[]
      const m = rows().shape[0] as number
      const each = p.draws.map((draw) => {
        let total = zeros([m]) as F
        for (const tree of draw.trees)
          total = add(total, take(tensor(tree.values), slotsOf(columns, m, tree.splits), 0)) as F
        return add(mul(total, p.range), p.middle) as F
      })
      return stack(each) as F
    })
    const predicted = step('predicted', () => mean(draws(), 0) as F)
    const std = step('query/std', () => sqrt(mean(square(sub(draws(), predicted())), 0)) as F)
    return { answers: { predicted }, channels: { 'query/draws': draws, 'query/std': std } }
  }

/**
 * Bayesian additive regression trees on the iterative base ({@link bartAlgorithm}): a posterior over sums of small trees,
 * so the prediction comes with its uncertainty. Four chains are sampled side by side by default and their draws pooled;
 * `bart/rhat` and `bart/ess` (R-hat and the effective sample size of the noise over the chains, from
 * `sampling/diagnostics`) say whether they agree, and an R-hat above 1.01 says the intervals are not yet to be trusted.
 * `sigmaTrace` (by chain) and `variableCounts` show the sampler's noise and which features it splits on; the fit of
 * every sweep is a channel. With `sigma` given, the leaf model is normal with that known noise.
 *
 * @index estimator Bayesian additive regression trees with posterior draws.
 * @example
 * ```ts
 * import { bart } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * // A step in the first feature; the second is noise.
 * const x = Array.from({ length: 40 }, (_, i) => [i / 39, (i * 17) % 40])
 * const y = x.map(([a = 0]) => (a > 0.5 ? 1 : 0))
 * const fitted = bart({ trees: 10, burn: 50, draws: 50 }).fit({ x, y })
 * const [low = 0, high = 0] = toFlat(fitted.predict([[0.2, 3], [0.8, 3]]))
 * high - low > 0.8 // => true
 * ```
 */
export const bart: EstimatorFactory<
  ObservableEstimator<
    BartHyper,
    BartState,
    BartParams,
    BartVerbs,
    never,
    RegressorAnswers,
    BartFitChannels,
    BartPredictChannels
  >
> = estimatorFactory(
  observable<
    BartHyper,
    BartState,
    BartParams,
    BartVerbs,
    never,
    RegressorAnswers,
    BartFitChannels,
    BartPredictChannels
  >({
    name: 'ensembles/bart',
    kind: 'regressor',
    defaults: {
      trees: 50,
      k: 2,
      nu: 3,
      q: 0.9,
      alpha: 0.95,
      beta: 2,
      burn: 100,
      draws: 50,
      chains: 4,
      sigma: null,
    },
    hyperSpace: (h) =>
      dict({
        trees: int(1, Math.max(200, h.trees), { default: h.trees, label: 'trees' }),
        k: real(0.5, Math.max(5, h.k), { default: h.k, label: 'leaf shrinkage' }),
        burn: int(0, Math.max(1000, h.burn), { default: h.burn, label: 'burn-in sweeps' }),
        draws: int(1, Math.max(1000, h.draws), { default: h.draws, label: 'kept draws per chain' }),
        chains: int(1, Math.max(16, h.chains), { default: h.chains, label: 'chains' }),
      }),
    // The fit's key is the sampler's one source of randomness.
    algorithm: (data, h) => bartAlgorithm(data, h),
    maxSteps: (h) => h.burn + h.draws,
    params: (s, data): BartParams => {
      const p = prepare(data)
      // A run stopped before any draw was kept answers with the last trees of each chain.
      const last: BartDraw[] = s.chains.map((c, chain) => ({
        trees: c.trees.map((t) => ({ splits: t.splits, values: t.values })),
        sigma: c.sigma * p.range,
        chain,
      }))
      return {
        draws: s.draws.length > 0 ? s.draws : last,
        chains: s.chains.length,
        middle: p.middle,
        range: p.range,
        nFeatures: p.d,
      }
    },
    channels: { fit: FIT, predict: PREDICT },
    contract: () => BART_CONTRACT,
    undeclared: MOVED,
    chain: bartChain,
    verbs: (p, _h, chain) => ({
      predict: (x) => chain(x).answers.predicted(),
      predictDraws: (x) => chain(x).channels['query/draws'](),
      predictWithStd: (x) => {
        const c = chain(x)
        return { mean: c.answers.predicted(), std: c.channels['query/std']() }
      },
      score: (data) => {
        const truth = tensor(Array.from(targetVector(data.y ?? [], WHO))) as F
        const residual = item(sum(square(sub(truth, chain(data.x).answers.predicted())))) as number
        const total = item(sum(square(sub(truth, mean(truth))))) as number
        return total === 0 ? 0 : 1 - residual / total
      },
      sigmaTrace: sigmaByChain(p.draws, p.chains),
      variableCounts: stack(p.draws.map((d) => splitCounts(d.trees, p.nFeatures))) as Tensor,
    }),
  }),
  {
    trees: 'number',
    k: 'number',
    nu: 'number',
    q: 'number',
    alpha: 'number',
    beta: 'number',
    burn: 'number',
    draws: 'number',
    chains: 'number',
    sigma: 'number',
  },
)
