/**
 * Leaf refresh for fitted forests and boosted models: every tree keeps its splits and its leaves are refilled from new
 * rows, one tree (or one boosting stage) at a time. A forest's leaves become the weighted means of the new targets (or
 * class counts); a boosted model's stages are walked in order on the new rows, each stage's leaf values recomputed by the
 * rule the model was fitted with (the loss's line search, a Newton step or the mean residual) against the predictions of
 * the stages already refreshed, as XGBoost's refresh updater does. What a learner sees is how far the leaves move, how
 * many no new row reaches, and the error after each tree or stage beside what the stale model would have had.
 */

import { OmaiError } from '../base/index.ts'
import type { LearnData } from '../learn/estimator.ts'
import { codesFor, matrixView, sampleWeightsOf, targetVector } from '../learn/validation.ts'
import {
  add,
  argmax,
  cast,
  div,
  fromStorage,
  item,
  mul,
  notEqual,
  ones,
  square,
  sub,
  sum as sumOf,
  type Tensor,
  tensor,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { type RefitOptions, refitTree } from '../trees/refit.ts'
import { applyTree, type FittedTree, treeOutputs } from '../trees/tree.ts'
import {
  type GradientBoostingHyper,
  type GradientBoostingParams,
  type LossSpec,
  lossSpec,
  stagedRawOf,
} from './_boosting.ts'
import { isSurvivalLoss } from './_survival-loss.ts'
import type { ForestParams } from './forest.ts'
import type { FittedForestLike } from './forest-weights.ts'

/** The leaves of a tree, in node order. */
const leavesOf = (tree: FittedTree): number[] => tree.left.flatMap((l, node) => (l === -1 ? [node] : []))

/** The nodes of a tree, each before its children. */
function preorder(tree: FittedTree): number[] {
  const out: number[] = []
  const stack = [0]
  while (stack.length > 0) {
    const node = stack.pop() as number
    out.push(node)
    for (const child of [tree.right[node] ?? -1, tree.left[node] ?? -1]) if (child >= 0) stack.push(child)
  }
  return out
}

/** What a refresh moved: the mean change of the value of the leaves some new row reached, and how many no row reached. */
interface Movement {
  readonly change: number
  readonly empty: number
  readonly leafValues: Tensor
}

/** How far a leaf's prediction moved: the difference of a regression value, half the L1 distance of class proportions. */
function moved(before: readonly number[], after: readonly number[], classification: boolean): number {
  if (!classification) return Math.abs((after[0] ?? 0) - (before[0] ?? 0))
  const total = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0) || 1
  const [tb, ta] = [total(before), total(after)]
  return 0.5 * after.reduce((a, v, c) => a + Math.abs(v / ta - (before[c] ?? 0) / tb), 0)
}

function movement(before: FittedTree, after: FittedTree): Movement {
  const classification = before.task === 'classification'
  const leaves = leavesOf(after)
  const reached = leaves.filter((node) => (after.nSamples[node] ?? 0) > 0)
  const total = reached.reduce(
    (a, node) => a + moved(before.value[node] ?? [], after.value[node] ?? [], classification),
    0,
  )
  const values = leaves.map((node) => {
    const v = after.value[node] ?? []
    return classification ? Math.max(...v) / (v.reduce((a, b) => a + b, 0) || 1) : (v[0] ?? 0)
  })
  return {
    change: reached.length === 0 ? 0 : total / reached.length,
    empty: leaves.length - reached.length,
    leafValues: tensor(values) as Tensor,
  }
}

/** The state of {@link refitForestAlgorithm}. */
export interface RefitForestState {
  /** The trees refilled so far. */
  readonly trees: readonly FittedTree[]
  /** The sums of the refilled trees' outputs, and of the original trees', on the new rows: a value per row, or per row and class. */
  readonly sum: Tensor
  readonly staleSum: Tensor
  readonly iteration: number
  /** The error of the average of the refilled trees on the new rows: mean squared error, or the weighted share misclassified. */
  readonly error: number
  /** The same for the first trees as they were. */
  readonly staleError: number
  readonly change: number
  readonly emptyLeaves: number
  /** The values of the leaves of the tree just refilled (a classifier's: the share of each leaf's majority class). */
  readonly leafValues: Tensor
}

/** What {@link refitForestAlgorithm} writes. */
export interface RefitForestChannels {
  readonly error: RealSteps
  readonly staleError: RealSteps
  readonly change: RealSteps
  readonly emptyLeaves: CountSteps
  readonly leafValues: TensorSteps<'float64'>
}

/**
 * The channels of {@link refitForestAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { refitForestChannels } from 'omai-engine/ensembles'
 * Object.keys(refitForestChannels) // => ['error', 'staleError', 'change', 'emptyLeaves', 'leafValues']
 * ```
 */
export const refitForestChannels: ChannelTable<RefitForestChannels> = {
  error: stepChannels.real('the error of the trees refilled so far, averaged, on the new rows', 'lower'),
  staleError: stepChannels.real('the error of the same trees as they were, averaged, on the new rows', 'lower'),
  change: stepChannels.real('the mean change of the leaves some new row reached, in the tree just refilled'),
  emptyLeaves: stepChannels.integer('the leaves of the tree just refilled that no new row reaches'),
  leafValues: stepChannels.float64('the new values of the leaves of the tree just refilled', 'leaves'),
}

const FOREST = 'refitForest'

function forestPrepare(forest: FittedForestLike, data: LearnData) {
  const p = forest.params
  if (p.trees.length === 0) throw new OmaiError('value', `${FOREST}: the forest has no trees`)
  if (data.y === undefined) throw new OmaiError('value', `${FOREST}: needs targets y`)
  const n = matrixView(data.x, FOREST, { nFeatures: p.nFeatures, allowNaN: true }).n
  const classification = p.classes.length > 0
  const y = fromStorage(
    classification ? Float64Array.from(codesFor(data.y, p.classes, FOREST)) : targetVector(data.y, FOREST, n),
    [n],
    'float64',
  )
  const w = fromStorage(sampleWeightsOf(data.weights, n, FOREST), [n], 'float64')
  const outputs = (tree: FittedTree): Tensor => treeOutputs(tree, data.x) as Tensor
  const errorOf = (total: Tensor, trees: number): number => {
    const average = div(total, trees)
    const miss = classification ? cast(notEqual(argmax(average, 1), y), 'float64') : square(sub(average, y))
    return item(div(sumOf(mul(w, miss)), sumOf(w))) as number
  }
  return { p, n, outputs, errorOf }
}

/**
 * Refilling the leaves of a forest as a traced algorithm: a step refills one tree from the new rows (all of them, none
 * left out, weighted by `weights`) and records the error of the trees refilled so far on those rows beside that of the
 * same trees as they were, how far the tree's leaves moved, how many of them no new row reaches, and the new leaf values.
 *
 * @param forest - A fitted random forest or extra trees (its `params`).
 * @param data - The new rows: `x`, `y` and optional `weights`.
 * @param options - The criterion that sets the values and what an empty leaf takes, as for {@link refitTree}.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a forest with no trees, no targets, or a label the forest has no class for.
 * @concept random-forests
 * @index algorithm Refill every tree of a forest from new rows, keeping its splits, tree by tree.
 * @example
 * ```ts
 * import { extraTreesRegressor, refitForestAlgorithm } from 'omai-engine/ensembles'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { key } from 'omai-engine/random'
 * const old = { x: [[0], [1], [2], [3]], y: [0, 1, 2, 3] }
 * const forest = extraTreesRegressor({ nEstimators: 3 }).fit(old, { key: key(0) })
 * // The same inputs with every target raised by 10: the refilled trees follow, the old ones are 10 off.
 * const run = runAlgorithm(refitForestAlgorithm(forest, { x: old.x, y: [10, 11, 12, 13] }), { maxSteps: 3 })
 * [run.status, run.state.error, Math.round(run.state.staleError)] // => ['completed', 0, 100]
 * ```
 */
export function refitForestAlgorithm(
  forest: FittedForestLike,
  data: LearnData,
  options: RefitOptions = {},
): Algorithm<RefitForestState, keyof RefitForestChannels> {
  const { p, outputs, errorOf } = forestPrepare(forest, data)
  const total = p.trees.length
  const empty = zeros((outputs(p.trees[0] as FittedTree) as Tensor).shape) as Tensor
  return {
    name: 'refit-forest',
    config: { trees: total, criterion: options.criterion ?? 'default', empty: options.empty ?? 'keep' },
    schema: channels({
      metrics: {
        error: { description: refitForestChannels.error.description, direction: 'lower', quantity: 'objective' },
        staleError: { description: refitForestChannels.staleError.description, direction: 'lower' },
        change: { description: refitForestChannels.change.description },
        emptyLeaves: { description: refitForestChannels.emptyLeaves.description },
      },
      tensors: {
        leafValues: { role: 'output', description: refitForestChannels.leafValues.description, shape: ['leaves'] },
      },
    }),
    init: () => ({
      trees: [],
      sum: empty,
      staleSum: empty,
      iteration: 0,
      error: Number.NaN,
      staleError: Number.NaN,
      change: Number.NaN,
      emptyLeaves: 0,
      leafValues: zeros([0]) as Tensor,
    }),
    step: (state) => {
      const before = p.trees[state.iteration] as FittedTree
      const after = refitTree(before, data, options)
      const sum = add(state.sum, outputs(after)) as Tensor
      const staleSum = add(state.staleSum, outputs(before)) as Tensor
      const move = movement(before, after)
      return {
        trees: [...state.trees, after],
        sum,
        staleSum,
        iteration: state.iteration + 1,
        error: errorOf(sum, state.iteration + 1),
        staleError: errorOf(staleSum, state.iteration + 1),
        change: move.change,
        emptyLeaves: move.empty,
        leafValues: move.leafValues,
      }
    },
    done: (state) =>
      (state.iteration > 0 ? divergedIfNotFinite(state.error) : undefined) ??
      (state.iteration >= total ? 'completed' : undefined),
    reason: (state) => (state.iteration >= total ? 'every tree is refilled' : undefined),
    observe: (state) =>
      state.iteration === 0
        ? { metrics: {}, tensors: {} }
        : {
            metrics: {
              error: state.error,
              staleError: state.staleError,
              change: state.change,
              emptyLeaves: state.emptyLeaves,
            },
            tensors: { leafValues: { role: 'output' as const, value: state.leafValues } },
          },
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as RefitForestState,
  }
}

/**
 * Refill the leaves of a fitted forest from new rows, keeping every split: the leaf of each tree becomes the weighted mean
 * of the new targets that reach it (the class counts for a classifier). With the rows the forest was grown on and no
 * bootstrap the forest comes back; with fresh rows it is an averager over regions grown once, which is what makes fitted
 * Q-iteration over totally randomised trees a contraction. The result is the parameters of a forest: give them to the
 * estimator's `revive` to predict with them.
 *
 * @param forest - A fitted random forest or extra trees (its `params`).
 * @param data - The new rows: `x`, `y` and optional `weights`.
 * @param options - The criterion that sets the values and what an empty leaf takes, as for {@link refitTree}.
 * @returns The forest's parameters with the new trees; `bags` count every new row once in every tree and `oobScore` is `null`.
 * @throws OmaiError with code `value` for a forest with no trees, no targets, or a label the forest has no class for.
 * @concept random-forests
 * @index function Refill the leaves of a fitted forest from new rows, keeping its splits.
 * @example
 * ```ts
 * import { extraTreesRegressor, refitForest } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const old = { x: [[0], [1], [2], [3]], y: [0, 1, 2, 3] }
 * const forest = extraTreesRegressor({ nEstimators: 4 }).fit(old, { key: key(0) })
 * const refilled = extraTreesRegressor().revive(refitForest(forest, { x: old.x, y: [10, 11, 12, 13] }))
 * toFlat(refilled.predict([[0], [3]])) // => [10, 13]
 * ```
 */
export function refitForest(forest: FittedForestLike, data: LearnData, options: RefitOptions = {}): ForestParams {
  const { p, n } = forestPrepare(forest, data)
  return {
    ...p,
    trees: p.trees.map((tree) => refitTree(tree, data, options)),
    oobScore: null,
    bags: p.trees.map(() => Array.from(toFlat(ones([n])))),
  }
}

/** What a refresh needs of a fitted boosted model: its parameters. */
export interface FittedBoostingLike {
  readonly params: GradientBoostingParams
}

/** Options of {@link refreshBoosting} and {@link refreshBoostingAlgorithm}. */
export interface RefreshBoostingOptions {
  /**
   * How a leaf value is set from the new rows: `'friedman'` (default) the loss's own line search, `'newton'` a second-order
   * step with penalty `l2`, `'mean'` the weighted mean of the negative gradient. Use the rule the model was fitted with.
   */
  readonly leaves?: 'friedman' | 'newton' | 'mean'
  /** The L2 penalty on leaf values in Newton mode (default 0). */
  readonly l2?: number
  /** The quantile of the quantile loss and the Huber cutoff quantile, as in the fit (default 0.9). */
  readonly alpha?: number
  /** Keep the model's initial constant (default) or compute it again from the new targets. */
  readonly init?: 'keep' | 'refit'
}

/** The state of {@link refreshBoostingAlgorithm}. */
export interface RefreshBoostingState {
  /** The raw predictions of the stages refreshed so far on the new rows, `[rows * outputs]`. */
  readonly f: Float64Array
  /** The stages refreshed so far. */
  readonly stages: readonly (readonly FittedTree[])[]
  readonly iteration: number
  /** The mean loss on the new rows after the stages refreshed so far (the initial constant's at the start). */
  readonly loss: number
  /** The mean loss of the same stages as they were. */
  readonly staleLoss: number
  readonly change: number
  readonly emptyLeaves: number
  /** The new leaf values of the stage's first tree. */
  readonly leafValues: Tensor
}

/** What {@link refreshBoostingAlgorithm} writes. */
export interface RefreshBoostingChannels {
  readonly loss: RealSteps
  readonly staleLoss: RealSteps
  readonly change: RealSteps
  readonly emptyLeaves: CountSteps
  readonly leafValues: TensorSteps<'float64'>
}

/**
 * The channels of {@link refreshBoostingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { refreshBoostingChannels } from 'omai-engine/ensembles'
 * Object.keys(refreshBoostingChannels) // => ['loss', 'staleLoss', 'change', 'emptyLeaves', 'leafValues']
 * ```
 */
export const refreshBoostingChannels: ChannelTable<RefreshBoostingChannels> = {
  loss: stepChannels.real('the mean loss on the new rows after the stages refreshed so far', 'lower'),
  staleLoss: stepChannels.real('the mean loss on the new rows of the same stages as they were', 'lower'),
  change: stepChannels.real('the mean change of the leaves some new row reached, in the stage just refreshed'),
  emptyLeaves: stepChannels.integer('the leaves of the stage just refreshed that no new row reaches'),
  leafValues: stepChannels.float64(
    'the new values of the leaves of the first tree of the stage just refreshed',
    'leaves',
  ),
}

const BOOST = 'refreshBoosting'

function boostingPrepare(model: FittedBoostingLike, data: LearnData, options: RefreshBoostingOptions) {
  const p = model.params
  if (p.survival !== undefined || isSurvivalLoss(p.loss as GradientBoostingHyper['loss']))
    throw new OmaiError('value', `${BOOST}: a survival loss is not refreshed, its baseline hazard belongs to the fit`)
  if (data.y === undefined) throw new OmaiError('value', `${BOOST}: needs targets y`)
  const n = matrixView(data.x, BOOST, { nFeatures: p.nFeatures, allowNaN: true }).n
  const y =
    p.classes.length > 0 ? Float64Array.from(codesFor(data.y, p.classes, BOOST)) : targetVector(data.y, BOOST, n)
  const w = sampleWeightsOf(data.weights, n, BOOST)
  const loss = lossSpec(
    { loss: p.loss as GradientBoostingHyper['loss'], alpha: options.alpha ?? 0.9 },
    y,
    w,
    p.classes.length,
  )
  if (loss.k !== p.init.length)
    throw new OmaiError('shape', `${BOOST}: the model has ${p.init.length} outputs, the loss ${loss.k}`)
  const rule = options.leaves ?? 'friedman'
  if (rule === 'newton' && loss.hessian === undefined)
    throw new OmaiError('value', `${BOOST}: Newton leaves need a smooth loss, not ${p.loss}`)
  const l2 = options.l2 ?? 0
  const rows = Array.from({ length: n }, (_, i) => i)
  const start = options.init === 'refit' ? loss.init() : p.init

  /** The value of a leaf from the rows that reach it, by the rule of the model. */
  const leafValue = (
    reached: readonly number[],
    residual: Float64Array,
    f: Float64Array,
    c: number,
    hess?: Float64Array,
  ): number => {
    let g = 0
    let total = 0
    let h = 0
    for (const r of reached) {
      g += (w[r] ?? 0) * (residual[r] ?? 0)
      total += w[r] ?? 0
      h += (w[r] ?? 0) * (hess?.[r] ?? 0)
    }
    if (rule === 'mean') return total > 0 ? g / total : 0
    if (rule === 'newton') return g / (h + l2 || 1e-12)
    return loss.leaf(reached, residual, f, c)
  }

  /** One stage on the new rows: its trees with refreshed values, the raw predictions after it and what moved. */
  const refreshStage = (stage: readonly FittedTree[], f: Float64Array) => {
    const next = Float64Array.from(f)
    const moves: Movement[] = []
    const trees = stage.map((tree, c) => {
      const residual = loss.gradient(f, c)
      const hess = rule === 'newton' ? (loss.hessian as NonNullable<LossSpec['hessian']>)(f, c) : undefined
      // The counts and impurities are those of the target the tree was grown on: the gradient, or the Newton step with its weights.
      const target = hess === undefined ? residual : residual.map((g, i) => g / Math.max(hess[i] ?? 0, 1e-12))
      const weights = hess === undefined ? w : w.map((v, i) => v * Math.max(hess[i] ?? 0, 1e-12))
      const counted = refitTree(tree, { x: data.x, y: target, weights }, { criterion: 'squared_error' })
      const leafOf = applyTree(tree, data.x)
      const byLeaf = new Map<number, number[]>()
      for (const r of rows) byLeaf.set(leafOf[r] ?? 0, [...(byLeaf.get(leafOf[r] ?? 0) ?? []), r])
      const value = counted.value.map((v) => [...v])
      for (const [leaf, reached] of byLeaf) value[leaf] = [leafValue(reached, residual, f, c, hess)]
      // An inner node holds the mean of the leaves below it, by the weight of the rows that reach each.
      for (const node of preorder(tree).reverse()) {
        const [l, r] = [tree.left[node] ?? -1, tree.right[node] ?? -1]
        if (l < 0) continue
        const [wl, wr] = [counted.weightedNSamples[l] ?? 0, counted.weightedNSamples[r] ?? 0]
        if (wl + wr > 0) value[node] = [(wl * (value[l]?.[0] ?? 0) + wr * (value[r]?.[0] ?? 0)) / (wl + wr)]
      }
      const refreshed: FittedTree = { ...counted, value }
      for (const r of rows)
        next[r * loss.k + c] = (next[r * loss.k + c] ?? 0) + p.learningRate * (value[leafOf[r] ?? 0]?.[0] ?? 0)
      moves.push(movement(tree, refreshed))
      return refreshed
    })
    const first = moves[0] as Movement
    return {
      trees,
      next,
      change: moves.reduce((a, m) => a + m.change, 0) / moves.length,
      empty: moves.reduce((a, m) => a + m.empty, 0),
      leafValues: first.leafValues,
    }
  }
  // What the model's stages as they were give on the new rows, after each of them.
  const stale = stagedRawOf(p, data.x, true).map((f) => loss.loss(f, rows))
  return { p, loss, start, rows, refreshStage, stale }
}

/**
 * Refreshing the leaves of a boosted model as a traced algorithm: a step takes the next stage, keeps the splits of its
 * trees and recomputes their leaf values on the new rows against the predictions of the stages already refreshed. It
 * records the mean loss on the new rows after the stages refreshed so far beside that of the same stages as they were, how
 * far the leaves moved, how many of them no new row reaches, and the new leaf values.
 *
 * @param model - A fitted gradient-boosting model (its `params`), of any loss but a survival one.
 * @param data - The new rows: `x`, `y` (class labels for a classifier) and optional `weights`.
 * @param options - The leaf rule the model was fitted with, the quantile of its loss and whether to recompute its constant.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a survival loss, no targets, or Newton leaves under a loss without a hessian.
 * @concept gradient-boosting
 * @index algorithm Refresh the leaf values of a boosted model's stages on new rows, stage by stage.
 * @example
 * ```ts
 * import { gradientBoostingRegressor, refreshBoostingAlgorithm } from 'omai-engine/ensembles'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { key } from 'omai-engine/random'
 * const old = { x: [[0], [1], [2], [3], [4], [5]], y: [0, 1, 2, 3, 4, 5] }
 * const model = gradientBoostingRegressor({ nEstimators: 5, maxDepth: 2, learningRate: 0.5 }).fit(old, { key: key(0) })
 * // The targets double: each refreshed stage brings the loss down, where the stale stages would not.
 * const run = runAlgorithm(refreshBoostingAlgorithm(model, { x: old.x, y: [0, 2, 4, 6, 8, 10] }), { maxSteps: 5 })
 * run.state.loss < run.state.staleLoss // => true
 * ```
 */
export function refreshBoostingAlgorithm(
  model: FittedBoostingLike,
  data: LearnData,
  options: RefreshBoostingOptions = {},
): Algorithm<RefreshBoostingState, keyof RefreshBoostingChannels> {
  const { p, loss, start, rows, refreshStage, stale } = boostingPrepare(model, data, options)
  const total = p.stages.length
  return {
    name: 'refresh-boosting',
    config: { stages: total, leaves: options.leaves ?? 'friedman', loss: p.loss, init: options.init ?? 'keep' },
    schema: channels({
      metrics: {
        loss: { description: refreshBoostingChannels.loss.description, direction: 'lower', quantity: 'objective' },
        staleLoss: { description: refreshBoostingChannels.staleLoss.description, direction: 'lower' },
        change: { description: refreshBoostingChannels.change.description },
        emptyLeaves: { description: refreshBoostingChannels.emptyLeaves.description },
      },
      tensors: {
        leafValues: { role: 'output', description: refreshBoostingChannels.leafValues.description, shape: ['leaves'] },
      },
    }),
    init: () => {
      const f = Float64Array.from({ length: rows.length * loss.k }, (_, j) => start[j % loss.k] ?? 0)
      return {
        f,
        stages: [],
        iteration: 0,
        loss: loss.loss(f, rows),
        staleLoss: stale[0] ?? Number.NaN,
        change: Number.NaN,
        emptyLeaves: 0,
        leafValues: zeros([0]) as Tensor,
      }
    },
    step: (state) => {
      const stage = refreshStage(p.stages[state.iteration] as FittedTree[], state.f)
      return {
        f: stage.next,
        stages: [...state.stages, stage.trees],
        iteration: state.iteration + 1,
        loss: loss.loss(stage.next, rows),
        staleLoss: stale[state.iteration + 1] ?? Number.NaN,
        change: stage.change,
        emptyLeaves: stage.empty,
        leafValues: stage.leafValues,
      }
    },
    done: (state) => divergedIfNotFinite(state.loss) ?? (state.iteration >= total ? 'completed' : undefined),
    reason: (state) => (state.iteration >= total ? 'every stage is refreshed' : undefined),
    observe: (state) => ({
      metrics: {
        loss: state.loss,
        staleLoss: state.staleLoss,
        ...(state.iteration > 0 ? { change: state.change, emptyLeaves: state.emptyLeaves } : {}),
      },
      tensors: state.iteration > 0 ? { leafValues: { role: 'output' as const, value: state.leafValues } } : {},
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as RefreshBoostingState,
  }
}

/**
 * Refresh the leaf values of a boosted model on new rows, keeping every split: the stages are taken in order, and each
 * stage's leaves are recomputed by the rule of the fit (the loss's line search, Newton, or the mean residual) from the new
 * rows' gradient at the predictions of the stages refreshed before it. On the rows the model was fitted to (without
 * subsampling) it comes back as it was. The result is the parameters of a model: give them to the estimator's `revive`.
 *
 * @param model - A fitted gradient-boosting model (its `params`), of any loss but a survival one.
 * @param data - The new rows: `x`, `y` (class labels for a classifier) and optional `weights`.
 * @param options - The leaf rule the model was fitted with, the quantile of its loss and whether to recompute its constant.
 * @returns The model's parameters with the refreshed stages (and the new constant under `init: 'refit'`).
 * @throws OmaiError with code `value` for a survival loss, no targets, or Newton leaves under a loss without a hessian.
 * @concept gradient-boosting
 * @index function Refresh the leaf values of a boosted model on new rows, keeping its splits.
 * @example
 * ```ts
 * import { gradientBoostingRegressor, refreshBoosting } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const old = { x: [[0], [1], [2], [3], [4], [5]], y: [0, 1, 2, 3, 4, 5] }
 * const estimator = gradientBoostingRegressor({ nEstimators: 10, maxDepth: 3, learningRate: 0.5 })
 * const model = estimator.fit(old, { key: key(0) })
 * // On its own rows nothing changes.
 * const same = estimator.revive(refreshBoosting(model, old))
 * const before = toFlat(model.predict(old.x))
 * Math.max(...toFlat(same.predict(old.x)).map((v, i) => Math.abs(v - (before[i] ?? 0)))) < 1e-9 // => true
 * ```
 */
export function refreshBoosting(
  model: FittedBoostingLike,
  data: LearnData,
  options: RefreshBoostingOptions = {},
): GradientBoostingParams {
  const { p, loss, start, rows, refreshStage } = boostingPrepare(model, data, options)
  let f = Float64Array.from({ length: rows.length * loss.k }, (_, j) => start[j % loss.k] ?? 0)
  const stages: FittedTree[][] = []
  for (const stage of p.stages) {
    const refreshed = refreshStage(stage, f)
    f = refreshed.next
    stages.push(refreshed.trees)
  }
  return { ...p, init: [...start], stages }
}
