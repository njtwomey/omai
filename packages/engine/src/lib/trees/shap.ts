/**
 * Tree SHAP: the exact Shapley values of a tree's path-dependent expectation, for a scalar-valued tree, for an ensemble
 * of them, and as the account a fitted tree, forest or boosted ensemble gives of each query, following its own routing
 * of categories and missing values.
 */

import { OmaiError, range } from '../base/index.ts'
import { type MatrixView, matrixView } from '../estimator/validation.ts'
import {
  add,
  asTensor,
  expandDims,
  mul,
  reshape,
  segmentSum,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import { type FittedTree, leafOutputs, routesLeft, type TreeModel } from './tree.ts'

/** Shapley values of a set of rows, and the base value E f(background). */
export interface ShapExplanation {
  /** values[row][feature]. */
  readonly values: readonly (readonly number[])[]
  readonly baseValue: number
}

/** A feature on the path to a node: the shares of the paths that reach it with the feature unknown (z) and known (o). */
interface PathElement {
  d: number
  z: number
  o: number
  w: number
}

function extend(path: PathElement[], pz: number, po: number, pi: number): PathElement[] {
  const l = path.length
  const out = path.map((e) => ({ ...e }))
  out.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 })
  for (let k = l - 1; k >= 0; k--) {
    const ek = out[k] as PathElement
    const ek1 = out[k + 1] as PathElement
    ek1.w += (po * ek.w * (k + 1)) / (l + 1)
    ek.w = (pz * ek.w * (l - k)) / (l + 1)
  }
  return out
}
function unwind(path: PathElement[], idx: number): PathElement[] {
  const l = path.length - 1
  const out = path.map((e) => ({ ...e }))
  const target = out[idx] as PathElement
  let n = (out[l] as PathElement).w
  for (let k = l - 1; k >= 0; k--) {
    const ek = out[k] as PathElement
    if (target.o !== 0) {
      const t = ek.w
      ek.w = (n * (l + 1)) / ((k + 1) * target.o)
      n = t - (ek.w * target.z * (l - k)) / (l + 1)
    } else {
      ek.w = (ek.w * (l + 1)) / (target.z * (l - k))
    }
  }
  for (let k = idx; k < l; k++) {
    const a = out[k] as PathElement
    const b = out[k + 1] as PathElement
    a.d = b.d
    a.z = b.z
    a.o = b.o
  }
  out.pop()
  return out
}
function unwoundSum(path: PathElement[], idx: number): number {
  const l = path.length - 1
  const target = path[idx] as PathElement
  let total = 0
  if (target.o !== 0) {
    let n = (path[l] as PathElement).w
    for (let k = l - 1; k >= 0; k--) {
      const tmp = (n * (l + 1)) / ((k + 1) * target.o)
      total += tmp
      n = (path[k] as PathElement).w - (tmp * target.z * (l - k)) / (l + 1)
    }
  } else {
    for (let k = l - 1; k >= 0; k--) total += ((path[k] as PathElement).w * (l + 1)) / (target.z * (l - k))
  }
  return total
}

/** A binary tree as the walk of Tree SHAP reads it. A node is a leaf when its left child is negative. */
interface Walked {
  readonly left: ArrayLike<number>
  readonly right: ArrayLike<number>
  readonly feature: ArrayLike<number>
  /** The training weight that reached each node. */
  readonly cover: ArrayLike<number>
  /** What the covers of a node's two children are divided by. */
  readonly total: (node: number) => number
}

/**
 * Algorithm 2 for one row: `share` is given each part of a feature's Shapley value, as the weight the value of a leaf is
 * multiplied by.
 */
function walkShap(
  tree: Walked,
  goesLeft: (node: number) => boolean,
  share: (feature: number, weight: number, leaf: number) => void,
  who: string,
): void {
  const recurse = (node: number, path0: PathElement[], pz: number, po: number, pi: number, depth: number): void => {
    if (depth > tree.left.length) throw new OmaiError('value', `${who}: the tree has a cycle`)
    const path = extend(path0, pz, po, pi)
    const left = tree.left[node] ?? -1
    if (left < 0) {
      for (let k = 1; k < path.length; k++) {
        const e = path[k] as PathElement
        share(e.d, unwoundSum(path, k) * (e.o - e.z), node)
      }
      return
    }
    const right = tree.right[node] ?? -1
    const f = tree.feature[node] ?? 0
    const toLeft = goesLeft(node)
    const hot = toLeft ? left : right
    const cold = toLeft ? right : left
    const total = tree.total(node)
    let iz = 1
    let io = 1
    let p = path
    const k = p.findIndex((e, t) => t > 0 && e.d === f)
    if (k > 0) {
      iz = (p[k] as PathElement).z
      io = (p[k] as PathElement).o
      p = unwind(p, k)
    }
    // A branch that no training row took, with its feature known or not, adds nothing to any coalition.
    const zHot = (iz * (tree.cover[hot] ?? 0)) / total
    const zCold = (iz * (tree.cover[cold] ?? 0)) / total
    if (zHot !== 0 || io !== 0) recurse(hot, p, zHot, io, f, depth + 1)
    if (zCold !== 0) recurse(cold, p, zCold, 0, f, depth + 1)
  }
  recurse(0, [], 1, 1, -1, 0)
}

/**
 * Tree SHAP (Lundberg, Erion and Lee 2018, algorithm 2; shap.TreeExplainer with tree_path_dependent perturbation):
 * exact Shapley values of the game v(S) = E[f(x) | x_S] where missing features follow the training data down the
 * tree (by cover), in time polynomial in the depth. The values sum to f(x) - E f.
 *
 * @param tree - The tree.
 * @param x - Rows to explain `[n, d]`.
 * @returns The values (`[n][d]`) and the base value (the cover-weighted mean leaf).
 * @index function Exact Shapley values for tree models.
 * @example
 * ```ts
 * import { treeShap } from 'omai-engine/trees'
 * const stump = { childrenLeft: [1, -1, -1], childrenRight: [2, -1, -1], feature: [0, -2, -2], threshold: [0.5, 0, 0], value: [0.5, 0, 1], cover: [2, 1, 1] }
 * treeShap(stump, [[1, 7]]) // => { values: [[0.5, 0]], baseValue: 0.5 }
 * ```
 */
export function treeShap(tree: TreeModel, x: TensorLike): ShapExplanation {
  const m = matrixView(x, 'treeShap')
  const baseValue = expectedLeaf(tree, 0)
  const walked: Walked = {
    left: tree.childrenLeft,
    right: tree.childrenRight,
    feature: tree.feature,
    cover: tree.cover,
    total: (node) => tree.cover[node] ?? 1,
  }
  const values = range(m.n).map((i) => {
    // What the walk gives each feature, added up by feature.
    const features: number[] = []
    const amounts: number[] = []
    walkShap(
      walked,
      (node) => (m.data[i * m.d + (tree.feature[node] ?? 0)] ?? 0) <= (tree.threshold[node] ?? 0),
      (d, weight, leaf) => {
        features.push(d)
        amounts.push(weight * (tree.value[leaf] ?? 0))
      },
      'treeShap',
    )
    return toFlat(segmentSum(tensor(amounts), tensor(features, { dtype: 'int32' }), m.d))
  })
  return { values, baseValue }
}

function expectedLeaf(tree: TreeModel, node: number): number {
  const left = tree.childrenLeft[node] ?? -1
  if (left < 0) return tree.value[node] ?? 0
  const right = tree.childrenRight[node] ?? -1
  const c = tree.cover[node] ?? 1
  return ((tree.cover[left] ?? 0) * expectedLeaf(tree, left) + (tree.cover[right] ?? 0) * expectedLeaf(tree, right)) / c
}

/**
 * Tree SHAP for an ensemble that averages (random forests) or sums (boosting, with a scale such as the learning rate)
 * its trees: the values of the trees combined the same way.
 *
 * @param trees - The trees.
 * @param x - Rows `[n, d]`.
 * @param options - `'mean'` (default) or `'sum'` and a scale (default 1) applied to the sum.
 * @returns The values and base value of the ensemble.
 * @index function Tree SHAP for an ensemble that averages or sums its trees.
 * @example
 * ```ts
 * import { ensembleTreeShap } from 'omai-engine/trees'
 * const stump = { childrenLeft: [1, -1, -1], childrenRight: [2, -1, -1], feature: [0, -2, -2], threshold: [0.5, 0, 0], value: [0.5, 0, 1], cover: [2, 1, 1] }
 * ensembleTreeShap([stump, stump], [[1]], { combine: 'sum' }).values // => [[1]]
 * ```
 */
export function ensembleTreeShap(
  trees: readonly TreeModel[],
  x: TensorLike,
  options: { readonly combine?: 'mean' | 'sum'; readonly scale?: number } = {},
): ShapExplanation {
  if (trees.length === 0) throw new OmaiError('value', 'ensembleTreeShap: no trees')
  const parts = trees.map((t) => treeShap(t, x))
  const factor = (options.combine === 'sum' ? 1 : 1 / trees.length) * (options.scale ?? 1)
  const first = parts[0] as ShapExplanation
  return {
    values: first.values.map((row, i) =>
      row.map((_, j) => factor * parts.reduce((s, p) => s + (p.values[i]?.[j] ?? 0), 0)),
    ),
    baseValue: factor * parts.reduce((s, p) => s + p.baseValue, 0),
  }
}

/** Each feature's share of each query's prediction, and the prediction before any feature is known. */
export interface TreeAccount {
  /** The shares: `[queries, features]`, or `[queries, features, classes]` for classification trees. */
  readonly contributions: Tensor<'float64'>
  /** What the shares are added to: `[1]`, or `[classes]`. */
  readonly baseline: Tensor<'float64'>
}

/**
 * The covers of a fitted tree as a division of each node's children: those of CART are its weighted row counts, and two
 * children no training row reached (as a Hoeffding tree can have) share evenly.
 */
function walkedOf(tree: FittedTree): Walked {
  const cover = [...tree.weightedNSamples]
  for (const [node, left] of tree.left.entries()) {
    const right = tree.right[node] ?? -1
    if (left < 0 || (tree.weightedNSamples[left] ?? 0) + (tree.weightedNSamples[right] ?? 0) > 0) continue
    cover[left] = 1
    cover[right] = 1
  }
  return {
    left: tree.left,
    right: tree.right,
    feature: tree.feature,
    cover,
    total: (node) => (cover[tree.left[node] as number] ?? 0) + (cover[tree.right[node] as number] ?? 0),
  }
}

/** The shares of one fitted tree `[queries * features, outputs]`, and its baseline `[outputs]`. */
function accountOf(tree: FittedTree, m: MatrixView): { readonly shares: Tensor; readonly baseline: Tensor } {
  const walked = walkedOf(tree)
  // What each node would answer as a leaf, as the tree's predictions read it: `[nodes, outputs]`.
  const outputs = tree.task === 'classification' ? tree.classes.length : 1
  const values = reshape(leafOutputs(tree, [...tree.left.keys()]), [tree.left.length, outputs])
  const weighted = (weights: number[], nodes: number[]): Tensor =>
    mul(expandDims(asTensor(weights, 'float64'), 1), take(values, asTensor(nodes, 'int32'), 0)) as Tensor

  const at: number[] = []
  const weights: number[] = []
  const leaves: number[] = []
  for (let i = 0; i < m.n; i++) {
    walkShap(
      walked,
      (node) => routesLeft(tree, node, m.data, i * m.d),
      (d, weight, leaf) => {
        at.push(i * m.d + d)
        weights.push(weight)
        leaves.push(leaf)
      },
      'treeContributions',
    )
  }

  // The probability of each leaf when no feature is known.
  const reached: number[] = []
  const probability: number[] = []
  const open: [number, number][] = [[0, 1]]
  for (let next = open.pop(); next !== undefined; next = open.pop()) {
    const [node, p] = next
    const left = tree.left[node] ?? -1
    if (left < 0) {
      reached.push(node)
      probability.push(p)
      continue
    }
    for (const child of [left, tree.right[node] as number])
      open.push([child, (p * (walked.cover[child] ?? 0)) / walked.total(node)])
  }

  return {
    shares:
      at.length === 0
        ? zeros([m.n * m.d, outputs])
        : (segmentSum(weighted(weights, leaves), asTensor(at, 'int32'), m.n * m.d) as Tensor),
    baseline: sum(weighted(probability, reached), 0) as Tensor,
  }
}

/**
 * Tree SHAP of fitted trees averaged (a forest) or summed (the stages of a boosted ensemble): each feature's share of
 * each query's prediction and the baseline they are added to. A query takes at each node the side the tree itself
 * takes, so categories, missing values and surrogate splits are followed, and the shares and the baseline sum to what
 * the trees predict (a mean, or the probability of each class). A missing value's share goes to the feature the split
 * tests.
 *
 * @param trees - The trees, of one task.
 * @param x - Queries `[n, d]`.
 * @param options - `'mean'` (default) or `'sum'`, and a scale (default 1) applied to both.
 * @returns The contributions and the baseline.
 * @throws OmaiError with code `value` without any tree.
 * @index function What each feature adds to a tree's or forest's prediction.
 * @example
 * ```ts
 * import { stumpTree, treeContributions } from 'omai-engine/trees'
 * import { toArray } from 'omai-engine/tensor'
 * const stump = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
 * const account = treeContributions([stump], [[1]])
 * toArray(account.contributions) // => [[0.5]]
 * toArray(account.baseline) // => [0.5]
 * ```
 */
export function treeContributions(
  trees: readonly FittedTree[],
  x: TensorLike,
  options: { readonly combine?: 'mean' | 'sum'; readonly scale?: number } = {},
): TreeAccount {
  const first = trees[0]
  if (first === undefined) throw new OmaiError('value', 'treeContributions: no trees')
  const m = matrixView(x, 'treeContributions', { nFeatures: first.nFeatures, allowNaN: true })
  const parts = trees.map((t) => accountOf(t, m))
  const factor = (options.combine === 'sum' ? 1 : 1 / trees.length) * (options.scale ?? 1)
  const total = (values: readonly Tensor[]): Tensor =>
    mul(
      values.reduce((a, b) => add(a, b) as Tensor),
      factor,
    ) as Tensor
  const classes = first.task === 'classification' ? [first.classes.length] : []
  return {
    contributions: reshape(total(parts.map((p) => p.shares)), [m.n, m.d, ...classes]) as Tensor<'float64'>,
    baseline: total(parts.map((p) => p.baseline)) as Tensor<'float64'>,
  }
}
