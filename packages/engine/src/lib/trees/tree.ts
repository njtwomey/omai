/**
 * A fitted decision tree as plain arrays in the layout of scikit-learn's `tree_` (split feature, threshold, children,
 * node values, impurities and sample counts), and what can be done with one: the leaf and the decision path of each
 * row, predictions, depth and leaf counts, the region of the feature space each node covers, impurity importances, a
 * structure for drawing and indented text. Splits may be numeric (`x <= threshold`) or categorical (a set of codes
 * going left), and each split says where a missing value goes. The scalar-valued `TreeModel` that tree SHAP and rule
 * extraction read (moved here from `explain`) is a view of a tree, made by `treeModel`.
 */

import { argmaxOf, OmaiError } from '../base/index.ts'
import { type MatrixView, matrixView } from '../estimator/validation.ts'
import { type TreeNode, type TreeRecord, treeRecord } from '../exposition/index.ts'
import { type Structure, structure } from '../scene/index.ts'
import { div, fromStorage, mean, stack, sum, type Tensor, type TensorLike, toFlat, zeros } from '../tensor/index.ts'

/**
 * A fitted decision tree as plain arrays (scikit-learn's `tree_`), one entry per node in growth order. Internal nodes
 * test `feature[i]`: a numeric split sends rows with `x <= threshold[i]` left, a categorical split (`categories[i]`
 * not empty) sends rows whose code is listed left, and a missing value goes left when `missingLeft[i]`. Leaves have
 * `left[i] = -1`, `feature[i] = -2` and `threshold[i] = -2`. `value` holds the weighted class counts of a classifier
 * and the (weighted) mean target, in a one-entry list, of a regressor.
 */
export type FittedTree = {
  readonly task: 'classification' | 'regression'
  /** Class labels of a classifier (empty for regression). */
  readonly classes: number[]
  readonly nFeatures: number
  readonly feature: number[]
  readonly threshold: number[]
  readonly left: number[]
  readonly right: number[]
  readonly value: number[][]
  readonly impurity: number[]
  readonly nSamples: number[]
  readonly weightedNSamples: number[]
  /** Whether a missing value at the node's split goes to the left child. */
  readonly missingLeft: boolean[]
  /** The category codes sent left by a categorical split (empty for numeric splits and leaves). */
  readonly categories: number[][]
  /**
   * CART's surrogate splits, per node, best first: when a row's value on `feature[i]` is missing, the first surrogate
   * whose feature has a value decides the side (see {@link Surrogate}); a row none of them can place goes by
   * `missingLeft[i]`. Absent from trees grown with `missing: 'direction'` (the default), whose missing values follow
   * `missingLeft` alone.
   */
  readonly surrogates?: Surrogate[][]
}

/**
 * A surrogate split of a node: a numeric test on another feature that mimics the node's primary split. A row with a value
 * `v` of `feature` goes left when `v <= threshold` (or, with `flip`, when `v > threshold`).
 */
export type Surrogate = {
  readonly feature: number
  readonly threshold: number
  /** Whether the test is reversed: rows with `v > threshold` go left. */
  readonly flip: boolean
  /** The share of the rows with a value on both features that it sends the way the primary split does. */
  readonly agreement: number
  /**
   * Breiman's predictive measure of association: how much better than sending every row to the larger side of the primary
   * split it does, `(agreement - majority) / (1 - majority)`, in (0, 1].
   */
  readonly association: number
}

/**
 * A binary decision tree as arrays with one scalar per node (sklearn's `tree_`, as tree SHAP and rule extraction read
 * it): node i splits on `feature[i]` at `threshold[i]` (going left when x <= threshold), leaves have
 * `childrenLeft[i] = -1`; `value[i]` is the node's prediction and `cover[i]` its (weighted) number of training samples.
 */
export interface TreeModel {
  readonly childrenLeft: readonly number[]
  readonly childrenRight: readonly number[]
  readonly feature: readonly number[]
  readonly threshold: readonly number[]
  readonly value: readonly number[]
  readonly cover: readonly number[]
}

/**
 * The prediction of a scalar-valued tree for each row.
 *
 * @param tree - The tree.
 * @param x - Rows `[n, d]`.
 * @returns Predictions `[n]`.
 * @example
 * ```ts
 * import { treePredict } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const stump = { childrenLeft: [1, -1, -1], childrenRight: [2, -1, -1], feature: [0, -2, -2], threshold: [0.5, 0, 0], value: [0.5, 0, 1], cover: [2, 1, 1] }
 * toFlat(treePredict(stump, [[0], [1]])) // => [0, 1]
 * ```
 */
export function treePredict(tree: TreeModel, x: TensorLike): Tensor {
  const m = matrixView(x, 'treePredict')
  return fromStorage(
    Float64Array.from({ length: m.n }, (_, i) => tree.value[leafOfModel(tree, m, i)] ?? 0),
    [m.n],
    'float64',
  )
}

/**
 * The leaf of a scalar-valued tree that a row of a matrix reaches.
 *
 * @param tree - The tree.
 * @param m - The matrix view.
 * @param i - The row.
 * @returns The leaf's node id.
 * @example
 * ```ts
 * import { leafOfModel } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const stump = { childrenLeft: [1, -1, -1], childrenRight: [2, -1, -1], feature: [0, -2, -2], threshold: [0.5, 0, 0], value: [0.5, 0, 1], cover: [2, 1, 1] }
 * leafOfModel(stump, matrixView([[0], [1]], 'demo'), 1) // => 2
 * ```
 */
export function leafOfModel(tree: TreeModel, m: MatrixView, i: number): number {
  let node = 0
  for (let guard = 0; (tree.childrenLeft[node] ?? -1) >= 0 && guard < tree.value.length; guard++) {
    const f = tree.feature[node] ?? 0
    node =
      (m.data[i * m.d + f] ?? 0) <= (tree.threshold[node] ?? 0)
        ? (tree.childrenLeft[node] ?? 0)
        : (tree.childrenRight[node] ?? 0)
  }
  return node
}

/**
 * Whether a node is a leaf.
 *
 * @param tree - The tree.
 * @param node - The node id.
 * @returns `true` for leaves.
 * @example
 * ```ts
 * import { isLeaf, stumpTree } from 'omai-engine/trees'
 * const t = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
 * isLeaf(t, 1) // => true
 * ```
 */
export function isLeaf(tree: FittedTree, node: number): boolean {
  return (tree.left[node] ?? -1) < 0
}

/**
 * A one-split regression tree, for tests and examples: the left leaf predicts `left`, the right leaf `right`.
 *
 * @param split - The feature, the threshold and the two leaf values.
 * @returns The tree over `feature + 1` features.
 * @example
 * ```ts
 * import { predictTree, stumpTree } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(predictTree(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }), [[0], [1]])) // => [0, 1]
 * ```
 */
export function stumpTree(split: {
  readonly feature: number
  readonly threshold: number
  readonly left: number
  readonly right: number
}): FittedTree {
  return {
    task: 'regression',
    classes: [],
    nFeatures: split.feature + 1,
    feature: [split.feature, -2, -2],
    threshold: [split.threshold, -2, -2],
    left: [1, -1, -1],
    right: [2, -1, -1],
    value: [[(split.left + split.right) / 2], [split.left], [split.right]],
    impurity: [0, 0, 0],
    nSamples: [2, 1, 1],
    weightedNSamples: [2, 1, 1],
    missingLeft: [false, false, false],
    categories: [[], [], []],
  }
}

/**
 * Whether a row goes to the left child of an internal node: by its value on the node's feature, or, when that is
 * missing, by the node's first surrogate split whose feature has a value, or else by `missingLeft`.
 *
 * @param tree - The tree.
 * @param node - An internal node.
 * @param data - The row-major feature values of the rows.
 * @param base - The offset of the row in `data`.
 * @returns Whether the row goes left.
 * @example
 * ```ts
 * import { routesLeft, stumpTree } from 'omai-engine/trees'
 * const tree = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
 * routesLeft(tree, 0, [0.2], 0) // => true
 * routesLeft(tree, 0, [0.9], 0) // => false
 * ```
 */
export function routesLeft(tree: FittedTree, node: number, data: ArrayLike<number>, base: number): boolean {
  const v = data[base + (tree.feature[node] ?? 0)] ?? 0
  if (Number.isNaN(v)) {
    for (const s of tree.surrogates?.[node] ?? []) {
      const u = data[base + s.feature] ?? Number.NaN
      if (!Number.isNaN(u)) return u <= s.threshold !== s.flip
    }
    return tree.missingLeft[node] === true
  }
  const cats = tree.categories[node] ?? []
  if (cats.length > 0) return cats.includes(v)
  return v <= (tree.threshold[node] ?? 0)
}

/**
 * The leaf each row reaches (scikit-learn's `apply`). Missing values (NaN) follow the split's surrogate splits when the
 * tree has them, else its `missingLeft`.
 *
 * @param tree - The tree.
 * @param x - Features `[m, d]`.
 * @returns Leaf ids, one per row.
 * @example
 * ```ts
 * import { applyTree, stumpTree } from 'omai-engine/trees'
 * Array.from(applyTree(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }), [[0], [1], [0.2]])) // => [1, 2, 1]
 * ```
 */
export function applyTree(tree: FittedTree, x: TensorLike): Int32Array {
  const m = matrixView(x, 'applyTree', { nFeatures: tree.nFeatures, allowNaN: true })
  const out = new Int32Array(m.n)
  for (let i = 0; i < m.n; i++) {
    let node = 0
    while (!isLeaf(tree, node)) {
      node = routesLeft(tree, node, m.data, i * m.d) ? (tree.left[node] ?? 0) : (tree.right[node] ?? 0)
    }
    out[i] = node
  }
  return out
}

/**
 * The walk of each row from the root to its leaf, one row after another: the nodes of row `i` are those from
 * `offsets[i]` up to `offsets[i + 1]`, and the last of them is its leaf.
 *
 * @param tree - The tree.
 * @param x - Features `[m, d]`.
 * @returns The offsets `[m + 1]` and the nodes.
 * @example
 * ```ts
 * import { stumpTree, walkTree } from 'omai-engine/trees'
 * const walk = walkTree(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }), [[0], [1]])
 * ;[Array.from(walk.offsets), Array.from(walk.nodes)] // => [[0, 2, 4], [0, 1, 0, 2]]
 * ```
 */
export function walkTree(
  tree: FittedTree,
  x: TensorLike,
): { readonly offsets: Int32Array; readonly nodes: Int32Array } {
  const m = matrixView(x, 'walkTree', { nFeatures: tree.nFeatures, allowNaN: true })
  const offsets = new Int32Array(m.n + 1)
  const nodes: number[] = []
  for (let i = 0; i < m.n; i++) {
    let node = 0
    nodes.push(node)
    while (!isLeaf(tree, node)) {
      node = routesLeft(tree, node, m.data, i * m.d) ? (tree.left[node] ?? 0) : (tree.right[node] ?? 0)
      nodes.push(node)
    }
    offsets[i + 1] = nodes.length
  }
  return { offsets, nodes: Int32Array.from(nodes) }
}

/**
 * The nodes each row passes through from the root to its leaf (scikit-learn's `decision_path`, as lists).
 *
 * @param tree - The tree.
 * @param x - Features `[m, d]`.
 * @returns One path of node ids per row.
 * @example
 * ```ts
 * import { decisionPath, stumpTree } from 'omai-engine/trees'
 * decisionPath(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }), [[0], [1]]) // => [[0, 1], [0, 2]]
 * ```
 */
export function decisionPath(tree: FittedTree, x: TensorLike): number[][] {
  const { offsets, nodes } = walkTree(tree, x)
  return Array.from({ length: offsets.length - 1 }, (_, i) => Array.from(nodes.subarray(offsets[i], offsets[i + 1])))
}

/**
 * The outputs of rows that reached given leaves: class proportions `[m, k]` for a classifier, means `[m]` for a
 * regressor.
 *
 * @param tree - The tree.
 * @param leaves - The leaf of each row.
 * @returns The outputs.
 * @example
 * ```ts
 * import { leafOutputs, stumpTree } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(leafOutputs(stumpTree({ feature: 0, threshold: 0.5, left: 3, right: 5 }), [2, 1])) // => [5, 3]
 * ```
 */
export function leafOutputs(tree: FittedTree, leaves: ArrayLike<number>): Tensor<'float64'> {
  if (tree.task === 'regression')
    return fromStorage(
      Float64Array.from(leaves, (l) => tree.value[l]?.[0] ?? 0),
      [leaves.length],
      'float64',
    )
  const k = tree.classes.length
  const out = new Float64Array(leaves.length * k)
  for (let i = 0; i < leaves.length; i++) {
    const v = tree.value[leaves[i] as number] ?? []
    const total = v.reduce((a, b) => a + b, 0) || 1
    for (let c = 0; c < k; c++) out[i * k + c] = (v[c] ?? 0) / total
  }
  return fromStorage(out, [leaves.length, k], 'float64')
}

/**
 * The predictions of rows that reached given leaves: the leaf's majority class, or its mean.
 *
 * @param tree - The tree.
 * @param leaves - The leaf of each row.
 * @returns Class labels or means `[m]`.
 * @example
 * ```ts
 * import { leafLabels, stumpTree } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(leafLabels(stumpTree({ feature: 0, threshold: 0.5, left: 1, right: 2 }), [2])) // => [2]
 * ```
 */
export function leafLabels(tree: FittedTree, leaves: ArrayLike<number>): Tensor<'float64'> {
  if (tree.task === 'regression') return leafOutputs(tree, leaves)
  return fromStorage(
    Float64Array.from(leaves, (l) => tree.classes[argmaxOf(tree.value[l] ?? [])] ?? 0),
    [leaves.length],
    'float64',
  )
}

/**
 * Per-row outputs of a tree: class probabilities `[m, k]` (the leaf's class proportions) for a classifier, the leaf
 * means `[m]` for a regressor.
 *
 * @param tree - The tree.
 * @param x - Features `[m, d]`.
 * @returns The outputs.
 * @example
 * ```ts
 * import { stumpTree, treeOutputs } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(treeOutputs(stumpTree({ feature: 0, threshold: 0.5, left: 3, right: 5 }), [[0], [1]])) // => [3, 5]
 * ```
 */
export function treeOutputs(tree: FittedTree, x: TensorLike): Tensor {
  return leafOutputs(tree, applyTree(tree, x))
}

/**
 * Predicted labels (the leaf's majority class) or values (the leaf's mean) of a tree.
 *
 * @param tree - The tree.
 * @param x - Features `[m, d]`.
 * @returns Class labels or means, `[m]`.
 * @example
 * ```ts
 * import { predictTree, stumpTree } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(predictTree(stumpTree({ feature: 0, threshold: 0.5, left: 1, right: 2 }), [[0.9]])) // => [2]
 * ```
 */
export function predictTree(tree: FittedTree, x: TensorLike): Tensor {
  return leafLabels(tree, applyTree(tree, x))
}

/**
 * The depth of a tree (0 for a single leaf).
 *
 * @param tree - The tree.
 * @returns The longest root-to-leaf path in edges.
 * @example
 * ```ts
 * import { stumpTree, treeDepth } from 'omai-engine/trees'
 * treeDepth(stumpTree({ feature: 0, threshold: 0, left: 0, right: 1 })) // => 1
 * ```
 */
export function treeDepth(tree: FittedTree): number {
  const depth = (node: number): number =>
    isLeaf(tree, node) ? 0 : 1 + Math.max(depth(tree.left[node] ?? 0), depth(tree.right[node] ?? 0))
  return depth(0)
}

/**
 * The number of leaves of a tree.
 *
 * @param tree - The tree.
 * @returns The leaf count.
 * @example
 * ```ts
 * import { leafCount, stumpTree } from 'omai-engine/trees'
 * leafCount(stumpTree({ feature: 0, threshold: 0, left: 0, right: 1 })) // => 2
 * ```
 */
export function leafCount(tree: FittedTree): number {
  return tree.left.filter((l) => l < 0).length
}

/** The region of feature space a node covers: per feature, the open lower bound and the closed upper bound. */
export interface NodeRegion {
  readonly node: number
  /** `lower[j] < x[j] <= upper[j]` (infinite where unbounded). Categorical splits do not bound a region. */
  readonly lower: readonly number[]
  readonly upper: readonly number[]
}

/**
 * The box of feature space each node covers: the root is everything, and each numeric split cuts its parent's box at
 * the threshold. Leaves' boxes tile the space, which is how a tree's decision regions are drawn.
 *
 * @param tree - The tree.
 * @returns One region per node, by node id.
 * @example
 * ```ts
 * import { nodeRegions, stumpTree } from 'omai-engine/trees'
 * const r = nodeRegions(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }))
 * r[1]?.upper[0] // => 0.5
 * ```
 */
export function nodeRegions(tree: FittedTree): NodeRegion[] {
  const d = tree.nFeatures
  const out: NodeRegion[] = new Array<NodeRegion>(tree.feature.length)
  out[0] = {
    node: 0,
    lower: new Array<number>(d).fill(Number.NEGATIVE_INFINITY),
    upper: new Array<number>(d).fill(Number.POSITIVE_INFINITY),
  }
  const stack = [0]
  while (stack.length > 0) {
    const node = stack.pop() ?? 0
    const region = out[node] as NodeRegion
    if (isLeaf(tree, node)) continue
    const f = tree.feature[node] ?? 0
    const numeric = (tree.categories[node] ?? []).length === 0
    const l = tree.left[node] ?? 0
    const r = tree.right[node] ?? 0
    const t = tree.threshold[node] ?? 0
    out[l] = {
      node: l,
      lower: region.lower,
      upper: numeric ? region.upper.map((u, j) => (j === f ? Math.min(u, t) : u)) : region.upper,
    }
    out[r] = {
      node: r,
      lower: numeric ? region.lower.map((u, j) => (j === f ? Math.max(u, t) : u)) : region.lower,
      upper: region.upper,
    }
    stack.push(l, r)
  }
  return out
}

/**
 * Impurity-based feature importances (mean decrease in impurity), normalised to sum to one (scikit-learn's
 * `feature_importances_`). With `normalise: false` they are the decreases weighted by the share of the root's weight
 * that reaches each node, without the final division (scikit-learn's `compute_feature_importances(normalize=False)`,
 * which gradient boosting averages over its trees).
 *
 * @param tree - The tree.
 * @param options - `normalise` (default true): divide by the total so the importances sum to one.
 * @returns One importance per feature (all zero for a single leaf).
 * @example
 * ```ts
 * import { stumpTree, treeFeatureImportances } from 'omai-engine/trees'
 * treeFeatureImportances({ ...stumpTree({ feature: 1, threshold: 0, left: 0, right: 1 }), impurity: [0.5, 0, 0] }) // => [0, 1]
 * ```
 */
export function treeFeatureImportances(tree: FittedTree, options: { readonly normalise?: boolean } = {}): number[] {
  const out = new Array<number>(tree.nFeatures).fill(0)
  for (let i = 0; i < tree.feature.length; i++) {
    if (isLeaf(tree, i)) continue
    const l = tree.left[i] ?? 0
    const r = tree.right[i] ?? 0
    const w = (k: number): number => tree.weightedNSamples[k] ?? 0
    const imp = (k: number): number => tree.impurity[k] ?? 0
    const f = tree.feature[i] ?? 0
    out[f] = (out[f] ?? 0) + w(i) * imp(i) - w(l) * imp(l) - w(r) * imp(r)
  }
  if (options.normalise === false) {
    const root = tree.weightedNSamples[0] ?? 0
    return root > 0 ? out.map((v) => v / root) : out
  }
  const total = out.reduce((a, b) => a + b, 0)
  return total > 0 ? out.map((v) => v / total) : out
}

/**
 * The impurity importances of an ensemble of trees, as scikit-learn computes them. Trees that are a single leaf are
 * left out (they decide nothing). A forest (`average: 'normalised'`, `RandomForest*.feature_importances_`) averages
 * each tree's normalised importances and normalises the mean again; gradient boosting (`average: 'raw'`,
 * `GradientBoosting*.feature_importances_`) averages the unnormalised decreases (see {@link treeFeatureImportances})
 * and normalises the mean, so a tree that reduces the impurity more counts for more. With no tree that splits, every
 * importance is zero.
 *
 * @param trees - The fitted trees.
 * @param nFeatures - The number of features.
 * @param average - `'normalised'` for a forest, `'raw'` for boosting.
 * @returns One importance per feature, summing to one (or all zero).
 * @example
 * ```ts
 * import { ensembleFeatureImportances, stumpTree } from 'omai-engine/trees'
 * const a = { ...stumpTree({ feature: 0, threshold: 0, left: 0, right: 1 }), nFeatures: 2, impurity: [0.5, 0, 0] }
 * const b = { ...stumpTree({ feature: 1, threshold: 0, left: 0, right: 1 }), impurity: [0.25, 0, 0] }
 * ensembleFeatureImportances([a, b], 2, 'normalised') // => [0.5, 0.5]
 * ensembleFeatureImportances([a, b], 2, 'raw') // => [0.6666666666666666, 0.3333333333333333]
 * ```
 */
export function ensembleFeatureImportances(
  trees: readonly FittedTree[],
  nFeatures: number,
  average: 'normalised' | 'raw',
): number[] {
  const relevant = trees.filter((t) => !isLeaf(t, 0))
  if (relevant.length === 0) return toFlat(zeros([nFeatures]))
  const each = stack(relevant.map((t) => treeFeatureImportances(t, { normalise: average === 'normalised' })))
  const meanOf = mean(each, 0)
  const total = toFlat(sum(meanOf))[0] ?? 0
  return total > 0 ? toFlat(div(meanOf, total)) : toFlat(meanOf)
}

/**
 * A tree as scalar-valued arrays for tree SHAP and rule extraction: a regressor's leaf means, a classifier's
 * probability of one class (or, with `output: 'label'`, the majority class label), with the node cover.
 *
 * @param tree - The tree.
 * @param output - A class index (default the last class, the positive class of a binary problem), or `'label'`.
 * @returns The scalar-valued tree. Categorical splits are not representable and are refused.
 * @throws OmaiError with code `value` when the tree has categorical splits.
 * @example
 * ```ts
 * import { stumpTree, treeModel } from 'omai-engine/trees'
 * treeModel(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })).value // => [0.5, 0, 1]
 * ```
 */
export function treeModel(tree: FittedTree, output?: number | 'label'): TreeModel {
  if (tree.categories.some((c) => c.length > 0))
    throw new OmaiError('value', 'treeModel: categorical splits have no scalar-valued form')
  const k = tree.classes.length
  const value = tree.value.map((v) => {
    if (tree.task === 'regression') return v[0] ?? 0
    if (output === 'label') return tree.classes[argmaxOf(v)] ?? 0
    const total = v.reduce((a, b) => a + b, 0) || 1
    return (v[output ?? k - 1] ?? 0) / total
  })
  return {
    childrenLeft: tree.left,
    childrenRight: tree.right,
    feature: tree.feature,
    threshold: tree.threshold,
    value,
    cover: tree.weightedNSamples,
  }
}

const fmt = (v: number): string => (Number.isInteger(v) ? String(v) : v.toFixed(3))

function testText(tree: FittedTree, node: number, name: (j: number) => string): string {
  const f = name(tree.feature[node] ?? 0)
  const cats = tree.categories[node] ?? []
  return cats.length > 0 ? `${f} in {${cats.join(', ')}}` : `${f} <= ${fmt(tree.threshold[node] ?? 0)}`
}

/**
 * A tree as a structure for drawing: internal nodes labelled with their test, leaves with their prediction, edges
 * labelled true and false.
 *
 * @param tree - The tree.
 * @param features - Feature names (default `x0, x1, ...`).
 * @param classNames - Class names (default the labels).
 * @returns The structure.
 * @example
 * ```ts
 * import { stumpTree, treeToStructure } from 'omai-engine/trees'
 * treeToStructure(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })).nodes.map((n) => n.label) // => ['x0 <= 0.500', '0', '1']
 * ```
 */
export function treeToStructure(
  tree: FittedTree,
  features: readonly string[] = [],
  classNames: readonly string[] = [],
): Structure {
  const name = (j: number): string => features[j] ?? `x${j}`
  const nodes = tree.feature.map((_, id) => {
    const leaf = isLeaf(tree, id)
    const value = tree.value[id] ?? []
    const prediction =
      tree.task === 'regression'
        ? fmt(value[0] ?? 0)
        : (classNames[argmaxOf(value)] ?? String(tree.classes[argmaxOf(value)] ?? ''))
    return {
      id: String(id),
      label: leaf ? prediction : testText(tree, id, name),
      role: leaf ? ('leaf' as const) : ('internal' as const),
      detail: `samples = ${tree.nSamples[id] ?? 0}, impurity = ${fmt(tree.impurity[id] ?? 0)}`,
      data: { value, impurity: tree.impurity[id] ?? 0, samples: tree.nSamples[id] ?? 0 },
    }
  })
  const edges = tree.left.flatMap((l, id) =>
    l < 0
      ? []
      : [
          { from: String(id), to: String(l), label: 'true', directed: true },
          { from: String(id), to: String(tree.right[id] ?? 0), label: 'false', directed: true },
        ],
  )
  return structure('decision-tree', nodes, edges, { direction: 'down' })
}

/**
 * A tree as indented text (scikit-learn's `export_text`).
 *
 * @param tree - The tree.
 * @param features - Feature names (default `x0, x1, ...`).
 * @returns The text, one line per test or leaf.
 * @example
 * ```ts
 * import { exportText, stumpTree } from 'omai-engine/trees'
 * exportText(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })).split('\n')[0] // => '|--- x0 <= 0.50'
 * ```
 */
export function exportText(tree: FittedTree, features: readonly string[] = []): string {
  const lines: string[] = []
  const name = (j: number): string => features[j] ?? `x${j}`
  const leafText = (id: number): string => {
    const v = tree.value[id] ?? []
    return tree.task === 'regression' ? `value: [${fmt(v[0] ?? 0)}]` : `class: ${tree.classes[argmaxOf(v)] ?? ''}`
  }
  const walk = (id: number, depth: number): void => {
    const pad = `${'|   '.repeat(depth)}|--- `
    if (isLeaf(tree, id)) {
      lines.push(`${pad}${leafText(id)}`)
      return
    }
    const cats = tree.categories[id] ?? []
    const f = name(tree.feature[id] ?? 0)
    const t = (tree.threshold[id] ?? 0).toFixed(2)
    lines.push(cats.length > 0 ? `${pad}${f} in {${cats.join(', ')}}` : `${pad}${f} <= ${t}`)
    walk(tree.left[id] ?? 0, depth + 1)
    lines.push(cats.length > 0 ? `${pad}${f} not in {${cats.join(', ')}}` : `${pad}${f} >  ${t}`)
    walk(tree.right[id] ?? 0, depth + 1)
  }
  walk(0, 0)
  return lines.join('\n')
}

/**
 * Whether a value is a fitted tree (the parameters of a decision tree), as the members of an ensemble of any estimator
 * may be.
 *
 * @param value - Anything.
 * @returns `true` for a {@link FittedTree}.
 * @example
 * ```ts
 * import { decisionTreeRegressor, isFittedTree } from 'omai-engine/trees'
 * isFittedTree(decisionTreeRegressor().fit({ x: [[0], [1]], y: [0, 1] }).params) // => true
 * isFittedTree({ weights: [1] }) // => false
 * ```
 */
export function isFittedTree(value: unknown): value is FittedTree {
  if (typeof value !== 'object' || value === null) return false
  const t = value as Partial<Record<keyof FittedTree, unknown>>
  return (
    (t.task === 'classification' || t.task === 'regression') &&
    Array.isArray(t.feature) &&
    Array.isArray(t.left) &&
    Array.isArray(t.right) &&
    Array.isArray(t.value)
  )
}

/**
 * The exposition record of a fitted tree: every node with its parent, depth, training rows, value, impurity and split.
 * A fitted tree keeps no candidate splits, so each node lists none (the record of a growing tree, `treeRecordOf`, has
 * them).
 *
 * @param tree - The fitted tree.
 * @param names - The criterion it was grown by, the feature names and, for a classifier, the class names.
 * @returns The record.
 * @example
 * ```ts
 * import { decisionTreeRegressor, fittedTreeRecord } from 'omai-engine/trees'
 * const tree = decisionTreeRegressor({ maxDepth: 1 }).fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }).params
 * const record = fittedTreeRecord(tree, { criterion: 'squared_error', features: ['x'] })
 * record.nodes.map((n) => n.depth) // => [0, 1, 1]
 * record.nodes[0]?.split?.threshold // => 1.5
 * ```
 */
export function fittedTreeRecord(
  tree: FittedTree,
  names: { readonly criterion: string; readonly features: readonly string[]; readonly classes?: readonly string[] },
): TreeRecord {
  const parentOf = new Map<number, number>()
  tree.left.forEach((left, node) => {
    if (left < 0) return
    parentOf.set(left, node)
    parentOf.set(tree.right[node] ?? -1, node)
  })
  const depths = new Map<number, number>()
  const depthOf = (node: number): number => {
    const known = depths.get(node)
    if (known !== undefined) return known
    const parent = parentOf.get(node)
    const depth = parent === undefined ? 0 : depthOf(parent) + 1
    depths.set(node, depth)
    return depth
  }
  const nodes: TreeNode[] = tree.feature.map((feature, node) => {
    const left = tree.left[node] ?? -1
    const categories = tree.categories[node] ?? []
    const surrogates = tree.surrogates?.[node] ?? []
    return {
      id: node,
      parent: parentOf.get(node) ?? null,
      depth: depthOf(node),
      samples: tree.nSamples[node] ?? 0,
      value: [...(tree.value[node] ?? [])],
      impurity: tree.impurity[node] ?? Number.NaN,
      candidates: [],
      order: node,
      ...(left < 0
        ? {}
        : {
            split: {
              feature,
              threshold: tree.threshold[node] ?? Number.NaN,
              left,
              right: tree.right[node] ?? -1,
              missingLeft: tree.missingLeft[node] === true,
              ...(categories.length === 0 ? {} : { categories: [...categories] }),
              ...(surrogates.length === 0 ? {} : { surrogates: surrogates.map((s) => ({ ...s })) }),
            },
          }),
    }
  })
  return treeRecord({
    criterion: names.criterion,
    features: [...names.features],
    ...(names.classes === undefined ? {} : { classes: [...names.classes] }),
    nodes,
  })
}
