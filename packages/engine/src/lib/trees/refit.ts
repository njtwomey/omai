/**
 * A fitted tree whose leaves are recomputed from new rows: every split stays where it is, and each node's value (the
 * weighted mean of the targets that reach it, or the class counts), impurity and sample counts are taken from the new
 * data. A tree grown on one set of rows then answers for another, as when the distribution has shifted but the regions
 * of the input space still make sense, when a forest's splits are kept and its leaves are filled from a fresh sample
 * (honest estimation), or when fitted Q-iteration over trees grown once is an averager that only needs its leaves
 * refilled.
 */

import { OmaiError } from '../base/index.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { codesFor, matrixView, sampleWeightsOf, targetVector } from '../estimator/validation.ts'
import { type Criterion, impurityOf, isClassificationCriterion, nodeValue, type SplitProblem } from './criteria.ts'
import { type FittedTree, walkTree } from './tree.ts'

/** Options of {@link refitTree}. */
export interface RefitOptions {
  /**
   * The criterion that fixes a node's value and impurity: the weighted mean and the variance for `'squared_error'` and
   * `'friedman_mse'` (the default for regression), the weighted median for `'absolute_error'`, the class counts and the
   * Gini index for `'gini'` (the default for classification), the entropy for `'entropy'`.
   */
  readonly criterion?: Criterion
  /**
   * What a node that no new row reaches takes: `'keep'` (default) its old value, `'parent'` the new value of its nearest
   * ancestor that some row reaches. Its counts and impurity are zero either way.
   */
  readonly empty?: 'keep' | 'parent'
}

const WHO = 'refitTree'

/**
 * Recompute the values of a fitted tree from new rows, keeping every split.
 *
 * Each row follows the splits to its leaf and counts in every node on the way, so the value, the impurity, the number of
 * samples and the weighted number of samples of all nodes (leaves and internal nodes) are those of the new rows; a
 * regression value is the weighted mean target, a classification value the weighted class counts. Fitting the same tree
 * to the data it was grown on gives its values back.
 *
 * @param tree - The fitted tree, from `decisionTreeRegressor`, `decisionTreeClassifier` or a forest.
 * @param data - The new rows: `x`, `y` (class labels for a classifier, as the tree was grown on) and optional `weights`.
 * @param options - The criterion that sets values and impurity, and what to do with a node no row reaches.
 * @returns The tree with the same structure and the new values, impurities and counts.
 * @throws OmaiError with code `value` when a label is not among the tree's classes or the criterion does not suit the task.
 * @concept decision-trees
 * @index function Recompute a fitted tree's leaf values from new rows, keeping its splits.
 * @example
 * ```ts
 * import { refitTree, stumpTree } from 'omai-engine/trees'
 * // A stump at 0.5 that was grown on other data: the new rows say 1 and 3 on the left, 10 on the right.
 * const stump = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
 * const refit = refitTree(stump, { x: [[0], [0.2], [1]], y: [1, 3, 10] })
 * refit.value // => [[14 / 3], [2], [10]]
 * refit.nSamples // => [3, 2, 1]
 * ```
 */
export function refitTree(tree: FittedTree, data: LearnData, options: RefitOptions = {}): FittedTree {
  const classification = tree.task === 'classification'
  const criterion = options.criterion ?? (classification ? 'gini' : 'squared_error')
  if (isClassificationCriterion(criterion) !== classification)
    throw new OmaiError('value', `${WHO}: the criterion ${criterion} does not suit a ${tree.task} tree`)
  if (data.y === undefined) throw new OmaiError('value', `${WHO}: needs targets y`)
  const x = matrixView(data.x, WHO, { nFeatures: tree.nFeatures, allowNaN: true })
  const w = sampleWeightsOf(data.weights, x.n, WHO)
  const y = classification ? Float64Array.from(codesFor(data.y, tree.classes, WHO)) : targetVector(data.y, WHO, x.n)
  const problem: SplitProblem = {
    x,
    y,
    w,
    k: classification ? tree.classes.length : 0,
    criterion,
    minSamplesLeaf: 1,
    minWeightLeaf: 0,
    totalWeight: w.reduce((a, b) => a + b, 0),
  }
  // The rows that reach each node: every node on a row's path from the root to its leaf.
  const nodes = tree.feature.length
  const reached: number[][] = Array.from({ length: nodes }, () => [])
  const walk = walkTree(tree, data.x)
  for (let i = 0; i < x.n; i++)
    for (let p = walk.offsets[i] ?? 0; p < (walk.offsets[i + 1] ?? 0); p++) reached[walk.nodes[p] ?? 0]?.push(i)
  // A node is processed after its parent, so that an empty one can take the value above it.
  const value: number[][] = tree.value.map((v) => [...v])
  const impurity: number[] = [...tree.impurity]
  const nSamples: number[] = [...tree.nSamples]
  const weightedNSamples: number[] = [...tree.weightedNSamples]
  const above = new Map<number, number>()
  const order: number[] = [0]
  for (let q = 0; q < order.length; q++) {
    const node = order[q] ?? 0
    for (const child of [tree.left[node] ?? -1, tree.right[node] ?? -1]) {
      if (child >= 0) {
        above.set(child, node)
        order.push(child)
      }
    }
  }
  for (const node of order) {
    const rows = reached[node] ?? []
    nSamples[node] = rows.length
    weightedNSamples[node] = rows.reduce((a, r) => a + (w[r] ?? 0), 0)
    if (rows.length > 0) {
      value[node] = nodeValue(problem, rows)
      impurity[node] = impurityOf(problem, rows)
    } else {
      impurity[node] = 0
      const parent = above.get(node)
      if (options.empty === 'parent' && parent !== undefined) value[node] = [...(value[parent] ?? [])]
    }
  }
  return { ...tree, value, impurity, nSamples, weightedNSamples }
}
