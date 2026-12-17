/**
 * Oblique decision trees: trees whose every split is a hyperplane w.x <= t over all the features instead of a threshold on
 * one, so a class boundary that runs at an angle takes one split where an axis-parallel tree needs a staircase. A fitted
 * tree is plain arrays (`ObliqueTree`: a unit direction and a threshold per node, children, node values), with routing,
 * prediction, probabilities, leaves, decision paths and text. The grower is an `Algorithm` that decides one node per step,
 * breadth-first, with two splitters: `'logistic'` fits a linear model at the node (a logistic regression on the two
 * super-classes of its labels, or least squares for a regression target) and cuts along its direction, `'oc1'` is
 * Murthy, Kasif and Salzberg's randomised hill climbing on the impurity of the hyperplane, coefficient by coefficient with
 * random perturbations and restarts. Both also consider the best axis-parallel cut, so a node is never worse off than in
 * CART. The soft tree of `soft-tree.ts` starts from, and hardens back to, this tree.
 */

import { argmaxOf, type Json, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type FittedFacts,
  type LearnData,
  type MatrixView,
  matrixView,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
  type Verbs,
  withDefaultScore,
} from '../learn/index.ts'
import { linearModel } from '../linear/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  steps,
} from '../trace/index.ts'
import { OBLIQUE_FIT, OBLIQUE_PREDICT, type ObliqueFitChannels, type ObliquePredictChannels } from './channels.ts'
import { type TreeData, treeData } from './grow.ts'

/** How a node's hyperplane is found. */
export type ObliqueSplitter = 'logistic' | 'oc1'

/** The impurity of a node: Gini or entropy for classes, the variance for a numeric target. */
export type ObliqueCriterion = 'gini' | 'entropy' | 'squared_error'

/**
 * A fitted oblique tree as plain arrays, one entry per node in growth order (breadth-first). A node with children sends a
 * row left when `direction[i] . x <= threshold[i]` and right otherwise; leaves have `left[i] = -1` and an empty direction.
 * `value` holds the class probabilities of a classifier and, in a one-entry list, the mean target of a regressor.
 */
export type ObliqueTree = {
  readonly task: 'classification' | 'regression'
  /** Class labels of a classifier (empty for regression). */
  readonly classes: number[]
  readonly nFeatures: number
  /** The unit normal of each internal node's hyperplane (an empty list at a leaf). */
  readonly direction: number[][]
  readonly threshold: number[]
  readonly left: number[]
  readonly right: number[]
  readonly value: number[][]
  /** The weighted impurity of each node's training rows. */
  readonly impurity: number[]
  readonly nSamples: number[]
}

const dot = (a: ArrayLike<number>, x: ArrayLike<number>, offset: number): number => {
  let s = 0
  for (let j = 0; j < a.length; j++) s += (a[j] as number) * (x[offset + j] as number)
  return s
}

/**
 * The leaf each row reaches.
 *
 * @param tree - The tree.
 * @param x - Rows.
 * @returns The node id of the leaf of each row.
 * @throws OmaiError with code `shape` for a wrong number of features.
 * @index function Leaf each row reaches in an oblique tree.
 * @example
 * ```ts
 * import { obliqueStump, applyOblique } from 'omai-engine/trees'
 * const tree = obliqueStump({ direction: [1, 1], threshold: 1, left: 0, right: 1 })
 * Array.from(applyOblique(tree, [[0, 0], [1, 1]])) // => [1, 2]
 * ```
 */
export function applyOblique(tree: ObliqueTree, x: TensorLike): Int32Array {
  return walkOblique(tree, matrixView(x, 'applyOblique', { nFeatures: tree.nFeatures }))
}

/** The leaf each row reaches; `visit` is told each hyperplane test a row passes. */
function walkOblique(
  tree: ObliqueTree,
  m: MatrixView,
  visit?: (row: number, node: number, margin: number, goesLeft: boolean) => void,
): Int32Array {
  return Int32Array.from({ length: m.n }, (_, i) => {
    let node = 0
    while ((tree.left[node] as number) >= 0) {
      const along = dot(tree.direction[node] as number[], m.data, i * m.d)
      const goesLeft = along <= (tree.threshold[node] as number)
      visit?.(i, node, along - (tree.threshold[node] as number), goesLeft)
      node = (goesLeft ? tree.left[node] : tree.right[node]) as number
    }
    return node
  })
}

/**
 * A one-split oblique tree, for tests and examples: the root's hyperplane and the values of its two leaves.
 *
 * @param split - The direction, threshold and the value (class index or mean) of the left and right leaf.
 * @returns A classification tree with classes 0 and 1, or a regression tree when the values are not 0 and 1.
 * @example
 * ```ts
 * import { obliqueStump, obliquePredict } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const tree = obliqueStump({ direction: [1, 1], threshold: 1, left: 0, right: 1 })
 * toFlat(obliquePredict(tree, [[0, 0], [2, 2]])) // => [0, 1]
 * ```
 */
export function obliqueStump(split: {
  readonly direction: readonly number[]
  readonly threshold: number
  readonly left: number
  readonly right: number
}): ObliqueTree {
  const probabilities = (c: number): number[] => (c === 0 ? [1, 0] : [0, 1])
  return {
    task: 'classification',
    classes: [0, 1],
    nFeatures: split.direction.length,
    direction: [[...split.direction], [], []],
    threshold: [split.threshold, 0, 0],
    left: [1, -1, -1],
    right: [2, -1, -1],
    value: [[0.5, 0.5], probabilities(split.left), probabilities(split.right)],
    impurity: [0.5, 0, 0],
    nSamples: [2, 1, 1],
  }
}

/**
 * The class probabilities of a classification tree's leaves for each row.
 *
 * @param tree - A classification tree.
 * @param x - Rows.
 * @returns `[m, k]`, columns in the order of `tree.classes`.
 * @throws OmaiError with code `value` for a regression tree.
 * @index function Class probabilities of an oblique tree per row.
 * @example
 * ```ts
 * import { obliqueStump, obliqueProbabilities } from 'omai-engine/trees'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(obliqueProbabilities(obliqueStump({ direction: [1, 0], threshold: 0, left: 0, right: 1 }), [[-1, 5]])) // => [[1, 0]]
 * ```
 */
export function obliqueProbabilities(tree: ObliqueTree, x: TensorLike): Tensor {
  if (tree.task !== 'classification')
    throw new OmaiError('value', 'obliqueProbabilities: a regression tree has no class probabilities')
  return probaOfLeaves(tree, applyOblique(tree, x))
}

/** The class probabilities of the leaf each row reached. */
function probaOfLeaves(tree: ObliqueTree, leaves: Int32Array): Tensor {
  const k = tree.classes.length
  const flat = new Float64Array(leaves.length * k)
  leaves.forEach((leaf, i) => {
    flat.set(tree.value[leaf] as number[], i * k)
  })
  return fromStorage(flat, [leaves.length, k], 'float64')
}

/** The label or mean of the leaf each row reached. */
function predictionsOfLeaves(tree: ObliqueTree, leaves: Int32Array): Float64Array {
  return tree.task === 'classification'
    ? Float64Array.from(leaves, (leaf) => tree.classes[argmaxOf(tree.value[leaf] as number[])] as number)
    : Float64Array.from(leaves, (leaf) => (tree.value[leaf] as number[])[0] as number)
}

/**
 * The prediction of each row: the class label of its leaf's largest probability, or the leaf's mean.
 *
 * @param tree - The tree.
 * @param x - Rows.
 * @returns `[m]`.
 * @index function Predictions of an oblique tree.
 * @example
 * ```ts
 * import { obliqueStump, obliquePredict } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(obliquePredict(obliqueStump({ direction: [0, 1], threshold: 0, left: 1, right: 0 }), [[0, -1], [0, 1]])) // => [1, 0]
 * ```
 */
export function obliquePredict(tree: ObliqueTree, x: TensorLike): Tensor {
  const out = predictionsOfLeaves(tree, applyOblique(tree, x))
  return fromStorage(out, [out.length], 'float64')
}

/**
 * The depth of the tree: the length of its longest path from the root.
 *
 * @param tree - The tree.
 * @returns The depth (0 for a single leaf).
 * @example
 * ```ts
 * import { obliqueStump, obliqueDepth } from 'omai-engine/trees'
 * obliqueDepth(obliqueStump({ direction: [1], threshold: 0, left: 0, right: 1 })) // => 1
 * ```
 */
export function obliqueDepth(tree: ObliqueTree): number {
  const depth = new Int32Array(tree.left.length)
  let deepest = 0
  tree.left.forEach((l, i) => {
    if (l < 0) return
    for (const child of [l, tree.right[i] as number]) depth[child] = (depth[i] as number) + 1
  })
  for (const v of depth) deepest = Math.max(deepest, v)
  return deepest
}

/**
 * The nodes each row passes, root to leaf.
 *
 * @param tree - The tree.
 * @param x - Rows.
 * @returns One list of node ids per row.
 * @index function Nodes each row passes through in an oblique tree.
 * @example
 * ```ts
 * import { obliqueStump, obliquePath } from 'omai-engine/trees'
 * obliquePath(obliqueStump({ direction: [1], threshold: 0, left: 0, right: 1 }), [[-1], [1]]) // => [[0, 1], [0, 2]]
 * ```
 */
export function obliquePath(tree: ObliqueTree, x: TensorLike): number[][] {
  const m = matrixView(x, 'obliquePath', { nFeatures: tree.nFeatures })
  return Array.from({ length: m.n }, (_, i) => {
    const path = [0]
    let node = 0
    while ((tree.left[node] as number) >= 0) {
      const goesLeft = dot(tree.direction[node] as number[], m.data, i * m.d) <= (tree.threshold[node] as number)
      node = (goesLeft ? tree.left[node] : tree.right[node]) as number
      path.push(node)
    }
    return path
  })
}

/**
 * The tree as indented text, one line per node, hyperplanes written as weighted sums.
 *
 * @param tree - The tree.
 * @param features - Feature names (default x0, x1, ...).
 * @returns The text.
 * @index function Oblique tree as indented text.
 * @example
 * ```ts
 * import { obliqueStump, exportObliqueText } from 'omai-engine/trees'
 * exportObliqueText(obliqueStump({ direction: [0.6, 0.8], threshold: 1, left: 0, right: 1 }))
 * // => '0.6 x0 + 0.8 x1 <= 1\n|   class 0\n0.6 x0 + 0.8 x1 > 1\n|   class 1'
 * ```
 */
export function exportObliqueText(tree: ObliqueTree, features: readonly string[] = []): string {
  const name = (j: number): string => features[j] ?? `x${j}`
  const lines: string[] = []
  const rule = (node: number): string => {
    const terms = (tree.direction[node] as number[])
      .map((w, j) => ({ w: Math.round(w * 1000) / 1000, j }))
      .filter((t) => t.w !== 0)
    const sum = terms
      .map((t, k) => `${k === 0 ? (t.w < 0 ? '-' : '') : t.w < 0 ? ' - ' : ' + '}${Math.abs(t.w)} ${name(t.j)}`)
      .join('')
    return `${sum} ${'<='} ${Math.round((tree.threshold[node] as number) * 1000) / 1000}`
  }
  const walk = (node: number, prefix: string): void => {
    if ((tree.left[node] as number) < 0) {
      const v = tree.value[node] as number[]
      lines.push(
        `${prefix}${tree.task === 'classification' ? `class ${tree.classes[argmaxOf(v)]}` : `value ${Math.round((v[0] as number) * 1000) / 1000}`}`,
      )
      return
    }
    const r = rule(node)
    lines.push(`${prefix}${r}`)
    walk(tree.left[node] as number, `${prefix}|   `)
    lines.push(`${prefix}${r.replace('<=', '>')}`)
    walk(tree.right[node] as number, `${prefix}|   `)
  }
  walk(0, '')
  return lines.join('\n')
}

// ---------------------------------------------------------------------------------------------------------------
// The search for a hyperplane. The loops below run over a node's rows as raw buffers: they are the inner kernel of a
// sort-and-sweep over at most a few hundred numbers per node, and a tensor operation per row would cost far more than the
// arithmetic they do.

/** What a node's split search reads: the matrix, targets, weights and the impurity. */
interface Problem {
  readonly classifier: boolean
  readonly k: number
  readonly criterion: ObliqueCriterion
  readonly x: Float64Array
  readonly d: number
  readonly y: Float64Array
  readonly w: Float64Array
}

/** The sufficient statistics of one side: class weights, or (weight, sum, sum of squares) of a numeric target. */
const newStats = (p: Problem): Float64Array => new Float64Array(p.classifier ? p.k : 3)

function addRow(p: Problem, s: Float64Array, row: number, sign: number): void {
  const w = sign * (p.w[row] as number)
  if (p.classifier) {
    s[p.y[row] as number] = (s[p.y[row] as number] as number) + w
    return
  }
  const y = p.y[row] as number
  s[0] = (s[0] as number) + w
  s[1] = (s[1] as number) + w * y
  s[2] = (s[2] as number) + w * y * y
}

const weightOf = (p: Problem, s: Float64Array): number =>
  p.classifier ? s.reduce((a, b) => a + b, 0) : (s[0] as number)

function impurityOf(p: Problem, s: Float64Array): number {
  const total = weightOf(p, s)
  if (!(total > 0)) return 0
  if (!p.classifier) return Math.max(0, (s[2] as number) / total - ((s[1] as number) / total) ** 2)
  let gini = 1
  let entropy = 0
  for (const c of s) {
    const q = c / total
    gini -= q * q
    if (q > 0) entropy -= q * Math.log2(q)
  }
  return p.criterion === 'entropy' ? entropy : Math.max(0, gini)
}

/** The weighted impurity of a side: its weight times its impurity. */
const costOf = (p: Problem, s: Float64Array): number => weightOf(p, s) * impurityOf(p, s)

/** The best shift along one direction of the coefficients, as {@link bestShift} returns it. */
interface Shift {
  readonly alpha: number
  readonly cost: number
}

/**
 * Of the partitions {V_i + alpha R_i <= 0} over every shift alpha, the one of least weighted impurity with at least
 * `minLeaf` rows a side. With R = -1 for every row (`slopes` null) this is the best cut of the values V; with R_i the i-th
 * value of one coefficient's column it is the optimal update of that coefficient of a hyperplane (OC1's line search),
 * and with a random R the perturbation of the hyperplane along a random direction. A row moves when alpha passes
 * -V_i / R_i; rows are swept in that order and the cost is read between consecutive distinct values.
 */
function bestShift(
  p: Problem,
  rows: readonly number[],
  v: Float64Array,
  slopes: Float64Array | null,
  minLeaf: number,
): Shift | undefined {
  const m = rows.length
  const slope = (i: number): number => (slopes === null ? -1 : (slopes[i] as number))
  const at = (i: number): number => (slopes === null ? (v[i] as number) : -(v[i] as number) / (slopes[i] as number))
  const left = newStats(p)
  const right = newStats(p)
  let nLeft = 0
  const movers: number[] = []
  for (let i = 0; i < m; i++) {
    // At alpha -> -infinity a row with a positive slope is on the left, one with a negative slope on the right.
    const onLeft = slope(i) > 0 || (slope(i) === 0 && (v[i] as number) <= 0)
    addRow(p, onLeft ? left : right, rows[i] as number, 1)
    if (onLeft) nLeft++
    if (slope(i) !== 0) movers.push(i)
  }
  const keys = Float64Array.from(movers, at)
  const order = Array.from(keys.keys()).sort((a, b) => (keys[a] as number) - (keys[b] as number))
  let best: Shift | undefined
  const consider = (alpha: number): void => {
    if (nLeft < minLeaf || m - nLeft < minLeaf) return
    const cost = costOf(p, left) + costOf(p, right)
    if (best === undefined || cost < best.cost - 1e-12) best = { alpha, cost }
  }
  consider((keys[order[0] as number] ?? 0) - 1)
  let k = 0
  while (k < order.length) {
    const here = keys[order[k] as number] as number
    let j = k
    while (j < order.length && keys[order[j] as number] === here) {
      const i = movers[order[j] as number] as number
      const toRight = slope(i) > 0
      addRow(p, toRight ? left : right, rows[i] as number, -1)
      addRow(p, toRight ? right : left, rows[i] as number, 1)
      nLeft += toRight ? -1 : 1
      j++
    }
    consider(j < order.length ? (here + (keys[order[j] as number] as number)) / 2 : here + 1)
    k = j
  }
  return best
}

/** A hyperplane as its d coefficients and a bias: the row goes left when sum_j coef_j x_j + bias <= 0. */
interface Hyperplane {
  readonly coef: Float64Array
  readonly cost: number
}

/** The rows' features as a local matrix, so that the sweeps read contiguous memory. */
const localMatrix = (p: Problem, rows: readonly number[]): Float64Array => {
  const out = new Float64Array(rows.length * p.d)
  rows.forEach((row, i) => {
    out.set(p.x.subarray(row * p.d, (row + 1) * p.d), i * p.d)
  })
  return out
}

/** The value of the hyperplane at each local row. */
const valuesOf = (p: Problem, local: Float64Array, coef: Float64Array): Float64Array =>
  Float64Array.from(
    { length: local.length / p.d },
    (_, i) => dot(coef.subarray(0, p.d), local, i * p.d) + (coef[p.d] as number),
  )

/** The best cut along each feature, as a hyperplane. */
function bestAxisCut(
  p: Problem,
  rows: readonly number[],
  local: Float64Array,
  minLeaf: number,
): Hyperplane | undefined {
  let best: Hyperplane | undefined
  for (let j = 0; j < p.d; j++) {
    const column = Float64Array.from({ length: rows.length }, (_, i) => local[i * p.d + j] as number)
    const shift = bestShift(p, rows, column, null, minLeaf)
    if (shift !== undefined && (best === undefined || shift.cost < best.cost - 1e-12)) {
      const coef = new Float64Array(p.d + 1)
      coef[j] = 1
      coef[p.d] = -shift.alpha
      best = { coef, cost: shift.cost }
    }
  }
  return best
}

/** The best cut along a given direction, as a hyperplane. */
function cutAlong(
  p: Problem,
  rows: readonly number[],
  local: Float64Array,
  direction: ArrayLike<number>,
  minLeaf: number,
): Hyperplane | undefined {
  const projection = Float64Array.from({ length: rows.length }, (_, i) => dot(direction, local, i * p.d))
  const shift = bestShift(p, rows, projection, null, minLeaf)
  if (shift === undefined) return undefined
  const coef = new Float64Array(p.d + 1)
  coef.set(Array.from(direction))
  coef[p.d] = -shift.alpha
  return { coef, cost: shift.cost }
}

/** The knobs of OC1's search. */
interface Oc1Options {
  readonly restarts: number
  readonly jumps: number
  readonly cycles: number
}

/**
 * Murthy, Kasif and Salzberg's OC1 at one node: from the best axis-parallel cut and from random directions, improve the
 * hyperplane one coefficient at a time (each to its best value given the others), and when no coefficient improves it, try
 * random perturbations; keep the best hyperplane found. A move is taken only when it lowers the impurity.
 */
function oc1(
  p: Problem,
  rows: readonly number[],
  local: Float64Array,
  minLeaf: number,
  options: Oc1Options,
  key: Key,
): Hyperplane | undefined {
  const m = rows.length
  const starts: Hyperplane[] = []
  const axis = bestAxisCut(p, rows, local, minLeaf)
  if (axis !== undefined) starts.push(axis)
  for (let r = 0; r < options.restarts; r++) {
    const random = Float64Array.from(toFlat(normal(foldIn(key, r), [p.d])))
    const start = cutAlong(p, rows, local, random, minLeaf)
    if (start !== undefined) starts.push(start)
  }
  let best: Hyperplane | undefined
  starts.forEach((start, s) => {
    const coef = Float64Array.from(start.coef)
    let cost = start.cost
    let values = valuesOf(p, local, coef)
    const apply = (slopes: Float64Array, direction: ArrayLike<number>): boolean => {
      const shift = bestShift(p, rows, values, slopes, minLeaf)
      if (shift === undefined || !(shift.cost < cost - 1e-12)) return false
      for (let j = 0; j <= p.d; j++) coef[j] = (coef[j] as number) + shift.alpha * (direction[j] as number)
      cost = shift.cost
      values = valuesOf(p, local, coef)
      return true
    }
    for (let cycle = 0; cycle < options.cycles; cycle++) {
      let improved = false
      for (let j = 0; j <= p.d; j++) {
        const unit = new Float64Array(p.d + 1)
        unit[j] = 1
        const slopes = Float64Array.from({ length: m }, (_, i) => (j < p.d ? (local[i * p.d + j] as number) : 1))
        if (apply(slopes, unit)) improved = true
      }
      for (let jump = 0; !improved && jump < options.jumps; jump++) {
        const direction = Float64Array.from(
          toFlat(normal(foldIn(foldIn(key, 1000 + s), cycle * 1000 + jump), [p.d + 1])),
        )
        const slopes = Float64Array.from(
          { length: m },
          (_, i) => dot(direction.subarray(0, p.d), local, i * p.d) + (direction[p.d] as number),
        )
        improved = apply(slopes, direction)
      }
      if (!improved) break
    }
    if (best === undefined || cost < best.cost - 1e-12) best = { coef, cost }
  })
  return best
}

/** Group the labels of a node into two super-classes by 2-means on the class centres (QUEST's reduction of many classes to two). */
function superClasses(p: Problem, rows: readonly number[]): Float64Array {
  const present = new Map<number, { weight: number; sum: Float64Array }>()
  for (const row of rows) {
    const c = p.y[row] as number
    const entry = present.get(c) ?? { weight: 0, sum: new Float64Array(p.d) }
    const w = p.w[row] as number
    entry.weight += w
    for (let j = 0; j < p.d; j++) entry.sum[j] = (entry.sum[j] as number) + w * (p.x[row * p.d + j] as number)
    present.set(c, entry)
  }
  const classes = [...present.keys()].sort((a, b) => a - b)
  const centre = (c: number): Float64Array => {
    const e = present.get(c) as { weight: number; sum: Float64Array }
    return Float64Array.from(e.sum, (v) => v / Math.max(e.weight, 1e-300))
  }
  const centres = classes.map(centre)
  const distance = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
    let s = 0
    for (let j = 0; j < p.d; j++) s += ((a[j] as number) - (b[j] as number)) ** 2
    return s
  }
  // Start from the two farthest centres, then alternate assignment and weighted means.
  let a = 0
  let b = 1
  let far = -1
  for (let i = 0; i < classes.length; i++) {
    for (let j = i + 1; j < classes.length; j++) {
      const dist = distance(centres[i] as Float64Array, centres[j] as Float64Array)
      if (dist > far) {
        far = dist
        a = i
        b = j
      }
    }
  }
  let means = [Float64Array.from(centres[a] as Float64Array), Float64Array.from(centres[b] as Float64Array)]
  let side = classes.map((_, i) =>
    distance(centres[i] as Float64Array, means[0] as Float64Array) <=
    distance(centres[i] as Float64Array, means[1] as Float64Array)
      ? 0
      : 1,
  )
  for (let iteration = 0; iteration < 20; iteration++) {
    means = [0, 1].map((s) => {
      const total = new Float64Array(p.d)
      let weight = 0
      classes.forEach((c, i) => {
        if (side[i] !== s) return
        const e = present.get(c) as { weight: number; sum: Float64Array }
        weight += e.weight
        for (let j = 0; j < p.d; j++) total[j] = (total[j] as number) + (e.sum[j] as number)
      })
      return Float64Array.from(total, (v) => v / Math.max(weight, 1e-300))
    })
    const next = classes.map((_, i) =>
      distance(centres[i] as Float64Array, means[0] as Float64Array) <=
      distance(centres[i] as Float64Array, means[1] as Float64Array)
        ? 0
        : 1,
    )
    if (next.every((v, i) => v === side[i])) break
    side = next
  }
  const sideOf = new Map(classes.map((c, i) => [c, side[i] as number]))
  return Float64Array.from(rows, (row) => sideOf.get(p.y[row] as number) as number)
}

/**
 * The direction a linear model fitted at the node points along: a logistic regression of the two super-classes of its
 * labels, or least squares of a numeric target. Falls back to the difference of the two group means when the model cannot
 * be fitted (a separable node, say), and to nothing when those are equal.
 */
function linearDirection(
  p: Problem,
  rows: readonly number[],
  local: Float64Array,
  alpha: number,
): Float64Array | undefined {
  const x = fromStorage(local, [rows.length, p.d], 'float64')
  const target = p.classifier ? superClasses(p, rows) : Float64Array.from(rows, (row) => p.y[row] as number)
  const weights = Float64Array.from(rows, (row) => p.w[row] as number)
  let coef: number[] | undefined
  try {
    const fit = linearModel({ family: p.classifier ? 'binomial' : 'gaussian', alpha }).fit({
      x,
      y: fromStorage(target, [rows.length], 'float64'),
      weights: fromStorage(weights, [rows.length], 'float64'),
    })
    coef = fit.params.coef
  } catch (error) {
    // A node the solver cannot fit offers no linear candidate; the group means below, or the axis cut, still do.
    if (!(error instanceof OmaiError)) throw error
  }
  const usable = (c: ArrayLike<number> | undefined): c is ArrayLike<number> =>
    c !== undefined && Array.from(c).every(Number.isFinite) && Array.from(c).some((v) => v !== 0)
  if (usable(coef)) return Float64Array.from(coef)
  const sums = [new Float64Array(p.d), new Float64Array(p.d)]
  const totals = [0, 0]
  rows.forEach((row, i) => {
    const side = p.classifier
      ? (target[i] as number)
      : (p.y[row] as number) > target.reduce((a, b) => a + b, 0) / target.length
        ? 1
        : 0
    totals[side] = (totals[side] as number) + (p.w[row] as number)
    for (let j = 0; j < p.d; j++)
      (sums[side] as Float64Array)[j] =
        ((sums[side] as Float64Array)[j] as number) + (p.w[row] as number) * (p.x[row * p.d + j] as number)
  })
  const difference = Float64Array.from(
    { length: p.d },
    (_, j) =>
      ((sums[1] as Float64Array)[j] as number) / Math.max(totals[1] as number, 1e-300) -
      ((sums[0] as Float64Array)[j] as number) / Math.max(totals[0] as number, 1e-300),
  )
  return usable(difference) ? difference : undefined
}

// ---------------------------------------------------------------------------------------------------------------
// The grower

/** The hyperparameters of the oblique tree estimators. */
export interface ObliqueTreeHyper {
  readonly splitter: ObliqueSplitter
  /** The deepest level of splits (default 3). */
  readonly maxDepth: number
  readonly minSamplesSplit: number
  readonly minSamplesLeaf: number
  /** The weighted impurity decrease a split must exceed, as a fraction of the total weight (default 0, so any gain). */
  readonly minImpurityDecrease: number
  readonly criterion: ObliqueCriterion
  /** The ridge penalty of the linear model of the `'logistic'` splitter (default 1e-3). */
  readonly alpha: number
  /** OC1: random starting hyperplanes beyond the axis-parallel one (default 4). */
  readonly restarts: number
  /** OC1: random perturbations tried when no coefficient improves (default 5). */
  readonly jumps: number
  /** OC1: the most sweeps over the coefficients per start (default 20). */
  readonly cycles: number
}

/** A node as the grower holds it. */
interface GrowNode {
  /** The training rows reaching the node (emptied once the node is decided). */
  readonly rows: number[]
  readonly depth: number
  readonly direction: number[]
  readonly threshold: number
  readonly left: number
  readonly right: number
  readonly value: number[]
  readonly impurity: number
  readonly weight: number
  /** The number of training rows that reached the node. */
  readonly samples: number
}

/** The state of the oblique grower: the nodes in breadth-first order and how many have been decided. */
export interface ObliqueGrowState {
  readonly nodes: GrowNode[]
  readonly decided: number
  /** The weighted impurity decrease of the last split. */
  readonly decrease: number
}

/** What {@link obliqueGrowAlgorithm} writes. */
export interface ObliqueGrowChannels {
  readonly leaves: CountSteps
  readonly depth: CountSteps
  readonly impurity: RealSteps
  readonly decrease: RealSteps
}

/**
 * The channels of {@link obliqueGrowAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { obliqueGrowChannels } from 'omai-engine/trees'
 * Object.keys(obliqueGrowChannels) // => ['leaves', 'depth', 'impurity', 'decrease']
 * ```
 */
export const obliqueGrowChannels: ChannelTable<ObliqueGrowChannels> = {
  leaves: stepChannels.integer('leaves so far, counting the nodes not yet decided'),
  depth: stepChannels.integer('the depth of the deepest node so far'),
  impurity: stepChannels.real('the weighted impurity of the leaves so far', 'lower'),
  decrease: stepChannels.real('the weighted impurity decrease of the node just split', 'higher'),
}

const growSchema = channels({
  metrics: {
    leaves: { description: obliqueGrowChannels.leaves.description },
    depth: { description: obliqueGrowChannels.depth.description },
    impurity: { description: obliqueGrowChannels.impurity.description, direction: 'lower' },
    decrease: { description: obliqueGrowChannels.decrease.description, direction: 'higher' },
  },
  tensors: {},
})

/** What the grower needs to know of the data besides the problem itself. */
interface ObliqueInfo {
  readonly task: 'classification' | 'regression'
  readonly classes: readonly number[]
  readonly nFeatures: number
}

function nodeOf(p: Problem, rows: number[], depth: number): GrowNode {
  const s = newStats(p)
  for (const row of rows) addRow(p, s, row, 1)
  const weight = weightOf(p, s)
  const value = p.classifier
    ? Array.from(s, (c) => c / Math.max(weight, 1e-300))
    : [(s[1] as number) / Math.max(weight, 1e-300)]
  return {
    rows,
    depth,
    direction: [],
    threshold: 0,
    left: -1,
    right: -1,
    value,
    impurity: impurityOf(p, s),
    weight,
    samples: rows.length,
  }
}

/**
 * The hyperplane for a node, or nothing when no split keeps `minLeaf` rows a side and lowers the impurity.
 */
function chooseHyperplane(
  p: Problem,
  rows: readonly number[],
  options: ObliqueTreeHyper,
  key: Key,
): { direction: number[]; threshold: number; cost: number } | undefined {
  const local = localMatrix(p, rows)
  const minLeaf = options.minSamplesLeaf
  let plane: Hyperplane | undefined
  if (options.splitter === 'oc1') {
    plane = oc1(p, rows, local, minLeaf, options, key)
  } else {
    plane = bestAxisCut(p, rows, local, minLeaf)
    const direction = linearDirection(p, rows, local, options.alpha)
    if (direction !== undefined) {
      const cut = cutAlong(p, rows, local, direction, minLeaf)
      if (cut !== undefined && (plane === undefined || cut.cost < plane.cost - 1e-12)) plane = cut
    }
  }
  if (plane === undefined) return undefined
  let length = 0
  for (let j = 0; j < p.d; j++) length += (plane.coef[j] as number) ** 2
  length = Math.sqrt(length)
  if (!(length > 0)) return undefined
  return {
    direction: Array.from(plane.coef.subarray(0, p.d), (v) => v / length),
    threshold: -(plane.coef[p.d] as number) / length,
    cost: plane.cost,
  }
}

/**
 * The oblique tree grower as a traced algorithm: one node is decided per step, breadth-first, as a leaf or as a hyperplane
 * split into two children. It logs the leaves so far, the depth, the weighted impurity of the leaves and the decrease of
 * the last split, and a state, even a partial one, gives a tree ({@link obliqueTreeOfState}).
 *
 * @param data - The prepared data (see {@link treeData}).
 * @param options - Splitter, depth and leaf limits, criterion and OC1's knobs.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a criterion that does not suit the task, or a depth below 1.
 * @index algorithm Grow an oblique tree.
 * @example
 * ```ts
 * import { obliqueGrowAlgorithm, obliqueTreeOfState, obliqueTreeDefaults, treeData } from 'omai-engine/trees'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const data = treeData({ x: [[0, 0], [1, 0], [0, 1], [1, 1], [2, 2], [3, 2], [2, 3], [3, 3]], y: [0, 0, 0, 0, 1, 1, 1, 1] }, true, 'demo')
 * const run = runAlgorithm(obliqueGrowAlgorithm(data, { ...obliqueTreeDefaults, maxDepth: 1 }), { maxSteps: 10 })
 * run.state.nodes.length // => 3
 * ```
 */
export function obliqueGrowAlgorithm(
  data: TreeData,
  options: ObliqueTreeHyper,
): Algorithm<ObliqueGrowState, keyof ObliqueGrowChannels> {
  const classifier = data.classes.length > 0
  if (options.maxDepth < 1)
    throw new OmaiError('value', `obliqueTree: maxDepth must be at least 1, got ${options.maxDepth}`)
  if (classifier !== (options.criterion !== 'squared_error'))
    throw new OmaiError(
      'value',
      `obliqueTree: criterion ${options.criterion} does not suit a ${classifier ? 'classification' : 'regression'} target`,
    )
  const problem: Problem = {
    classifier,
    k: data.classes.length,
    criterion: options.criterion,
    x: data.x.data,
    d: data.x.d,
    y: data.y,
    w: data.w,
  }
  const total = data.w.reduce((a, b) => a + b, 0)
  const summary = (nodes: GrowNode[]): { leaves: number; depth: number; impurity: number } => {
    const leaves = nodes.filter((n) => n.left < 0)
    return {
      leaves: leaves.length,
      depth: nodes.reduce((a, n) => Math.max(a, n.depth), 0),
      impurity: leaves.reduce((a, n) => a + (n.weight * n.impurity) / Math.max(total, 1e-300), 0),
    }
  }
  return {
    name: 'oblique-tree',
    config: { ...options } as unknown as Json,
    schema: growSchema,
    init: () => ({ nodes: [nodeOf(problem, Array.from(data.y.keys()), 0)], decided: 0, decrease: 0 }),
    step: (s, ctx) => {
      const node = s.nodes[s.decided] as GrowNode
      const nodes = s.nodes.slice()
      const settle = (done: GrowNode, decrease: number): ObliqueGrowState => {
        nodes[s.decided] = done
        return { nodes, decided: s.decided + 1, decrease }
      }
      const leaf: GrowNode = { ...node, rows: [] }
      const stop =
        node.depth >= options.maxDepth ||
        node.rows.length < options.minSamplesSplit ||
        node.rows.length < 2 * options.minSamplesLeaf ||
        !(node.impurity > 1e-12)
      if (stop) return settle(leaf, 0)
      const found = chooseHyperplane(problem, node.rows, options, foldIn(ctx.key, s.decided))
      if (found === undefined) return settle(leaf, 0)
      const to = (side: boolean): number[] =>
        node.rows.filter((row) => dot(found.direction, problem.x, row * problem.d) <= found.threshold === side)
      const [lows, highs] = [to(true), to(false)]
      const decrease = (node.weight * node.impurity - found.cost) / Math.max(total, 1e-300)
      if (
        lows.length < options.minSamplesLeaf ||
        highs.length < options.minSamplesLeaf ||
        !(decrease > Math.max(options.minImpurityDecrease, 1e-12))
      )
        return settle(leaf, 0)
      nodes.push(nodeOf(problem, lows, node.depth + 1), nodeOf(problem, highs, node.depth + 1))
      return settle(
        {
          ...node,
          rows: [],
          direction: found.direction,
          threshold: found.threshold,
          left: nodes.length - 2,
          right: nodes.length - 1,
        },
        decrease,
      )
    },
    done: (s) => (s.decided >= s.nodes.length ? 'completed' : undefined),
    reason: () => 'every node is decided',
    observe: (s): ObservationOf<ObliqueGrowChannels> => ({ metrics: { ...summary(s.nodes), decrease: s.decrease } }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ObliqueGrowState,
  }
}

/**
 * The tree a grower's state gives: nodes not yet decided count as leaves.
 *
 * @param state - A state of {@link obliqueGrowAlgorithm}.
 * @param info - The task, classes and number of features.
 * @returns The tree.
 * @example
 * ```ts
 * import { obliqueTreeOfState } from 'omai-engine/trees'
 * const node = { rows: [], depth: 0, direction: [], threshold: 0, left: -1, right: -1, value: [3], impurity: 0, weight: 1, samples: 1 }
 * obliqueTreeOfState({ nodes: [node], decided: 1, decrease: 0 }, { task: 'regression', classes: [], nFeatures: 1 }).value // => [[3]]
 * ```
 */
export function obliqueTreeOfState(state: ObliqueGrowState, info: ObliqueInfo): ObliqueTree {
  const n = state.nodes
  return {
    task: info.task,
    classes: [...info.classes],
    nFeatures: info.nFeatures,
    direction: n.map((v) => [...v.direction]),
    threshold: n.map((v) => v.threshold),
    left: n.map((v) => v.left),
    right: n.map((v) => v.right),
    value: n.map((v) => [...v.value]),
    impurity: n.map((v) => v.impurity),
    nSamples: n.map((v) => v.samples),
  }
}

/** The verbs of a fitted oblique tree. */
export interface ObliqueTreeVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  /** The leaf each row reaches. */
  readonly apply: (x: TensorLike) => Int32Array
  /** The nodes each row passes, root to leaf. */
  readonly decisionPath: (x: TensorLike) => number[][]
  /** The signed distance of each row to each internal node's hyperplane, `[m, nodes]` (leaves read 0). */
  readonly margins: (x: TensorLike) => Tensor
  readonly exportText: (features?: readonly string[]) => string
  readonly depth: number
  readonly leaves: number
  readonly nFeaturesIn: number
}

/** The chain of a tree with timing off, for verbs made outside an estimator. */
function chainOfTree(tree: ObliqueTree): (x: TensorLike) => PredictChain<ClassifierAnswers, ObliquePredictChannels> {
  const chain = obliqueChain<ClassifierAnswers>(tree)
  return (x) => chain(x, steps())
}

/** The steps of an oblique tree's prediction: one walk, its tests and leaf, then the answers. */
function obliqueChain<A>(tree: ObliqueTree): Chain<A, ObliquePredictChannels> {
  return (x, step) => {
    const walk = step('walk', () => {
      const m = matrixView(x, 'applyOblique', { nFeatures: tree.nFeatures })
      const offsets = new Int32Array(m.n + 1)
      const node: number[] = []
      const margin: number[] = []
      const goesLeft: boolean[] = []
      const leaves = walkOblique(tree, m, (row, at, distance, left) => {
        offsets[row + 1] = (offsets[row + 1] ?? 0) + 1
        node.push(at)
        margin.push(distance)
        goesLeft.push(left)
      })
      for (let i = 0; i < m.n; i++) offsets[i + 1] = (offsets[i + 1] ?? 0) + (offsets[i] ?? 0)
      return { leaves, offsets, node, margin, goesLeft }
    })
    const predicted = step('predicted', () => {
      const out = predictionsOfLeaves(tree, walk().leaves)
      return fromStorage(out, [out.length], 'float64') as Tensor<'float64'>
    })
    const ints = (values: ArrayLike<number>): Tensor<'int32'> =>
      fromStorage(Int32Array.from(values), [values.length], 'int32') as Tensor<'int32'>
    const answers =
      tree.task === 'classification'
        ? { predicted, proba: step('proba', () => probaOfLeaves(tree, walk().leaves)) }
        : { predicted }
    return {
      answers: answers as unknown as PredictChain<A, ObliquePredictChannels>['answers'],
      channels: {
        'query/leaf': step('query/leaf', () => ints(walk().leaves)),
        'query/path': step('query/path', () => {
          const w = walk()
          return {
            offsets: ints(w.offsets),
            node: ints(w.node),
            margin: fromStorage(Float64Array.from(w.margin), [w.margin.length], 'float64') as Tensor<'float64'>,
            goesLeft: fromStorage(
              Uint8Array.from(w.goesLeft, Number),
              [w.goesLeft.length],
              'bool',
            ) as unknown as Tensor<'bool'>,
          }
        }),
      },
    }
  }
}

/**
 * The verbs of an oblique tree from its arrays.
 *
 * @param tree - The tree.
 * @returns Predictions, probabilities, apply, decision path, margins and text.
 * @example
 * ```ts
 * import { obliqueStump, obliqueTreeVerbs } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(obliqueTreeVerbs(obliqueStump({ direction: [1, 0], threshold: 0, left: 0, right: 1 })).predict([[-1, 0], [1, 0]])) // => [0, 1]
 * ```
 */
export function obliqueTreeVerbs(
  tree: ObliqueTree,
  chain: (x: TensorLike) => PredictChain<ClassifierAnswers, ObliquePredictChannels> = chainOfTree(tree),
): ObliqueTreeVerbs {
  const classifier = tree.task === 'classification'
  return {
    predict: (x) => chain(x).answers.predicted(),
    ...(classifier ? { predictProba: (x: TensorLike) => chain(x).answers.proba(), classes: tree.classes } : {}),
    apply: (x) => chain(x).channels['query/leaf']().data as Int32Array,
    decisionPath: (x) => obliquePath(tree, x),
    margins: (x) => {
      const m = matrixView(x, 'obliqueTree', { nFeatures: tree.nFeatures })
      const nodes = tree.left.length
      const out = new Float64Array(m.n * nodes)
      for (let i = 0; i < m.n; i++) {
        for (let k = 0; k < nodes; k++) {
          if ((tree.left[k] as number) >= 0)
            out[i * nodes + k] = dot(tree.direction[k] as number[], m.data, i * m.d) - (tree.threshold[k] as number)
        }
      }
      return fromStorage(out, [m.n, nodes], 'float64')
    },
    exportText: (features) => exportObliqueText(tree, features),
    depth: obliqueDepth(tree),
    leaves: tree.left.filter((l) => l < 0).length,
    nFeaturesIn: tree.nFeatures,
  }
}

/** The defaults of {@link ObliqueTreeHyper}. */
export const obliqueTreeDefaults: ObliqueTreeHyper = {
  splitter: 'logistic',
  maxDepth: 3,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minImpurityDecrease: 0,
  criterion: 'gini',
  alpha: 1e-3,
  restarts: 4,
  jumps: 5,
  cycles: 20,
}

/** An oblique tree estimator over its answers `A`: nothing is observed until `withObservables` switches it on. */
type ObservableOblique<A> = ObservableEstimator<
  ObliqueTreeHyper,
  ObliqueGrowState,
  ObliqueTree,
  ObliqueTreeVerbs,
  never,
  A,
  ObliqueFitChannels,
  ObliquePredictChannels
>

/** The oblique classification tree's type. */
export type ObliqueClassifierEstimator = ObservableOblique<ClassifierAnswers>

/** The oblique regression tree's type. */
export type ObliqueRegressorEstimator = ObservableOblique<RegressorAnswers>

/** Either oblique tree estimator. */
export type ObliqueTreeEstimator = ObliqueClassifierEstimator | ObliqueRegressorEstimator

function obliqueEstimator<A>(name: string, classifier: boolean, defaults: ObliqueTreeHyper): ObservableOblique<A> {
  const prepared = new WeakMap<LearnData, { data: TreeData; info: ObliqueInfo }>()
  const prepare = (learn: LearnData): { data: TreeData; info: ObliqueInfo } => {
    let p = prepared.get(learn)
    if (p === undefined) {
      const data = treeData(learn, classifier, name)
      if (data.x.data.some(Number.isNaN))
        throw new OmaiError('value', `${name}: oblique trees do not take missing values`)
      p = {
        data,
        info: { task: classifier ? 'classification' : 'regression', classes: data.classes, nFeatures: data.x.d },
      }
      prepared.set(learn, p)
    }
    return p
  }
  return observable<
    ObliqueTreeHyper,
    ObliqueGrowState,
    ObliqueTree,
    ObliqueTreeVerbs,
    never,
    A,
    ObliqueFitChannels,
    ObliquePredictChannels
  >({
    name,
    kind: classifier ? 'classifier' : 'regressor',
    defaults,
    hyperSpace: (h) =>
      dict({
        splitter: choice(['logistic', 'oc1'] as const, { default: h.splitter, label: 'splitter' }),
        maxDepth: int(1, Math.max(12, h.maxDepth), { default: h.maxDepth, label: 'maximum depth' }),
        minSamplesLeaf: int(1, Math.max(50, h.minSamplesLeaf), {
          default: h.minSamplesLeaf,
          label: 'minimum leaf size',
        }),
        criterion: choice(classifier ? (['gini', 'entropy'] as const) : (['squared_error'] as const), {
          default: h.criterion as never,
          label: 'criterion',
        }),
        ...(h.splitter === 'logistic'
          ? { alpha: real(1e-8, 10, { default: h.alpha, log: true, label: 'ridge penalty' }) }
          : {}),
        ...(h.splitter === 'oc1'
          ? {
              restarts: int(0, 50, { default: h.restarts, label: 'random restarts' }),
              jumps: int(0, 50, { default: h.jumps, label: 'random jumps' }),
            }
          : {}),
      }),
    algorithm: (learn, h) => obliqueGrowAlgorithm(prepare(learn).data, h),
    maxSteps: (h) => 2 ** (h.maxDepth + 1),
    params: (state, learn) => obliqueTreeOfState(state, prepare(learn).info),
    channels: { fit: OBLIQUE_FIT, predict: OBLIQUE_PREDICT },
    chain: (tree) => obliqueChain<A>(tree),
    verbs: (tree, _h, chain) =>
      withDefaultScore(
        classifier ? 'classifier' : 'regressor',
        obliqueTreeVerbs(
          tree,
          chain as unknown as (x: TensorLike) => PredictChain<ClassifierAnswers, ObliquePredictChannels>,
        ),
      ),
  })
}

/**
 * An oblique classification tree: every split is a hyperplane over all the features. The `'logistic'` splitter fits a
 * logistic regression at the node (on two groups of classes when there are more than two) and cuts along its direction at
 * the threshold of least impurity; `'oc1'` climbs the impurity of the hyperplane coefficient by coefficient with random
 * restarts and perturbations (Murthy, Kasif and Salzberg 1994). Both also try the best axis-parallel cut. A fit is a
 * session of the grower, one node per step, so `.method(data)` and `.session(data)` exist beside `.fit`.
 *
 * Nothing is logged unless switched on with `withObservables`. A fit can report `solver/leaves`, `solver/depth`,
 * `solver/impurity` and `solver/decrease`; a query `query/path` (the hyperplane tests each row passed, with the signed
 * distance) and `query/leaf`.
 *
 * @param hyper - `splitter`, `maxDepth` (3), leaf and split sizes, `criterion`, `alpha` and OC1's `restarts`, `jumps`, `cycles`.
 * @returns The estimator; a fitted value is an {@link ObliqueTree} with {@link ObliqueTreeVerbs}.
 * @throws OmaiError with code `value` for a non-classification criterion, missing values or no targets.
 * @reference S. K. Murthy, S. Kasif and S. Salzberg, A system for induction of oblique decision trees, JAIR 2 (1994).
 * @index estimator Oblique classification tree: hyperplane splits by logistic fits or OC1 hill climbing.
 * @example
 * ```ts
 * import { obliqueTreeClassifier } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * // The classes lie either side of the diagonal x0 + x1 = 3 and no cut along one axis separates them.
 * const x = [[0, 0], [2, 0], [0, 2], [1, 1.5], [1.5, 1], [3, 3], [4, 1], [1, 4], [3.5, 2], [2, 3.5]]
 * const fitted = obliqueTreeClassifier({ maxDepth: 1 }).fit({ x, y: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] })
 * toFlat(fitted.predict([[0.5, 0.5], [3, 3], [0.5, 3.5]])) // => [0, 1, 1]
 * ```
 */
export function obliqueTreeClassifier(hyper: Partial<ObliqueTreeHyper> = {}): ObliqueClassifierEstimator {
  return obliqueEstimator<ClassifierAnswers>('oblique-tree-classifier', true, { ...obliqueTreeDefaults, ...hyper })
}

/**
 * An oblique regression tree: hyperplane splits that lower the variance of the target, found by a least-squares direction
 * (`'logistic'`, here a linear fit of the target) or by OC1; leaves hold the mean. Else as {@link obliqueTreeClassifier}.
 *
 * @param hyper - As {@link obliqueTreeClassifier}, with `criterion` `'squared_error'`.
 * @returns The estimator.
 * @throws OmaiError with code `value` for a classification criterion, missing values or no targets.
 * @index estimator Oblique regression tree: hyperplane splits by least squares or OC1.
 * @example
 * ```ts
 * import { obliqueTreeRegressor } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [2, 0], [0, 2], [1, 1.5], [1.5, 1], [3, 3], [4, 1], [1, 4], [3.5, 2], [2, 3.5]]
 * const fitted = obliqueTreeRegressor({ maxDepth: 1 }).fit({ x, y: [0, 0, 0, 0, 0, 5, 5, 5, 5, 5] })
 * toFlat(fitted.predict([[0.5, 0.5], [3, 3], [0.5, 3.5]])) // => [0, 5, 5]
 * ```
 */
export function obliqueTreeRegressor(hyper: Partial<ObliqueTreeHyper> = {}): ObliqueRegressorEstimator {
  return obliqueEstimator<RegressorAnswers>('oblique-tree-regressor', false, {
    ...obliqueTreeDefaults,
    criterion: 'squared_error',
    ...hyper,
  })
}
