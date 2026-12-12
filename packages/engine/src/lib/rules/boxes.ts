/**
 * Boxes and literals: the leaves of a fitted classification tree as axis-aligned boxes with their class and cover, and the
 * conversions between a box and the threshold literals of a rule (a finite lower end is a `>` literal, a finite upper
 * end a `<=` literal), which is how a tree's decision regions are drawn as rules and a rule is drawn as a region.
 */

import { OmaiError } from '../base/index.ts'
import { full, toFlat } from '../tensor/index.ts'
import { type FittedTree, isLeaf, nodeRegions } from '../trees/index.ts'
import { argmaxOf, type Literal } from './rule.ts'

/** An axis-aligned box: `lower[j] < x[j] <= upper[j]` for every feature `j` (either end may be infinite). */
export type RuleBox = { readonly lower: number[]; readonly upper: number[] }

/** A leaf of a tree as a box, with the class it predicts (the class value) and the share of the training rows in it. */
export type LeafBox = RuleBox & { readonly label: number; readonly cover: number }

/**
 * The leaves of a fitted classification tree as boxes (`nodeRegions` of the leaves), each with its majority class and the
 * share of the training rows that reach it. The boxes tile the feature space.
 *
 * @param tree - A fitted classification tree with numeric splits.
 * @returns One box per leaf, in node order.
 * @throws OmaiError with code `value` for a regression tree.
 * @concept rule-extraction
 * @example
 * ```ts
 * import { leafBoxes } from 'omai-engine/rules'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const tree = decisionTreeClassifier({ maxDepth: 1 }).fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }).params
 * leafBoxes(tree).map((b) => [b.upper[0], b.label, b.cover]) // => [[1.5, 0, 0.5], [Infinity, 1, 0.5]]
 * ```
 */
export function leafBoxes(tree: FittedTree): LeafBox[] {
  if (tree.task !== 'classification') throw new OmaiError('value', 'leafBoxes: a classification tree is required')
  const total = tree.nSamples[0] || 1
  const out: LeafBox[] = []
  for (const r of nodeRegions(tree)) {
    if (r === undefined || !isLeaf(tree, r.node)) continue
    out.push({
      lower: [...r.lower],
      upper: [...r.upper],
      label: tree.classes[argmaxOf(tree.value[r.node] ?? [])] ?? 0,
      cover: (tree.nSamples[r.node] ?? 0) / total,
    })
  }
  return out
}

/**
 * The threshold literals of a box: a finite lower end is `feature > value`, a finite upper end `feature <= value`.
 *
 * @param box - The box.
 * @returns The literals, lower ends first, by feature.
 * @concept rule-extraction
 * @index function Threshold literals of a box.
 * @example
 * ```ts
 * import { boxLiterals } from 'omai-engine/rules'
 * boxLiterals({ lower: [0.5, -Infinity], upper: [Infinity, 2] }).map((l) => [l.feature, l.op, l.value]) // => [[0, '>', 0.5], [1, '<=', 2]]
 * ```
 */
export function boxLiterals(box: RuleBox): Literal[] {
  const out: Literal[] = []
  box.lower.forEach((value, feature) => {
    if (Number.isFinite(value)) out.push({ feature, op: '>', value })
  })
  box.upper.forEach((value, feature) => {
    if (Number.isFinite(value)) out.push({ feature, op: '<=', value })
  })
  return out
}

/**
 * The box of a conjunction of threshold literals over `d` features: several bounds on one feature are intersected, and
 * equality literals are not boxes (they are refused).
 *
 * @param literals - Literals with the operators `>` and `<=`.
 * @param d - The number of features.
 * @returns The box.
 * @throws OmaiError with code `value` for an equality literal or a feature outside `[0, d)`.
 * @concept rule-extraction
 * @index function Box of a conjunction of threshold literals.
 * @example
 * ```ts
 * import { literalsBox } from 'omai-engine/rules'
 * const box = literalsBox([{ feature: 0, op: '>', value: 1 }, { feature: 0, op: '>', value: 2 }], 2)
 * [box.lower, box.upper] // => [[2, -Infinity], [Infinity, Infinity]]
 * ```
 */
export function literalsBox(literals: readonly Literal[], d: number): RuleBox {
  const lower = Array.from(toFlat(full([d], Number.NEGATIVE_INFINITY)))
  const upper = Array.from(toFlat(full([d], Number.POSITIVE_INFINITY)))
  for (const l of literals) {
    if (l.op === '==' || !(l.feature >= 0 && l.feature < d))
      throw new OmaiError(
        'value',
        `literalsBox: the literal on feature ${l.feature} is not a threshold on one of ${d} features`,
      )
    if (l.op === '>') lower[l.feature] = Math.max(lower[l.feature] ?? Number.NEGATIVE_INFINITY, l.value)
    else upper[l.feature] = Math.min(upper[l.feature] ?? Number.POSITIVE_INFINITY, l.value)
  }
  return { lower, upper }
}
