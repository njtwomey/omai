/**
 * The constraints a tree can be grown under, shared by the trees, the forests and the boosters. A monotonic constraint
 * says that the prediction may not fall (1) or may not rise (-1) as a feature rises: a split on the feature must order
 * its children that way, and the value half way between them bounds everything grown below each (scikit-learn's
 * `monotonic_cst`). An interaction constraint lists groups of features that may be used together on one path from the
 * root (scikit-learn's `interaction_cst`); features in no group form a group of their own.
 */

import { OmaiError } from '../base/index.ts'
import { arange, toFlat } from '../tensor/index.ts'

/** The range a node's value, and every value below it, must lie in: lower and upper end (infinite when free). */
export type LeafBounds = readonly [lower: number, upper: number]

/** The bounds of a root: none. */
export const UNBOUNDED: LeafBounds = [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY]

/**
 * Check monotonic constraints against the data of a fit.
 *
 * @param monotonic - Per feature: 1 (the prediction may not fall as the feature rises), -1 (it may not rise) or 0.
 * @param of - The number of features, the number of classes (0 for regression), the categorical features and the
 *   caller's name (for errors).
 * @returns The constraints, or `undefined` when there is none (not given, or all 0).
 * @throws OmaiError with code `value` for a wrong length or entry, more than two classes, or a constrained categorical
 *   feature.
 * @example
 * ```ts
 * import { monotonicOf } from 'omai-engine/trees'
 * monotonicOf([1, 0], { features: 2, classes: 0, categorical: [], who: 'demo' }) // => [1, 0]
 * monotonicOf([0, 0], { features: 2, classes: 0, categorical: [], who: 'demo' }) // => undefined
 * ```
 */
export function monotonicOf(
  monotonic: readonly number[] | undefined,
  of: {
    readonly features: number
    readonly classes: number
    readonly categorical: readonly number[]
    readonly who: string
  },
): readonly number[] | undefined {
  if (monotonic === undefined) return undefined
  const { who } = of
  if (monotonic.length !== of.features)
    throw new OmaiError(
      'value',
      `${who}: monotonic has ${monotonic.length} entries but the data has ${of.features} features`,
    )
  for (const [j, sign] of monotonic.entries()) {
    if (sign !== -1 && sign !== 0 && sign !== 1)
      throw new OmaiError('value', `${who}: monotonic[${j}] must be -1, 0 or 1, not ${sign}`)
    if (sign !== 0 && of.categorical.includes(j))
      throw new OmaiError('value', `${who}: feature ${j} is categorical, so it has no order to be monotonic in`)
  }
  if (monotonic.every((sign) => sign === 0)) return undefined
  if (of.classes > 2)
    throw new OmaiError('value', `${who}: monotonic constraints need regression or two classes, not ${of.classes}`)
  return monotonic
}

/**
 * The groups of an interaction constraint in full: the given groups, and one more for the features in none of them.
 *
 * @param interactions - Groups of feature indices that may appear together on a path.
 * @param features - The number of features.
 * @param who - The caller's name (for errors).
 * @returns The groups, or `undefined` when none are given.
 * @throws OmaiError with code `value` for an empty list or a feature index out of range.
 * @example
 * ```ts
 * import { interactionGroups } from 'omai-engine/trees'
 * interactionGroups([[0, 1]], 4, 'demo') // => [[0, 1], [2, 3]]
 * ```
 */
export function interactionGroups(
  interactions: readonly (readonly number[])[] | undefined,
  features: number,
  who: string,
): readonly (readonly number[])[] | undefined {
  if (interactions === undefined) return undefined
  if (interactions.length === 0) throw new OmaiError('value', `${who}: interactions lists no group`)
  const listed = new Set<number>()
  for (const group of interactions)
    for (const j of group) {
      if (!Number.isInteger(j) || j < 0 || j >= features)
        throw new OmaiError('value', `${who}: interactions names feature ${j} of ${features}`)
      listed.add(j)
    }
  const rest = toFlat(arange(features)).filter((j) => !listed.has(j))
  return rest.length === 0 ? interactions : [...interactions, rest]
}

/**
 * The features a node may split on: those of any group still open on its path.
 *
 * @param groups - The groups of {@link interactionGroups}.
 * @param open - The indices of the groups that hold every feature split on above the node.
 * @returns The features, ascending.
 * @example
 * ```ts
 * import { allowedFeatures } from 'omai-engine/trees'
 * allowedFeatures([[0, 1], [1, 2], [3]], [0, 1]) // => [0, 1, 2]
 * ```
 */
export function allowedFeatures(groups: readonly (readonly number[])[], open: readonly number[]): number[] {
  return [...new Set(open.flatMap((g) => groups[g] ?? []))].sort((a, b) => a - b)
}

/**
 * The groups still open below a split: those that were open above it and hold its feature.
 *
 * @param groups - The groups of {@link interactionGroups}.
 * @param open - The groups open at the node that splits.
 * @param feature - The feature it splits on.
 * @returns The groups open at its children.
 * @example
 * ```ts
 * import { openGroups } from 'omai-engine/trees'
 * openGroups([[0, 1], [1, 2], [3]], [0, 1, 2], 2) // => [1]
 * ```
 */
export function openGroups(groups: readonly (readonly number[])[], open: readonly number[], feature: number): number[] {
  return open.filter((g) => groups[g]?.includes(feature) === true)
}

/**
 * A value brought into its bounds.
 *
 * @param value - The value.
 * @param bounds - The bounds.
 * @returns The value, or the end of the bounds it passed.
 * @example
 * ```ts
 * import { boundedValue } from 'omai-engine/trees'
 * boundedValue(3, [0, 2]) // => 2
 * ```
 */
export function boundedValue(value: number, bounds: LeafBounds): number {
  return Math.min(Math.max(value, bounds[0]), bounds[1])
}

/**
 * The bounds of the two children of a split. On a constrained feature the value half way between the children's values
 * is the upper bound of the one that must be lower and the lower bound of the other; on a free feature both keep the
 * parent's.
 *
 * @param bounds - The parent's bounds.
 * @param sign - The split feature's constraint (-1, 0 or 1).
 * @param left - The left child's value (rows at or below the threshold).
 * @param right - The right child's value.
 * @returns The bounds of the left and of the right child.
 * @example
 * ```ts
 * import { childBounds, UNBOUNDED } from 'omai-engine/trees'
 * childBounds(UNBOUNDED, 1, 2, 4) // => { left: [-Infinity, 3], right: [3, Infinity] }
 * ```
 */
export function childBounds(
  bounds: LeafBounds,
  sign: number,
  left: number,
  right: number,
): { readonly left: LeafBounds; readonly right: LeafBounds } {
  if (sign === 0) return { left: bounds, right: bounds }
  const middle = boundedValue((left + right) / 2, bounds)
  const below: LeafBounds = [bounds[0], middle]
  const above: LeafBounds = [middle, bounds[1]]
  return sign > 0 ? { left: below, right: above } : { left: above, right: below }
}

/**
 * The node values of a tree made monotonic: from the root down, each value is brought into the bounds its ancestors set
 * ({@link childBounds}). Applied to values the splits were chosen on it changes nothing; applied to leaf values that were
 * estimated again afterwards (a booster's line search) it restores the order the constraint asks for.
 *
 * @param tree - The tree's children and split features (`left[i] = -1` at a leaf), parents before children.
 * @param values - The value of every node, leaves and internal nodes alike.
 * @param monotonic - Per feature: 1, -1 or 0.
 * @returns The values within their bounds, one per node.
 * @concept decision-trees
 * @index function Bring a tree's node values into monotonic order.
 * @example
 * ```ts
 * import { monotoneValues } from 'omai-engine/trees'
 * const stump = { feature: [0, -2, -2], left: [1, -1, -1], right: [2, -1, -1] }
 * monotoneValues(stump, [0, 3, 1], [1]) // => [0, 2, 2]
 * ```
 */
export function monotoneValues(
  tree: { readonly feature: readonly number[]; readonly left: readonly number[]; readonly right: readonly number[] },
  values: readonly number[],
  monotonic: readonly number[],
): number[] {
  const bounds: LeafBounds[] = values.map(() => UNBOUNDED)
  const out = values.slice()
  for (let node = 0; node < values.length; node++) {
    const own = bounds[node] ?? UNBOUNDED
    out[node] = boundedValue(values[node] ?? 0, own)
    const l = tree.left[node] ?? -1
    const r = tree.right[node] ?? -1
    if (l < 0 || r < 0) continue
    const sign = monotonic[tree.feature[node] ?? 0] ?? 0
    const children = childBounds(own, sign, boundedValue(values[l] ?? 0, own), boundedValue(values[r] ?? 0, own))
    bounds[l] = children.left
    bounds[r] = children.right
  }
  return out
}
