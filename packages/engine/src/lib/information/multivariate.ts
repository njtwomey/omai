/**
 * Information among several variables, from a table of their joint distribution (one axis per variable) or from samples
 * counted into one: the total correlation (multi-information) that measures how far the variables are from independent,
 * the dual total correlation (binding information) that measures the part of the joint entropy shared between them,
 * their difference the O-information of Rosas and others (redundancy against synergy), and the variation of
 * information between two variables, a metric on their partitions.
 */

import { OmaiError, range } from '../base/index.ts'
import {
  add,
  asTensor,
  bincount,
  cast,
  div,
  greater,
  mul,
  reshape,
  sub,
  sum,
  type TensorLike,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { float, inBase, type Labels, labelCodes } from './_shared.ts'
import { jointEntropy, type TableOptions } from './discrete.ts'

/** Options of {@link variationOfInformation}. */
export interface VariationOptions extends TableOptions {
  /** Divide by the joint entropy H(X, Y), which gives a metric in [0, 1] that does not depend on the base (default false). */
  readonly normalised?: boolean
}

/** A table with one axis per variable, as a float value. */
function variables(joint: TensorLike, name: string, count?: number): Value {
  const p = float(joint)
  if (p.shape.length < 2 || (count !== undefined && p.shape.length !== count)) {
    const wanted = count === undefined ? 'at least two axes' : `${count} axes`
    throw new OmaiError(
      'shape',
      `${name}: expected a joint table with ${wanted}, one per variable, got shape [${p.shape.join(', ')}]`,
    )
  }
  return p
}

/** The entropy in nats of the table with the given axes summed out. */
function without(p: Value, axes: readonly number[]): Value {
  return jointEntropy(sum(p, axes))
}

/** The axes other than the one. */
function others(rank: number, axis: number): number[] {
  return range(rank).filter((i) => i !== axis)
}

/** The sum of the marginal entropies less the joint entropy, in nats. */
function totalNats(p: Value): Value {
  const rank = p.shape.length
  let total = mul(jointEntropy(p), -1)
  for (let i = 0; i < rank; i++) total = add(total, without(p, others(rank, i)))
  return total
}

/** The joint entropy less the entropy of each variable given the others, in nats. */
function dualNats(p: Value): Value {
  const rank = p.shape.length
  let total = mul(jointEntropy(p), 1 - rank)
  for (let i = 0; i < rank; i++) total = add(total, without(p, [i]))
  return total
}

/**
 * Count samples of several variables into a joint table with one axis per variable, which the functions of this file and
 * the partial information decomposition take. The values of each variable are numbered in order of first appearance, so
 * the axes of the table are in that order.
 *
 * @param columns - One array of discrete observations (numbers or strings) per variable, all of the same length.
 * @returns The table of counts, of shape one entry per distinct value of each variable.
 * @throws OmaiError with code `shape` for no variables or columns of different lengths, `value` for no samples.
 * @concept contingency-table
 * @index function Count paired discrete samples into a joint table.
 * @example
 * ```ts
 * import { countTable } from 'omai-engine/information'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(countTable([0, 0, 1, 1, 1], ['a', 'b', 'b', 'b', 'a'])) // => [[1, 1], [1, 2]]
 * ```
 */
export function countTable(...columns: readonly Labels[]): Value {
  if (columns.length === 0) throw new OmaiError('shape', 'countTable: needs at least one variable')
  const coded = columns.map((c) => labelCodes(c, 'countTable'))
  const n = coded[0]?.codes.length ?? 0
  if (coded.some((c) => c.codes.length !== n))
    throw new OmaiError('shape', 'countTable: the variables differ in length')
  const shape = coded.map((c) => c.m)
  // The row-major cell of each sample, then how many samples fall in each cell.
  const cell = coded.reduce<Value>((so, c) => add(mul(so, c.m), asTensor(c.codes)), zeros([n]))
  return reshape(
    cast(
      bincount(
        cast(cell, 'int32'),
        shape.reduce((a, b) => a * b, 1),
      ),
      'float64',
    ),
    shape,
  )
}

/**
 * The total correlation (multi-information, Watanabe 1960) of the variables of a joint table: the sum of their marginal
 * entropies less the joint entropy, which is the Kullback-Leibler divergence of the joint from the product of its
 * marginals. It is zero exactly when the variables are independent, and for two variables it is the mutual information.
 *
 * @param joint - A table of probabilities or counts with one axis per variable (two or more).
 * @param options - The logarithm base (default e).
 * @returns The total correlation, at least zero.
 * @throws OmaiError with code `shape` for fewer than two axes.
 * @concept total-correlation
 * @index function Total correlation (multi-information) of a joint table.
 * @example
 * ```ts
 * import { totalCorrelation } from 'omai-engine/information'
 * import { item } from 'omai-engine/tensor'
 * // Three copies of one fair bit: each says what the other two say, and the total is two bits.
 * item(totalCorrelation([[[0.5, 0], [0, 0]], [[0, 0], [0, 0.5]]], { base: 2 })) // => 2
 * ```
 */
export function totalCorrelation(joint: TensorLike, options: TableOptions = {}): Value {
  return inBase(totalNats(variables(joint, 'totalCorrelation')), options.base)
}

/**
 * The dual total correlation (binding information, Han 1978) of the variables of a joint table: the joint entropy less
 * the entropy each variable keeps given all the others, which is the part of the joint entropy that is shared between at
 * least two of them. Zero exactly when the variables are independent; for two variables it is the mutual information.
 *
 * @param joint - A table of probabilities or counts with one axis per variable (two or more).
 * @param options - The logarithm base (default e).
 * @returns The dual total correlation, at least zero.
 * @throws OmaiError with code `shape` for fewer than two axes.
 * @concept total-correlation
 * @index function Dual total correlation (binding information) of a joint table.
 * @example
 * ```ts
 * import { dualTotalCorrelation } from 'omai-engine/information'
 * import { item } from 'omai-engine/tensor'
 * // Three copies of one fair bit share that bit once, not twice: one bit, where the total correlation is two.
 * item(dualTotalCorrelation([[[0.5, 0], [0, 0]], [[0, 0], [0, 0.5]]], { base: 2 })) // => 1
 * ```
 */
export function dualTotalCorrelation(joint: TensorLike, options: TableOptions = {}): Value {
  return inBase(dualNats(variables(joint, 'dualTotalCorrelation')), options.base)
}

/**
 * The O-information of Rosas and others (2019), the total correlation less the dual total correlation (the enigmatic
 * information of James, Ellison and Crutchfield). Positive when the dependence among the variables is mostly
 * redundancy (the same thing known several times, as three copies of a bit), negative when it is mostly synergy (what is
 * known only from several together, as the parity of two bits); it is zero for two variables.
 *
 * @param joint - A table of probabilities or counts with one axis per variable (two or more).
 * @param options - The logarithm base (default e).
 * @returns The O-information, of either sign.
 * @throws OmaiError with code `shape` for fewer than two axes.
 * @concept total-correlation
 * @index function O-information: redundancy against synergy among several variables.
 * @example
 * ```ts
 * import { oInformation } from 'omai-engine/information'
 * import { item } from 'omai-engine/tensor'
 * // The third bit is the parity of the first two: pure synergy, one bit.
 * item(oInformation([[[0.25, 0], [0, 0.25]], [[0, 0.25], [0.25, 0]]], { base: 2 })) // => -1
 * ```
 */
export function oInformation(joint: TensorLike, options: TableOptions = {}): Value {
  const p = variables(joint, 'oInformation')
  return inBase(sub(totalNats(p), dualNats(p)), options.base)
}

/**
 * The variation of information of Meila (2003) between two variables, H(X | Y) + H(Y | X) = 2 H(X, Y) - H(X) - H(Y):
 * zero when each determines the other, and a metric on partitions, so it compares two clusterings of the same items
 * (give it the table of counts of items by the pair of cluster labels). With `normalised` it is divided by H(X, Y), which
 * gives a metric between 0 and 1 (Kraskov and others 2005) and does not depend on the base.
 *
 * @param joint - A two-way table of probabilities or counts.
 * @param options - The logarithm base (default e) and whether to normalise.
 * @returns The variation of information, at least zero.
 * @throws OmaiError with code `shape` unless the table has two axes.
 * @concept mutual-information
 * @index function Variation of information between two variables or clusterings.
 * @example
 * ```ts
 * import { variationOfInformation } from 'omai-engine/information'
 * import { item } from 'omai-engine/tensor'
 * // Two clusterings that agree on the items but split the second group differently.
 * item(variationOfInformation([[2, 0, 0], [0, 1, 1]], { base: 2 })) // => 0.5
 * ```
 */
export function variationOfInformation(joint: TensorLike, options: VariationOptions = {}): Value {
  const p = variables(joint, 'variationOfInformation', 2)
  const both = jointEntropy(p)
  const vi = sub(sub(mul(both, 2), jointEntropy(sum(p, 1))), jointEntropy(sum(p, 0)))
  if (options.normalised === true) return div(vi, where(greater(both, 0), both, 1))
  return inBase(vi, options.base)
}
