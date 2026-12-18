/**
 * The functional ANOVA of a full grid of results: a table of a loss over every combination of a few hyperparameter values
 * splits exactly into its mean, a main effect for each axis, an interaction for each pair of axes and what is left, and
 * the variance of the table splits the same way, so the share of each term is how much of the variation of the loss that
 * parameter (or pair) explains. It is the grid case of the importance `fanovaImportance` estimates from a surrogate.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  all,
  asFloat,
  asTensor,
  isfinite,
  item,
  mean,
  reshape,
  square,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
} from '../tensor/index.ts'

/** The main effect of one axis of a table. */
export interface TableMainEffect {
  /** The axis of the table. */
  readonly axis: number
  /** Its name: the one given for it, else `axis0`, `axis1`, and so on. */
  readonly name: string
  /** The mean of the table over every other axis, `[size of the axis]`: the curve a one-parameter plot shows. */
  readonly marginal: Tensor
  /** The variance of the marginal over the axis (the variance the axis explains alone). */
  readonly variance: number
  /** That variance as a share of the variance of the table (0 for a constant table). */
  readonly fraction: number
}

/** The interaction of a pair of axes of a table. */
export interface TablePairEffect {
  /** The two axes, the lower first. */
  readonly axes: readonly [number, number]
  /** Their names. */
  readonly names: readonly [string, string]
  /** The interaction itself, `[size of the first, size of the second]`: the mean over the other axes less the two marginals and plus the mean. */
  readonly effect: Tensor
  /** The variance of the interaction. */
  readonly variance: number
  /** That variance as a share of the variance of the table. */
  readonly fraction: number
}

/** The functional ANOVA of a table. */
export interface TableAnova {
  /** The mean of the table. */
  readonly mean: number
  /** The variance of the table over its cells (uniform on the grid). */
  readonly variance: number
  /** The main effect of each axis, in axis order. */
  readonly main: readonly TableMainEffect[]
  /** The interaction of each pair of axes, in order of the lower axis then the higher (none for one axis). */
  readonly pairs: readonly TablePairEffect[]
  /** The share of the variance in interactions of three or more axes: what the main effects and pairs leave. */
  readonly higher: number
}

/** Options of {@link fanovaTable}. */
export interface FanovaTableOptions {
  /** The name of each axis (default `axis0`, `axis1`, ...). */
  readonly axes?: readonly string[]
}

/**
 * The exact functional ANOVA of a table f[i1, ..., id] on a full grid under the uniform measure on its cells (Hutter, Hoos
 * and Leyton-Brown 2014, the grid case, where the integrals are sums). With f0 the mean, the main effect of axis a is the
 * mean over the other axes less f0, the interaction of axes a and b is the mean over the rest less both main effects and f0,
 * and these terms are uncorrelated, so the variance of the table is the sum of theirs and of the higher-order remainder. The
 * share of each is its importance. For a table of cross-validated error on a grid of two hyperparameters it says how much of
 * the variation of the error one parameter explains alone and how much needs both.
 *
 * @param table - A table of values over a full grid, any number of axes from one.
 * @param options - Names of the axes.
 * @returns The mean, the variance, the main effects with their marginals, the pairs with their interactions and the
 *   remainder.
 * @throws OmaiError with code `shape` for an empty table or names of the wrong number, and `value` for entries that are not finite.
 * @concept hyperparameter-importance
 * @reference Hutter, Hoos and Leyton-Brown (2014), An efficient approach for assessing hyperparameter importance.
 * @index function Exact functional ANOVA of a table over a grid: main effects, pair interactions and shares.
 * @example
 * ```ts
 * import { fanovaTable } from 'omai-engine/tune'
 * const result = fanovaTable([[0, 1], [2, 7]])
 * result.variance // => 7.25
 * result.main.map((m) => m.fraction) // => [0.551724, 0.310345]
 * result.pairs[0]?.fraction // => 0.137931
 * ```
 */
export function fanovaTable(table: TensorLike, options: FanovaTableOptions = {}): TableAnova {
  const f = asFloat(asTensor(table)) as Tensor
  const d = f.shape.length
  if (d < 1 || f.shape.some((s) => s < 1))
    throw new OmaiError('shape', 'fanovaTable: the table needs at least one axis and no empty axis')
  if (item(all(isfinite(f))) === 0) throw new OmaiError('value', 'fanovaTable: every entry must be finite')
  const names = options.axes ?? f.shape.map((_, a) => `axis${a}`)
  if (names.length !== d) throw new OmaiError('shape', `fanovaTable: ${d} axis names are needed, got ${names.length}`)
  const f0 = item(mean(f)) as number
  const variance = item(mean(square(sub(f, f0)))) as number
  const share = (v: number): number => (variance > 0 ? v / variance : 0)
  const axesOf = (keep: readonly number[]): number[] => f.shape.map((_, a) => a).filter((a) => !keep.includes(a))
  const over = (keep: readonly number[]): Value => (keep.length === d ? f : mean(f, axesOf(keep)))
  const marginals = f.shape.map((_, a) => over([a]) as Tensor)
  const main = marginals.map((marginal, a) => {
    const v = item(mean(square(sub(marginal, f0)))) as number
    return { axis: a, name: names[a] as string, marginal, variance: v, fraction: share(v) }
  })
  const pairs: TablePairEffect[] = []
  for (let a = 0; a < d; a++)
    for (let b = a + 1; b < d; b++) {
      const joint = over([a, b])
      const both = add(
        sub(joint, add(reshape(marginals[a] as Tensor, [-1, 1]), reshape(marginals[b] as Tensor, [1, -1]))),
        f0,
      ) as Tensor
      const v = item(mean(square(both))) as number
      pairs.push({
        axes: [a, b],
        names: [names[a] as string, names[b] as string],
        effect: both,
        variance: v,
        fraction: share(v),
      })
    }
  const explained = main.reduce((s, m) => s + m.variance, 0) + pairs.reduce((s, p) => s + p.variance, 0)
  return { mean: f0, variance, main, pairs, higher: variance > 0 ? Math.max(0, (variance - explained) / variance) : 0 }
}
