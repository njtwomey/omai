/**
 * Rules from a threshold unit with binary inputs (Fu 1994, the SUBSET algorithm): `subsetRules` finds the minimal sets of
 * input literals that guarantee the unit fires whatever the other inputs are, and `substituteRules` composes layers, a
 * rule over hidden units becoming rules over the inputs by replacing each hidden unit with the rules that make it fire.
 * Literals are equalities on binary features (`x_j == 1`, or `x_j == 0` when negations are allowed), the rule kind of
 * this domain. The enumeration is exponential in the number of literals, so it is bounded by `maxLiterals`.
 */

import { OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import type { Literal } from './rule.ts'

/** Options of {@link subsetRules}. */
export type SubsetRulesOptions = {
  /** The most literals in a rule (default 4). */
  readonly maxLiterals?: number
  /** Allow `x_j == 0` literals, which help against a negative weight (default false). */
  readonly negations?: boolean
}

/**
 * The inclusion-minimal sets of literals that guarantee a threshold unit fires, whatever the free inputs: the unit
 * fires when `sum_j w_j x_j + b > 0` over binary inputs, a free input takes the worst value (`min(0, w_j)`), a positive
 * weight needs `x_j == 1` to count and a negative weight is lifted by `x_j == 0` when negations are allowed. An empty set
 * means the unit fires on every input.
 *
 * @param weights - The unit's weights `[d]`.
 * @param bias - The unit's bias.
 * @param options - `maxLiterals` (4) and `negations` (false).
 * @returns The rules, each a list of equality literals ordered by feature; fewer literals first.
 * @throws OmaiError with code `value` for a weight that is not finite.
 * @concept rule-extraction
 * @index function Minimal literal sets that guarantee a threshold unit fires (SUBSET).
 * @example
 * ```ts
 * import { subsetRules } from 'omai-engine/rules'
 * // The unit fires when 3 x0 + 2 x1 - 2 x2 - 1.5 > 0: x0 and x1 together do it whatever x2 is.
 * subsetRules([3, 2, -2], -1.5).map((r) => r.map((l) => [l.feature, l.value])) // => [[[0, 1], [1, 1]]]
 * ```
 */
export function subsetRules(weights: TensorLike, bias: number, options: SubsetRulesOptions = {}): Literal[][] {
  const w = Array.from(toFlat(asTensor(weights)))
  if (w.some((v) => !Number.isFinite(v)) || !Number.isFinite(bias))
    throw new OmaiError('value', 'subsetRules: the weights and the bias must be finite')
  const maxLiterals = options.maxLiterals ?? 4
  // With every input free the sum is at its worst: the negative weights count in full.
  const worst = bias + w.reduce((s, v) => s + Math.min(0, v), 0)
  if (worst > 0) return [[]]
  const need = -worst
  const items = w
    .flatMap((v, feature) =>
      v > 0
        ? [{ feature, value: 1, gain: v }]
        : v < 0 && options.negations === true
          ? [{ feature, value: 0, gain: -v }]
          : [],
    )
    .sort((a, b) => b.gain - a.gain || a.feature - b.feature)
  const found: (typeof items)[] = []
  const chosen: typeof items = []
  const walk = (from: number, sum: number): void => {
    if (sum > need + 1e-12) {
      // The smallest gain is the first to remove, so the set is minimal when that leaves too little.
      const smallest = Math.min(...chosen.map((c) => c.gain))
      if (sum - smallest <= need + 1e-12) found.push([...chosen])
      return
    }
    if (chosen.length >= maxLiterals) return
    // Even the largest gains still to come cannot reach the need.
    let reach = sum
    for (let j = from; j < items.length && j < from + maxLiterals - chosen.length; j++) reach += items[j]?.gain ?? 0
    if (reach <= need + 1e-12) return
    for (let j = from; j < items.length; j++) {
      const item = items[j]
      if (item === undefined) continue
      chosen.push(item)
      walk(j + 1, sum + item.gain)
      chosen.pop()
    }
  }
  walk(0, 0)
  return found
    .map((set) =>
      set.map((c): Literal => ({ feature: c.feature, op: '==', value: c.value })).sort((a, b) => a.feature - b.feature),
    )
    .sort(
      (a, b) =>
        a.length - b.length ||
        a
          .map((l) => l.feature)
          .join()
          .localeCompare(b.map((l) => l.feature).join()),
    )
}

/** The conjunction of two sets of equality literals, or undefined when they contradict each other. */
function conjoin(a: readonly Literal[], b: readonly Literal[]): Literal[] | undefined {
  const byFeature = new Map<number, number>()
  for (const l of [...a, ...b]) {
    const seen = byFeature.get(l.feature)
    if (seen !== undefined && seen !== l.value) return undefined
    byFeature.set(l.feature, l.value)
  }
  return [...byFeature.entries()]
    .sort((x, y) => x[0] - y[0])
    .map(([feature, value]): Literal => ({ feature, op: '==', value }))
}

/**
 * Compose two layers of rules: a rule over hidden units (`x_k == 1`: unit `k` fires) becomes rules over the inputs by
 * replacing each hidden unit with each of the rules that make it fire (the `subsetRules` of that unit), taking every
 * combination, dropping combinations that contradict themselves and rules that another rule already implies. A hidden
 * literal of the form `unit == 0` cannot be composed: rules that guarantee a unit fires say nothing of when it does not.
 *
 * @param rules - Rules over hidden units, each a conjunction of `feature == 1` literals (the feature is the unit's index).
 * @param unitRules - For each hidden unit, the rules over the inputs that make it fire.
 * @returns The rules over the inputs, fewer literals first.
 * @throws OmaiError with code `value` for a hidden literal other than `== 1` or a unit with no rules entry.
 * @concept rule-extraction
 * @index function Compose two layers of rules.
 * @example
 * ```ts
 * import { substituteRules } from 'omai-engine/rules'
 * const unit0 = [[{ feature: 0, op: '==', value: 1 }]] as const
 * const unit1 = [[{ feature: 1, op: '==', value: 1 }], [{ feature: 2, op: '==', value: 1 }]] as const
 * // Output fires when hidden 0 and hidden 1 fire: x0 with x1, or x0 with x2.
 * substituteRules([[{ feature: 0, op: '==', value: 1 }, { feature: 1, op: '==', value: 1 }]], [unit0, unit1]).map((r) => r.map((l) => l.feature)) // => [[0, 1], [0, 2]]
 * ```
 */
export function substituteRules(
  rules: readonly (readonly Literal[])[],
  unitRules: readonly (readonly (readonly Literal[])[])[],
): Literal[][] {
  const out: Literal[][] = []
  for (const rule of rules) {
    let partial: Literal[][] = [[]]
    for (const literal of rule) {
      if (literal.op !== '==' || literal.value !== 1)
        throw new OmaiError('value', 'substituteRules: only literals that a hidden unit fires can be composed')
      const options = unitRules[literal.feature]
      if (options === undefined)
        throw new OmaiError('value', `substituteRules: no rules for hidden unit ${literal.feature}`)
      partial = partial.flatMap((p) =>
        options.flatMap((o) => {
          const joined = conjoin(p, o)
          return joined === undefined ? [] : [joined]
        }),
      )
    }
    out.push(...partial)
  }
  const implied = (small: readonly Literal[], big: readonly Literal[]): boolean =>
    small.every((s) => big.some((b) => b.feature === s.feature && b.value === s.value))
  const unique = out.filter(
    (r, i) =>
      !out.some((o, j) => j !== i && implied(o, r) && (o.length < r.length || (o.length === r.length && j < i))),
  )
  return unique.sort((a, b) => a.length - b.length)
}
