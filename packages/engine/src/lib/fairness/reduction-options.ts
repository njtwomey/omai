/**
 * The slot of the fairness reductions that varies as an option table: the moment constrained, either demographic
 * parity, equalised odds, or one half of it (true-positive or false-positive rate parity). The table is one `union`
 * space for controls, grids and tuners, and builds the constraint name from a configuration. Beside it, the options of
 * the exponentiated-gradient reduction as a space, with the constraint as its slot.
 */

import { type DictSpace, dict, int, type Option, type OptionTable, optionTable, real } from '../space/index.ts'
import type { ReductionConstraint } from './in-processing.ts'

/** What a constraint equalises, for validity rules and selectors. */
export interface ReductionConstraintProperties {
  /** Whether it conditions on the true label (so it needs labels) or only on the decision. */
  readonly conditionsOnLabel: boolean
}

function constraint(
  description: string,
  name: ReductionConstraint,
  conditionsOnLabel: boolean,
): Option<ReductionConstraint, ReductionConstraintProperties> {
  return { description, properties: { conditionsOnLabel }, space: dict({}), make: () => name }
}

/**
 * The constraints of the reductions as one slot: `demographicParity` (equal rate of positive decisions across groups),
 * `equalisedOdds` (equal true- and false-positive rates), `truePositiveRateParity` (equal opportunity) and
 * `falsePositiveRateParity`.
 *
 * @concept algorithmic-fairness
 * @example
 * ```ts
 * import { reductionConstraints } from 'omai-engine/fairness'
 * reductionConstraints.make({ kind: 'equalisedOdds' }) // => 'equalisedOdds'
 * ```
 */
export const reductionConstraints: OptionTable<ReductionConstraint, ReductionConstraintProperties> = optionTable(
  {
    demographicParity: constraint('equal rate of positive decisions across groups', 'demographicParity', false),
    equalisedOdds: constraint('equal true-positive and false-positive rates across groups', 'equalisedOdds', true),
    truePositiveRateParity: constraint(
      'equal true-positive rate across groups (equal opportunity)',
      'truePositiveRateParity',
      true,
    ),
    falsePositiveRateParity: constraint('equal false-positive rate across groups', 'falsePositiveRateParity', true),
  },
  {
    default: 'demographicParity',
    label: 'constraint',
    description: 'The moment the classifier is constrained to equalise.',
  },
)

/**
 * The options of the exponentiated-gradient reduction (`exponentiatedGradientAlgorithm` and
 * `exponentiatedGradientReduction`) as a space, with fairlearn's defaults, for controls, grids and tuners: the
 * constraint (a configuration of {@link reductionConstraints}: pass `reductionConstraints.make(value)` to the
 * algorithm), fairlearn's `eps`, the violation allowed, the iteration cap and the step size. The duality-gap tolerance
 * `nu` defaults to a value of the data and is left to the call.
 *
 * @concept algorithmic-fairness
 * @index table The options of the exponentiated-gradient reduction as a space.
 * @example
 * ```ts
 * import { exponentiatedGradientKnobs } from 'omai-engine/fairness'
 * import { defaults } from 'omai-engine/space'
 * defaults(exponentiatedGradientKnobs) // => { constraint: { kind: 'demographicParity' }, epsilon: 0.01, differenceBound: 0.01, iterations: 50, eta: 2 }
 * ```
 */
export const exponentiatedGradientKnobs: DictSpace = dict({
  constraint: reductionConstraints.space,
  epsilon: real(0.001, 1, { default: 0.01, log: true, label: 'epsilon (the multipliers are bounded by 1 / epsilon)' }),
  differenceBound: real(0, 0.5, { default: 0.01, label: 'violation allowed' }),
  iterations: int(1, 1000, { default: 50, log: true, label: 'rounds at most' }),
  eta: real(0.1, 100, { default: 2, log: true, label: 'step size times the bound' }),
})
