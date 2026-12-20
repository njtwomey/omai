/**
 * The controls of an example, made from the option table of the estimator it runs: `optionsOf` picks a few dimensions
 * of the estimator's `hyperSpace` (with their ranges, labels, descriptions and defaults), and `valuesOf` fills in the
 * defaults of the ones a reader has not set. Nothing about a hyperparameter is declared twice.
 */

import { complete, type DictSpace, dict, type Space, type SpaceValue } from 'omai-engine/space'
import type { Values } from './contract.ts'

/** A space with its default replaced (the dimensions that have one), for a round starting value. */
function withDefault(space: Space, value: SpaceValue): Space {
  return { ...space, default: value } as Space
}

/** A space without a condition on a sibling that was not picked (it would never hold). */
function unconditioned(space: Space, keys: readonly string[]): Space {
  if (space.when === undefined || keys.includes(space.when.key)) return space
  const { when: _, ...rest } = space
  return rest as Space
}

/**
 * The controls of an example: the dimensions `keys` of an estimator's option table, in that order.
 *
 * @param space - The estimator's option table (`estimator.hyperSpace`), a dict space.
 * @param keys - The hyperparameters to offer, few: free numbers with round defaults.
 * @param start - Round defaults where the example starts somewhere other than the estimator.
 * @returns A dict space of those dimensions, for `SpaceControls` on the site and `valuesOf` in the example.
 */
export function optionsOf(space: Space | undefined, keys: readonly string[], start: Values = {}): DictSpace {
  if (space === undefined || space.kind !== 'dict') throw new Error('optionsOf: the estimator has no option table')
  const picked: Record<string, Space> = {}
  for (const k of keys) {
    const s = space.spaces[k]
    if (s === undefined) throw new Error(`optionsOf: the option table has no "${k}"`)
    const given = start[k]
    picked[k] = unconditioned(given === undefined ? s : withDefault(s, given), keys)
  }
  return dict(picked)
}

/**
 * The values to run with: those given, and the defaults of the options for the rest.
 *
 * @param options - The example's `options`.
 * @param values - What the reader chose (none for the still).
 * @returns Every active option's value.
 */
export function valuesOf(options: DictSpace, values: Values = {}): Values {
  return complete(options, values) as Values
}
