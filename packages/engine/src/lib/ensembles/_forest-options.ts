/**
 * The option table of the forests, derived from each forest's defaults: the criteria of its task and the words of the
 * options that take one of a list, declared once for the family. Not part of the public API: the forests, the balanced
 * forest and the quantile forest read it.
 */

import { type OptionSpec, optionTable } from '../estimator/options.ts'
import type { Criterion } from '../trees/criteria.ts'
import type { ForestHyper } from './forest.ts'

/** The option table of a forest whose defaults are `defaults`, with the criteria of its task. */
export function forestOptions<H extends ForestHyper>(
  defaults: Partial<H>,
  criteria: readonly Criterion[],
  extra: Partial<OptionSpec<Partial<H>>> = {},
): OptionSpec<Partial<H>> {
  return optionTable<Partial<H>>(defaults, {
    criterion: criteria,
    maxDepth: 'number',
    maxFeatures: 'any',
    maxLeafNodes: 'number',
    maxSamples: 'number',
    splitter: ['random', 'best'],
    balance: 'any',
    missing: ['direction', 'surrogate'],
    maxSurrogates: 'number',
    monotonic: 'any',
    interactions: 'any',
    ...extra,
  } as Partial<OptionSpec<Partial<H>>>)
}
