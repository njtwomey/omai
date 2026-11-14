/**
 * The targets of the variational suite as one list, with the lookup by name and by difficulty: `viTargets` (every target, in
 * the order of the difficulties), `viTarget(name)` and `viTargetsOf(difficulty)`. Each difficulty is one file under `targets/`
 * that ends with its own array; nothing here is exported one by one. The list is the only place the files are put together.
 */

import { OmaiError } from '../../../base/index.ts'
import { conjugateTargets } from './targets/conjugate.ts'
import { constrainedTargets } from './targets/constrained.ts'
import { correlatedTargets } from './targets/correlated.ts'
import { discreteLatentTargets } from './targets/discrete-latent.ts'
import { funnelTargets } from './targets/funnel.ts'
import { heavyTailTargets } from './targets/heavy-tails.ts'
import { hierarchicalTargets } from './targets/hierarchical.ts'
import { highDimensionalTargets } from './targets/high-dimensional.ts'
import { identifiabilityTargets } from './targets/identifiability.ts'
import { multimodalTargets } from './targets/multimodal.ts'
import { nonConjugateTargets } from './targets/non-conjugate.ts'
import { nonparametricTargets } from './targets/nonparametric.ts'
import { subsampledTargets } from './targets/subsampled.ts'
import type { ViDifficulty, ViTarget } from './vi-target-types.ts'
import { viDifficulties } from './vi-target-types.ts'

const all: readonly ViTarget[] = [
  ...conjugateTargets,
  ...correlatedTargets,
  ...funnelTargets,
  ...heavyTailTargets,
  ...multimodalTargets,
  ...discreteLatentTargets,
  ...nonConjugateTargets,
  ...constrainedTargets,
  ...highDimensionalTargets,
  ...subsampledTargets,
  ...hierarchicalTargets,
  ...nonparametricTargets,
  ...identifiabilityTargets,
]

/**
 * Every target of the suite, in the order of the difficulties.
 *
 * @concept variational-inference
 * @index table The VI suite's targets: posteriors with a reference answer, a difficulty and declared differences.
 * @example
 * ```ts
 * import { viTargets } from 'omai-engine/probprog/variational'
 * viTargets.every((t) => t.reference.source.length > 0) // => true
 * ```
 */
export const viTargets: readonly ViTarget[] = [...all].sort(
  (a, b) => viDifficulties.indexOf(a.difficulty) - viDifficulties.indexOf(b.difficulty),
)

/**
 * One target by name.
 *
 * @param name - The target's name.
 * @returns The target.
 * @throws OmaiError with code `value` listing the names that exist.
 * @example
 * ```ts
 * import { viTarget } from 'omai-engine/probprog/variational'
 * viTarget('normal-normal-mean').difficulty // => 'conjugate'
 * ```
 */
export function viTarget(name: string): ViTarget {
  const t = viTargets.find((x) => x.name === name)
  if (t === undefined)
    throw new OmaiError('value', `no target called '${name}' (known: ${viTargets.map((x) => x.name).join(', ')})`)
  return t
}

/**
 * The targets of one difficulty.
 *
 * @param difficulty - The difficulty.
 * @returns The targets, in order.
 * @example
 * ```ts
 * import { viTargetsOf } from 'omai-engine/probprog/variational'
 * viTargetsOf('conjugate').map((t) => t.name).includes('normal-normal-mean') // => true
 * ```
 */
export function viTargetsOf(difficulty: ViDifficulty): readonly ViTarget[] {
  return viTargets.filter((t) => t.difficulty === difficulty)
}
