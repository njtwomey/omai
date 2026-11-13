/**
 * The verdicts the registry's entries and the variational methods share. `continuousLatents` is the capability check every
 * stochastic variational method has had (a continuous latent site, no unbounded discrete one), written once: the methods
 * call it through `checkOf` (so a program is judged by the engine's own `applies`) and the entries of the three tables use the
 * same function as their `check`. `discreteLatents` says whether a model has finite discrete latents, which the estimators
 * that do not enumerate them cannot be right on.
 */

import { checkOf, isProgramAnalysis, type ModelAnalysis, no, priorOnly, yes } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import type { SpecAnalysis } from '../../model/analysis.ts'
import { sviEngine } from '../engines/svi.ts'

/**
 * Whether a spec has a continuous latent site to fit a guide to and no unbounded discrete latent (the refusal sentences of
 * every variational method). A spec with no observed node is accepted with a note that the target is the prior.
 *
 * @param a - The analysis of a bound spec.
 * @returns The verdict.
 */
export const continuousLatents = (a: SpecAnalysis): Verdict => {
  if (a.continuous.length === 0)
    return no('no continuous latent nodes', ['continuous latents'], 'use enumeration or Gibbs')
  if (a.unboundedDiscrete.length > 0)
    return no(
      `unbounded discrete latents (${a.unboundedDiscrete.join(', ')})`,
      ['finite discrete latents'],
      'bound them, or use Gibbs',
    )
  return yes(`continuous latents with a differentiable density${priorOnly(a)}`)
}

/**
 * The same check over either analysis: the spec rule for a spec, the engine's `applies` for a program (the one function the
 * methods and the registry entries call).
 *
 * @param a - The analysis of a spec or of a program.
 * @returns The verdict.
 */
export const latentsVerdict = (a: ModelAnalysis): Verdict => checkOf(sviEngine(), continuousLatents)(a)

/**
 * The finite discrete latents of a model, by name (the sites a closed-form mean field does not sum over).
 *
 * @param a - The analysis of a spec or of a program.
 * @returns The names, empty for a model with none.
 */
export const discreteLatents = (a: ModelAnalysis): readonly string[] =>
  isProgramAnalysis(a) ? a.discrete.sites : a.finiteDiscrete
