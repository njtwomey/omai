/**
 * Stochastic variational inference with a semi-implicit guide (Yin and Zhou 2018), as a method of its own: the guide of the
 * `semiImplicit` group (a Gaussian whose mean is a learned map of noise), the plain `trace` estimator, and the knobs of the
 * guide (`mixing`, `inner`, `mixingScale`). It is a spec given to `variationalMethod`, so it has the tape, the state, the
 * posterior and the safeguards of every `svi` kind. It is not a variant of `svi-structured`: that method defaults to sticking
 * the landing, which drops a term of the gradient that the density of a mixture needs.
 */

import type { Config } from '../../../trace/index.ts'
import type { MethodModel, ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import type { SviState } from '../engines/svi.ts'
import { exposeKnobs } from '../registry/define.ts'
import { estimators } from '../registry/estimators.ts'
import {
  type VariationalOptions,
  type VariationalPath,
  type VariationalSpec,
  variationalMethod,
} from './variational-method.ts'

type Made = InferenceMethod<SviState, Config, VariationalPath, ModelAnalysis>

/**
 * The spec of `svi-semi-implicit`: the semi-implicit guide, the `trace` estimator and its particles (default 4).
 *
 * @concept variational-inference
 */
export const semiImplicitSpec: VariationalSpec = {
  name: 'svi-semi-implicit',
  description:
    'SVI with a semi-implicit guide: a Gaussian whose mean is a learned map of noise, scored by the K-sample bound',
  guides: { groups: ['semiImplicit'] },
  init: false,
  estimator: 'trace',
  knobs: exposeKnobs(estimators.get('trace'), ['numParticles'], { numParticles: { default: 4 } }),
}

/**
 * SVI with a semi-implicit guide (Yin and Zhou 2018): the posterior is fitted as a mixture of Gaussians over a learned
 * distribution of their means, which can have several modes, skew and correlations a Gaussian lacks. Knobs: the mixing map
 * (`mlp` or `linear`), the inner draws K of the bound, the initial spread of the mixture, the particles, the optimiser. The
 * number `svi/elbo` is the K-sample semi-implicit bound, below the ELBO of the guide and so below the log evidence, and
 * rising with K; the density of the guide has no closed form, so the posterior has no entropy and the diagnostics that
 * need `log q` read the surrogate at the guide's own draws.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with a semi-implicit guide, a mixture of Gaussians.
 * @example
 * ```ts
 * import { semiImplicitSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(semiImplicitSviMethod(model), { steps: 10, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function semiImplicitSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, semiImplicitSpec, options)
}
