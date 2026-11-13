/**
 * Stochastic variational inference as an inference method: one optimiser step per step, with the ELBO and the guide's
 * parameters on the tape, a state that serialises (so a run resumes, seeks and forks), and `posterior` reading the
 * variational posterior of any state, which is what an anytime snapshot shows while the fit goes on. The guide family, the
 * ELBO estimator and the optimiser are knobs; the one-call `svi` and its planner entry are unchanged. The method is the
 * `sviSpec` given to `variationalMethod`, so it has what the family has: every guide of the `standard` group and the Laplace
 * guide, the guide knobs, a step-size schedule, the gradient norm and the variance estimates on the tape, and a guide written
 * by hand through its options.
 */

import { choice, type DictSpace } from '../../../space/index.ts'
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
  variationalKnobs,
  variationalMethod,
} from './variational-method.ts'

/** The paths the SVI method logs (the paths of every variational method: it logs the gradient norm and the estimator's own numbers too). */
export type SviPath = VariationalPath

// The `elbo` knob: its values are the names methods have always used, each the entry of the estimator table it stands for.
const ELBO = {
  trace: 'trace',
  traceMeanField: 'traceMeanField',
  importanceWeighted: 'importanceWeighted',
} as const

/**
 * The spec of the plain SVI method: the guides of the `standard` group and the Laplace guide, the three estimators of the
 * `elbo` knob (`trace`, `traceMeanField`, `importanceWeighted`), the optimiser and its schedule. Given to
 * {@link variationalMethod} it is `sviMethod`.
 *
 * @concept variational-inference
 */
export const sviSpec: VariationalSpec = {
  name: 'svi',
  description: 'stochastic variational inference, one optimiser step per step',
  guides: { groups: ['standard', 'laplace'] },
  estimator: { knob: 'elbo', options: ELBO },
  knobs: {
    elbo: choice(Object.keys(ELBO), { default: 'trace', label: 'ELBO estimator' }),
    ...exposeKnobs(estimators.get('trace'), ['numParticles'], {
      numParticles: {
        description:
          'draws of the guide per estimate; with `importanceWeighted` the K of the K-sample bound, which a larger K tightens but whose pathwise gradient gets noisier (svi-stl with `dreg` has the same bound with the tight gradient)',
      },
    }),
  },
}

/**
 * The knobs of {@link sviMethod} (the budget and snapshot knobs are added to them): the guide choice and the knobs of the
 * guide families, the estimator (`elbo`) and its particles, the optimiser, its schedule, the step size, the tolerance and the
 * gradient-variance estimates.
 *
 * @concept variational-inference
 */
export const sviKnobs: DictSpace = variationalKnobs(sviSpec)

/**
 * SVI on a model as a method with a fine step: one gradient step of the guide's parameters per step, the ELBO and the
 * parameters on the tape, the state serialisable. `posterior(state)` is the variational posterior of the parameters at
 * that step, so an anytime snapshot shows the approximation sharpen while the fit runs. The run ends `converged` when the
 * moving average of the ELBO stays within `tol` for `patience` checks (`window`, `minSteps`), and `diverged`, rolled back to
 * the last healthy parameters, on a non-finite or blown-up ELBO, a non-finite gradient, a parameter beyond `maxParam` or an
 * estimator that throws; otherwise the session's `steps` or a budget stops it, and the posterior's status says `completed`
 * when the ELBO had stopped rising by then and `stopped` when it had not. `restarts`, `clipNorm`, `warmup`, `average`,
 * `initScale`, `init` and `subsample` are knobs, all off at their defaults.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and, in place of the automatic guide the `guide` knob names, a guide written by hand.
 * @returns The method, with `check` (a likelihood and continuous latent sites) and `posterior`.
 * @concept variational-inference
 * @index estimator Stochastic variational inference as a steppable, resumable method with anytime posteriors.
 * @example
 * ```ts
 * import { sviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = sviMethod(model)
 * const s = session(method, { steps: 1500, mode: 'eager', config: { learningRate: 0.05 } })
 * Math.abs(item(method.posterior?.(s.state, s.config).mean('m') ?? 0) - 1) < 0.15 // => true
 * ```
 */
export function sviMethod(
  model: MethodModel,
  options: VariationalOptions = {},
): InferenceMethod<SviState, Config, SviPath, ModelAnalysis> {
  return variationalMethod(model, sviSpec, options)
}
