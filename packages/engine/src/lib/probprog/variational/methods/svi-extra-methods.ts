/**
 * Stochastic variational inference with another way of forming the gradient, each as its own method with its own knobs
 * and tape beside `sviMethod`: the Rao-Blackwellised score-function ELBO with baselines for non-reparameterised sites
 * (`traceGraphSviMethod`), the ELBO with discrete latents summed out (`traceEnumSviMethod`), sticking the landing and the
 * doubly reparameterised importance-weighted gradient (`stickingTheLandingMethod`) and the Renyi alpha-divergence bound
 * (`renyiSviMethod`). Every one is a steppable, resumable method that logs the ELBO, the gradient norm and what its estimator
 * reports about itself (baselines, enumerated cells, weights), can estimate the variance of its own gradient as it runs, and
 * takes a guide written by hand as well as the automatic ones.
 */

import { choice } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { MethodModel, ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import type { SviState } from '../engines/svi.ts'
import { exposeKnobs } from '../registry/define.ts'
import { estimators } from '../registry/estimators.ts'
import {
  type EstimatorSpec,
  type VariationalOptions,
  type VariationalPath,
  type VariationalSpec,
  variationalMethod,
} from './variational-method.ts'

type Made = InferenceMethod<SviState, Config, VariationalPath, ModelAnalysis>

/**
 * The spec of `svi-trace-graph`: the `standard` guides, the `traceGraph` estimator and its knobs (the control variate, its
 * decay, the particles, scoring every site).
 *
 * @concept variational-inference
 */
export const traceGraphSpec: VariationalSpec = {
  name: 'svi-trace-graph',
  description: 'SVI with a Rao-Blackwellised score-function ELBO and baselines for non-reparameterised sites',
  guides: { groups: ['standard'] },
  estimator: 'traceGraph',
  knobs: exposeKnobs(estimators.get('traceGraph'), ['baseline', 'baselineDecay', 'numParticles', 'scoreAll'], {
    numParticles: {
      default: 2,
      description: 'draws of the guide per estimate (leave-one-out needs 2 or more)',
    },
  }),
}

/**
 * The spec of `svi-trace-enum`: the `standard` guides, the `traceEnum` estimator and its knobs (which guide sites are
 * enumerated, the most joint states, the particles).
 *
 * @concept variational-inference
 */
export const traceEnumSpec: VariationalSpec = {
  name: 'svi-trace-enum',
  description: 'SVI with the discrete latents of the model summed out and those of the guide enumerated',
  guides: { groups: ['standard'] },
  estimator: 'traceEnum',
  knobs: exposeKnobs(estimators.get('traceEnum'), ['enumerateGuide', 'maxCells', 'numParticles']),
}

// The two estimators of `svi-stl`: sticking the landing takes one particle whatever the knob says.
const STL: Extract<EstimatorSpec, { knob: string }>['options'] = {
  stl: { entry: 'stl', reads: [] },
  dreg: 'dreg',
}

/**
 * The spec of `svi-stl`: the `standard` guides whose objective is a bound (the estimators need reparameterised draws and a
 * spread), the `estimator` knob (`stl`, `dreg`) and the particles of `dreg`.
 *
 * @concept variational-inference
 */
export const stlSpec: VariationalSpec = {
  name: 'svi-stl',
  description: 'SVI with sticking-the-landing and doubly reparameterised gradients',
  guides: { groups: ['standard'], where: (g) => g.bound !== 'none' },
  estimator: { knob: 'estimator', options: STL },
  knobs: {
    estimator: choice(Object.keys(STL), {
      default: 'stl',
      label: 'estimator',
      description: 'stl: one particle; dreg: the importance-weighted bound',
    }),
    ...exposeKnobs(estimators.get('dreg'), ['numParticles'], {
      numParticles: { description: 'of dreg (stl uses one per estimate)' },
    }),
  },
}

/**
 * The spec of `svi-renyi`: the `standard` guides whose objective is a bound, the `renyi` estimator and its knobs (alpha and
 * the particles).
 *
 * @concept variational-inference
 */
export const renyiSpec: VariationalSpec = {
  name: 'svi-renyi',
  description: 'SVI on the Renyi alpha-divergence bound',
  guides: { groups: ['standard'], where: (g) => g.bound !== 'none' },
  estimator: 'renyi',
  knobs: exposeKnobs(estimators.get('renyi'), ['alpha', 'numParticles'], {
    alpha: { default: 0.5 },
    numParticles: { default: 4 },
  }),
}

/**
 * SVI with the Rao-Blackwellised score-function ELBO and a control variate: for each guide site without a reparameterised
 * sampler (a discrete site, a gamma or beta without implicit gradients) only the costs that depend on the site, found by
 * tracking which draws every density was computed from, score its draw, minus a baseline (`none`, a `decay`ing moving average,
 * `leaveOneOut` over particles, or one `learned` by recursive least squares from the site's parents). The tape adds
 * `svi/diag/baseline.<site>` and `svi/diag/cost.<site>`, and `svi/gradVariance` every `varianceEvery` steps. The guide knob
 * names an automatic guide; a guide written by hand (`options.guide`) is where non-reparameterised sites come from.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with a Rao-Blackwellised score-function ELBO and baselines (TraceGraph).
 * @example
 * ```ts
 * import { traceGraphSviMethod } from 'omai-engine/probprog/inference'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { observe, param, sample } from 'omai-engine/probprog'
 * import { sigmoid, tensor } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const c = sample('c', bernoulli({ probs: 0.4 })); observe('y', normal(c, 1), 1) }
 * const guide = () => { sample('c', bernoulli({ logits: param('l', tensor(0)) })) }
 * const s = session(traceGraphSviMethod(model, { guide }), { steps: 200, mode: 'eager', config: { learningRate: 0.1 } })
 * s.status // => 'completed'
 * ```
 */
export function traceGraphSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, traceGraphSpec, options)
}

/**
 * SVI with discrete latents summed out: the model's finite discrete sites are marginalised by plated contraction inside
 * every particle, and the guide's finite discrete sites are enumerated (every joint state run and weighted by the guide's
 * probability of it) so their gradient is exact. Knobs: which guide sites to enumerate, the most joint states per particle,
 * the particles of the continuous draws. The tape adds `svi/diag/cells` and `svi/diag/maxWeight`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with discrete latents summed out exactly (TraceEnum).
 * @example
 * ```ts
 * import { traceEnumSviMethod } from 'omai-engine/probprog/inference'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { observe, param, sample } from 'omai-engine/probprog'
 * import { tensor } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const c = sample('c', bernoulli({ probs: 0.4 })); observe('y', normal(c, 1), 1) }
 * const guide = () => { sample('c', bernoulli({ logits: param('l', tensor(0)) })) }
 * const s = session(traceEnumSviMethod(model, { guide }), { steps: 100, mode: 'eager', config: { learningRate: 0.1 } })
 * s.status // => 'completed'
 * ```
 */
export function traceEnumSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, traceEnumSpec, options)
}

/**
 * SVI whose gradient sticks the landing: the guide's density is evaluated at stopped parameters, so the gradient's noise
 * vanishes as the guide approaches the posterior (`stl`, one particle), or, for several particles, the doubly
 * reparameterised gradient of the importance-weighted bound (`dreg`). Needs reparameterised guide sites. The tape adds
 * `svi/diag/ess` and `svi/diag/maxWeight` for `dreg`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with sticking-the-landing and doubly reparameterised gradients.
 * @example
 * ```ts
 * import { stickingTheLandingMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(stickingTheLandingMethod(model), { steps: 20, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function stickingTheLandingMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, stlSpec, options)
}

/**
 * SVI on the Renyi alpha-divergence bound (Li and Turner 2016): alpha = 0 is the importance-weighted bound, alpha tending
 * to 1 the ELBO, a negative alpha a mass-covering fit. Knobs: alpha and the particles.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference on the Renyi alpha-divergence bound.
 * @example
 * ```ts
 * import { renyiSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(renyiSviMethod(model), { steps: 20, mode: 'eager', config: { alpha: 0.5 } }).status // => 'completed'
 * ```
 */
export function renyiSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, renyiSpec, options)
}
