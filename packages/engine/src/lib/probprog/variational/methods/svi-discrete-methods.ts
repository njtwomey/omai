/**
 * Stochastic variational inference for models with discrete latent sites, each as its own method with its own knobs and tape
 * beside `sviMethod`, all on the automatic discrete guide (`autoDiscrete`: a normal per continuous site, a categorical,
 * Bernoulli or Poisson with learned parameters per discrete site). `discreteSviMethod` forms the gradient of the discrete
 * parameters by summing over their joint states when they fit and by the Rao-Blackwellised score function with baselines otherwise,
 * `vimcoSviMethod` by the multi-sample score function with the leave-one-out baseline of VIMCO, `relaxedSviMethod` by the Concrete
 * relaxation and `straightThroughSviMethod` by the straight-through estimator. The relaxed methods refuse a model that uses a
 * discrete value as an index or through a step, naming the operation. A guide written by hand is accepted by all of them.
 */

import { choice } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import { type MethodModel, type ModelAnalysis, yes } from '../../inference/_support.ts'
import type { InferenceMethod, Verdict } from '../../inference/method.ts'
import type { SviState } from '../engines/svi.ts'
import { discreteGuideVerdict, relaxableVerdict, relaxedProgramVerdict } from '../registry/checks-discrete.ts'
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

/** The first verdict that refuses, else the last. */
const firstRefusal = (verdicts: readonly Verdict[]): Verdict =>
  verdicts.find((v) => !v.applies) ?? (verdicts[verdicts.length - 1] as Verdict)

// The estimators of `svi-discrete`: the one that chooses, and the two it chooses between, each at the knobs it has.
const DISCRETE: Extract<EstimatorSpec, { knob: string }>['options'] = {
  auto: { entry: 'traceDiscrete' },
  score: { entry: 'traceGraph', reads: ['baseline', 'baselineDecay', 'numParticles'] },
  enumerate: { entry: 'traceEnum', reads: ['maxCells', 'numParticles'] },
}

/**
 * The spec of `svi-discrete`: the discrete guide, the `estimator` knob (`auto`: sum over the cells when they fit, else the score
 * function; `score`: the Rao-Blackwellised score function; `enumerate`: the sum over the cells) and the knobs of those.
 *
 * @concept variational-inference
 */
export const discreteSpec: VariationalSpec = {
  name: 'svi-discrete',
  description:
    'SVI with a categorical, Bernoulli or Poisson guide for the discrete latents, summed over their states where they fit, else by the score function with baselines',
  guides: { groups: ['discrete'] },
  init: false,
  estimator: { knob: 'estimator', options: DISCRETE },
  knobs: {
    estimator: choice(Object.keys(DISCRETE), {
      default: 'auto',
      label: 'gradient of the discrete parameters',
      description:
        'auto: summed over the joint states when they fit in maxCells, else the score function; score: Rao-Blackwellised score function with baselines; enumerate: summed over the joint states',
    }),
    ...exposeKnobs(estimators.get('traceDiscrete'), ['numParticles', 'maxCells', 'baseline', 'baselineDecay']),
  },
  check: (a, _program, custom) => (custom ? yes('a guide written by hand') : discreteGuideVerdict(a)),
}

/**
 * The spec of `svi-vimco`: the discrete guide and the `vimco` estimator with its particles and baseline.
 *
 * @concept variational-inference
 */
export const vimcoSpec: VariationalSpec = {
  name: 'svi-vimco',
  description:
    'SVI on the K-sample importance-weighted bound with the score function and a leave-one-out baseline (VIMCO) for the discrete latents',
  guides: { groups: ['discrete'] },
  init: false,
  estimator: 'vimco',
  knobs: exposeKnobs(estimators.get('vimco'), ['numParticles', 'baseline']),
  check: (a, _program, custom) => (custom ? yes('a guide written by hand') : discreteGuideVerdict(a)),
}

/**
 * The spec of `svi-relaxed`: the discrete guide and the `relaxed` estimator with the temperature, its annealing and the particles.
 * Its check refuses a model with an integer discrete site, an index use or a step use of a discrete value.
 *
 * @concept variational-inference
 */
export const relaxedSpec: VariationalSpec = {
  name: 'svi-relaxed',
  description:
    'SVI on the Concrete (Gumbel-softmax) relaxation of the Bernoulli and one-hot latents, with an annealed temperature',
  guides: { groups: ['discrete'] },
  init: false,
  estimator: 'relaxed',
  knobs: exposeKnobs(estimators.get('relaxed'), [
    'temperature',
    'temperatureEnd',
    'annealSteps',
    'anneal',
    'numParticles',
  ]),
  check: (a, program, custom) =>
    firstRefusal([
      ...(custom ? [] : [discreteGuideVerdict(a)]),
      relaxableVerdict(a),
      relaxedProgramVerdict(program, 'concrete'),
    ]),
}

/**
 * The spec of `svi-straight-through`: the discrete guide and the `straightThrough` estimator with the temperature and the particles.
 *
 * @concept variational-inference
 */
export const straightThroughSpec: VariationalSpec = {
  name: 'svi-straight-through',
  description: 'SVI with hard Bernoulli and one-hot draws and the gradient of their relaxation (straight-through)',
  guides: { groups: ['discrete'] },
  init: false,
  estimator: 'straightThrough',
  knobs: exposeKnobs(estimators.get('straightThrough'), [
    'temperature',
    'temperatureEnd',
    'annealSteps',
    'anneal',
    'numParticles',
  ]),
  check: (a, program, custom) =>
    firstRefusal([
      ...(custom ? [] : [discreteGuideVerdict(a)]),
      relaxableVerdict(a),
      relaxedProgramVerdict(program, 'straightThrough'),
    ]),
}

/**
 * SVI for a model with discrete latents on the automatic discrete guide: a normal for each continuous site and, for each discrete
 * one, a categorical, Bernoulli or Poisson with logits (or a rate) learned per element of its plates. The gradient of the discrete
 * parameters is exact where the joint states of the guide's discrete sites fit in `maxCells` (they are summed over, with no
 * score-function noise) and is otherwise the Rao-Blackwellised score function with a baseline (`estimator` is `auto`, `score` or
 * `enumerate`). The tape is that of the other SVI methods and adds `svi/diag/enumerated` (1 when summed over, 0 when scored),
 * `svi/diag/cells` and `svi/diag/maxWeight` when it sums over the states, and `svi/diag/baseline.<site>` and
 * `svi/diag/cost.<site>` when it scores. `svi/elbo` is an estimate of a lower bound on the log evidence. The posterior has the
 * categorical, Bernoulli or Poisson marginals of the fitted guide.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a guide written by hand.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with an automatic categorical or Bernoulli guide for discrete latents.
 * @example
 * ```ts
 * import { discreteSviMethod } from 'omai-engine/probprog/inference'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { mul } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const c = sample('c', bernoulli({ probs: 0.4 })); observe('y', normal(mul(c, 3), 1), 2.5) }
 * const s = session(discreteSviMethod(model), { steps: 200, mode: 'eager', config: { learningRate: 0.1 } })
 * s.status // => 'completed'
 * ```
 */
export function discreteSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, discreteSpec, options)
}

/**
 * SVI on the K-sample importance-weighted bound with the score function and the leave-one-out baseline of VIMCO (Mnih and
 * Rezende 2016) for the discrete latents of the automatic discrete guide: each draw's learning signal has the bound with that
 * draw's weight replaced by the geometric mean of the others' subtracted, so the gradient is unbiased and needs no learned
 * baseline. `svi/elbo` is the K-sample bound, tighter than the ELBO of the same guide and a lower bound on the log evidence. The
 * tape adds `svi/diag/ess`, `svi/diag/maxWeight` and `svi/diag/signal`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a guide written by hand.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with VIMCO: multi-sample bound with leave-one-out baselines for discrete latents.
 * @example
 * ```ts
 * import { vimcoSviMethod } from 'omai-engine/probprog/inference'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { mul } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const c = sample('c', bernoulli({ probs: 0.4 })); observe('y', normal(mul(c, 3), 1), 2.5) }
 * const s = session(vimcoSviMethod(model), { steps: 100, mode: 'eager', config: { learningRate: 0.1 } })
 * s.status // => 'completed'
 * ```
 */
export function vimcoSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, vimcoSpec, options)
}

/**
 * SVI on the Concrete (Gumbel-softmax) relaxation of the Bernoulli and one-hot categorical latents, with the pathwise gradient
 * and an annealed temperature. The model is evaluated on the relaxed values, so it must read each discrete value through a
 * smooth function (a `oneHotCategorical` site contracted with a matrix, a `bernoulli` used as a number): the check refuses a
 * model that indexes by the value, compares it, or has a discrete site of another family, and says which. `svi/elbo` is the ELBO
 * of the relaxed model, not a bound on the evidence of the original one; the fitted guide is the discrete one. The tape adds
 * `svi/diag/temperature`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a guide written by hand.
 * @returns The method.
 * @throws OmaiError with code `value` at the first step for a model the check refuses.
 * @concept variational-inference
 * @index estimator Variational inference on the Concrete (Gumbel-softmax) relaxation of discrete latents with an annealed temperature.
 * @example
 * ```ts
 * import { relaxedSviMethod } from 'omai-engine/probprog/inference'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { mul } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const c = sample('c', bernoulli({ probs: 0.4 })); observe('y', normal(mul(c, 3), 1), 2.5) }
 * const s = session(relaxedSviMethod(model), { steps: 100, mode: 'eager', config: { learningRate: 0.1 } })
 * s.status // => 'completed'
 * ```
 */
export function relaxedSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, relaxedSpec, options)
}

/**
 * SVI with the straight-through estimator for the Bernoulli and one-hot categorical latents: the draws are exactly hard and
 * scored under the discrete densities, so `svi/elbo` is an estimate of the ELBO of the discrete guide, a lower bound on the log
 * evidence, and the gradient is that of the relaxed draw (biased; less so at a lower temperature). The model must accept
 * one-hot values; the check refuses an index use and a discrete site of another family. The tape adds `svi/diag/temperature`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a guide written by hand.
 * @returns The method.
 * @throws OmaiError with code `value` at the first step for a model the check refuses.
 * @concept variational-inference
 * @index estimator Variational inference with the straight-through estimator: hard discrete draws, relaxed gradient.
 * @example
 * ```ts
 * import { straightThroughSviMethod } from 'omai-engine/probprog/inference'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { mul } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const c = sample('c', bernoulli({ probs: 0.4 })); observe('y', normal(mul(c, 3), 1), 2.5) }
 * const s = session(straightThroughSviMethod(model), { steps: 100, mode: 'eager', config: { learningRate: 0.1 } })
 * s.status // => 'completed'
 * ```
 */
export function straightThroughSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, straightThroughSpec, options)
}
