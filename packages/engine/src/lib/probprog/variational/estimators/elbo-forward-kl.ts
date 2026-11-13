/**
 * The forward-KL estimator: the wake-phi step of reweighted wake-sleep (Bornschein and Bengio 2015), which fits the guide q
 * by minimising KL(p(z | x) || q(z)), the other way round from the ELBO. The gradient is -E_p[grad log q(z)], estimated by
 * self-normalised importance sampling with the guide as the proposal; the draws are held constant, so no reparameterised
 * sampler is needed and discrete guide sites work. Optionally the same draws give the wake-theta step: the gradient of the
 * importance estimate of the log evidence with respect to the model's own parameters.
 */

import { OmaiError } from '../../../base/index.ts'
import { foldIn, type Key } from '../../../random/index.ts'
import { importanceEss, paretoSmoothedWeights } from '../../../sampling/index.ts'
import {
  arange,
  item,
  logSoftmax,
  logsumexp,
  mul,
  neg,
  primalOf,
  softmax,
  stack,
  stopGradient,
  sub,
  sum,
  type TensorLike,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { logJoint, traceLogJoint } from '../../density.ts'
import { enumerate, replay, seed, substitute, traceOf } from '../../handlers.ts'
import type { Model } from '../../primitives.ts'
import type { ElboEstimate, ElboEstimator } from './elbo.ts'

const num = (v: Value): number => item(primalOf(v))

/** Options of {@link forwardKlElbo}. */
export interface ForwardKlOptions {
  /** Particles K (default 8; at least 2: one particle has weight one and no gradient). */
  readonly numParticles?: number
  /** `none` (default): fit the guide only; `wake`: also take the wake-theta gradient of the model's own parameters. */
  readonly modelStep?: 'none' | 'wake'
}

/**
 * The wake-phi step of reweighted wake-sleep (Bornschein and Bengio 2015, "Reweighted wake-sleep", ICLR 2015, arXiv:1406.2751):
 * draw K values z_k from the guide (held constant), weigh them by w_k = p(z_k, x) / q(z_k), normalise, and take the loss
 * -sum_k wbar_k log q(z_k; phi). Its gradient is the self-normalised importance estimate of -E_p[grad_phi log q(z)], the gradient
 * of the forward KL divergence KL(p(z | x) || q(z; phi)); for a Gaussian guide the minimiser is the posterior's mean and covariance
 * (moment matching), and the fit is mass-covering where the ELBO's is mode-seeking. The estimate is biased by O(1/K) and has
 * no signal for K = 1 (the single weight is 1 and the score of a draw has mean zero), so K is at least 2; it is a score-function
 * form (the draws are constants) and works for guide sites with no reparameterised sampler, discrete ones included.
 *
 * With `modelStep: 'wake'` the loss adds the wake-theta term, minus the importance estimate of the log evidence log (1/K) sum_k
 * w_k taken with the draws and the guide's density held constant and the model's density live, whose gradient with respect to
 * the model's own `param` sites is the self-normalised estimate of grad_theta log p(x; theta) (Fisher's identity). Plain
 * wake-sleep's sleep step (fitting q on data simulated from the model) needs an amortised guide and is not included.
 *
 * This is not a bound: the loss is a surrogate for a divergence whose gradient is estimated, and what is reported as the
 * objective is the importance estimate of the log evidence, log (1/K) sum_k w_k, which is itself a stochastic lower bound but
 * is not what the fit maximises. The diagnostics carry the plug-in estimate of the forward KL (log K minus the entropy of the
 * normalised weights, which cannot exceed log K), the effective sample size of the weights and their Pareto k-hat (NaN below 25
 * particles).
 *
 * @param options - The number of particles and the model step.
 * @returns The estimator (stateless).
 * @throws OmaiError with code `value` for fewer than 2 particles.
 * @concept variational-inference
 * @reference J. Bornschein and Y. Bengio, Reweighted wake-sleep (ICLR 2015, arXiv:1406.2751); G. E. Hinton, P. Dayan, B. J. Frey and R. M. Neal, The wake-sleep algorithm for unsupervised neural networks (Science 1995).
 * @index estimator Forward-KL fit by self-normalised importance weighting (reweighted wake-sleep, wake-phi); not a bound.
 * @example
 * ```ts
 * import { forwardKlElbo } from 'omai-engine/probprog'
 * forwardKlElbo({ numParticles: 16 }).name // => 'forwardKlElbo'
 * ```
 */
export function forwardKlElbo(options: ForwardKlOptions = {}): ElboEstimator<null> {
  const k = options.numParticles ?? 8
  const wake = options.modelStep === 'wake'
  if (!(Number.isInteger(k) && k >= 2))
    throw new OmaiError('value', 'forwardKlElbo: numParticles must be an integer of at least 2')
  return {
    name: 'forwardKlElbo',
    init: () => null,
    estimate: (key, model, guide, data, params): ElboEstimate<null> => {
      const stopped: Record<string, Value> = Object.fromEntries(
        Object.entries(params).map(([name, v]) => [name, stopGradient(v)]),
      )
      const draws = toFlat(arange(k)).map((i) => drawOne(foldIn(key, i), model, guide, data, params, stopped, wake))
      const logW = stack(draws.map((d) => d.logW))
      const w = primalOf(softmax(logW))
      const logQ = stack(draws.map((d) => d.logQ))
      let loss: Value = neg(sum(mul(w, logQ)))
      if (wake) loss = sub(loss, sub(logsumexp(stack(draws.map((d) => d.logP))), Math.log(k)))
      const evidence = num(logsumexp(logW)) - Math.log(k)
      const entropy = -num(sum(mul(w, logSoftmax(logW))))
      return {
        loss,
        elbo: evidence,
        state: null,
        diagnostics: {
          logEvidence: evidence,
          klForward: Math.log(k) - entropy,
          ess: importanceEss(primalOf(logW)),
          khat: k >= 25 ? paretoSmoothedWeights(primalOf(logW)).paretoK : Number.NaN,
        },
      }
    },
  }
}

/** One draw: its log weight (a number), the guide's log density with live parameters at the held draw, and the model's log joint. */
function drawOne<D>(
  key: Key,
  model: Model<D>,
  guide: Model<D>,
  data: D,
  params: Readonly<Record<string, TensorLike>>,
  stopped: Readonly<Record<string, Value>>,
  wake: boolean,
): { readonly logW: Value; readonly logQ: Value; readonly logP: Value } {
  const held = traceOf(seed(substitute(guide, stopped), key), data)
  const values: Record<string, Value> = {}
  for (const s of held.sites.values()) if (s.type === 'sample' && !s.isObserved) values[s.name] = stopGradient(s.value)
  const live = traceOf(seed(substitute(guide, { ...params, ...values }), key), data)
  const modelParams = wake ? params : stopped
  const logP = logJoint(
    seed(replay(substitute(enumerate(model), modelParams), held), foldIn(key, 1 << 30)),
    data,
  ).logJoint
  const logQHeld = traceLogJoint(held)
  const logW = stopGradient(sub(logP, logQHeld))
  // The model's density enters the wake-theta term through logP; the guide's through the live density.
  return { logW, logQ: traceLogJoint(live), logP: sub(logP, stopGradient(logQHeld)) }
}
