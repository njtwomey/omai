/**
 * Stochastic variational inference on objectives other than the ELBO, each a spec given to `variationalMethod` and so a
 * steppable, resumable method with the guide choice, the optimiser knobs and the tape of every `svi` kind: the forward KL by
 * self-normalised importance weighting (`svi-forward-kl`, the wake-phi step of reweighted wake-sleep), the chi upper bound
 * CUBO (`svi-cubo`), the f-divergence objective with a table of generators (`svi-f-divergence`) and the tail-adaptive
 * importance-weighted gradient (`svi-tail-adaptive`). What the number `svi/elbo` is differs by kind and is said by the
 * contract of the method from the `bound` the estimator entry declares: a forward-KL fit reports the importance estimate of the
 * log evidence and is not a bound, a CUBO fit reports minus the upper bound (so `svi/loss` is the bound itself).
 */

import { maxOf, minOf, OmaiError } from '../../../base/index.ts'
import { paretoSmoothedWeights } from '../../../sampling/index.ts'
import type { Tensor } from '../../../tensor/index.ts'
import { div, exp, expandDims, mul, square, sub, sum, toFlat, variance } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { MethodModel } from '../../inference/_support.ts'
import { cuboRanOff } from '../estimators/elbo-divergence.ts'
import { exposeKnobs } from '../registry/define.ts'
import { estimators } from '../registry/estimators.ts'
import {
  type RunawayProbe,
  type VariationalMethod,
  type VariationalOptions,
  type VariationalSpec,
  variationalMethod,
} from './variational-method.ts'

/**
 * The spec of `svi-forward-kl`: the `standard` guides that have a density, the `forwardKl` estimator and its knobs (the
 * particles and the model step).
 *
 * @concept variational-inference
 */
export const forwardKlSpec: VariationalSpec = {
  name: 'svi-forward-kl',
  description:
    'SVI on the forward KL(p(z | x) || q) by self-normalised importance weighting (wake-phi of reweighted wake-sleep)',
  guides: { groups: ['standard'], where: (g) => g.bound !== 'none' },
  estimator: 'forwardKl',
  knobs: exposeKnobs(estimators.get('forwardKl'), ['numParticles', 'modelStep']),
}

/** A guide scale below this share of the scale it started at has collapsed onto a point. */
const COLLAPSED = 1e-3

/** How often, in steps, the CUBO's run checks the tail of its guide's importance ratios, and with how many draws. */
const TAIL_EVERY = 100
const TAIL_DRAWS = 256
/** The Pareto k-hat above which importance ratios are unusable (Vehtari et al.), whatever the order of the bound. */
const TAIL_LIMIT = 0.7

/**
 * The CUBO's runaway: as a guide's scale collapses, the Monte Carlo estimate of the bound falls without limit (below the
 * log evidence it bounds) while the location drifts, and nothing is ever non-finite. Three tests end the run `diverged`: the
 * smoothed CUBO estimate fallen below the best smoothed ELBO estimate of the run (`cuboRanOff`, read from the estimator's
 * state), a scale below `COLLAPSED` times the one the guide started at (`initScale`, read from the `_scale` parameters of
 * the standard guides), and every `TAIL_EVERY` steps the tail of the importance ratios p / q of fresh draws
 * (`narrowerThanPosterior`).
 */
function cuboRunaway(
  params: Readonly<Record<string, Tensor>>,
  config: Config,
  estimatorState: unknown,
  probe: RunawayProbe,
): string | undefined {
  return cuboRanOff(estimatorState) ?? collapsedScale(params, config) ?? narrowerThanPosterior(config, probe)
}

/**
 * A guide narrower than the posterior, from fresh draws of it. Two readings must agree. The tail of the importance ratios
 * r = p(z, x) / q(z): their Pareto k-hat says how many moments r has (those below order 1 / k), and the bound of order n,
 * (1/n) log E_q[r^n], is infinite once k is 1 / n or more; the test asks for more than the larger of 1 / n and
 * `TAIL_LIMIT`. And the spread the weights give: the variance of a coordinate under the smoothed weights against its
 * variance under the guide, which is the posterior's spread against the guide's where the draws reach, above n / (n - 1) in
 * some coordinate. For a normal guide and posterior both say the same thing (k = 1 - (sd of q / sd of the posterior)^2, and
 * the bound is infinite below sd of q = sd of the posterior times sqrt((n - 1) / n)); a heavy-tailed posterior under a broad
 * guide passes the first and not the second (its ratios have a heavy tail however wide the guide, and the fit can still
 * agree), so the second keeps those runs going. This is the case the other two tests miss: a guide that starts narrower than
 * the posterior has nothing to widen it (the K-sample estimate of an infinite bound is finite and biased low), keeps its
 * scale (so the floor does not fire) and drifts slowly, so its smoothed bound sinks below the run's best ELBO by less than
 * the sandwich's margin (`initScale` 0.1, seed 3, on the normal-mean model: a crossing of 0.37 nats after 1000 steps, the
 * mean at -0.94 against 0.44 and the spread a tenth of the posterior's).
 */
function narrowerThanPosterior(config: Config, probe: RunawayProbe): string | undefined {
  if (probe.step < TAIL_EVERY || probe.step % TAIL_EVERY !== 0) return undefined
  const order = typeof config['order'] === 'number' ? config['order'] : 2
  const limit = Math.max(TAIL_LIMIT, 1 / order)
  const { logWeights, values } = probe.draws(TAIL_DRAWS)
  let smoothed: ReturnType<typeof paretoSmoothedWeights>
  try {
    smoothed = paretoSmoothedWeights(logWeights)
  } catch (error) {
    // A constant tail (every draw the same weight) has no shape to fit, and is no heavy tail.
    if (error instanceof OmaiError) return undefined
    throw error
  }
  const k = smoothed.paretoK
  if (!(k > limit)) return undefined
  const w = expandDims(exp(smoothed.logWeights), 1)
  const centre = sum(mul(w, values), 0)
  const weighted = sum(mul(w, square(sub(values, centre))), 0)
  const widest = maxOf(toFlat(div(weighted, variance(values, 0))))
  if (!(widest > order / (order - 1))) return undefined
  return `the importance ratios of the guide have a Pareto k-hat of ${k.toFixed(2)}, above ${limit}, and the weights spread a coordinate ${widest.toFixed(1)} times as widely as the guide does: the ratio has fewer than ${order} finite moments, so the bound of order ${order} is infinite and its estimate is not a bound: the guide narrowed below the posterior`
}

/** A guide scale below `COLLAPSED` times its start, as a reason, or `undefined`. */
function collapsedScale(params: Readonly<Record<string, Tensor>>, config: Config): string | undefined {
  const start = typeof config['initScale'] === 'number' ? config['initScale'] : 1
  for (const [name, value] of Object.entries(params)) {
    if (!name.endsWith('_scale')) continue
    const smallest = minOf(toFlat(value))
    if (smallest < COLLAPSED * start)
      return `the guide's ${name} fell to ${smallest.toExponential(2)} from ${start}: the guide collapsed onto a point and the CUBO estimate ran off below the log evidence it bounds`
  }
  return undefined
}

/**
 * The spec of `svi-cubo`: the `standard` guides with reparameterised draws and a density, the `cubo` estimator and its knobs
 * (the order, the particles and the decay of the reference that scales the step). The guide starts broad (`initScale` 1): a
 * guide narrower than the posterior has an infinite bound (for a normal guide and posterior, below sd times sqrt((n - 1) / n)),
 * whose K-sample estimate, biased low, has nothing to pull the scale back up, and a fit from the loop's narrow 0.1 drifts
 * away (a mean of 2.6 against 0.44 on the normal-mean model) and ends `diverged` (`cuboRunaway`); `init: 'laplace'` starts
 * it at the posterior's curvature.
 *
 * @concept variational-inference
 */
export const cuboSpec: VariationalSpec = {
  name: 'svi-cubo',
  description: 'SVI on the chi upper bound CUBO of the log evidence (CHIVI)',
  guides: { groups: ['standard'], where: (g) => g.bound !== 'none' && g.reparameterised },
  estimator: 'cubo',
  knobs: exposeKnobs(estimators.get('cubo'), ['order', 'numParticles', 'centreDecay']),
  initScale: 1,
  runaway: cuboRunaway,
}

/**
 * The spec of `svi-f-divergence`: the `standard` guides with reparameterised draws and a density, the `fDivergence`
 * estimator and its knobs (the generator, its alpha and the particles).
 *
 * @concept variational-inference
 */
export const fDivergenceSpec: VariationalSpec = {
  name: 'svi-f-divergence',
  description: 'SVI on an f-divergence of the posterior from the guide (f-VI), for a table of generators',
  guides: { groups: ['standard'], where: (g) => g.bound !== 'none' && g.reparameterised },
  estimator: 'fDivergence',
  knobs: exposeKnobs(estimators.get('fDivergence'), ['generator', 'alpha', 'numParticles', 'centreDecay']),
}

/**
 * The spec of `svi-tail-adaptive`: the `standard` guides with reparameterised draws and a density, the `tailAdaptive`
 * estimator and its knobs (the weighting, beta and the particles).
 *
 * @concept variational-inference
 */
export const tailAdaptiveSpec: VariationalSpec = {
  name: 'svi-tail-adaptive',
  description: 'SVI with the tail-adaptive f-divergence gradient: importance weights adapted to their own tail',
  guides: { groups: ['standard'], where: (g) => g.bound !== 'none' && g.reparameterised },
  estimator: 'tailAdaptive',
  knobs: exposeKnobs(estimators.get('tailAdaptive'), ['weights', 'beta', 'power', 'numParticles']),
}

/**
 * SVI on the forward KL divergence KL(p(z | x) || q) (the wake-phi step of reweighted wake-sleep, Bornschein and Bengio
 * 2015): the guide is fitted by self-normalised importance weighting of its own draws, so a Gaussian guide ends at the moments of
 * the posterior where the ELBO's fit is narrower, and a bimodal posterior is covered by one wide guide where the ELBO picks a mode.
 * Not a bound: `svi/elbo` is the importance estimate of the log evidence of the draws. Knobs: the particles (at least 2) and
 * `modelStep` (`wake` adds the wake-theta gradient of the model's own parameters).
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference on the forward KL by importance weighting (reweighted wake-sleep, wake-phi).
 * @example
 * ```ts
 * import { forwardKlSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = forwardKlSviMethod(model)
 * const s = session(method, { steps: 600, mode: 'eager', config: { numParticles: 32, learningRate: 0.05 } })
 * Math.abs(item(method.posterior?.(s.state, s.config).mean('m') ?? 0) - 1) < 0.3 // => true
 * ```
 */
export function forwardKlSviMethod(model: MethodModel, options: VariationalOptions = {}): VariationalMethod {
  return variationalMethod(model, forwardKlSpec, options)
}

/**
 * SVI on the chi upper bound CUBO (Dieng et al. 2017, CHIVI): the guide is fitted by lowering an upper bound on the log
 * evidence, which gives a mass-covering fit that is not narrower than the posterior. `svi/elbo` is minus the CUBO estimate and
 * `svi/loss` the estimate. Knobs: the order of the bound and the particles.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference by minimising the chi upper bound CUBO (CHIVI).
 * @example
 * ```ts
 * import { cuboSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(cuboSviMethod(model), { steps: 20, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function cuboSviMethod(model: MethodModel, options: VariationalOptions = {}): VariationalMethod {
  return variationalMethod(model, cuboSpec, options)
}

/**
 * SVI on an f-divergence of the posterior from the guide (Wan, Li and Hovakimyan 2020, f-VI): the generator is a knob
 * (`reverseKl` is the ELBO, `forwardKl`, `hellinger`, `chiSquare`, `jensenShannon`, `totalVariation`, `alpha`). Not a bound:
 * `svi/elbo` is minus the estimated divergence. The objective is estimated from the guide's own draws, so a mass-covering generator
 * has no signal where the guide has no mass: start from a guide that covers the posterior (`initScale` of 1 or more, or `init: 'laplace'`).
 * Knobs: the generator, its alpha, the particles and the decay of the running centre.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference on an f-divergence of the posterior from the guide, for a table of generators.
 * @example
 * ```ts
 * import { fDivergenceSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(fDivergenceSviMethod(model), { steps: 20, mode: 'eager', config: { generator: 'hellinger' } }).status // => 'completed'
 * ```
 */
export function fDivergenceSviMethod(model: MethodModel, options: VariationalOptions = {}): VariationalMethod {
  return variationalMethod(model, fDivergenceSpec, options)
}

/**
 * SVI with the tail-adaptive f-divergence gradient (Wang, Liu and Liu 2018): the mass-covering importance-weighted gradient
 * with weights that follow the tail of the importance weights, so its variance stays finite when the plain alpha-divergence
 * gradient's would not. The tape adds `svi/diag/khat`, `svi/diag/ess` and `svi/diag/maxWeight`. Knobs: the weighting
 * (`rank` or `pareto`), beta and the particles.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with the tail-adaptive f-divergence gradient.
 * @example
 * ```ts
 * import { tailAdaptiveSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(tailAdaptiveSviMethod(model), { steps: 20, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function tailAdaptiveSviMethod(model: MethodModel, options: VariationalOptions = {}): VariationalMethod {
  return variationalMethod(model, tailAdaptiveSpec, options)
}
