/**
 * Stochastic variational inference with a guide that follows the model, each as its own method with its own knobs and tape
 * beside `sviMethod`: structured and flow guides, optionally started at the Laplace approximation (`structuredSviMethod`), a
 * mixture-of-Gaussians guide whose component is enumerated (`mixtureSviMethod`), and an amortised guide whose local latents
 * come from a neural encoder of each data point (`amortisedSviMethod`).
 */

import { choice, int } from '../../../space/index.ts'
import type { TensorLike } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
import { type MethodModel, type ModelAnalysis, programOf } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import type { Model } from '../../primitives.ts'
import type { SviState } from '../engines/svi.ts'
import { exposeKnobs } from '../registry/define.ts'
import { estimators } from '../registry/estimators.ts'
import { guides } from '../registry/guides.ts'
import {
  type VariationalOptions,
  type VariationalPath,
  type VariationalSpec,
  variationalMethod,
} from './variational-method.ts'

type Made = InferenceMethod<SviState, Config, VariationalPath, ModelAnalysis>

// The `estimator` knob of `svi-structured` and of the amortised method: the names it has always had, each an entry of the table.
const STRUCTURED = { stl: 'stl', trace: 'trace', meanField: 'traceMeanField' } as const
const AMORTISED = { stl: 'stl', trace: 'trace' } as const

/**
 * The spec of `svi-structured`: the guides of the `structured` group (the structured guide leads), the `init` knob, the
 * `estimator` knob (`stl`, `trace`, `meanField`) and its particles.
 *
 * @concept variational-inference
 */
export const structuredSpec: VariationalSpec = {
  name: 'svi-structured',
  description: 'SVI with a structured or flow guide, optionally started at the Laplace approximation',
  guides: { groups: ['structured'] },
  init: true,
  estimator: { knob: 'estimator', options: STRUCTURED },
  knobs: {
    estimator: choice(Object.keys(STRUCTURED), { default: 'stl', label: 'estimator' }),
    ...exposeKnobs(estimators.get('trace'), ['numParticles'], { numParticles: { default: 2 } }),
  },
}

/**
 * The spec of `svi-mixture`: the mixture guide, whose component is summed out by the `traceEnum` estimator, with its most
 * joint states and its particles.
 *
 * @concept variational-inference
 */
export const mixtureSpec: VariationalSpec = {
  name: 'svi-mixture',
  description: 'SVI with a mixture-of-Gaussians guide whose component is enumerated',
  guides: { groups: ['mixture'] },
  init: false,
  estimator: 'traceEnum',
  knobs: {
    maxCells: int(1, 4096, { default: 64, label: 'most joint states' }),
    ...exposeKnobs(estimators.get('traceEnum'), ['numParticles'], { numParticles: { default: 2 } }),
  },
}

/**
 * The spec of the amortised method: the encoder of the `amortised` guide (its layers, width and activation are knobs), the
 * `estimator` knob (`stl`, `trace`) and its particles. The sites it encodes and the features of the plate are options of the
 * factory, not knobs.
 *
 * @concept variational-inference
 */
export const amortisedSpec: VariationalSpec = {
  name: 'svi-amortised',
  description: 'SVI with a neural encoder for the local latents',
  guides: { own: 'amortised' },
  init: false,
  guideKnobs: Object.keys(guides.get('amortised').knobs.spaces),
  estimator: { knob: 'estimator', options: AMORTISED },
  knobs: {
    ...guides.get('amortised').knobs.spaces,
    estimator: choice(Object.keys(AMORTISED), { default: 'stl', label: 'estimator' }),
    numParticles: int(1, 64, { default: 2, label: 'particles' }),
  },
}

/**
 * SVI with a structured, low-rank, full-rank or normalising-flow guide, from the model's graph or the user's choice,
 * optionally started at the Laplace approximation of the model (`init: laplace`). Knobs: the family, what a structured
 * guide's blocks depend on and their covariance, the flow's layer and depth, the low-rank factor's rank, the estimator
 * (`stl`, `trace`, `meanField`) and its particles, the optimiser. The tape is that of the other SVI methods.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name and a guide written by hand.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with structured, full-rank, low-rank or flow guides, optionally Laplace-started.
 * @example
 * ```ts
 * import { structuredSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { add } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const a = sample('a', normal(0, 1)); const b = sample('b', normal(0, 1)); observe('y', normal(add(a, b), 0.5), 1) }
 * session(structuredSviMethod(model), { steps: 10, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function structuredSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, structuredSpec, options)
}

/**
 * SVI with a mixture-of-Gaussians guide whose component is a guide site summed out exactly (`traceEnumElbo`), for
 * posteriors with several modes. Knobs: the number of components, the most joint states, the particles of the continuous
 * draws, the optimiser. The bound is that of the guide's joint of component and latent, below the mixture's own by the
 * information the latent carries about the component. That is the documented bound; the audit measured the objective above
 * the log evidence by about ln K on a unimodal posterior (`docs/probprog/svi-audit.md` gap 1), so the guide's entry in the
 * registry declares `bound: 'none'` until the estimator mathematics is fixed. The tape adds `svi/diag/cells` and `svi/diag/maxWeight`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with a mixture guide whose component is enumerated, for multimodal posteriors.
 * @example
 * ```ts
 * import { mixtureSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(mixtureSviMethod(model), { steps: 10, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function mixtureSviMethod(model: MethodModel, options: VariationalOptions = {}): Made {
  return variationalMethod(model, mixtureSpec, options)
}

/** What an amortised method needs that a knob cannot carry. */
export interface AmortisedMethodOptions {
  readonly name?: string
  /** The local sites the encoder covers (latents of shape `[N]` or `[N, k]` under one plate). */
  readonly sites: readonly string[]
  /** The features of every element of the plate, `[N, d]`. */
  readonly input: () => TensorLike
}

/**
 * SVI with an amortised guide: the local latents of the listed sites come from a neural encoder of each data point's
 * features (hidden layers and width, activation, are knobs), the other sites are mean-field. The encoder's weights are
 * the guide's parameters, so they ride the tape as `svi/params/<site>_enc_<i>` and the posterior of any state reads through the
 * encoder.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - The amortised sites, the features and a name.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Variational inference with a neural encoder for the local latents (amortised inference).
 * @example
 * ```ts
 * import { amortisedSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, plate, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const x = [0.5, -0.3, 1.1]
 * const model = () => plate('n', 3, () => { const z = sample('z', normal(0, 1)); observe('x', normal(z, 0.5), x) })
 * session(amortisedSviMethod(model, { sites: ['z'], input: () => x }), { steps: 5, mode: 'eager' }).status // => 'completed'
 * ```
 */
export function amortisedSviMethod(model: MethodModel, options: AmortisedMethodOptions): Made {
  const program = programOf(model)
  const guide = guides.get('amortised')
  return variationalMethod(model, amortisedSpec, {
    ...(options.name === undefined ? {} : { name: options.name }),
    guideFrom: (c) => guide.make(program, c, { sites: options.sites, input: options.input }) as Model,
  })
}
