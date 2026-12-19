/**
 * The bases for a model with nothing between its input and its answer: a baseline, a closed-form transform, a filter
 * selector. It still declares its channels, as every base requires, and declares them empty
 * (`channels: NOTHING_TO_OBSERVE`): asking such a model for a channel does not compile, and a table with a channel in it
 * is refused here. A model with something to report is made with `observableEstimator`, `observableExplained`,
 * `observable` or `observableTrainer`. The answers of a query are the verbs' own.
 *
 * @index structure Bases for estimators with nothing to observe: a declared, empty channel table.
 */

import type { Json } from '../../base/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import type { Step } from '../../trace/index.ts'
import type { EstimatorSpec, FitOptions, FittedFacts, Hyper, LearnData, Verbs } from '../estimator.ts'
import type { ExplainedFit } from '../explained.ts'
import { type Chain, type ModelChannels, NO_CHANNELS, type NoChannels, type PredictChain } from './observable.ts'
import {
  type DirectValue,
  type ExplainedValue,
  type ObservableDirectEstimator,
  observableEstimator,
  observableExplained,
} from './observable-direct.ts'

/** The channels of a model with nothing to report: both phases declared, and empty. */
export interface NothingToObserve {
  readonly fit: Readonly<Record<string, never>>
  readonly predict: Readonly<Record<string, never>>
}

/**
 * The declaration of a model with nothing to report while it fits or while it predicts.
 *
 * @example
 * ```ts
 * import { NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * Object.keys(NOTHING_TO_OBSERVE.fit).length // => 0
 * ```
 */
export const NOTHING_TO_OBSERVE: NothingToObserve = { fit: {}, predict: {} }

/** The answers of a query of a model with nothing to observe: what its verbs return. */
export type VerbAnswers<V> = (V extends { readonly predict: unknown } ? { readonly predicted: Tensor } : NoChannels) &
  (V extends { readonly predictProba: unknown } ? { readonly proba: Tensor } : NoChannels) &
  (V extends { readonly transform: unknown } ? { readonly transformed: Tensor } : NoChannels)

/**
 * The query chain of a model with nothing between its input and its answer: the answers are its verbs, and there are no
 * channels.
 *
 * @param verbs - The verbs of the fitted model.
 * @returns The chain.
 * @example
 * ```ts
 * import { verbChain } from 'omai-engine/estimator'
 * import { asTensor, mul, toFlat } from 'omai-engine/tensor'
 * import { steps } from 'omai-engine/trace'
 * const chain = verbChain({ transform: (x) => mul(asTensor(x), 2) })
 * toFlat(chain([1, 2], steps()).answers.transformed()) // => [2, 4]
 * ```
 */
export function verbChain<V extends Verbs>(verbs: V): Chain<VerbAnswers<V>, NoChannels> {
  return (x, step) => {
    const { predict, predictProba, transform } = verbs
    const answers: Record<string, Step<unknown>> = {}
    if (predict !== undefined) answers['predicted'] = step('predicted', () => predict(x))
    if (predictProba !== undefined) answers['proba'] = step('proba', () => predictProba(x))
    if (transform !== undefined) answers['transformed'] = step('transformed', () => transform(x))
    // Which answers there are follows the verbs, so the record is built by name.
    return { answers: answers as PredictChain<VerbAnswers<V>, NoChannels>['answers'], channels: {} }
  }
}

/** A {@link EstimatorSpec} with its declaration of nothing to observe. */
export interface DefinedSpec<H extends Hyper, P extends Json, V extends Verbs & FittedFacts>
  extends EstimatorSpec<H, P, V> {
  /** `NOTHING_TO_OBSERVE`: a model with channels is made with `observableEstimator`. */
  readonly channels: NothingToObserve
}

/** A {@link DefinedSpec} whose fit also returns exposition records. */
export interface DefinedExplainedSpec<H extends Hyper, P extends Json, V extends Verbs & FittedFacts>
  extends Omit<DefinedSpec<H, P, V>, 'fit'> {
  fit(data: LearnData, hyper: H, options: FitOptions): ExplainedFit<P>
}

/** An estimator with nothing to observe whose fitted values have the verbs `V`. */
export type DefinedEstimator<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
> = ObservableDirectEstimator<H, DirectValue<P, V>, VerbAnswers<V>, NoChannels, NoChannels>

/** An estimator with nothing to observe whose fits carry exposition records. */
export type DefinedExplainedEstimator<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
> = ObservableDirectEstimator<H, ExplainedValue<P, V>, VerbAnswers<V>, NoChannels, NoChannels>

const NONE: ModelChannels<NoChannels, NoChannels> = { fit: NO_CHANNELS, predict: NO_CHANNELS }

/** What the two bases share of a spec, as a particular of the observable surface. */
function particular<H extends Hyper, P extends Json, V extends Verbs & FittedFacts>(
  spec: Omit<DefinedSpec<H, P, V>, 'fit'>,
  hyper: H,
) {
  return {
    name: spec.name,
    kind: spec.kind,
    defaults: hyper,
    channels: NONE,
    ...(spec.hyperSpace === undefined ? {} : { hyperSpace: spec.hyperSpace }),
    ...(spec.update === undefined ? {} : { update: spec.update }),
    ...(spec.fitTransform === undefined ? {} : { fitTransform: spec.fitTransform }),
    chain: (params: P, h: H): Chain<VerbAnswers<V>, NoChannels> => verbChain(spec.methods(params, h)),
    verbs: (params: P, h: H): V => spec.methods(params, h),
  }
}

/**
 * An estimator with nothing to observe, from a spec and hyperparameters. The fitted value gets the default `score` of its
 * kind when the spec gives none, and `with` re-applies the spec to changed hyperparameters, so every estimator made this
 * way can be cloned, tuned, cross-validated and serialised. It declares its channels, and declares them empty; a model
 * with something to report is made with `observableEstimator`.
 *
 * @param spec - Name, kind, the declaration of nothing to observe, hyperparameter space, `fit` and `methods`.
 * @param hyper - The hyperparameters.
 * @returns The estimator.
 * @concept estimator-protocol
 * @index function Build an estimator with nothing to observe from a spec.
 * @example
 * ```ts
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full, mean, item, toFlat } from 'omai-engine/tensor'
 * const meanRegressor = defineEstimator(
 *   {
 *     name: 'mean',
 *     kind: 'regressor',
 *     channels: NOTHING_TO_OBSERVE,
 *     fit: (data) => ({ mean: item(mean(data.y)) }),
 *     methods: (p) => ({ predict: (x) => full([x.length], p.mean) }),
 *   },
 *   {},
 * )
 * const fitted = meanRegressor.fit({ x: [[0], [1]], y: [1, 3] })
 * fitted.params // => { mean: 2 }
 * toFlat(fitted.predict([[5]])) // => [2]
 * meanRegressor.revive({ mean: 4 }).params // => { mean: 4 }
 * ```
 */
export function defineEstimator<H extends Hyper, P extends Json, V extends Verbs & FittedFacts>(
  spec: DefinedSpec<H, P, V>,
  hyper: H,
): DefinedEstimator<H, P, V> {
  return observableEstimator<H, P, V, VerbAnswers<V>, NoChannels, NoChannels>(
    { ...particular(spec, hyper), fit: (data, h, options) => spec.fit(data, h, options) },
    hyper,
  )
}

/**
 * As {@link defineEstimator}, for a fit that returns exposition records with its parameters: the plain data a view or a
 * sentence of explanation needs (paths, trees, stages, margins). Revived values have no records (only the parameters
 * are serialised).
 *
 * @param spec - As for {@link defineEstimator}, with `fit` returning `{ params, exposition }`.
 * @param hyper - The hyperparameters.
 * @returns The estimator.
 * @concept estimator-protocol
 * @index function Build an estimator with nothing to observe whose fits carry records.
 * @example
 * ```ts
 * import { defineExplainedEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { coefficientTable } from 'omai-engine/exposition'
 * import { full, item, mean } from 'omai-engine/tensor'
 * const meanRegressor = defineExplainedEstimator(
 *   {
 *     name: 'mean',
 *     kind: 'regressor',
 *     channels: NOTHING_TO_OBSERVE,
 *     fit: (data) => {
 *       const m = item(mean(data.y))
 *       return { params: { mean: m }, exposition: [coefficientTable({ names: ['mean'], estimates: [m] })] }
 *     },
 *     methods: (p) => ({ predict: (x) => full([x.length], p.mean) }),
 *   },
 *   {},
 * )
 * const fitted = meanRegressor.fit({ x: [[0], [1]], y: [1, 3] })
 * fitted.exposition[0]?.kind // => 'coefficientTable'
 * meanRegressor.revive({ mean: 4 }).exposition // => []
 * ```
 */
export function defineExplainedEstimator<H extends Hyper, P extends Json, V extends Verbs & FittedFacts>(
  spec: DefinedExplainedSpec<H, P, V>,
  hyper: H,
): DefinedExplainedEstimator<H, P, V> {
  return observableExplained<H, P, V, VerbAnswers<V>, NoChannels, NoChannels>(
    { ...particular(spec, hyper), fit: (data, h, options) => spec.fit(data, h, options) },
    hyper,
  )
}
