/**
 * The estimator protocol every learner in the library follows, scikit-learn's ideas in functional form: an `Estimator`
 * has hyperparameters and an optional tuning space, `fit` returns a new `Fitted` value whose parameters are plain JSON
 * and whose verbs (`predict`, `transform`, `predictProba` and so on) are closures over them, and `channels` lists what
 * it can report, switched on by `withObservables`. Every estimator has both: the bases that make one
 * (`estimator/bases`) require a channel table. Here also cloning, capability guards, serialisation and revival, and the
 * `EstimatorClass` wrapper for `new X().fit(x, y).predict(x)` code.
 *
 * @index structure The estimator protocol: hyperparameters, fitted values with verbs, channels, serialisation.
 */

import { type Json, OmaiError } from '../base/index.ts'
import type { Context } from '../context/index.ts'
import type { Distribution } from '../dists/index.ts'
import { accuracyScore, r2Score } from '../metrics/index.ts'
import type { Key } from '../random/index.ts'
import type { Space } from '../space/index.ts'
import type { Tensor, TensorLike } from '../tensor/index.ts'
import type { ChannelInfo, RunHandle, Subscription, TracePolicy, TraceTarget } from '../trace/index.ts'

/** Hyperparameters: an object of plain values, nested estimators or functions, by name. */
export type Hyper = object

/**
 * What an estimator fits: features `x` and, for supervised learners, targets `y` and sample weights. Every tabular
 * dataset (`RegressionData`, `ClassificationData`) is one.
 */
export interface LearnData {
  /** Features `[n, d]`. */
  readonly x: TensorLike
  /** Targets `[n]` (or `[n, k]`), class labels for classifiers. */
  readonly y?: TensorLike
  /** Sample weights `[n]`. */
  readonly weights?: TensorLike
  /**
   * A known offset `[n]` added to the linear predictor of a generalised linear model (log exposure for counts): the GLM
   * estimators (`linearModel`, `negativeBinomialRegression`) read it, and an estimator without a linear predictor
   * refuses it. Resampling (`takeData`) takes the rows of it with the rest.
   */
  readonly offset?: TensorLike
}

/**
 * The options every `fit` accepts: randomness (section 3.2), what the fit's own tape keeps (`logs`, `inner`) and the
 * caller's run to nest under (`parent`). A fit records to its own tape (`fitted.run`, or its session's); there is no
 * tracer to pass.
 */
export interface FitOptions {
  readonly key?: Key
  readonly ctx?: Context
  /**
   * The caller's run: the fit's run is recorded under it as well, as a child of it, so a composite (a pipeline, a
   * search, a cross-validation, an ensemble) and its parts make one tree of runs. The fit's own tape (`fitted.run`)
   * stays as it is.
   */
  readonly parent?: RunHandle
  /**
   * Whether to record how training went in the exposition (a decision surface at each step, say): default true. Fits
   * inside model selection (folds, trials) pass false, so a search does not pay for records nobody reads. A fit with
   * `explain: false` also keeps only what its estimator's `withObservables` switched on, as a member does.
   */
  readonly explain?: boolean
  /**
   * For estimators on the log contract (`lib/estimator/bases`): what the fit's session keeps (default the method's
   * `defaults`, or only what `withObservables` switched on for a member or when `explain` is false).
   */
  readonly logs?: Subscription
  /**
   * What the runs inside the fit keep (an inner solve): a policy, or `off`. Without it an inner solve shares the fit's
   * subscription: its `run` and `end` are on the fit's tape, and what it reports under the fit's own paths. The fit of
   * a member, which keeps a tape of its own, is put on the fit's tape as that tape is (what its own estimator chose),
   * unless `inner` (or `members`) is `off`.
   */
  readonly inner?: TracePolicy | 'off'
  /**
   * Fitted as a member of a composite (a fold of a cross-validation, a candidate of a search, a step of a pipeline, a model
   * of an ensemble): the fit keeps what its estimator's `withObservables` switched on and nothing else (its run and end
   * always), whatever `explain` is. `innerFitOptions` sets it; a composite never switches a member's channels on or off.
   */
  readonly member?: boolean
  /**
   * For a composite: `off` keeps nothing of its members' fits on its tape, not even their run and end (their own tapes
   * keep only those). The composite's own records (its scores by fold or candidate) are kept all the same.
   */
  readonly members?: 'off'
  /**
   * Rows held out by the caller to watch the fit on, never trained on (a cross-validation's test fold, under
   * `validateOnHeldOut`): a trainer reports its `eval/` channels on them in place of a split of its own
   * (`validationFraction`), and refuses a callback that would act on them (an early stop, a plateau schedule, a best
   * checkpoint on a validation metric). An estimator that watches no validation rows does not read them.
   */
  readonly validation?: LearnData
}

/**
 * The options of a learn call that is not a fit (a search, a cross-validation, an explainer, a drift detector, a
 * coreset): a fit's options, and where the call's own run goes, as for `runAlgorithm`: on a tracer under its policy, or
 * under the caller's run (`parent`). A call returns a result, not a fitted model with a tape of its own.
 */
export interface CallOptions extends FitOptions, TraceTarget {}

/** What an estimator learns to do. */
export type EstimatorKind = 'regressor' | 'classifier' | 'transformer' | 'clusterer' | 'density' | 'outlier' | 'other'

/** The verbs of section 2 a fitted estimator may offer. Each maps new data to a tensor and never mutates. */
export interface Verbs {
  /** Point predictions `[m]` (labels for classifiers). */
  readonly predict?: (x: TensorLike) => Tensor
  /** Class probabilities `[m, k]`, columns in the order of `classes`. */
  readonly predictProba?: (x: TensorLike) => Tensor
  /** Decision scores: `[m]` for binary problems (positive class), `[m, k]` otherwise. */
  readonly decisionFunction?: (x: TensorLike) => Tensor
  /** The full predictive distribution (batched over the `m` rows). */
  readonly predictDistribution?: (x: TensorLike) => Distribution
  /** Map data forwards. */
  readonly transform?: (x: TensorLike) => Tensor
  /** Map transformed data back. */
  readonly inverseTransform?: (x: TensorLike) => Tensor
  /** The default metric on data (accuracy for classifiers, R^2 for regressors), higher is better. */
  readonly score?: (data: LearnData) => number
}

/** Facts about a fitted estimator that the toolkit reads (selection, inspection, feature names). */
export interface FittedFacts {
  /** The number of features seen in `fit`. */
  readonly nFeaturesIn?: number
  /** The class labels, sorted, for classifiers. */
  readonly classes?: readonly number[]
  /** One importance per input feature (|coefficients|, impurity decrease): what RFE and `selectFromModel` rank. */
  readonly featureImportances?: readonly number[]
  /** The names of the output features of a transformer, given the input names. */
  readonly featureNamesOut?: (input?: readonly string[]) => string[]
}

/**
 * A fitted estimator: the estimator's name and kind, its learnt parameters as plain JSON (serialisable, see
 * {@link serialiseFitted}) and the verbs as functions closed over those parameters.
 */
export interface Fitted<P extends Json = Json> extends Verbs, FittedFacts {
  readonly estimator: string
  readonly kind: EstimatorKind
  readonly params: P
}

/** What an estimator can report, by phase and name, whichever estimator it is. */
export interface AnyChannels {
  /** What a fit can report. */
  readonly fit: Readonly<Record<string, ChannelInfo>>
  /** What a query can report. */
  readonly predict: Readonly<Record<string, ChannelInfo>>
}

/**
 * A choice of channels for an estimator whose names are not known where it is used: `'all'` of a phase, or choices by
 * name. An estimator of a known type checks the names; here they cannot be.
 */
export interface AnyChannelChoice {
  readonly fit?: 'all' | object
  readonly predict?: 'all' | object
}

/**
 * What fitting an estimator gives, as its own type has it: for an estimator with channels, a fitted model whose tape
 * reads with their names and types. A wrapper that hands back a model it fitted uses it.
 */
export type FittedOf<E extends Estimator> = ReturnType<E['fit']>

/**
 * The models a composite fitted, by name, each as its estimator fits it, from the list of `[name, estimator, ...]`
 * entries it was given. An entry without an estimator (a passthrough, a resampler) has none. A list whose length is not
 * known to the compiler gives a record of any fitted model.
 */
export type FittedByName<S extends readonly (readonly [string, unknown, ...unknown[]])[]> = number extends S['length']
  ? Readonly<Record<string, Fitted>>
  : {
      readonly [E in S[number] as Extract<E[1], Estimator> extends never ? never : E[0]]: FittedOf<
        Extract<E[1], Estimator>
      >
    }

/**
 * The estimator contract (section 3.7): a name, the hyperparameters it was made with, an optional `hyperSpace` for
 * tuning, `fit` returning a new {@link Fitted} value (never mutating), `revive` rebuilding a fitted value from its
 * parameters, `with` returning a copy with some hyperparameters changed, and the observable surface: `channels`, what
 * it can report, and `withObservables`, which switches some on.
 */
export interface Estimator<H extends Hyper = Hyper, F extends Fitted = Fitted> {
  readonly name: string
  readonly kind: EstimatorKind
  readonly hyper: H
  readonly hyperSpace?: Space
  fit(data: LearnData, options?: FitOptions): F
  revive(params: Json): F
  with(changes: Readonly<Record<string, unknown>>): Estimator<H, F>
  /** What it can report, by phase and name. A model with nothing between its input and its answer lists nothing. */
  readonly channels: AnyChannels
  /** The same estimator with these channels switched on and every other off: a new model. */
  withObservables(choices: AnyChannelChoice): Estimator<H, Fitted>
  /**
   * Fit and return the transform of the training data, when that differs from `fit(data).transform(data.x)` (a
   * cross-fitted target encoding); pipelines call it for intermediate steps.
   */
  readonly fitTransform?: (
    data: LearnData,
    options?: FitOptions,
  ) => { readonly fitted: F; readonly transformed: Tensor }
}

/**
 * How to build an estimator: a base (`defineEstimator`, with the channels declared) turns a spec and hyperparameters
 * into an {@link Estimator}.
 */
export interface EstimatorSpec<H extends Hyper, P extends Json, V extends Verbs & FittedFacts> {
  readonly name: string
  readonly kind: EstimatorKind
  /** The tunable hyperparameters, given the current ones. */
  readonly hyperSpace?: (hyper: H) => Space
  /** Learn the parameters (plain JSON). */
  fit(data: LearnData, hyper: H, options: FitOptions): P
  /** The verbs and facts of a fitted value, from its parameters. */
  methods(params: P, hyper: H): V
  /** Apply hyperparameter changes (default: a shallow merge); composites route `step.param` keys here. */
  update?(hyper: H, changes: Readonly<Record<string, unknown>>): H
  /** The transform of the training data, when it is not `transform(data.x)` (cross-fitting). */
  fitTransform?(fitted: Fitted<P> & V, data: LearnData): Tensor
}

function defaultScore(kind: EstimatorKind, verbs: Verbs): ((data: LearnData) => number) | undefined {
  const predict = verbs.predict
  if (predict === undefined) return undefined
  if (kind === 'classifier') {
    return (data) => accuracyScore(requireTargets(data, 'score'), predict(data.x), optionalWeights(data)).estimate.value
  }
  if (kind === 'regressor') {
    return (data) => r2Score(requireTargets(data, 'score'), predict(data.x), optionalWeights(data)).estimate.value
  }
  return undefined
}

/**
 * Verbs `V` of a kind `K` with the kind's default score: `score` is there (not optional) when the verbs predict and
 * the kind has a default (a classifier or a regressor), and stays as the verbs had it otherwise.
 */
export type WithDefaultScore<K extends EstimatorKind, V extends Verbs> = V &
  (V extends { readonly predict: (x: TensorLike) => Tensor }
    ? K extends 'classifier' | 'regressor'
      ? { readonly score: (data: LearnData) => number }
      : { readonly score?: (data: LearnData) => number }
    : { readonly score?: (data: LearnData) => number })

/**
 * The verbs with the default `score` of the kind added when they lack one (accuracy for classifiers, R^2 for
 * regressors): what the bases do for their fitted values, for estimators that build their verbs themselves. With the
 * kind written as a literal and a `predict`, the type says `score` is there, so a caller writes `fitted.score(data)`.
 *
 * @param kind - The estimator's kind.
 * @param verbs - The verbs (and facts) of a fitted value.
 * @returns The same verbs plus `score`, when the kind has a default and the verbs predict.
 * @example
 * ```ts
 * import { withDefaultScore } from 'omai-engine/estimator'
 * const verbs = withDefaultScore('regressor', { predict: (x) => x })
 * verbs.score({ x: [1, 2], y: [1, 2] }) // => 1
 * ```
 */
export function withDefaultScore<K extends EstimatorKind, V extends Verbs>(kind: K, verbs: V): WithDefaultScore<K, V> {
  const score = verbs.score ?? defaultScore(kind, verbs)
  return (score === undefined ? verbs : { ...verbs, score }) as WithDefaultScore<K, V>
}

function optionalWeights(data: LearnData): { readonly sampleWeight?: TensorLike } {
  return data.weights === undefined ? {} : { sampleWeight: data.weights }
}

/**
 * The targets of a dataset, or a clear error when a supervised step is given none.
 *
 * @param data - The data.
 * @param who - The caller (for the error).
 * @returns `data.y`.
 * @throws OmaiError with code `value` when `y` is missing.
 * @example
 * ```ts
 * import { requireTargets } from 'omai-engine/estimator'
 * requireTargets({ x: [[1]], y: [2] }, 'demo') // => [2]
 * requireTargets({ x: [[1]] }, 'demo') // => throws value
 * ```
 */
export function requireTargets(data: LearnData, who: string): TensorLike {
  if (data.y === undefined) throw new OmaiError('value', `${who}: this step needs targets y`)
  return data.y
}

/**
 * A copy of an estimator with some hyperparameters changed (sklearn's `clone` plus `set_params`): the original is
 * untouched, and nothing fitted is carried over.
 *
 * @param estimator - The estimator.
 * @param changes - Hyperparameters to change (composites accept `step.param` keys).
 * @returns The new estimator.
 * @index function Copy an estimator with some hyperparameters changed.
 * @example
 * ```ts
 * import { cloneEstimator } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * cloneEstimator(standardScaler(), { withMean: false }).hyper.withMean // => false
 * ```
 */
export function cloneEstimator<E extends Estimator>(estimator: E, changes: Readonly<Record<string, unknown>> = {}): E {
  // `with` gives the same estimator with other hyperparameters, its channels with it.
  return estimator.with(changes) as E
}

/** `T` without the members named `K`, its other members and index signature as they are. */
type Without<T, K> = { [P in keyof T as P extends K ? never : P]: T[P] }

/**
 * A wrapper whose hyperparameter `F` is typed as the very model given to it, `M`, so that
 * `wrapper.hyper.estimator.channels` lists that model's channels and `withObservables` on it knows their names. `with`
 * and `withObservables` on the wrapper give its plain type again, in which the model is any {@link Estimator}.
 */
export type Holding<W extends { readonly hyper: object }, M, F extends string = 'estimator'> = Without<W, 'hyper'> & {
  readonly hyper: Without<W['hyper'], F> & Readonly<Record<F, M>>
}

/**
 * `wrapper`, typed as holding `model` under `hyper[field]`, after checking that it does: the last line of a wrapper's
 * factory.
 *
 * @param wrapper - The estimator made.
 * @param field - The hyperparameter that holds the model.
 * @param model - The model the caller gave; `undefined` when the wrapper chose its own, which is not checked.
 * @returns The same estimator.
 * @throws OmaiError with code `value` when the wrapper holds another model.
 * @example
 * ```ts
 * import { dummyClassifier, oneVsRest } from 'omai-engine/learn'
 * import { holding } from 'omai-engine/estimator'
 * const base = dummyClassifier()
 * holding(oneVsRest({ estimator: base }), 'estimator', base).hyper.estimator === base // => true
 * holding(oneVsRest({ estimator: base }), 'estimator', dummyClassifier()) // => throws value
 * ```
 */
export function holding<W extends { readonly name: string; readonly hyper: object }, M, F extends string>(
  wrapper: W,
  field: F,
  model: M | undefined,
): Holding<W, M, F> {
  const made: unknown = wrapper
  if (!holds<Holding<W, M, F>>(made, wrapper.hyper, field, model))
    throw new OmaiError('value', `${wrapper.name}: hyper.${field} is not the model given`)
  return made
}

// The one narrowing: `made` is the wrapper whose hyperparameters are `hyper`, and the field is compared.
function holds<R>(made: unknown, hyper: object, field: string, model: unknown): made is R {
  return model === undefined || (hyper as Readonly<Record<string, unknown>>)[field] === model
}

/**
 * Whether a value follows the estimator contract.
 *
 * @param x - Any value.
 * @returns `true` for an estimator.
 * @example
 * ```ts
 * import { isEstimator } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * isEstimator(standardScaler()) // => true
 * isEstimator({ fit: 1 }) // => false
 * ```
 */
export function isEstimator(x: unknown): x is Estimator {
  if (typeof x !== 'object' || x === null) return false
  const e = x as Partial<Estimator>
  return (
    typeof e.name === 'string' &&
    typeof e.fit === 'function' &&
    typeof e.revive === 'function' &&
    typeof e.with === 'function' &&
    typeof e.withObservables === 'function' &&
    typeof e.channels === 'object'
  )
}

/** A fitted value known to offer one verb. */
export type With<V extends keyof Verbs> = Fitted & Required<Pick<Verbs, V>>

/**
 * Whether a fitted value offers a verb (a capability guard).
 *
 * @param fitted - The fitted value.
 * @param verb - The verb.
 * @returns `true` when the verb is available; the type narrows.
 * @example
 * ```ts
 * import { can } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * const f = standardScaler().fit({ x: [[1], [3]] })
 * can(f, 'inverseTransform') // => true
 * can(f, 'predictProba') // => false
 * ```
 */
export function can<V extends keyof Verbs>(fitted: Fitted, verb: V): fitted is With<V> {
  return typeof fitted[verb] === 'function'
}

/**
 * A verb of a fitted value, or a clear error naming the estimator and the caller.
 *
 * @param fitted - The fitted value.
 * @param verb - The verb.
 * @param who - The caller (for the error).
 * @returns The verb's function.
 * @throws OmaiError with code `value` when the estimator lacks the verb.
 * @example
 * ```ts
 * import { requireVerb } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * const f = standardScaler().fit({ x: [[1], [3]] })
 * typeof requireVerb(f, 'transform', 'demo') // => 'function'
 * requireVerb(f, 'predict', 'demo') // => throws value
 * ```
 */
export function requireVerb<V extends keyof Verbs>(fitted: Fitted, verb: V, who: string): NonNullable<Verbs[V]> {
  const f = fitted[verb]
  if (typeof f !== 'function') {
    throw new OmaiError('value', `${who}: ${fitted.estimator} has no ${verb}`, { estimator: fitted.estimator })
  }
  return f as NonNullable<Verbs[V]>
}

/**
 * Whether a fitted value is a classifier (it has classes and predicts labels).
 *
 * @param fitted - The fitted value.
 * @returns `true` for classifiers.
 * @example
 * ```ts
 * import { isClassifier } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * isClassifier(standardScaler().fit({ x: [[1], [3]] })) // => false
 * ```
 */
export function isClassifier(fitted: Fitted): boolean {
  return fitted.kind === 'classifier' && fitted.classes !== undefined
}

/** A fitted value as JSON: the estimator's name and its parameters. */
export interface SerialisedFitted {
  readonly estimator: string
  readonly params: Json
}

/**
 * A fitted value as JSON (its verbs are rebuilt by {@link revive}).
 *
 * @param fitted - The fitted value.
 * @returns `{ estimator, params }`.
 * @example
 * ```ts
 * import { serialiseFitted } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * serialiseFitted(standardScaler().fit({ x: [[1], [3]] })).estimator // => 'standard-scaler'
 * ```
 */
export function serialiseFitted(fitted: Fitted): SerialisedFitted {
  return { estimator: fitted.estimator, params: fitted.params }
}

/**
 * Rebuild a fitted value from JSON, with the estimator that made it (after `JSON.parse`, a worker message or storage).
 *
 * @param estimator - The estimator (same name and hyperparameters as at fit time).
 * @param json - What {@link serialiseFitted} produced.
 * @returns The fitted value with its verbs.
 * @throws OmaiError with code `value` when the names differ.
 * @example
 * ```ts
 * import { revive, serialiseFitted } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const est = standardScaler()
 * const json = JSON.parse(JSON.stringify(serialiseFitted(est.fit({ x: [[1], [3]] }))))
 * toArray(revive(est, json).transform([[3]])) // => [[1]]
 * ```
 */
export function revive<H extends Hyper, F extends Fitted>(estimator: Estimator<H, F>, json: SerialisedFitted): F {
  if (json.estimator !== estimator.name) {
    throw new OmaiError('value', `revive: parameters of ${json.estimator} given to ${estimator.name}`)
  }
  return estimator.revive(json.params)
}

/**
 * The base of sklearn-style class wrappers: `new EstimatorClass(est).fit(x, y).predict(x)`. The wrapper holds the
 * latest fitted value (the only mutable state, replaced on every `fit`); the functional estimator underneath is
 * unchanged. Subclasses fix the estimator in their constructor (`class StandardScaler extends EstimatorClass`).
 *
 * @concept estimator-protocol
 * @example
 * ```ts
 * import { EstimatorClass } from 'omai-engine/estimator'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const scaler = new EstimatorClass(standardScaler())
 * toArray(scaler.fitTransform([[1], [3]])) // => [[-1], [1]]
 * scaler.getParams().withMean // => true
 * ```
 */
export class EstimatorClass<H extends Hyper = Hyper, F extends Fitted = Fitted> {
  /** The functional estimator. */
  estimator: Estimator<H, F>
  /** The latest fitted value, if any. */
  fitted: F | undefined

  /**
   * Wrap an estimator.
   *
   * @param estimator - The functional estimator.
   */
  constructor(estimator: Estimator<H, F>) {
    this.estimator = estimator
    this.fitted = undefined
  }

  /** The fitted value, or an error when `fit` has not been called. */
  get model(): F {
    if (this.fitted === undefined) throw new OmaiError('value', `${this.estimator.name}: call fit first`)
    return this.fitted
  }

  /**
   * Fit on features and optional targets.
   *
   * @param x - Features.
   * @param y - Targets.
   * @param options - Weights, randomness and tracing.
   * @returns This wrapper.
   */
  fit(x: TensorLike, y?: TensorLike, options: FitOptions & { readonly weights?: TensorLike } = {}): this {
    const { weights, ...rest } = options
    this.fitted = this.estimator.fit(
      { x, ...(y === undefined ? {} : { y }), ...(weights === undefined ? {} : { weights }) },
      rest,
    )
    return this
  }

  /**
   * Predictions of the fitted model.
   *
   * @param x - Features.
   * @returns Predictions.
   */
  predict(x: TensorLike): Tensor {
    return requireVerb(this.model, 'predict', 'predict')(x)
  }

  /**
   * Class probabilities of the fitted model.
   *
   * @param x - Features.
   * @returns Probabilities.
   */
  predictProba(x: TensorLike): Tensor {
    return requireVerb(this.model, 'predictProba', 'predictProba')(x)
  }

  /**
   * Decision scores of the fitted model.
   *
   * @param x - Features.
   * @returns Scores.
   */
  decisionFunction(x: TensorLike): Tensor {
    return requireVerb(this.model, 'decisionFunction', 'decisionFunction')(x)
  }

  /**
   * Transform data with the fitted model.
   *
   * @param x - Features.
   * @returns Transformed features.
   */
  transform(x: TensorLike): Tensor {
    return requireVerb(this.model, 'transform', 'transform')(x)
  }

  /**
   * Map transformed data back.
   *
   * @param x - Transformed features.
   * @returns Features.
   */
  inverseTransform(x: TensorLike): Tensor {
    return requireVerb(this.model, 'inverseTransform', 'inverseTransform')(x)
  }

  /**
   * Fit, then transform the same data.
   *
   * @param x - Features.
   * @param y - Targets.
   * @returns Transformed features.
   */
  fitTransform(x: TensorLike, y?: TensorLike): Tensor {
    return this.fit(x, y).transform(x)
  }

  /**
   * The default metric of the fitted model.
   *
   * @param x - Features.
   * @param y - Targets.
   * @returns The score (higher is better).
   */
  score(x: TensorLike, y: TensorLike): number {
    return requireVerb(this.model, 'score', 'score')({ x, y })
  }

  /** The hyperparameters. */
  getParams(): H {
    return this.estimator.hyper
  }

  /**
   * Change hyperparameters (dropping the fitted model).
   *
   * @param changes - Hyperparameters to change.
   * @returns This wrapper.
   */
  setParams(changes: Readonly<Record<string, unknown>>): this {
    this.estimator = this.estimator.with(changes)
    this.fitted = undefined
    return this
  }
}
