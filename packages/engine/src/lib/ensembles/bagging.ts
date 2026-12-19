/**
 * Bagging (bootstrap aggregation, as scikit-learn's `BaggingClassifier` and `BaggingRegressor`) on the iterative base:
 * any estimator of the library as the member (a decision tree by default), fitted on bootstrap samples of the rows, one
 * member per step, with predictions averaged (probabilities for classifiers, values for regressors). Pasting (samples
 * without replacement) and random subspaces (each member sees a random subset of the features) are modes. With its
 * channels switched on a fit reports the out-of-bag error as members are added, which is the variance reduction made
 * visible.
 */

import type { Json } from '../base/index.ts'
import { argmaxOf } from '../base/index.ts'
import { categorical, type Distribution, normal } from '../dists/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
} from '../estimator/bases/observable.ts'
import {
  type Estimator,
  type Fitted,
  type FittedFacts,
  type Holding,
  holding,
  type LearnData,
  type Verbs,
  withDefaultScore,
} from '../estimator/estimator.ts'
import { classNamesOf, decisionSurfaceOf, featureNamesOf } from '../estimator/explained.ts'
import { fittedEnd, innerFitOptions } from '../estimator/members.ts'
import { checkOptions } from '../estimator/options.ts'
import { encodeLabels, fromView, matrixView, takeColumns, takeData, targetVector } from '../estimator/validation.ts'
import type { Exposition } from '../exposition/index.ts'
import { type BalancedBagOptions, balancedBag } from '../learn/preprocessing/resampling.ts'
import { foldIn, type Key, subsample } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import { fromStorage, stack, type Tensor, type TensorLike, take, toFlat } from '../tensor/index.ts'
import { type Contract, channelWriter, defineContract, derived, type RunHandle } from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/decision-tree.ts'
import { fittedTreeRecord, isFittedTree } from '../trees/tree.ts'
import { memberProba, stagesFromRun } from './_stages.ts'
import {
  type AveragingMember,
  type AveragingPath,
  type AveragingState,
  averagingAlgorithm,
  averagingStages,
} from './averaging.ts'
import {
  type BaggingFitChannels,
  baggingChannels,
  baggingPredictChannels,
  type EnsembleAnswers,
  type MemberChannels,
} from './channels.ts'

/** Hyperparameters of the bagging ensembles. */
export interface BaggingHyper {
  /** The member estimator (default a decision tree). */
  readonly estimator: Estimator
  readonly nEstimators: number
  /** Rows per sample, as a fraction (default 1). */
  readonly maxSamples: number
  /** Features per member, as a fraction, or a count when above 1 (random subspaces; default all). */
  readonly maxFeatures: number
  /** Sample with replacement (otherwise every member sees all rows, or a sample without replacement when `maxSamples` < 1). */
  readonly bootstrap: boolean
  /** Balance each member's sample by random under-sampling (as imbalanced-learn's balanced bagging), see {@link balancedBag}. */
  readonly balance?: BalancedBagOptions
}

/** One member of a bagged ensemble: the features it saw and its parameters. */
export type BaggedMember = { readonly features: number[]; readonly params: Json }

/** Parameters of a fitted bagging ensemble. */
export type BaggingParams = {
  readonly members: BaggedMember[]
  readonly classes: number[]
  readonly nFeatures: number
  /** The out-of-bag score (accuracy or R^2) of the whole ensemble, when members were sampled. */
  readonly oobScore: number | null
}

/** Verbs and facts of a fitted bagging ensemble. */
export interface BaggingVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly predictDistribution: (x: TensorLike) => Distribution
  readonly nFeaturesIn: number
}

/**
 * The paths bagging logs and declares: the averaging ensemble's and the derived `model/memberSurface`.
 *
 * @example
 * ```ts
 * import type { BaggingPath } from 'omai-engine/ensembles'
 * const path: BaggingPath = 'model/memberSurface'
 * path // => 'model/memberSurface'
 * ```
 */
export type BaggingPath = AveragingPath | 'ensemble/tree' | 'model/memberSurface'

/** A bagging estimator of either task: the observable base over the averaging state. */
export type BaggingEstimator = ObservableEstimator<
  BaggingHyper,
  AveragingState<BaggedMember>,
  BaggingParams,
  BaggingVerbs,
  BaggingPath,
  EnsembleAnswers,
  BaggingFitChannels,
  MemberChannels
>

/** A bagging classifier: its queries answer `proba` as well. */
export type BaggingClassifierEstimator = ObservableEstimator<
  BaggingHyper,
  AveragingState<BaggedMember>,
  BaggingParams,
  BaggingVerbs,
  BaggingPath,
  ClassifierAnswers,
  BaggingFitChannels,
  MemberChannels
>

/** The columns of learning data at some feature indices. */
function columnsOf(data: LearnData, features: readonly number[]): LearnData {
  const m = matrixView(data.x, 'bagging', { allowNaN: true })
  return { ...data, x: fromView(takeColumns(m, features)) }
}

/** A member as a fitted value over all the features (it looks at its own subset). */
function memberFitted(estimator: Estimator, member: BaggedMember): Fitted {
  const inner = estimator.revive(member.params)
  const project = (x: TensorLike): Tensor =>
    fromView(takeColumns(matrixView(x, 'bagging', { allowNaN: true }), member.features))
  return {
    ...inner,
    ...(inner.predict === undefined
      ? {}
      : { predict: (x: TensorLike) => (inner.predict as Verbs['predict'] & object)(project(x)) }),
    ...(inner.predictProba === undefined
      ? {}
      : { predictProba: (x: TensorLike) => (inner.predictProba as Verbs['predictProba'] & object)(project(x)) }),
  }
}

/** The mean and standard deviation across members of their outputs. */
function spread(outs: readonly Float64Array[]): { readonly mean: Float64Array; readonly sd: Float64Array } {
  const len = outs[0]?.length ?? 0
  const mean = new Float64Array(len)
  for (const o of outs) for (let i = 0; i < len; i++) mean[i] = (mean[i] ?? 0) + (o[i] ?? 0) / outs.length
  const sd = new Float64Array(len)
  for (const o of outs)
    for (let i = 0; i < len; i++) sd[i] = (sd[i] ?? 0) + ((o[i] ?? 0) - (mean[i] ?? 0)) ** 2 / outs.length
  return { mean, sd: sd.map(Math.sqrt) }
}

/** The members' values `[queries, members]` as one vector per member. */
function memberValues(table: Tensor): Float64Array[] {
  const [, members = 0] = table.shape
  return Array.from({ length: members }, (_, s) => Float64Array.from(toFlat(take(table, s, 1) as Tensor)))
}

/** Prediction of a fitted bagging ensemble: what each member says, and the mean of it. */
function baggingChain(
  p: BaggingParams,
  classifier: boolean,
  members: readonly Fitted[],
): Chain<EnsembleAnswers, MemberChannels> {
  const k = p.classes.length
  return (x, step) => {
    if (!classifier) {
      const outs = step('members', () =>
        members.map((f) => Float64Array.from(toFlat((f.predict as NonNullable<Verbs['predict']>)(x)))),
      )
      const predicted = step('predicted', () => {
        const { mean } = spread(outs())
        return fromStorage(mean, [mean.length], 'float64')
      })
      const table = step(
        'table',
        () =>
          stack(
            outs().map((o) => fromStorage(o, [o.length], 'float64')),
            1,
          ) as Tensor<'float64'>,
      )
      return { answers: { predicted }, channels: { 'query/members': table } }
    }
    const outs = step('members', () => members.map((f) => memberProba(f, x, p.classes)))
    const proba = step('proba', () => {
      const { mean } = spread(outs())
      return fromStorage(mean, [mean.length / k, k], 'float64')
    })
    const predicted = step('predicted', () => {
      const pr = proba()
      const m = pr.shape[0] ?? 0
      return fromStorage(
        Float64Array.from({ length: m }, (_, i) => p.classes[argmaxOf(pr.data.subarray(i * k, (i + 1) * k))] ?? 0),
        [m],
        'float64',
      )
    })
    const table = step(
      'table',
      () =>
        stack(
          outs().map((o) => fromStorage(o, [o.length / k, k], 'float64')),
          1,
        ) as Tensor<'float64'>,
    )
    return { answers: { predicted, proba }, channels: { 'query/members': table } }
  }
}

/**
 * The bagging estimator under a name: the engine of {@link baggingClassifier}, {@link baggingRegressor} and the
 * balanced ensembles built on it.
 *
 * @param name - The estimator's name.
 * @param classifier - Classification (probabilities averaged) or regression.
 * @param defaults - The hyperparameters in full.
 * @returns The estimator.
 * @example
 * ```ts
 * import { baggingEstimator } from 'omai-engine/ensembles'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const estimator = baggingEstimator('my-bagging', true, {
 *   estimator: decisionTreeClassifier({ record: 0 }),
 *   nEstimators: 3,
 *   maxSamples: 1,
 *   maxFeatures: 1,
 *   bootstrap: true,
 * })
 * estimator.name // => 'my-bagging'
 * ```
 */
export function baggingEstimator(name: string, classifier: boolean, defaults: BaggingHyper): BaggingEstimator {
  const classesOf = (data: LearnData): readonly number[] => (classifier ? encodeLabels(data.y ?? [], name).classes : [])
  const fitChannels = baggingChannels(classifier)
  const memberOf = (data: LearnData, h: BaggingHyper): AveragingMember<BaggedMember, 'ensemble/tree'> => {
    const d = matrixView(data.x, name, { allowNaN: true }).d
    const classes = classesOf(data)
    const features = featureNamesOf(data, d)
    const classNames = classifier ? classNamesOf(data, classes) : undefined
    // The criterion a member tree was grown by, from the estimator's options.
    const criterion = String((h.estimator.hyper as { readonly criterion?: unknown } | undefined)?.criterion ?? '')
    const nf = h.maxFeatures <= 1 ? Math.max(1, Math.round(h.maxFeatures * d)) : Math.min(d, Math.round(h.maxFeatures))
    const fitMember = (counts: Float64Array, key: Key, parent?: RunHandle) => {
      const rows: number[] = []
      counts.forEach((c, i) => {
        for (let r = 0; r < c; r++) rows.push(i)
      })
      const features =
        nf >= d ? Array.from({ length: d }, (_, j) => j) : Array.from(toFlat(subsample(foldIn(key, 2), d, nf)))
      const fitted = h.estimator.fit(
        columnsOf(takeData(data, rows), features),
        innerFitOptions({}, foldIn(key, 3), parent),
      )
      const end = fittedEnd(fitted)
      return { params: { features, params: fitted.params }, ...(end === undefined ? {} : { end }) }
    }
    return {
      fit: (counts, key: Key, parent) => fitMember(counts, key, parent).params,
      fitMember,
      outputs: (m) => {
        const f = memberFitted(h.estimator, m)
        return classifier
          ? memberProba(f, data.x, classes)
          : Float64Array.from(toFlat((f.predict as NonNullable<Verbs['predict']>)(data.x)))
      },
      // A member that is a tree goes on the tape as a tree record over the features it saw.
      after: (members, ctx) => {
        const added = members.at(-1)
        if (added === undefined || !isFittedTree(added.params)) return
        const tree = added.params
        channelWriter(ctx, fitChannels)('ensemble/tree', () =>
          fittedTreeRecord(tree, {
            criterion,
            features: added.features.map((j) => features[j] ?? `x${j}`),
            ...(classNames === undefined ? {} : { classes: classNames }),
          }),
        )
      },
    }
  }
  return observable<
    BaggingHyper,
    AveragingState<BaggedMember>,
    BaggingParams,
    BaggingVerbs,
    BaggingPath,
    EnsembleAnswers,
    BaggingFitChannels,
    MemberChannels
  >(
    {
      channels: { fit: fitChannels, predict: baggingPredictChannels(classifier) },
      // A tree record per step is large: the run's header declares it only when it is switched on.
      onRequest: ['ensemble/tree'],
      name,
      kind: classifier ? 'classifier' : 'regressor',
      defaults,
      hyperSpace: (h) =>
        dict({
          nEstimators: int(1, Math.max(200, h.nEstimators), { default: h.nEstimators, label: 'members' }),
          maxSamples: real(0.1, 1, { default: h.maxSamples, label: 'sample fraction' }),
        }),
      algorithm: (data, h) => {
        const classes = classesOf(data)
        const y = classifier ? encodeLabels(data.y ?? [], name).codes : targetVector(data.y ?? [], name)
        // Only a balanced bag reads the label of each row, and the classes are looked up once, not once per row.
        const labels = h.balance === undefined ? [] : Array.from(y, (code) => classes[code] ?? code)
        // The estimator declares what a step writes by its typed channels, not by the algorithm's schema.
        const { schema: _declared, ...steps } = averagingAlgorithm(
          name,
          { y, k: classes.length },
          {
            nEstimators: h.nEstimators,
            bootstrap: h.bootstrap,
            maxSamples: h.maxSamples <= 1 ? h.maxSamples * y.length : h.maxSamples,
            ...(h.balance === undefined
              ? {}
              : {
                  balance: (counts, key) => balancedBag(labels, counts, h.balance as BalancedBagOptions, key),
                }),
          },
          memberOf(data, h),
        )
        return steps
      },
      params: (state, data) => ({
        members: [...state.members],
        classes: [...classesOf(data)],
        nFeatures: matrixView(data.x, name, { allowNaN: true }).d,
        oobScore: Number.isFinite(state.oobScores.at(-1)) ? (state.oobScores.at(-1) as number) : null,
      }),
      chain: (p, h) =>
        baggingChain(
          p,
          classifier,
          p.members.map((m) => memberFitted(h.estimator, m)),
        ),
      verbs: (p, _h, chain) => {
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        if (!classifier)
          return withDefaultScore('regressor', {
            predict,
            predictDistribution: (x: TensorLike) => {
              const { mean, sd } = spread(memberValues(chain(x).channels['query/members']()))
              return normal(
                fromStorage(mean, [mean.length], 'float64'),
                fromStorage(
                  sd.map((v) => Math.max(v, 1e-12)),
                  [mean.length],
                  'float64',
                ),
              )
            },
            nFeaturesIn: p.nFeatures,
          })
        const proba = (x: TensorLike): Tensor => chain(x).answers.proba?.() as Tensor
        return withDefaultScore('classifier', {
          predict,
          predictProba: proba,
          predictDistribution: (x: TensorLike) => categorical({ probs: proba(x) }),
          classes: p.classes,
          nFeaturesIn: p.nFeatures,
        })
      },
      maxSteps: (h) => h.nEstimators,
      contract: (data, h): Contract<AveragingState<BaggedMember>, BaggingPath> => {
        const features = featureNamesOf(data, matrixView(data.x, name, { allowNaN: true }).d)
        const classes = classifier ? classNamesOf(data, classesOf(data)) : undefined
        // The fit channels are declared in `channels`; here is what is computed from the state when asked for.
        return defineContract({
          'model/memberSurface': derived<AveragingState<BaggedMember>>({
            description: 'the decision surface of one member (args: member, resolution), beside the average’s',
            cost: 'dear',
            compute: (state, args) => {
              const a = (args ?? {}) as { readonly member?: number; readonly resolution?: number }
              const m = state.members[Math.min(a.member ?? 0, state.members.length - 1)]
              // Before the first member there is no surface to draw.
              if (m === undefined) return null
              return decisionSurfaceOf(memberFitted(h.estimator, m), data.x, {
                featureNames: features,
                ...(a.resolution === undefined ? {} : { resolution: a.resolution }),
                ...(classes === undefined ? {} : { classNames: classes }),
                ...(data.y === undefined ? {} : { y: data.y }),
              })
            },
          }),
        }) as unknown as Contract<AveragingState<BaggedMember>, BaggingPath>
      },
      projections: {
        'ensemble/stages': (run, _data, _h, state) =>
          (state === undefined
            ? stagesFromRun(run, {
                method: name,
                scoreName: classifier ? 'accuracy' : 'R²',
                higherIsBetter: true,
                weight: 'ensemble/weight',
                train: 'ensemble/trainScore',
                valid: 'ensemble/oobScore',
                bootstrap: 'ensemble/bootstrap',
              })
            : averagingStages(name, classifier, state)) as Exposition | undefined,
      },
    },
    defaults,
  )
}

function baggingDefaults(hyper: Partial<BaggingHyper>, estimator: Estimator): BaggingHyper {
  return {
    estimator: hyper.estimator ?? estimator,
    nEstimators: hyper.nEstimators ?? 10,
    maxSamples: hyper.maxSamples ?? 1,
    maxFeatures: hyper.maxFeatures ?? 1,
    bootstrap: hyper.bootstrap ?? true,
    ...(hyper.balance === undefined ? {} : { balance: hyper.balance }),
  }
}

/**
 * Bagging for classification (sklearn.ensemble.BaggingClassifier): any classifier fitted on keyed bootstrap samples,
 * probabilities averaged (votes for members without probabilities), one member per step. Its fit records the stages
 * (`ensemble/stages`: training and out-of-bag accuracy as members are added, each member's bootstrap rows) and a
 * session answers the probe `model/memberSurface`. `withObservables` switches on the fit channels
 * (`ensemble/oobError`, `ensemble/memberError`, `ensemble/bootstrap`, the scores) and `query/members`, what each
 * member says of a query.
 *
 * @param hyper - Member estimator (default a decision tree), members (default 10), sample fraction, features per
 *   member (random subspaces) and bootstrap (false with a fraction below 1 is pasting).
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Bagging with out-of-bag bookkeeping.
 * @example
 * ```ts
 * import { baggingClassifier } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40, ((i * 7) % 11) / 11])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * const fitted = baggingClassifier({ nEstimators: 5 }).fit({ x, y }, { key: key(0) })
 * fitted.params.members.length // => 5
 * ```
 */
export function baggingClassifier<E extends Estimator = Estimator>(
  hyper: Partial<BaggingHyper> & { readonly estimator?: E } = {},
): Holding<BaggingClassifierEstimator, E> {
  checkOptions('bagging-classifier', hyper, {
    estimator: 'any',
    nEstimators: 'number',
    maxSamples: 'number',
    maxFeatures: 'number',
    bootstrap: 'boolean',
    balance: 'any',
  })
  return holding(
    baggingEstimator(
      'bagging-classifier',
      true,
      baggingDefaults(hyper, decisionTreeClassifier({ record: 0 })),
    ) as BaggingClassifierEstimator,
    'estimator',
    hyper.estimator,
  )
}

/**
 * Bagging for regression (sklearn.ensemble.BaggingRegressor): member predictions averaged; `predictDistribution` is
 * normal with the members' mean and spread. The channels are those of {@link baggingClassifier}, with R^2 and mean
 * squared errors, and `query/members` holds each member's prediction.
 *
 * @param hyper - Member estimator (default a regression tree), members, sample fraction, features and bootstrap.
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Bagged regressors averaged over bootstrap samples.
 * @example
 * ```ts
 * import { baggingRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [i / 30])
 * baggingRegressor({ nEstimators: 4 }).fit({ x, y: x.map(([a = 0]) => 2 * a) }, { key: key(0) }).params.members.length // => 4
 * ```
 */
export function baggingRegressor<E extends Estimator = Estimator>(
  hyper: Partial<BaggingHyper> & { readonly estimator?: E } = {},
): Holding<BaggingEstimator, E> {
  checkOptions('bagging-regressor', hyper, {
    estimator: 'any',
    nEstimators: 'number',
    maxSamples: 'number',
    maxFeatures: 'number',
    bootstrap: 'boolean',
    balance: 'any',
  })
  return holding(
    baggingEstimator('bagging-regressor', false, baggingDefaults(hyper, decisionTreeRegressor({ record: 0 }))),
    'estimator',
    hyper.estimator,
  )
}
