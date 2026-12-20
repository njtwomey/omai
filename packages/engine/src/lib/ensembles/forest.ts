/**
 * Random forests and extremely randomised trees (as scikit-learn's), and the random trees embedding, on the iterative
 * base: many decision trees, each grown by the library's grower on a bootstrap sample of the rows with a random subset
 * of the features at every split (or a random threshold per feature, for extra trees), averaged into one prediction.
 * A fit is a session with one tree per step, logging the out-of-bag error as the forest grows; the forest also gives the
 * leaf each row reaches in every tree, the proximity between rows, and the impurity importances. The embedding maps a row
 * to the leaves it falls in across totally random trees grown without targets.
 */

import { argmaxOf, OmaiError } from '../base/index.ts'
import { categorical, type Distribution, normal } from '../dists/index.ts'
import type { ModelProbeContext } from '../estimator/bases/kinds.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type TransformerAnswers,
} from '../estimator/bases/observable.ts'
import { type FittedFacts, type LearnData, type Verbs, withDefaultScore } from '../estimator/estimator.ts'
import { classNamesOf, featureNamesOf } from '../estimator/explained.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, sampleWeightsOf, takeRows } from '../estimator/validation.ts'
import type { Exposition } from '../exposition/index.ts'
import { type BalancedBagOptions, balancedBag } from '../learn/preprocessing/resampling.ts'
import { foldIn, uniform } from '../random/index.ts'
import { choice, dict, int } from '../space/index.ts'
import { fromStorage, stack, type Tensor, type TensorLike, take, tensor, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSources,
  channels,
  channelWriter,
  type NoArgs,
  type ProbeDecl,
  probe,
  withContract,
} from '../trace/index.ts'
import {
  CLASSIFICATION_CRITERIA,
  type ClassificationCriterion,
  type Criterion,
  REGRESSION_CRITERIA,
  type RegressionCriterion,
} from '../trees/criteria.ts'
import { type GrowOptions, growTree, type MaxFeatures, type TreeData, treeData } from '../trees/grow.ts'
import { treeContributions } from '../trees/shap.ts'
import {
  applyTree,
  ensembleFeatureImportances,
  type FittedTree,
  fittedTreeRecord,
  leafCount,
  treeOutputs,
} from '../trees/tree.ts'
import { forestOptions } from './_forest-options.ts'
import { stagesFromRun } from './_stages.ts'
import {
  type AveragingMember,
  type AveragingPath,
  type AveragingState,
  averagingAlgorithm,
  averagingStages,
} from './averaging.ts'
import {
  EMBEDDING_FIT,
  EMBEDDING_PREDICT,
  type EmbeddingFitChannels,
  type EnsembleAnswers,
  type ForestFitChannels,
  type ForestPredictChannels,
  forestChannels,
  forestPredictChannels,
  type LeavesChannels,
} from './channels.ts'

/** Hyperparameters of the forests. */
export interface ForestHyper {
  readonly nEstimators: number
  readonly criterion: Criterion
  readonly maxDepth?: number
  readonly minSamplesSplit: number
  readonly minSamplesLeaf: number
  readonly maxFeatures: MaxFeatures
  readonly maxLeafNodes?: number
  readonly minImpurityDecrease: number
  /** Draw a bootstrap sample per tree (random forests) or use every row (extra trees). */
  readonly bootstrap: boolean
  /** Rows per bootstrap, as a fraction when at most 1, else a count (default all). */
  readonly maxSamples?: number
  readonly splitter: 'best' | 'random'
  /** Indices of the categorical features. */
  readonly categorical: readonly number[]
  /** Balance each tree's sample by random under-sampling (as imbalanced-learn's balanced forest), see {@link balancedBag}. */
  readonly balance?: BalancedBagOptions
  /**
   * How the trees treat rows with a missing value: `'direction'` (default) learns a side at each split, `'surrogate'` places
   * them by CART's surrogate splits (see `surrogateSplits` of `omai-engine/trees`), at most `maxSurrogates` (default 5) per node.
   */
  readonly missing?: 'direction' | 'surrogate'
  readonly maxSurrogates?: number
  /** Monotonic constraints of every tree, one entry per feature (-1, 0 or 1): see `GrowOptions.monotonic`. */
  readonly monotonic?: readonly number[]
  /** Interaction constraints of every tree, groups of features: see `GrowOptions.interactions`. */
  readonly interactions?: readonly (readonly number[])[]
}

/** Parameters of a fitted forest. */
export type ForestParams = {
  readonly trees: FittedTree[]
  readonly classes: number[]
  readonly nFeatures: number
  /** The out-of-bag score (accuracy or R^2) when trees were sampled. */
  readonly oobScore: number | null
  /** Per tree: how many times each training row is in its sample (0: out of bag). Read by `forestWeights`. */
  readonly bags: number[][]
}

/** Verbs and facts of a fitted forest. */
export interface ForestVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  /** Categorical averaged probabilities, or normal with the trees' mean and spread. */
  readonly predictDistribution: (x: TensorLike) => Distribution
  /** The leaf each row reaches in each tree, `[m, trees]`. */
  readonly apply: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
  readonly featureImportances: readonly number[]
}

/**
 * The paths a forest logs and declares: the averaging ensemble's, the importances so far (`ensemble/importances`) and
 * the probes `model/proximity` and `model/importances` (typed in {@link ForestProbes}).
 *
 * @example
 * ```ts
 * import type { ForestPath } from 'omai-engine/ensembles'
 * const path: ForestPath = 'model/proximity'
 * path // => 'model/proximity'
 * ```
 */
export type ForestPath =
  | AveragingPath
  | 'ensemble/importances'
  | 'ensemble/tree'
  | 'model/proximity'
  | 'model/importances'

/** The context a forest's probes are given: the state's data (the hyperparameters are not needed). */
type ForestProbeContext = ModelProbeContext<AveragingState<FittedTree>>

/**
 * The probes of a forest: how often each pair of training rows shares a leaf over the trees so far, and the impurity
 * importance of each feature over them.
 */
export type ForestProbes = {
  readonly 'model/proximity': ProbeDecl<AveragingState<FittedTree>, NoArgs, number[][], ForestProbeContext>
  readonly 'model/importances': ProbeDecl<AveragingState<FittedTree>, NoArgs, number[], ForestProbeContext>
}

/** A forest estimator of either task. */
export type ForestEstimator = ObservableEstimator<
  ForestHyper,
  AveragingState<FittedTree>,
  ForestParams,
  ForestVerbs,
  ForestPath,
  EnsembleAnswers,
  ForestFitChannels,
  ForestPredictChannels,
  NoChannels,
  NoChannels,
  never,
  ForestProbes
>

/** A forest classifier: its queries answer `proba` as well. */
export type ForestClassifierEstimator = ObservableEstimator<
  ForestHyper,
  AveragingState<FittedTree>,
  ForestParams,
  ForestVerbs,
  ForestPath,
  ClassifierAnswers,
  ForestFitChannels,
  ForestPredictChannels,
  NoChannels,
  NoChannels,
  never,
  ForestProbes
>

/** The mean and standard deviation across trees of their outputs. */
function acrossTrees(outs: readonly Float64Array[]): { readonly mean: Float64Array; readonly sd: Float64Array } {
  const len = outs[0]?.length ?? 0
  const mean = new Float64Array(len)
  for (const o of outs) for (let i = 0; i < len; i++) mean[i] = (mean[i] ?? 0) + (o[i] ?? 0) / outs.length
  const sd = new Float64Array(len)
  for (const o of outs)
    for (let i = 0; i < len; i++) sd[i] = (sd[i] ?? 0) + ((o[i] ?? 0) - (mean[i] ?? 0)) ** 2 / outs.length
  return { mean, sd: sd.map(Math.sqrt) }
}

/** Prediction of a fitted forest: what each tree says, the leaf it puts each query in, and the average. */
function forestChain(p: ForestParams): Chain<EnsembleAnswers, ForestPredictChannels> {
  const classifier = p.classes.length > 0
  const k = p.classes.length
  return (x, step) => {
    const outputs = step('trees', () => p.trees.map((t) => Float64Array.from(toFlat(treeOutputs(t, x)))))
    const average = step('mean', () => acrossTrees(outputs()))
    const reached = step('leaves', () => p.trees.map((t) => applyTree(t, x)))
    const members = step(
      'table',
      () =>
        stack(
          outputs().map((o) => fromStorage(o, classifier ? [o.length / k, k] : [o.length], 'float64')),
          1,
        ) as Tensor<'float64'>,
    )
    const leaves = step(
      'leaf table',
      () =>
        stack(
          reached().map((l) => fromStorage(Int32Array.from(l), [l.length], 'int32')),
          1,
        ) as Tensor<'int32'>,
    )
    const account = step('account', () => treeContributions(p.trees, x))
    const channels = {
      'query/members': members,
      'query/leaves': leaves,
      'query/contributions': step('query/contributions', () => account().contributions),
      'query/baseline': step('query/baseline', () => account().baseline),
    }
    if (!classifier) {
      const predicted = step('predicted', () => {
        const { mean } = average()
        return fromStorage(mean, [mean.length], 'float64')
      })
      return { answers: { predicted }, channels }
    }
    const proba = step('proba', () => {
      const { mean } = average()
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
    return { answers: { predicted, proba }, channels }
  }
}

function forestVerbs(
  p: ForestParams,
  chain: (x: TensorLike) => PredictChain<EnsembleAnswers, ForestPredictChannels>,
): ForestVerbs {
  const classifier = p.classes.length > 0
  const importances = ensembleFeatureImportances(p.trees, p.nFeatures, 'normalised')
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  const common = {
    apply: (x: TensorLike) => {
      const leaves = chain(x).channels['query/leaves']()
      return fromStorage(Float64Array.from(toFlat(leaves)), leaves.shape, 'float64')
    },
    nFeaturesIn: p.nFeatures,
    featureImportances: importances,
  }
  if (classifier) {
    const proba = (x: TensorLike): Tensor => chain(x).answers.proba?.() as Tensor
    return withDefaultScore('classifier', {
      ...common,
      predict,
      predictProba: proba,
      predictDistribution: (x: TensorLike) => categorical({ probs: proba(x) }),
      classes: p.classes,
    })
  }
  return withDefaultScore('regressor', {
    ...common,
    predict,
    predictDistribution: (x: TensorLike) => {
      const members = chain(x).channels['query/members']()
      const [, trees = 0] = members.shape
      const { mean, sd } = acrossTrees(
        Array.from({ length: trees }, (_, t) => Float64Array.from(toFlat(take(members, t, 1) as Tensor))),
      )
      return normal(
        fromStorage(mean, [mean.length], 'float64'),
        fromStorage(
          sd.map((v) => Math.max(v, 1e-12)),
          [mean.length],
          'float64',
        ),
      )
    },
  })
}

/** The fraction of trees in which each pair of training rows share a leaf, `[n, n]`. */
function proximityOf(trees: readonly FittedTree[], x: TensorLike): number[][] {
  const leaves = trees.map((t) => applyTree(t, x))
  const n = leaves[0]?.length ?? 0
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => leaves.filter((l) => l[i] === l[j]).length / Math.max(1, trees.length)),
  )
}

/** The fit of a forest apart from its estimator, for an estimator that reads the forest otherwise (the quantile forest). */
export interface ForestFit {
  /** The fit channels. */
  readonly channels: ChannelTable<ForestFitChannels>
  /** The forest grown one tree a step. */
  readonly algorithm: (learn: LearnData, h: ForestHyper) => Algorithm<AveragingState<FittedTree>, ForestPath>
  /** The forest's parameters at a state. */
  readonly params: (state: AveragingState<FittedTree>, learn: LearnData) => ForestParams
  /** What is computed from the state when asked for: `model/proximity` and `model/importances`. */
  readonly probes: ForestProbes
}

/**
 * The fit of a forest under a name, one tree a step: its channels, its algorithm, its parameters at a state and what is
 * computed from the state. {@link forestEstimator} and the quantile forest are built on it.
 *
 * @param name - The estimator's name.
 * @param classifier - Classification or regression.
 * @returns The parts of the fit.
 * @example
 * ```ts
 * import { forestFit } from 'omai-engine/ensembles'
 * Object.keys(forestFit('my-forest', false).channels).includes('ensemble/tree') // => true
 * ```
 */
export function forestFit(name: string, classifier: boolean): ForestFit {
  const prepare = (learn: LearnData): TreeData => treeData(learn, classifier, name)
  const growOf = (h: ForestHyper): GrowOptions => ({
    criterion: h.criterion,
    splitter: h.splitter,
    growth: 'depth',
    ...(h.maxDepth === undefined ? {} : { maxDepth: h.maxDepth }),
    minSamplesSplit: h.minSamplesSplit,
    minSamplesLeaf: h.minSamplesLeaf,
    minWeightFractionLeaf: 0,
    maxFeatures: h.maxFeatures,
    ...(h.maxLeafNodes === undefined ? {} : { maxLeafNodes: h.maxLeafNodes }),
    minImpurityDecrease: h.minImpurityDecrease,
    ...(h.missing === undefined ? {} : { missing: h.missing }),
    ...(h.maxSurrogates === undefined ? {} : { maxSurrogates: h.maxSurrogates }),
    ...(h.monotonic === undefined ? {} : { monotonic: h.monotonic }),
    ...(h.interactions === undefined ? {} : { interactions: h.interactions }),
    record: 0,
  })
  const fitChannels = forestChannels(classifier)
  const algorithm = (learn: LearnData, h: ForestHyper): Algorithm<AveragingState<FittedTree>, ForestPath> => {
    const data = prepare(learn)
    const n = data.x.n
    if (!(h.nEstimators >= 1)) throw new OmaiError('value', `${name}: nEstimators must be at least 1`)
    const options = growOf(h)
    const names = {
      criterion: h.criterion,
      features: featureNamesOf(learn, data.x.d),
      ...(classifier ? { classes: classNamesOf(learn, data.classes) } : {}),
    }
    const member: AveragingMember<FittedTree, 'ensemble/importances' | 'ensemble/tree'> = {
      fit: (counts, key) => {
        const rows = Array.from({ length: n }, (_, i) => i).filter((i) => (counts[i] ?? 0) > 0)
        const sub: TreeData =
          rows.length === n && counts.every((c) => c === 1)
            ? data
            : {
                x: takeRows(data.x, rows),
                y: Float64Array.from(rows, (r) => data.y[r] ?? 0),
                w: Float64Array.from(rows, (r) => (data.w[r] ?? 0) * (counts[r] ?? 0)),
                classes: data.classes,
              }
        return growTree(sub, options, { key, categorical: h.categorical }).tree
      },
      outputs: (tree) =>
        Float64Array.from(toFlat(treeOutputs(tree, fromStorage(data.x.data, [n, data.x.d], 'float64')))),
      after: (trees, ctx) => {
        const write = channelWriter(ctx, fitChannels)
        write('ensemble/importances', () => tensor(ensembleFeatureImportances(trees, data.x.d, 'normalised')))
        const added = trees.at(-1)
        if (added !== undefined) write('ensemble/tree', () => fittedTreeRecord(added, names))
      },
    }
    // The estimator declares what a step writes by its typed channels, not by the algorithm's schema.
    const { schema: _declared, ...steps } = averagingAlgorithm(
      name,
      { y: data.y, k: data.classes.length },
      {
        nEstimators: h.nEstimators,
        bootstrap: h.bootstrap,
        ...(h.maxSamples === undefined ? {} : { maxSamples: h.maxSamples <= 1 ? h.maxSamples * n : h.maxSamples }),
        ...(h.balance === undefined
          ? {}
          : {
              balance: (counts, key) =>
                balancedBag(
                  Array.from(data.y, (code) => data.classes[code] ?? code),
                  counts,
                  h.balance as BalancedBagOptions,
                  key,
                ),
            }),
      },
      member,
    )
    return steps
  }
  const params = (state: AveragingState<FittedTree>, learn: LearnData): ForestParams => {
    const data = prepare(learn)
    return {
      trees: [...state.members],
      classes: [...data.classes],
      nFeatures: data.x.d,
      oobScore: Number.isFinite(state.oobScores.at(-1)) ? (state.oobScores.at(-1) as number) : null,
      bags: state.bags.map((b) => Array.from(b)),
    }
  }
  // The fit channels are declared in `channels`; here is what is computed from the state when asked for.
  const probes: ForestProbes = {
    'model/proximity': probe({
      description: 'the fraction of trees in which each pair of training rows share a leaf',
      cost: 'dear',
      compute: (state: AveragingState<FittedTree>, _args, ctx: ForestProbeContext) =>
        proximityOf(state.members, ctx.data.x),
    }),
    'model/importances': probe({
      description: 'the impurity importance of each feature over the trees so far',
      compute: (state: AveragingState<FittedTree>, _args, ctx: ForestProbeContext) =>
        ensembleFeatureImportances(state.members, matrixView(ctx.data.x, name, { allowNaN: true }).d, 'normalised'),
    }),
  }
  return { channels: fitChannels, algorithm, params, probes }
}

/**
 * The forest estimator under a name: the engine of the random forests, the extra trees and the balanced forest.
 *
 * @param name - The estimator's name.
 * @param classifier - Classification or regression.
 * @param defaults - The hyperparameters in full.
 * @returns The estimator.
 * @example
 * ```ts
 * import { forestEstimator } from 'omai-engine/ensembles'
 * const estimator = forestEstimator('my-forest', true, {
 *   nEstimators: 3,
 *   criterion: 'gini',
 *   minSamplesSplit: 2,
 *   minSamplesLeaf: 1,
 *   maxFeatures: 'sqrt',
 *   minImpurityDecrease: 0,
 *   bootstrap: true,
 *   splitter: 'best',
 *   categorical: [],
 * })
 * estimator.name // => 'my-forest'
 * ```
 */
export function forestEstimator(name: string, classifier: boolean, defaults: ForestHyper): ForestEstimator {
  const fit = forestFit(name, classifier)
  const fitChannels = fit.channels
  return observable<
    ForestHyper,
    AveragingState<FittedTree>,
    ForestParams,
    ForestVerbs,
    ForestPath,
    EnsembleAnswers,
    ForestFitChannels,
    ForestPredictChannels,
    NoChannels,
    NoChannels,
    never,
    ForestProbes
  >(
    {
      channels: { fit: fitChannels, predict: forestPredictChannels(classifier) },
      name,
      kind: classifier ? 'classifier' : 'regressor',
      defaults,
      hyperSpace: (h) =>
        dict({
          nEstimators: int(1, Math.max(300, h.nEstimators), { default: h.nEstimators, label: 'trees' }),
          maxFeatures: choice<string | number>(
            ['sqrt', 'log2', 'all', ...(typeof h.maxFeatures === 'number' ? [h.maxFeatures] : [])],
            {
              label: 'features per split',
              description: 'How many features each split considers: √d, log₂ d, all of them, or a count or fraction.',
              default: h.maxFeatures,
            },
          ),
          minSamplesLeaf: int(1, Math.max(50, h.minSamplesLeaf), {
            default: h.minSamplesLeaf,
            label: 'minimum leaf size',
          }),
          ...(h.maxDepth === undefined
            ? {}
            : { maxDepth: int(1, Math.max(30, h.maxDepth), { default: h.maxDepth, label: 'maximum depth' }) }),
        }),
      algorithm: fit.algorithm,
      params: (state, learn) => fit.params(state, learn),
      chain: (p) => forestChain(p),
      verbs: (p, _h, chain) => forestVerbs(p, chain),
      maxSteps: (h) => h.nEstimators,
      probes: fit.probes,
      // A tree record per step is large: the run's header declares it only when it is switched on.
      onRequest: ['ensemble/tree'],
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

function forestDefaults(hyper: Partial<ForestHyper>, base: ForestHyper): ForestHyper {
  return {
    ...base,
    ...hyper,
    categorical: hyper.categorical ?? [],
  }
}

const base = (
  criterion: Criterion,
  maxFeatures: MaxFeatures,
  bootstrap: boolean,
  splitter: 'best' | 'random',
): ForestHyper => ({
  nEstimators: 100,
  criterion,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  maxFeatures,
  minImpurityDecrease: 0,
  bootstrap,
  splitter,
  categorical: [],
})

/**
 * A random forest classifier (sklearn.ensemble.RandomForestClassifier): trees grown on keyed bootstrap samples with
 * sqrt(d) features per split, probabilities averaged. A session adds one tree per step, the probes are
 * `model/proximity` and `model/importances`, and the fit records the stages. `withObservables` switches on the fit
 * channels (`ensemble/oobError`, `ensemble/importances`, `ensemble/bootstrap`, the scores) and the predict channels
 * `query/members` and `query/leaves`, what each tree says of a query and the leaf it puts it in.
 *
 * @param hyper - Trees (default 100), criterion (default gini), depth and leaf limits, features per split, bootstrap.
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Random forest; regressor and extra-trees twins beside it.
 * @example
 * ```ts
 * import { randomForestClassifier } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40, ((i * 7) % 11) / 11])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * randomForestClassifier({ nEstimators: 8 }).fit({ x, y }, { key: key(0) }).params.trees.length // => 8
 * ```
 */
export function randomForestClassifier(
  hyper: Partial<ForestHyper & { readonly criterion: ClassificationCriterion | 'gain_ratio' }> = {},
): ForestClassifierEstimator {
  checkOptions(
    'random-forest-classifier',
    hyper,
    forestOptions(base('gini', 'sqrt', true, 'best'), CLASSIFICATION_CRITERIA),
  )
  return forestEstimator(
    'random-forest-classifier',
    true,
    forestDefaults(hyper, base('gini', 'sqrt', true, 'best')),
  ) as ForestClassifierEstimator
}

/**
 * A random forest regressor (sklearn.ensemble.RandomForestRegressor): all features per split by default, predictions
 * averaged; `predictDistribution` is normal with the trees' mean and standard deviation.
 *
 * @param hyper - As {@link randomForestClassifier} (criterion default squared error).
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Random forest regression.
 * @example
 * ```ts
 * import { randomForestRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [i / 30])
 * randomForestRegressor({ nEstimators: 5 }).fit({ x, y: x.map(([a = 0]) => a * a) }, { key: key(0) }).params.trees.length // => 5
 * ```
 */
export function randomForestRegressor(
  hyper: Partial<ForestHyper & { readonly criterion: RegressionCriterion }> = {},
): ForestEstimator {
  checkOptions(
    'random-forest-regressor',
    hyper,
    forestOptions(base('squared_error', 'all', true, 'best'), REGRESSION_CRITERIA),
  )
  return forestEstimator(
    'random-forest-regressor',
    false,
    forestDefaults(hyper, base('squared_error', 'all', true, 'best')),
  )
}

/**
 * Extremely randomised trees for classification (sklearn.ensemble.ExtraTreesClassifier): every row, one random
 * threshold per feature, sqrt(d) features per split; no bootstrap by default, so no out-of-bag score.
 *
 * @param hyper - As {@link randomForestClassifier} (bootstrap default false).
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Extremely randomised trees for classification.
 * @example
 * ```ts
 * import { extraTreesClassifier } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40, ((i * 7) % 11) / 11])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * extraTreesClassifier({ nEstimators: 6 }).fit({ x, y }, { key: key(0) }).params.oobScore // => null
 * ```
 */
export function extraTreesClassifier(
  hyper: Partial<ForestHyper & { readonly criterion: ClassificationCriterion | 'gain_ratio' }> = {},
): ForestClassifierEstimator {
  checkOptions(
    'extra-trees-classifier',
    hyper,
    forestOptions(base('gini', 'sqrt', false, 'random'), CLASSIFICATION_CRITERIA),
  )
  return forestEstimator(
    'extra-trees-classifier',
    true,
    forestDefaults(hyper, base('gini', 'sqrt', false, 'random')),
  ) as ForestClassifierEstimator
}

/**
 * Extremely randomised trees for regression (sklearn.ensemble.ExtraTreesRegressor).
 *
 * @param hyper - As {@link randomForestRegressor} (bootstrap default false).
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Extremely randomised trees for regression.
 * @example
 * ```ts
 * import { extraTreesRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [i / 30])
 * extraTreesRegressor({ nEstimators: 5 }).fit({ x, y: x.map(([a = 0]) => a) }, { key: key(0) }).params.trees.length // => 5
 * ```
 */
export function extraTreesRegressor(
  hyper: Partial<ForestHyper & { readonly criterion: RegressionCriterion }> = {},
): ForestEstimator {
  checkOptions(
    'extra-trees-regressor',
    hyper,
    forestOptions(base('squared_error', 'all', false, 'random'), REGRESSION_CRITERIA),
  )
  return forestEstimator(
    'extra-trees-regressor',
    false,
    forestDefaults(hyper, base('squared_error', 'all', false, 'random')),
  )
}

/** Options of {@link randomTreesEmbedding}. */
export interface EmbeddingHyper {
  readonly nEstimators: number
  readonly maxDepth: number
  readonly minSamplesSplit: number
}

/** The trees of a fitted embedding, and where each tree's leaves start in the embedding's columns. */
export type EmbeddingParams = {
  readonly trees: FittedTree[]
  /** `offsets[t]` is the first column of tree t's leaves; the last entry is the number of columns. */
  readonly offsets: number[]
  readonly nFeatures: number
}

/** The state of the embedding algorithm: the trees so far. */
export interface EmbeddingState {
  readonly trees: readonly FittedTree[]
}

/** Verbs of a fitted embedding. */
export interface EmbeddingVerbs extends Verbs, FittedFacts {
  readonly transform: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
}

/**
 * The paths the random trees embedding logs: trees so far and leaves in all of them.
 *
 * @example
 * ```ts
 * import type { EmbeddingPath } from 'omai-engine/ensembles'
 * const path: EmbeddingPath = 'ensemble/leaves'
 * path // => 'ensemble/leaves'
 * ```
 */
export type EmbeddingPath = 'ensemble/member' | 'ensemble/leaves'

/** An embedding estimator. */
export type EmbeddingEstimator = ObservableEstimator<
  EmbeddingHyper,
  EmbeddingState,
  EmbeddingParams,
  EmbeddingVerbs,
  EmbeddingPath,
  TransformerAnswers,
  EmbeddingFitChannels,
  LeavesChannels
>

/**
 * The random trees embedding as an algorithm: one totally random tree per step, grown on uniformly random targets with
 * one random feature and one random threshold per split (sklearn's `RandomTreesEmbedding`), so its leaves partition the
 * space without looking at any label. Logs `ensemble/member` and `ensemble/leaves` (leaves in all trees so far).
 *
 * @param data - Rows `[n, d]` (targets are ignored).
 * @param options - Trees, depth and minimum samples to split.
 * @returns The algorithm.
 * @concept ensembles
 * @example
 * ```ts
 * import { randomTreesEmbeddingAlgorithm } from 'omai-engine/ensembles'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = Array.from({ length: 20 }, (_, i) => [i / 20, (i * 3) % 7])
 * const alg = randomTreesEmbeddingAlgorithm({ x }, { nEstimators: 3, maxDepth: 2, minSamplesSplit: 2 })
 * runAlgorithm(alg, { maxSteps: 10, seed: 0 }).state.trees.length // => 3
 * ```
 */
export function randomTreesEmbeddingAlgorithm(
  data: LearnData,
  options: EmbeddingHyper,
): Algorithm<EmbeddingState, EmbeddingPath> {
  const m = matrixView(data.x, 'randomTreesEmbedding', { allowNaN: true })
  const w = sampleWeightsOf(undefined, m.n, 'randomTreesEmbedding')
  const grow: GrowOptions = {
    criterion: 'squared_error',
    splitter: 'random',
    growth: 'depth',
    maxDepth: options.maxDepth,
    minSamplesSplit: options.minSamplesSplit,
    minSamplesLeaf: 1,
    minWeightFractionLeaf: 0,
    maxFeatures: 1,
    minImpurityDecrease: 0,
    record: 0,
  }
  return {
    name: 'randomTreesEmbedding',
    config: { nEstimators: options.nEstimators, maxDepth: options.maxDepth },
    // What a step writes, so that the algorithm run on its own declares it (the estimator types the same channels).
    schema: withContract(channels({}), channelSources(EMBEDDING_FIT)),
    init: () => ({ trees: [] }),
    step: (s, ctx) => {
      const y = toFlat(uniform(foldIn(ctx.key, 0), [m.n]))
      const tree = growTree({ x: m, y: Float64Array.from(y), w, classes: [] }, grow, { key: foldIn(ctx.key, 1) }).tree
      const trees = [...s.trees, tree]
      const write = channelWriter(ctx, EMBEDDING_FIT)
      write('ensemble/member', () => trees.length)
      write('ensemble/leaves', () => trees.reduce((a, t) => a + leafCount(t), 0))
      return { trees }
    },
    done: (s) => (s.trees.length >= options.nEstimators ? 'completed' : undefined),
    reason: () => `all ${options.nEstimators} trees grown`,
  }
}

/** The column of each leaf of each tree, in node order. */
function leafColumns(p: EmbeddingParams): Map<number, number>[] {
  return p.trees.map((t, i) => {
    const at = new Map<number, number>()
    t.left.forEach((l, node) => {
      if (l < 0) at.set(node, (p.offsets[i] ?? 0) + at.size)
    })
    return at
  })
}

/** The embedding of some rows: the leaf each reaches in every tree, and a one in that leaf's column. */
function embeddingChain(p: EmbeddingParams): Chain<TransformerAnswers, LeavesChannels> {
  const columns = leafColumns(p)
  return (x, step) => {
    const reached = step('leaves', () => p.trees.map((t) => applyTree(t, x)))
    const transformed = step('transformed', () => {
      const leaves = reached()
      const m = leaves[0]?.length ?? 0
      const width = p.offsets.at(-1) ?? 0
      const out = new Float64Array(m * width)
      leaves.forEach((l, t) => {
        for (let i = 0; i < m; i++) out[i * width + (columns[t]?.get(l[i] ?? 0) ?? 0)] = 1
      })
      return fromStorage(out, [m, width], 'float64')
    })
    const leaves = step(
      'leaf table',
      () =>
        stack(
          reached().map((l) => fromStorage(Int32Array.from(l), [l.length], 'int32')),
          1,
        ) as Tensor<'int32'>,
    )
    return { answers: { transformed }, channels: { 'query/leaves': leaves } }
  }
}

/**
 * The random trees embedding (sklearn.ensemble.RandomTreesEmbedding) as an estimator: `transform` maps each row to a
 * one-hot indicator of the leaf it reaches in each tree (a dense `[m, leaves]` matrix), an unsupervised, non-linear,
 * high-dimensional representation in which linear models do well.
 *
 * @param hyper - Trees (default 10), depth (5) and minimum samples to split (2).
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Random-tree leaf codes as a sparse feature map.
 * @example
 * ```ts
 * import { randomTreesEmbedding } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 20 }, (_, i) => [i / 20])
 * const f = randomTreesEmbedding({ nEstimators: 3, maxDepth: 2 }).fit({ x }, { key: key(0) })
 * // One leaf per tree is hot in every row.
 * toFlat(f.transform([[0.3]])).reduce((a, b) => a + b, 0) // => 3
 * ```
 */
export function randomTreesEmbedding(hyper: Partial<EmbeddingHyper> = {}): EmbeddingEstimator {
  checkOptions('random-trees-embedding', hyper, {
    nEstimators: 'number',
    maxDepth: 'number',
    minSamplesSplit: 'number',
  })
  const defaults: EmbeddingHyper = {
    nEstimators: hyper.nEstimators ?? 10,
    maxDepth: hyper.maxDepth ?? 5,
    minSamplesSplit: hyper.minSamplesSplit ?? 2,
  }
  return observable<
    EmbeddingHyper,
    EmbeddingState,
    EmbeddingParams,
    EmbeddingVerbs,
    EmbeddingPath,
    TransformerAnswers,
    EmbeddingFitChannels,
    LeavesChannels
  >(
    {
      channels: { fit: EMBEDDING_FIT, predict: EMBEDDING_PREDICT },
      name: 'random-trees-embedding',
      kind: 'transformer',
      defaults,
      hyperSpace: (h) =>
        dict({
          nEstimators: int(1, Math.max(100, h.nEstimators), { default: h.nEstimators, label: 'trees' }),
          maxDepth: int(1, Math.max(12, h.maxDepth), { default: h.maxDepth, label: 'maximum depth' }),
        }),
      algorithm: (data, h) => {
        // The estimator declares what a step writes by its typed channels, not by the algorithm's schema.
        const { schema: _declared, ...steps } = randomTreesEmbeddingAlgorithm(data, h)
        return steps
      },
      params: (state, data) => {
        const offsets = [0]
        for (const t of state.trees) offsets.push((offsets.at(-1) ?? 0) + leafCount(t))
        return {
          trees: [...state.trees],
          offsets,
          nFeatures: matrixView(data.x, 'randomTreesEmbedding', { allowNaN: true }).d,
        }
      },
      chain: (p) => embeddingChain(p),
      verbs: (p, _h, chain) => ({
        transform: (x: TensorLike) => chain(x).answers.transformed(),
        nFeaturesIn: p.nFeatures,
        featureNamesOut: () => leafColumns(p).flatMap((c, i) => [...c.keys()].map((node) => `tree${i}_leaf${node}`)),
      }),
      maxSteps: (h) => h.nEstimators,
    },
    defaults,
  )
}
