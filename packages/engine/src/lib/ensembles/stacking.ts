/**
 * Voting and stacking over a set of base estimators of the library, on the iterative base, one base estimator per
 * step. A voting ensemble combines the bases' predictions directly (hard: a weighted majority; soft: the weighted mean
 * of the probabilities; for regression the weighted mean). A stacking ensemble feeds the bases' out-of-fold predictions
 * (from cross-validation, so the meta-learner never sees a prediction made on a row the base was fitted to) to a final
 * estimator, in a last step. The tape shows the bases' own scores, how much they disagree and what the combination
 * learnt to trust.
 */

import type { Json } from '../base/index.ts'
import { argmaxOf, OmaiError } from '../base/index.ts'
import { categorical, type Distribution } from '../dists/index.ts'
import { type Chain, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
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
import { BROKEN_BASE, brokenFit, fittedEnd, innerFitOptions, type MemberEnd, membersEnd } from '../estimator/members.ts'
import { checkOptions, type OptionSpec } from '../estimator/options.ts'
import { encodeLabels, matrixView, rowsOf, takeData, targetVector } from '../estimator/validation.ts'
import type { Exposition } from '../exposition/index.ts'
import { crossValPredict } from '../learn/model-selection/cross-validation.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import { asTensor, fromStorage, stack, type Tensor, type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { type Algorithm, type Contract, channelWriter, defineContract, derived } from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/decision-tree.ts'
import { memberProba, stagesFromRun, stagesOf } from './_stages.ts'
import {
  type EnsembleAnswers,
  STACKING_FIT,
  STACKING_PREDICT,
  type StackingFitChannels,
  type StackingPredictChannels,
} from './channels.ts'

/** A named base estimator. */
export type NamedEstimator = readonly [string, Estimator]

/** Hyperparameters of the voting ensembles: the bases, how they vote and their weights (no final estimator, no folds). */
export type VotingHyper = Pick<StackingHyper, 'estimators' | 'voting' | 'weights'>

/** The options the voting ensembles take. */
const VOTING_OPTIONS: OptionSpec<Partial<VotingHyper>> = {
  estimators: 'any',
  voting: ['hard', 'soft'],
  weights: 'any',
}

/**
 * Hyperparameters of the stacking ensembles: the bases, the final estimator, the folds (or the share held out to blend)
 * and whether the final estimator sees the features too. A stack has no vote and no weights of its own.
 */
export type StackHyper = Pick<StackingHyper, 'estimators' | 'final' | 'cv' | 'passthrough' | 'blend'>

/** The options the stacking ensembles take. */
const STACKING_OPTIONS: OptionSpec<Partial<StackHyper>> = {
  estimators: 'any',
  final: 'any',
  cv: 'number',
  blend: 'number',
  passthrough: 'boolean',
}

/** Hyperparameters of the voting and stacking ensembles. */
export interface StackingHyper {
  readonly estimators: readonly NamedEstimator[]
  /** `voting`: combine the bases directly; `stacking`: train `final` on their out-of-fold predictions. */
  readonly mode: 'voting' | 'stacking'
  /** Voting classifiers: majority of labels (`hard`) or mean of probabilities (`soft`). */
  readonly voting: 'hard' | 'soft'
  /** Voting weights per base (default equal). */
  readonly weights?: readonly number[]
  /**
   * The meta-learner of a stack (default a tree of depth 2, which takes any number of classes: the library's logistic
   * regression, `linearModel` with the binomial family, takes two).
   */
  readonly final: Estimator
  /** Folds for the out-of-fold predictions of a stack (default 5). */
  readonly cv: number
  /**
   * Blending in place of folds: this share of the rows is held out, the bases are fitted to the rest and the final
   * estimator to their predictions on the held-out rows (the bases are not refitted on all rows).
   */
  readonly blend?: number
  /** Give the final estimator the original features beside the predictions. */
  readonly passthrough: boolean
}

/** How a base's predictions enter the combination. */
type Method = 'predictProba' | 'decisionFunction' | 'predict'

/** The state of the voting and stacking algorithm. */
export interface StackingState {
  /** The bases fitted so far (parameters), in order. */
  readonly bases: readonly Json[]
  /** Each base's out-of-fold (stacking) or in-sample (voting) predictions on the training rows: `[n * width]`. */
  readonly meta: readonly Float64Array[]
  /** Each base's labels on those rows (classifiers) or values (regressors). */
  readonly labels: readonly Float64Array[]
  /** Each base's training score. */
  readonly baseScores: readonly number[]
  /** The ensemble's score after each step. */
  readonly scores: readonly number[]
  /** The final estimator of a stack, once fitted. */
  readonly final: Json | null
  /** The rows held out for blending, in order; null otherwise. */
  readonly holdout: readonly number[] | null
  /** How each member's fit ended (the bases, then a stack's final estimator), folded into the ensemble's end. */
  readonly ends: readonly (MemberEnd | null)[]
}

/** Parameters of a fitted voting or stacking ensemble. */
export type StackingParams = {
  readonly bases: Json[]
  readonly final: Json | null
  readonly classes: number[]
  readonly nFeatures: number
  readonly mode: 'voting' | 'stacking'
  /** The coefficients of the final estimator if it has any, else the voting weights. */
  readonly weights: number[]
  /**
   * The matrix Z a stack's final estimator was fitted to, `[rows, columns]`: each row's predictions from bases that did
   * not see it (and the features, under passthrough). Null for a vote.
   */
  readonly outOfFold: number[][] | null
  /** The rows of Z when blending; null when they are all the training rows. */
  readonly holdout: number[] | null
}

/** Verbs and facts of a fitted voting or stacking ensemble. */
export interface StackingVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly predictDistribution?: (x: TensorLike) => Distribution
  readonly nFeaturesIn: number
}

/**
 * The paths of voting and stacking: what each base adds, the training score (`eval/accuracy` for classifiers,
 * `eval/r2` for regressors) and the derived `model/diversity`.
 *
 * @example
 * ```ts
 * import type { StackingPath } from 'omai-engine/ensembles'
 * const path: StackingPath = 'ensemble/baseScores'
 * path // => 'ensemble/baseScores'
 * ```
 */
export type StackingPath =
  | 'ensemble/baseScores'
  | 'ensemble/weights'
  | 'ensemble/diversity'
  | 'ensemble/weight'
  | 'ensemble/trainScore'
  | 'ensemble/outOfFold'
  | 'eval/accuracy'
  | 'eval/r2'
  | 'model/diversity'

/** A voting or stacking estimator. */
export type StackingEstimator<H extends object = StackingHyper> = ObservableEstimator<
  H,
  StackingState,
  StackingParams,
  StackingVerbs,
  StackingPath,
  EnsembleAnswers,
  StackingFitChannels,
  StackingPredictChannels
>

/** How a base is read: probabilities when it has them, else decision scores, else predictions. */
function methodOf(f: Fitted, classifier: boolean): Method {
  if (!classifier) return 'predict'
  if (f.predictProba !== undefined) return 'predictProba'
  if (f.decisionFunction !== undefined) return 'decisionFunction'
  return 'predict'
}

/** A base's output on rows as columns `[m * width]`; binary probabilities keep only the positive class. */
function outputsOf(
  f: Fitted,
  method: Method,
  x: TensorLike,
  k: number,
): { readonly values: Float64Array; readonly width: number } {
  const fn = f[method] as (x: TensorLike) => Tensor
  const t = fn(x)
  const flat = Float64Array.from(toFlat(t))
  const m = t.shape[0] ?? 0
  const width = flat.length / Math.max(m, 1)
  if (method === 'predictProba' && k === 2) {
    const out = new Float64Array(m)
    for (let i = 0; i < m; i++) out[i] = flat[i * 2 + 1] ?? 0
    return { values: out, width: 1 }
  }
  return { values: flat, width }
}

/** The meta-feature matrix `[m, total]` from the bases' outputs (and the original features when passing through). */
function metaMatrix(parts: readonly (readonly [Float64Array, number])[], m: number, x?: TensorLike): Tensor {
  const extra = x === undefined ? undefined : matrixView(x, 'stacking', { allowNaN: true })
  const total = parts.reduce((a, [, w]) => a + w, 0) + (extra?.d ?? 0)
  const out = new Float64Array(m * total)
  for (let i = 0; i < m; i++) {
    let col = 0
    for (const [v, w] of parts) {
      for (let c = 0; c < w; c++) out[i * total + col++] = v[i * w + c] ?? 0
    }
    if (extra !== undefined) for (let c = 0; c < extra.d; c++) out[i * total + col++] = extra.data[i * extra.d + c] ?? 0
  }
  return fromStorage(out, [m, total], 'float64')
}

/** The matrix Z of a stack: the bases' predictions on the rows the final estimator learns from. */
function levelOne(state: StackingState, rows: LearnData, passthrough: boolean): Tensor {
  const n = rowsOf(rows.x)
  return metaMatrix(
    state.meta.map((v) => [v, v.length / n] as const),
    n,
    passthrough ? rows.x : undefined,
  )
}

/** The rows held out for blending: a share of them at random, in order. */
function heldOut(share: number, n: number, key: Key): number[] {
  const count = Math.min(n - 1, Math.max(1, Math.round(share * n)))
  return (toFlat(permutation(key, n)) as number[]).slice(0, count).sort((a, b) => a - b)
}

/** The rows not held out. */
function kept(holdout: readonly number[], n: number): number[] {
  const out = new Set(holdout)
  return Array.from({ length: n }, (_, i) => i).filter((i) => !out.has(i))
}

const vectorOf = (values: readonly number[]): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), [values.length], 'float64')

/** Prediction of a fitted vote or stack: what the bases say, and the answer the vote or the final estimator gives. */
function stackingChain(
  name: string,
  classifier: boolean,
  p: StackingParams,
  h: StackingHyper,
): Chain<EnsembleAnswers, StackingPredictChannels> {
  const fits = p.bases.map((b, i) => (h.estimators[i] as NamedEstimator)[1].revive(b))
  const final = p.final === null ? undefined : h.final.revive(p.final)
  const k = p.classes.length
  const weights = h.weights ?? new Array<number>(fits.length).fill(1)
  const hasProba = classifier && (final !== undefined ? final.predictProba !== undefined : h.voting === 'soft')
  return (x, step) => {
    const meta = step('bases', () => {
      const m = matrixView(x, name, { allowNaN: true }).n
      const parts = fits.map((f) => {
        const o = outputsOf(f, methodOf(f, classifier), x, k)
        return [o.values, o.width] as const
      })
      return metaMatrix(parts, m, h.passthrough ? x : undefined) as Tensor<'float64'>
    })
    const predictions = step(
      'base predictions',
      () =>
        stack(
          fits.map((f) => (f.predict as NonNullable<Verbs['predict']>)(x)),
          1,
        ) as Tensor<'float64'>,
    )
    const channels = { 'query/meta': meta, 'query/predictions': predictions }
    const proba = step('proba', () => {
      if (final?.predictProba !== undefined) return final.predictProba(meta())
      const m = matrixView(x, name, { allowNaN: true }).n
      const mean = new Float64Array(m * k)
      let total = 0
      for (const [i, f] of fits.entries()) {
        const pr = memberProba(f, x, p.classes)
        total += weights[i] ?? 1
        for (let j = 0; j < mean.length; j++) mean[j] = (mean[j] ?? 0) + (weights[i] ?? 1) * (pr[j] ?? 0)
      }
      return fromStorage(
        mean.map((v) => v / (total || 1)),
        [m, k],
        'float64',
      )
    })
    const predicted = step('predicted', () => {
      if (final !== undefined) return final.predict?.(meta()) as Tensor
      if (classifier && h.voting === 'soft') {
        const pr = proba()
        const m = pr.shape[0] ?? 0
        return fromStorage(
          Float64Array.from({ length: m }, (_, i) => p.classes[argmaxOf(pr.data.subarray(i * k, (i + 1) * k))] ?? 0),
          [m],
          'float64',
        )
      }
      const pred = voteOf(fits, weights, x, h, classifier ? p.classes : [])
      return fromStorage(pred, [pred.length], 'float64')
    })
    return { answers: hasProba ? { predicted, proba } : { predicted }, channels }
  }
}

function stackingEstimator<H extends { readonly estimators: readonly NamedEstimator[] }>(
  name: string,
  classifier: boolean,
  defaults: H,
  settings: (hyper: H) => StackingHyper,
): StackingEstimator<H> {
  const classesOf = (data: LearnData): readonly number[] => (classifier ? encodeLabels(data.y ?? [], name).classes : [])
  const algorithmOf = (data: LearnData, h: StackingHyper): Algorithm<StackingState, StackingPath> => {
    if (h.estimators.length === 0) throw new OmaiError('value', `${name}: needs at least one base estimator`)
    if (h.weights !== undefined && h.weights.length !== h.estimators.length)
      throw new OmaiError('value', `${name}: ${h.weights.length} weights for ${h.estimators.length} estimators`)
    const n = rowsOf(data.x)
    const classes = classesOf(data)
    const k = classes.length
    const y = classifier ? Float64Array.from(encodeLabels(data.y ?? [], name).codes) : targetVector(data.y ?? [], name)
    const stack = h.mode === 'stacking'
    const nBases = h.estimators.length
    const blend = stack ? h.blend : undefined
    if (blend !== undefined && !(blend > 0 && blend < 1))
      throw new OmaiError('value', `${name}: the share held out for blending must lie in (0, 1)`)
    /** The ensemble's training score from the bases' outputs so far (a vote, or the stacked model). */
    const scoreOfVote = (state: readonly Fitted[], weights: readonly number[]): number => {
      const pred = voteOf(state, weights, data.x, h, classes)
      let right = 0
      let sse = 0
      let sst = 0
      const mean = Array.from(y).reduce((a, b) => a + b, 0) / n
      for (let i = 0; i < n; i++) {
        if (classifier) right += pred[i] === (classes[y[i] ?? 0] ?? 0) ? 1 : 0
        else {
          sse += ((pred[i] ?? 0) - (y[i] ?? 0)) ** 2
          sst += ((y[i] ?? 0) - mean) ** 2
        }
      }
      return classifier ? right / n : sst > 0 ? 1 - sse / sst : 1
    }
    return {
      name,
      config: { mode: h.mode, bases: h.estimators.map(([id]) => id), voting: h.voting },
      init: () => ({
        bases: [],
        meta: [],
        labels: [],
        baseScores: [],
        scores: [],
        final: null,
        holdout: null,
        ends: [],
      }),
      step: (s, ctx) => {
        const b = s.bases.length
        if (b < nBases) {
          const [, est] = h.estimators[b] as NamedEstimator
          const holdout = blend === undefined ? null : (s.holdout ?? heldOut(blend, n, foldIn(ctx.key, 0)))
          const fitted = est.fit(
            holdout === null ? data : takeData(data, kept(holdout, n)),
            innerFitOptions({}, foldIn(ctx.key, 1), ctx.run),
          )
          const method = methodOf(fitted, classifier)
          // A stack trains on out-of-fold (or held-out) predictions; a vote shows the bases as fitted.
          const meta = stack
            ? (() => {
                if (holdout !== null) return outputsOf(fitted, method, takeData(data, holdout).x, k).values
                const folded = crossValPredict(est, data, {
                  cv: h.cv,
                  method,
                  key: foldIn(ctx.key, 0),
                  parent: ctx.run,
                })
                const flat = Float64Array.from(toFlat(folded))
                if (method === 'predictProba' && k === 2)
                  return Float64Array.from({ length: n }, (_, i) => flat[i * 2 + 1] ?? 0)
                return flat
              })()
            : outputsOf(fitted, method, data.x, k).values
          const labels = Float64Array.from(toFlat(fitted.predict?.(data.x) as Tensor))
          const baseScore = fitted.score?.(data) ?? Number.NaN
          const bases = [...s.bases, fitted.params]
          const fits = bases.map((p, i) => (h.estimators[i] as NamedEstimator)[1].revive(p))
          const weights = (h.weights ?? new Array<number>(nBases).fill(1)).slice(0, bases.length)
          const score = scoreOfVote(fits, weights)
          const write = channelWriter(ctx, STACKING_FIT)
          write('ensemble/baseScores', () => vectorOf([...s.baseScores, baseScore]))
          write(classifier ? 'eval/accuracy' : 'eval/r2', () => score)
          write('ensemble/trainScore', () => score)
          write('ensemble/weight', () => h.weights?.[b] ?? 1)
          const allLabels = [...s.labels, labels]
          write('ensemble/diversity', () => asTensor(disagreement(allLabels)) as Tensor<'float64'>)
          write('ensemble/weights', () =>
            vectorOf(h.weights === undefined ? new Array<number>(bases.length).fill(1) : weights),
          )
          return {
            bases,
            meta: [...s.meta, meta],
            labels: allLabels,
            baseScores: [...s.baseScores, baseScore],
            scores: [...s.scores, score],
            final: null,
            holdout,
            ends: [...s.ends, fittedEnd(fitted) ?? null],
          }
        }
        // The final estimator of a stack, on the out-of-fold (or held-out) predictions.
        const rows = s.holdout === null ? data : takeData(data, s.holdout)
        const features = levelOne(s, rows, h.passthrough)
        const final = h.final.fit({ ...rows, x: features }, innerFitOptions({}, foldIn(ctx.key, 2), ctx.run))
        const fits = s.bases.map((p, i) => (h.estimators[i] as NamedEstimator)[1].revive(p))
        const methods = fits.map((f) => methodOf(f, classifier))
        const parts = fits.map((f, i) => {
          const o = outputsOf(f, methods[i] as Method, data.x, k)
          return [o.values, o.width] as const
        })
        const predicted = Float64Array.from(
          toFlat(final.predict?.(metaMatrix(parts, n, h.passthrough ? data.x : undefined)) as Tensor),
        )
        let right = 0
        let sse = 0
        let sst = 0
        const mean = Array.from(y).reduce((a, b) => a + b, 0) / n
        for (let i = 0; i < n; i++) {
          if (classifier) right += predicted[i] === (classes[y[i] ?? 0] ?? 0) ? 1 : 0
          else {
            sse += ((predicted[i] ?? 0) - (y[i] ?? 0)) ** 2
            sst += ((y[i] ?? 0) - mean) ** 2
          }
        }
        const score = classifier ? right / n : sst > 0 ? 1 - sse / sst : 1
        const write = channelWriter(ctx, STACKING_FIT)
        write(classifier ? 'eval/accuracy' : 'eval/r2', () => score)
        write('ensemble/trainScore', () => score)
        write('ensemble/weights', () => vectorOf(weightsOf(final.params, final.featureImportances, s.bases.length)))
        write('ensemble/outOfFold', () => features as Tensor<'float64'>)
        return { ...s, scores: [...s.scores, score], final: final.params, ends: [...s.ends, fittedEnd(final) ?? null] }
      },
      // The ensemble ends as the worst of its members (membersEnd): converged only when every member did.
      done: (s) => {
        if (s.bases.length < nBases || (stack && s.final === null)) return undefined
        const broken = s.bases.some((p, i) => brokenFit((h.estimators[i] as NamedEstimator)[1], p, data.x))
        if (broken) return 'diverged'
        return (
          membersEnd(
            s.ends.map((e) => e ?? undefined),
            'member',
          )?.status ?? 'completed'
        )
      },
      reason: (s, _t, status) => {
        if (status === 'diverged') return BROKEN_BASE
        return (
          membersEnd(
            s.ends.map((e) => e ?? undefined),
            'member',
          )?.reason ??
          (stack ? `all ${nBases} base estimators and the final one fitted` : `all ${nBases} base estimators fitted`)
        )
      },
    }
  }
  return observable<
    H,
    StackingState,
    StackingParams,
    StackingVerbs,
    StackingPath,
    EnsembleAnswers,
    StackingFitChannels,
    StackingPredictChannels
  >(
    {
      channels: { fit: STACKING_FIT, predict: STACKING_PREDICT },
      name,
      kind: classifier ? 'classifier' : 'regressor',
      defaults,
      // A vote has nothing to search; a stack its folds.
      ...('cv' in defaults
        ? {
            hyperSpace: (hyper: H) => {
              const h = settings(hyper)
              return dict({ cv: int(2, Math.max(10, h.cv), { default: h.cv, label: 'folds' }) })
            },
          }
        : {}),
      algorithm: (data, hyper) => algorithmOf(data, settings(hyper)),
      params: (state, data, hyper) => {
        const h = settings(hyper)
        return {
          bases: [...state.bases],
          final: state.final,
          classes: [...classesOf(data)],
          outOfFold:
            state.final === null
              ? null
              : (toArray(
                  levelOne(state, state.holdout === null ? data : takeData(data, state.holdout), h.passthrough),
                ) as number[][]),
          holdout: state.holdout === null ? null : [...state.holdout],
          nFeatures: matrixView(data.x, name, { allowNaN: true }).d,
          mode: h.mode,
          weights:
            state.final !== null
              ? weightsOf(state.final, undefined, state.bases.length)
              : (h.weights ?? new Array<number>(state.bases.length).fill(1)).slice(0, state.bases.length),
        }
      },
      chain: (p, hyper) => stackingChain(name, classifier, p, settings(hyper)),
      verbs: (p, hyper, chain) => {
        const h = settings(hyper)
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        if (!classifier) return withDefaultScore('regressor', { predict, nFeaturesIn: p.nFeatures })
        const final = p.final === null ? undefined : h.final.revive(p.final)
        const hasProba = final !== undefined ? final.predictProba !== undefined : h.voting === 'soft'
        const proba = (x: TensorLike): Tensor => chain(x).answers.proba?.() as Tensor
        return withDefaultScore('classifier', {
          predict,
          ...(hasProba
            ? { predictProba: proba, predictDistribution: (x: TensorLike) => categorical({ probs: proba(x) }) }
            : {}),
          classes: p.classes,
          nFeaturesIn: p.nFeatures,
        })
      },
      maxSteps: (hyper) => {
        const h = settings(hyper)
        return h.estimators.length + (h.mode === 'stacking' ? 1 : 0)
      },
      contract: (): Contract<StackingState, StackingPath> =>
        // The fit channels are declared in `channels`; here is what is computed from the state when asked for.
        defineContract({
          'model/diversity': derived<StackingState>({
            description: 'the pairwise disagreement of the bases fitted so far',
            compute: (state) => disagreement(state.labels),
          }),
        }) as unknown as Contract<StackingState, StackingPath>,
      projections: {
        'ensemble/stages': (run, _data, hyper, state) => {
          const h = settings(hyper)
          const columns = {
            method: name,
            scoreName: classifier ? 'training accuracy' : 'training R²',
            higherIsBetter: true,
          }
          return (
            state === undefined
              ? stagesFromRun(run, { ...columns, weight: 'ensemble/weight', train: 'ensemble/trainScore' })
              : stagesOf({
                  ...columns,
                  // One weight per base; a stack's last stage is its final estimator, and the weights are then left out.
                  weights: state.bases.map((_, b) => h.weights?.[b] ?? 1),
                  train: state.scores,
                })
          ) as Exposition | undefined
        },
      },
    },
    defaults,
  )
}

/** The ensemble's predictions from its bases: the weighted majority of labels, the mean of probabilities, or values. */
function voteOf(
  fits: readonly Fitted[],
  weights: readonly number[],
  x: TensorLike,
  h: Pick<StackingHyper, 'mode' | 'voting'>,
  classes: readonly number[],
): Float64Array {
  const m = matrixView(x, 'voting', { allowNaN: true }).n
  const k = classes.length
  const w = (i: number): number => weights[i] ?? 1
  if (k === 0) {
    const mean = new Float64Array(m)
    let total = 0
    for (const [i, f] of fits.entries()) {
      const pred = toFlat((f.predict as NonNullable<Verbs['predict']>)(x))
      total += w(i)
      for (let r = 0; r < m; r++) mean[r] = (mean[r] ?? 0) + w(i) * (pred[r] ?? 0)
    }
    return mean.map((v) => v / (total || 1))
  }
  const soft = h.mode === 'voting' ? h.voting === 'soft' : fits.every((f) => f.predictProba !== undefined)
  const score = new Float64Array(m * k)
  for (const [i, f] of fits.entries()) {
    if (soft) {
      const pr = memberProba(f, x, classes)
      for (let j = 0; j < score.length; j++) score[j] = (score[j] ?? 0) + w(i) * (pr[j] ?? 0)
    } else {
      const pred = toFlat((f.predict as NonNullable<Verbs['predict']>)(x))
      for (let r = 0; r < m; r++) {
        const c = classes.indexOf(pred[r] ?? Number.NaN)
        if (c >= 0) score[r * k + c] = (score[r * k + c] ?? 0) + w(i)
      }
    }
  }
  return Float64Array.from({ length: m }, (_, r) => classes[argmaxOf(score.subarray(r * k, (r + 1) * k))] ?? 0)
}

/** How often each pair of bases differ on the training rows (labels), or their mean squared difference (values). */
function disagreement(labels: readonly Float64Array[]): number[][] {
  return labels.map((a) =>
    labels.map((b) => {
      const n = a.length
      let differ = 0
      let discrete = true
      for (let i = 0; i < n; i++) {
        if (!Number.isInteger(a[i] ?? 0) || !Number.isInteger(b[i] ?? 0)) discrete = false
      }
      for (let i = 0; i < n; i++)
        differ += discrete ? ((a[i] ?? 0) === (b[i] ?? 0) ? 0 : 1) : ((a[i] ?? 0) - (b[i] ?? 0)) ** 2
      return differ / Math.max(n, 1)
    }),
  )
}

/** What a stack's final estimator gave each base: its coefficients, else its importances, else equal weights. */
function weightsOf(params: Json, importances: readonly number[] | undefined, nBases: number): number[] {
  if (typeof params === 'object' && params !== null && !Array.isArray(params)) {
    const record = params as { readonly [key: string]: Json }
    const coef = record['coef'] ?? record['coefficients']
    if (Array.isArray(coef)) return coef.flat(2).filter((v): v is number => typeof v === 'number')
  }
  return importances !== undefined && importances.length > 0 ? [...importances] : new Array<number>(nBases).fill(1)
}

// The one normaliser of the voting ensembles, for the factory and `with`.
const votingDefaults = (hyper: Partial<VotingHyper>): VotingHyper => ({
  estimators: hyper.estimators ?? [],
  voting: hyper.voting ?? 'hard',
  ...(hyper.weights === undefined ? {} : { weights: hyper.weights }),
})

// What a vote reads: the settings of a stack with no final estimator.
const votingSettings =
  (final: Estimator) =>
  (h: VotingHyper): StackingHyper => ({ ...h, mode: 'voting', final, cv: 5, passthrough: false })

// The one normaliser of the stacking ensembles, for the factory and `with`.
const stackingDefaults =
  (final: Estimator) =>
  (hyper: Partial<StackHyper>): StackHyper => ({
    estimators: hyper.estimators ?? [],
    final: hyper.final ?? final,
    cv: hyper.cv ?? 5,
    passthrough: hyper.passthrough ?? false,
    ...(hyper.blend === undefined ? {} : { blend: hyper.blend }),
  })

// What a stack reads.
const stackSettings = (h: StackHyper): StackingHyper => ({ ...h, mode: 'stacking', voting: 'hard' })

/**
 * A voting classifier (sklearn.ensemble.VotingClassifier): the bases are fitted one per step and their predictions
 * combined, by a weighted majority of labels (`hard`) or the weighted mean of probabilities (`soft`). `withObservables`
 * switches on the fit channels `ensemble/baseScores` (each base's training score), `ensemble/diversity` (pairwise
 * disagreement), `ensemble/weights` and `eval/accuracy` of the vote so far, and the predict channels `query/meta` and
 * `query/predictions`, what the bases say of a query.
 *
 * @param hyper - The named bases, `voting` (hard) and `weights`.
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Vote over several fitted classifiers.
 * @example
 * ```ts
 * import { votingClassifier, baggingClassifier } from 'omai-engine/ensembles'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * const bases = [['a', decisionTreeClassifier({ maxDepth: 1 })], ['b', decisionTreeClassifier({ maxDepth: 2 })]]
 * votingClassifier({ estimators: bases, voting: 'soft' }).fit({ x, y }).params.bases.length // => 2
 * ```
 */
export function votingClassifier<const L extends readonly NamedEstimator[]>(
  hyper: Partial<VotingHyper> & { readonly estimators: L },
): Holding<StackingEstimator<VotingHyper>, L, 'estimators'> {
  checkOptions('voting-classifier', hyper, VOTING_OPTIONS)
  const made = stackingEstimator(
    'voting-classifier',
    true,
    votingDefaults(hyper),
    votingSettings(decisionTreeClassifier({ maxDepth: 2, record: 0 })),
  )
  return holding(made, 'estimators', hyper.estimators)
}

/**
 * A voting regressor (sklearn.ensemble.VotingRegressor): the weighted mean of the bases' predictions.
 *
 * @param hyper - The named bases and `weights`.
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Weighted mean of several regressors.
 * @example
 * ```ts
 * import { votingRegressor } from 'omai-engine/ensembles'
 * import { decisionTreeRegressor } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 20 }, (_, i) => [i])
 * const f = votingRegressor({ estimators: [['a', decisionTreeRegressor({ maxDepth: 1 })], ['b', decisionTreeRegressor({ maxDepth: 2 })]] })
 * toFlat(f.fit({ x, y: x.map(([a = 0]) => a) }).predict([[3]])).length // => 1
 * ```
 */
export function votingRegressor<const L extends readonly NamedEstimator[]>(
  hyper: Partial<VotingHyper> & { readonly estimators: L },
): Holding<StackingEstimator<VotingHyper>, L, 'estimators'> {
  checkOptions('voting-regressor', hyper, VOTING_OPTIONS)
  const made = stackingEstimator(
    'voting-regressor',
    false,
    votingDefaults(hyper),
    votingSettings(decisionTreeRegressor({ maxDepth: 2, record: 0 })),
  )
  return holding(made, 'estimators', hyper.estimators)
}

/**
 * A stacking classifier (sklearn.ensemble.StackingClassifier): each base is fitted and cross-validated in turn (one per
 * step), and a last step fits the final estimator on the bases' out-of-fold probabilities (decision scores or labels
 * for bases without), so it learns how far to trust each. `passthrough` adds the original features.
 *
 * @param hyper - The named bases, the `final` estimator (default a shallow tree), `cv` folds (5) and `passthrough`.
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Stacked generalisation; voting ensembles sit beside it.
 * @example
 * ```ts
 * import { stackingClassifier } from 'omai-engine/ensembles'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 60, ((i * 7) % 11) / 11])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * const bases = [['stump', decisionTreeClassifier({ maxDepth: 1 })], ['deep', decisionTreeClassifier()]]
 * stackingClassifier({ estimators: bases, cv: 3 }).fit({ x, y }).params.final === null // => false
 * ```
 */
export function stackingClassifier<const L extends readonly NamedEstimator[], M extends Estimator = Estimator>(
  hyper: Partial<StackHyper> & { readonly estimators: L; readonly final?: M },
): Holding<Holding<StackingEstimator<StackHyper>, L, 'estimators'>, M, 'final'> {
  checkOptions('stacking-classifier', hyper, STACKING_OPTIONS)
  const made = stackingEstimator(
    'stacking-classifier',
    true,
    stackingDefaults(decisionTreeClassifier({ maxDepth: 2, record: 0 }))(hyper),
    stackSettings,
  )
  return holding(holding(made, 'estimators', hyper.estimators), 'final', hyper.final)
}

/**
 * A stacking regressor (sklearn.ensemble.StackingRegressor): the final estimator is fitted on the bases' out-of-fold
 * predictions.
 *
 * @param hyper - As {@link stackingClassifier}.
 * @returns The estimator.
 * @concept ensembles
 * @index estimator Stacked regressors with a fitted final estimator.
 * @example
 * ```ts
 * import { stackingRegressor } from 'omai-engine/ensembles'
 * import { decisionTreeRegressor } from 'omai-engine/trees'
 * const x = Array.from({ length: 30 }, (_, i) => [i])
 * const f = stackingRegressor({ estimators: [['a', decisionTreeRegressor({ maxDepth: 2 })]], cv: 3 })
 * f.fit({ x, y: x.map(([a = 0]) => a) }).params.mode // => 'stacking'
 * ```
 */
export function stackingRegressor<const L extends readonly NamedEstimator[], M extends Estimator = Estimator>(
  hyper: Partial<StackHyper> & { readonly estimators: L; readonly final?: M },
): Holding<Holding<StackingEstimator<StackHyper>, L, 'estimators'>, M, 'final'> {
  checkOptions('stacking-regressor', hyper, STACKING_OPTIONS)
  const made = stackingEstimator(
    'stacking-regressor',
    false,
    stackingDefaults(decisionTreeRegressor({ maxDepth: 2, record: 0 }))(hyper),
    stackSettings,
  )
  return holding(holding(made, 'estimators', hyper.estimators), 'final', hyper.final)
}
