/**
 * The estimator kinds as add-ons to a base: what a classifier, a regressor, a clusterer, a transformer or an outlier
 * detector brings to every method of its kind, whatever way it runs. Each kind contributes standard probes, computed
 * from any state through the fitted value it yields: a decision surface over the plane and the predictions on the
 * training rows for classifiers and regressors, the assignments for clusterers, the embedding for transformers, the
 * scores for outlier detectors. They are one probe table (`kindProbeTable`), with their arguments and result types, so a
 * session's `probe` is typed for them; adding a probe to every classifier is one entry here.
 */

import { type Json, OmaiError, toRows } from '../../base/index.ts'
import type { DecisionSurface } from '../../exposition/index.ts'
import { int, multiDiscrete, real } from '../../space/index.ts'
import { asTensor, type Tensor, toFlat } from '../../tensor/index.ts'
import {
  type DerivedSource,
  type NoArgs,
  type ProbeDecl,
  type ProbeIndex,
  probe,
  probeInfo,
  probeSources,
} from '../../trace/index.ts'
import type { EstimatorKind, Fitted, LearnData } from '../estimator.ts'
import { decisionSurfaceOf } from '../explained.ts'

/** What the kind probes need: the training data and the fitted value a state yields. */
export interface KindContext<S> {
  readonly data: LearnData
  fitted(state: S): Fitted
}

/**
 * What a model's own probes are given beside the state: the training data, the hyperparameters, and the fitted value
 * of any state.
 */
export interface ModelProbeContext<S = unknown, H = unknown> extends KindContext<S> {
  readonly hyper: H
}

/** The standard derived paths of a kind, as contract sources. */
export type KindProbes<S> = Readonly<Record<string, DerivedSource<S>>>

/** The arguments of `model/decision-surface`: the grid's resolution, the two features it spans and its padding. */
export interface SurfaceProbeArgs {
  /** Points along each axis of the grid. */
  readonly resolution: number
  /** The two columns the grid spans (the others are held at their means). */
  readonly features: readonly number[]
  /** How far the grid reaches beyond the rows, as a fraction of their range. */
  readonly padding: number
}

/** The probes the kinds add, with the arguments each takes and the type it returns. */
export interface KindProbeTable {
  /** Classifiers and regressors: the prediction over a grid of two features, with the training rows. */
  readonly 'model/decision-surface': ProbeDecl<unknown, SurfaceProbeArgs, DecisionSurface, KindContext<unknown>>
  /** Classifiers and regressors: the prediction for each training row. */
  readonly 'model/predictions': ProbeDecl<unknown, NoArgs, number[], KindContext<unknown>>
  /** Clusterers: the cluster of each training row. */
  readonly 'model/assignments': ProbeDecl<unknown, NoArgs, number[], KindContext<unknown>>
  /** Transformers: the training rows mapped forwards, one list per row. */
  readonly 'model/embedding': ProbeDecl<unknown, NoArgs, number[][], KindContext<unknown>>
  /** Outlier detectors: the score of each training row. */
  readonly 'model/scores': ProbeDecl<unknown, NoArgs, number[], KindContext<unknown>>
}

/** The paths the kinds add, as a type: the bases include them in the paths of their sessions. */
export type KindPath = keyof KindProbeTable

/** The probe every estimator has: its fitted parameters at a step, of type `P`. */
export interface ParamsProbe<P> {
  readonly 'model/params': ProbeDecl<unknown, NoArgs, P, unknown>
}

/** The probes of an estimator's session whose parameters are `P`: the kind's and `model/params`. */
export type EstimatorProbes<P> = KindProbeTable & ParamsProbe<P>

const PARAMS = 'the fitted parameters at this step'

const rows = (t: Tensor): number[][] => {
  const d = t.shape[1] ?? 1
  const flat = toFlat(t)
  return toRows(flat, Math.ceil(flat.length / d), d)
}

function verb<K extends 'predict' | 'transform' | 'decisionFunction'>(fitted: Fitted, name: K): NonNullable<Fitted[K]> {
  const f = fitted[name]
  if (f === undefined) throw new OmaiError('value', `${fitted.estimator}: no ${name} to derive from`)
  return f
}

// The two columns a surface spans, checked against the data (one column: the grid is a line along it).
function surfaceFeatures(x: LearnData['x'], features: readonly number[]): readonly [number, number] {
  const d = asTensor(x).shape[1] ?? 1
  const [fi = 0, fj = 1] = features
  if (d === 1) return [0, 0]
  if (fi >= d || fj >= d || fi === fj)
    throw new OmaiError('value', `model/decision-surface: features [${fi}, ${fj}] are not two of the ${d} columns`)
  return [fi, fj]
}

/**
 * The probes the kinds add: `model/decision-surface` (its resolution, features and padding as arguments),
 * `model/predictions`, `model/assignments`, `model/embedding` and `model/scores`. Each predicts or maps every
 * training row, so each is dear.
 *
 * @index table The probes of the estimator kinds, with their arguments and result types.
 * @example
 * ```ts
 * import { kindProbeTable } from 'omai-engine/estimator'
 * Object.keys(kindProbeTable['model/decision-surface'].args) // => ['resolution', 'features', 'padding']
 * ```
 */
export const kindProbeTable: KindProbeTable = {
  'model/decision-surface': probe({
    description: 'the prediction over the plane of two features, with the training rows',
    cost: 'dear',
    args: {
      resolution: int(2, 400, { default: 30, description: 'points along each axis of the grid' }),
      features: multiDiscrete([1_000_000, 1_000_000], {
        default: [0, 1],
        description: 'the two columns the grid spans; the others are held at their means',
      }),
      padding: real(0, 10, { default: 0.1, description: 'how far the grid reaches beyond the rows, as a fraction' }),
    },
    compute: (s: unknown, { resolution, features, padding }, ctx: KindContext<unknown>): DecisionSurface => {
      const { data } = ctx
      const names = (data as { readonly featureNames?: readonly string[] }).featureNames
      return decisionSurfaceOf(ctx.fitted(s), data.x, {
        resolution,
        features: surfaceFeatures(data.x, features),
        padding,
        ...(data.y === undefined ? {} : { y: data.y }),
        ...(names === undefined ? {} : { featureNames: names }),
      })
    },
  }),
  'model/predictions': probe({
    description: 'the predictions on the training rows',
    cost: 'dear',
    compute: (s: unknown, _args, ctx: KindContext<unknown>) => toFlat(verb(ctx.fitted(s), 'predict')(ctx.data.x)),
  }),
  'model/assignments': probe({
    description: 'the cluster of each training row',
    cost: 'dear',
    compute: (s: unknown, _args, ctx: KindContext<unknown>) => toFlat(verb(ctx.fitted(s), 'predict')(ctx.data.x)),
  }),
  'model/embedding': probe({
    description: 'the training rows mapped forwards',
    cost: 'dear',
    compute: (s: unknown, _args, ctx: KindContext<unknown>) => rows(verb(ctx.fitted(s), 'transform')(ctx.data.x)),
  }),
  'model/scores': probe({
    description: 'the outlier score of each training row',
    cost: 'dear',
    compute: (s: unknown, _args, ctx: KindContext<unknown>) =>
      toFlat(verb(ctx.fitted(s), 'decisionFunction')(ctx.data.x)),
  }),
}

/**
 * The probes of one kind.
 *
 * @param kind - The kind.
 * @returns The paths of `kindProbeTable` that the kind has (none for a density, say).
 * @example
 * ```ts
 * import { kindProbePaths } from 'omai-engine/estimator'
 * kindProbePaths('regressor') // => ['model/decision-surface', 'model/predictions']
 * ```
 */
export function kindProbePaths(kind: EstimatorKind): readonly KindPath[] {
  switch (kind) {
    case 'classifier':
    case 'regressor':
      return ['model/decision-surface', 'model/predictions']
    case 'clusterer':
      return ['model/assignments']
    case 'transformer':
      return ['model/embedding']
    case 'outlier':
      return ['model/scores']
    default:
      return []
  }
}

/**
 * The probes of one kind listed by name, as a model shows them beside its channels.
 *
 * @param kind - The kind.
 * @returns Description, cost and argument spaces of each probe of the kind.
 * @example
 * ```ts
 * import { kindProbeInfo } from 'omai-engine/estimator'
 * Object.keys(kindProbeInfo('clusterer')) // => ['model/assignments']
 * ```
 */
export function kindProbeInfo(kind: EstimatorKind): Partial<ProbeIndex<KindProbeTable>> {
  const all = probeInfo(kindProbeTable)
  return Object.fromEntries(kindProbePaths(kind).map((path) => [path, all[path]])) as Partial<
    ProbeIndex<KindProbeTable>
  >
}

/**
 * The standard derived paths of an estimator kind, as contract sources: the kind's probes of `kindProbeTable`, which
 * check and complete their arguments.
 *
 * @param kind - The kind.
 * @param ctx - The data and the fitted value of a state.
 * @returns Derived sources by path (`model/decision-surface`, `model/predictions`, `model/assignments`,
 *   `model/embedding`, `model/scores`), empty for kinds with none.
 * @concept log-contract
 * @example
 * ```ts
 * import { kindProbes } from 'omai-engine/estimator'
 * const fitted = () => ({ estimator: 'x', kind: 'classifier', params: {} })
 * Object.keys(kindProbes('classifier', { data: { x: [[0, 0]] }, fitted })) // => ['model/decision-surface', 'model/predictions']
 * ```
 */
export function kindProbes<S>(kind: EstimatorKind, ctx: KindContext<S>): KindProbes<S> {
  const table = Object.fromEntries(kindProbePaths(kind).map((path) => [path, kindProbeTable[path]]))
  return probeSources<S, KindContext<S>, typeof table>(table, ctx, 'kind') as KindProbes<S>
}

/**
 * How `model/params` is listed: the probe every estimator has.
 *
 * @returns Its entry, under its path.
 * @example
 * ```ts
 * import { paramsProbeInfo } from 'omai-engine/estimator'
 * paramsProbeInfo()['model/params'].cost // => 'cheap'
 * ```
 */
export function paramsProbeInfo(): ProbeIndex<ParamsProbe<Json>> {
  return { 'model/params': { name: 'model/params', description: PARAMS, cost: 'cheap', args: {} } }
}

/**
 * The `model/params` probe of a base: the fitted parameters at a step, as plain JSON.
 *
 * @param params - The parameters of a state.
 * @returns The probe, for a probe table.
 * @example
 * ```ts
 * import { paramsProbe } from 'omai-engine/estimator'
 * paramsProbe((s: number) => ({ mean: s })).compute(2, {}, undefined) // => { mean: 2 }
 * ```
 */
export function paramsProbe<S, P extends Json>(params: (state: S) => P): ProbeDecl<S, NoArgs, P, unknown> {
  return probe({ description: PARAMS, compute: (s: S, _args, _ctx: unknown) => params(s) })
}
