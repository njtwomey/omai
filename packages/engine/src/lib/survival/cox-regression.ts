/**
 * Cox's proportional hazards regression as an estimator on the observable base: `fit(data)` minimises the partial
 * likelihood with the solver of the slot (Newton by default), `session(data)` steps the same run one iteration at a
 * time, and `withObservables` records what happens inside at every step (coefficients, score, the risk-set means each
 * failure is compared with, the baseline hazard, the martingale residuals). The data may hold late entries and
 * covariates that change over time: `{ x, time, event, entry, id }`, one row per interval (see `startStopRows`). The
 * numbers are those of `coxPh`, which is the same fit as one call.
 *
 * @index structure Cox regression as an estimator that can be stepped and watched.
 */

import { OmaiError } from '../base/index.ts'
import {
  type IterativeSessionOptions,
  type LearnData,
  type NoChannels,
  type ObservableEstimator,
  type ObservableFitOptions,
  observable,
  type Verbs,
  type WrittenChoices,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { coefficientTable, type Exposition } from '../exposition/index.ts'
import { newtonAt, type SlotState, slotAlgorithm, smoothSolverConfig, smoothSolvers } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { choice, dict, type SpaceValue } from '../space/index.ts'
import {
  asTensor,
  concat,
  exp,
  expandDims,
  fromStorage,
  matmul,
  mul,
  neg,
  searchsorted,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  channelSchema,
  defineContract,
  derived,
  type ObservationOf,
  type StandardChannels,
} from '../trace/index.ts'
import { planOf, riskSetMeans } from './_cox-plan.ts'
import { summariseCox } from './_cox-summary.ts'
import { COX_FIT, COX_PREDICT, type CoxFitChannels, type CoxPredictChannels, coxSolverChannels } from './channels.ts'
import { concordanceIndex } from './concordance.ts'
import {
  type CoxData,
  type CoxFit,
  type CoxProblem,
  type CoxTies,
  coxData,
  coxProblem,
  martingaleResiduals,
} from './cox.ts'
import { breslowBaseline } from './cox-loss.ts'
import { type CovariatePath, coxPredictSurvivalChanging } from './start-stop.ts'

/** The data of `coxRegression`: covariates with times, and what says when each row was at risk. */
export interface CoxRegressionData {
  /** The covariates `[rows, p]` (a vector is one covariate). */
  readonly x: TensorLike
  /** When each row ends. */
  readonly time: TensorLike
  /** 1 where the row ends with the event (omitted: all events). */
  readonly event?: TensorLike
  /** When each row starts to be at risk: late entry, or the start of an interval. */
  readonly entry?: TensorLike
  /** The subject of each row, where a subject has several. */
  readonly id?: TensorLike
  /** A baseline hazard for each value. */
  readonly strata?: TensorLike
  /** The names of the covariates. */
  readonly names?: readonly string[]
}

/** The hyperparameters of {@link coxRegression}. */
export interface CoxRegressionHyper {
  /** Tied event times: `'efron'` (default) or `'breslow'`. */
  readonly ties: CoxTies
  /** A ridge penalty: `ridge / 2 |beta|^2` on the mean negative log-likelihood (default 0). */
  readonly ridge: number
  /** The solver, a value of `smoothSolvers.space` (default Newton). */
  readonly solver: SpaceValue
  /** Stop when the largest entry of the objective's gradient falls below this (default 1e-10). */
  readonly tol: number
  /** The step budget (default 100). */
  readonly maxIterations: number
  /** The confidence level of the intervals (default 0.95). */
  readonly level: number
}

/** The state of the solver run of {@link coxRegression}. */
export type CoxRegressionState = SlotState & {
  readonly coefficients: readonly number[]
  readonly objective: number
  readonly logLikelihood: number
  /** The gradient of the partial log-likelihood. */
  readonly score: readonly number[]
  readonly gradient: number
  readonly evaluations: number
  readonly stalled: boolean
}

/** The fitted parameters of {@link coxRegression}: plain JSON, enough to predict from. */
export type CoxRegressionParams = {
  readonly names: string[]
  /** The log hazard ratio of a unit increase of each covariate. */
  readonly coef: number[]
  readonly standardError: number[]
  readonly pValue: number[]
  /** The interval of each coefficient at `level`. */
  readonly lower: number[]
  readonly upper: number[]
  /** The inverse observed information. */
  readonly covariance: number[][]
  readonly logLikelihood: number
  readonly nullLogLikelihood: number
  /** The likelihood-ratio, Wald and score tests of all coefficients being zero. */
  readonly tests: {
    readonly likelihoodRatio: { statistic: number; pValue: number }
    readonly wald: { statistic: number; pValue: number }
    readonly score: { statistic: number; pValue: number }
  }
  /** Harrell's C on the training rows (-1 when no pair can be compared). */
  readonly concordance: number
  /** Breslow's baseline cumulative hazard of each stratum. */
  readonly baseline: { stratum: number; time: number[]; cumulativeHazard: number[] }[]
  /** Rows, subjects and events. */
  readonly n: number
  readonly nSubjects: number
  readonly nEvents: number
  readonly level: number
  readonly ties: CoxTies
  readonly iterations: number
  readonly converged: boolean
}

/** What a fitted Cox regression offers. */
export interface CoxRegressionVerbs extends Verbs {
  /** The linear predictor `[queries]`: the log hazard ratio against covariates of zero. */
  readonly predict: (x: TensorLike) => Tensor
  /** The hazard ratio against covariates of zero `[queries]`. */
  readonly hazardRatio: (x: TensorLike) => Tensor
  /** `H(t | x) = H0(t) exp(x beta)` `[queries, times]` (default times: the stratum's event times). */
  readonly cumulativeHazard: (x: TensorLike, times?: ArrayLike<number>, stratum?: number) => Tensor
  /** `S(t | x) = exp(-H(t | x))` `[queries, times]`. */
  readonly survival: (x: TensorLike, times?: ArrayLike<number>, stratum?: number) => Tensor
  /** The survival curve of one subject whose covariates change, `[times]`. */
  readonly survivalChanging: (path: CovariatePath, times: ArrayLike<number>, stratum?: number) => Tensor
  /** Harrell's C on rows of the same shape as the training data. */
  readonly score: (data: LearnData) => number
  readonly nFeaturesIn: number
}

/** The answers of a query of {@link coxRegression}. */
export interface CoxAnswers {
  /** The linear predictor `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** What `hazardRatio` returns. */
  readonly hazardRatio: Tensor
}

type Direct<FC, C> = ObservableEstimator<
  CoxRegressionHyper,
  CoxRegressionState,
  CoxRegressionParams,
  CoxRegressionVerbs,
  never,
  CoxAnswers,
  CoxFitChannels,
  CoxPredictChannels,
  FC,
  C
>

/** The Cox regression estimator: the observable base over survival data. */
export interface CoxRegressionEstimator<FC = NoChannels, C = NoChannels>
  extends Omit<Direct<FC, C>, 'fit' | 'with' | 'withObservables' | 'method' | 'session'> {
  /** The method of the fit on a dataset. */
  method(data: CoxRegressionData): ReturnType<Direct<FC, C>['method']>
  /** A session of the fit, one solver iteration a step, with the model at any reached step. */
  session(data: CoxRegressionData, options?: IterativeSessionOptions): ReturnType<Direct<FC, C>['session']>
  /** Fit the model. */
  fit(data: CoxRegressionData, options?: ObservableFitOptions<CoxFitChannels, never>): ReturnType<Direct<FC, C>['fit']>
  /** The same estimator with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<CoxFitChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<CoxPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, CoxFitChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, CoxPredictChannels & StandardChannels>
  }): CoxRegressionEstimator<U, W>
  with(changes: Partial<CoxRegressionHyper>): CoxRegressionEstimator<FC, C>
}

const DEFAULTS: CoxRegressionHyper = {
  ties: 'efron',
  ridge: 0,
  solver: newtonAt(1e-10),
  tol: 1e-10,
  maxIterations: 100,
  level: 0.95,
}

// The data are read, and the partial likelihood built, once for each dataset handed over.
const read = new WeakMap<LearnData, CoxData>()

function coxDataOf(data: LearnData): CoxData {
  let cox = read.get(data)
  if (cox === undefined) {
    const d = data as unknown as CoxRegressionData
    if (d.time === undefined || d.x === undefined)
      throw new OmaiError('value', 'coxRegression: the data need x and time: { x, time, event, entry, id }')
    cox = coxData(d.time, d.event, d.x, {
      ...(d.strata === undefined ? {} : { strata: d.strata }),
      ...(d.names === undefined ? {} : { names: d.names }),
      ...(d.entry === undefined ? {} : { entry: d.entry }),
      ...(d.id === undefined ? {} : { id: d.id }),
    })
    read.set(data, cox)
  }
  return cox
}

const problemOf = (data: LearnData, h: CoxRegressionHyper): CoxProblem =>
  coxProblem(coxDataOf(data), { ties: h.ties, ridge: h.ridge })

/** The tables of `solver/objective` and the rest, as the algorithm declares them. */
function algorithmOf(data: LearnData, h: CoxRegressionHyper, key: Key): Algorithm<CoxRegressionState> {
  const cox = coxDataOf(data)
  const problem = problemOf(data, h)
  const n = cox.sample.n
  return slotAlgorithm<CoxRegressionState>({
    name: 'cox-regression',
    config: { ties: h.ties, ridge: h.ridge, tol: h.tol, solver: h.solver },
    schema: channelSchema(coxSolverChannels),
    problem,
    solver: h.solver,
    key,
    tol: h.tol,
    view: (r, evaluations, stalled) => {
      const beta = tensor(Array.from(r.x))
      const penalty = (h.ridge / 2) * (toFlat(sum(mul(beta, beta)))[0] ?? 0)
      // The objective is the mean negative log-likelihood plus the penalty: undo both for what the model reports.
      return {
        coefficients: Array.from(r.x),
        objective: r.value,
        logLikelihood: -n * (r.value - penalty),
        score: toFlat(mul(sub(tensor(Array.from(r.grad)), mul(beta, h.ridge)), -n)),
        gradient: Math.max(0, ...Array.from(r.grad, Math.abs)),
        evaluations,
        stalled,
      }
    },
    observe: (s): ObservationOf<unknown> => ({
      metrics: { objective: s.objective, logLikelihood: s.logLikelihood },
      tensors: {
        coefficients: { role: 'param', value: s.coefficients as number[], shape: [cox.p] },
        score: { role: 'grad', value: s.score as number[], shape: [cox.p] },
      },
    }),
  })
}

/** The linear predictor of every training row at some coefficients. */
function linearPredictor(cox: CoxData, beta: readonly number[]): Tensor {
  return matmul(fromStorage(cox.x, [cox.sample.n, cox.p], 'float64'), tensor(Array.from(beta))) as Tensor
}

/** Breslow's baseline hazard of the training rows at some coefficients. */
function baselineOf(cox: CoxData, beta: readonly number[]): CoxFit['baseline'] {
  return breslowBaseline(linearPredictor(cox, beta), cox.sample.time, cox.sample.event, {
    strata: cox.strata,
    ...(cox.entry === undefined ? {} : { entry: cox.entry }),
  })
}

/** The covariates' mean over each event time's risk set, weighted by the risk scores `[events, p]`. */
function riskMeansOf(cox: CoxData, beta: readonly number[]): number[][] {
  const plan = planOf(cox)
  const scores = toFlat(exp(take(linearPredictor(cox, beta), Array.from(plan.order))) as Tensor)
  const means = riskSetMeans(plan, Float64Array.from(scores))
  return toArray(fromStorage(means, [plan.groupStart.length, cox.p], 'float64')) as number[][]
}

function paramsOf(s: CoxRegressionState, data: LearnData, h: CoxRegressionHyper): CoxRegressionParams {
  const cox = coxDataOf(data)
  const fit = summariseCox(cox, problemOf(data, h), s.coefficients, h.level)
  const test = (t: CoxFit['wald']): { statistic: number; pValue: number } => ({
    statistic: t.statistic,
    pValue: t.pValue,
  })
  return {
    names: [...fit.names],
    coef: [...fit.beta],
    standardError: fit.coefficients.map((c) => c.standardError),
    pValue: fit.coefficients.map((c) => c.pValue),
    lower: fit.coefficients.map((c) => c.lower),
    upper: fit.coefficients.map((c) => c.upper),
    covariance: fit.covariance.map((row) => [...row]),
    logLikelihood: fit.logLikelihood,
    nullLogLikelihood: fit.nullLogLikelihood,
    tests: { likelihoodRatio: test(fit.likelihoodRatio), wald: test(fit.wald), score: test(fit.score) },
    concordance: Number.isNaN(fit.concordance) ? -1 : fit.concordance,
    baseline: fit.baseline.map((b) => ({
      stratum: b.stratum,
      time: [...b.time],
      cumulativeHazard: [...b.cumulativeHazard],
    })),
    n: fit.n,
    nSubjects: fit.nSubjects,
    nEvents: fit.nEvents,
    level: h.level,
    ties: h.ties,
    iterations: s.evaluations,
    converged: s.gradient <= h.tol,
  }
}

/** A matrix of queries with a column per coefficient (a vector is one covariate when there is one). */
function queriesOf(x: TensorLike, p: number): Tensor {
  const t = asTensor(x) as Tensor
  const m = t.shape.length === 1 && p === 1 ? (expandDims(t, 1) as Tensor) : t
  if (m.shape.length !== 2 || m.shape[1] !== p)
    throw new OmaiError('shape', `coxRegression: queries need ${p} columns, got shape [${m.shape.join(', ')}]`)
  return m
}

/** `H0` of a stratum at some times, as a row. */
function hazardAt(par: CoxRegressionParams, times: ArrayLike<number> | undefined, stratum: number | undefined): Tensor {
  const wanted = stratum ?? par.baseline[0]?.stratum ?? 0
  const baseline = par.baseline.find((b) => b.stratum === wanted)
  if (baseline === undefined) throw new OmaiError('value', `coxRegression: no stratum ${wanted}`)
  const at = times === undefined ? baseline.time : Array.from(times)
  const steps = concat([tensor([0]), tensor(baseline.cumulativeHazard)], 0) as Tensor
  return take(steps, toFlat(searchsorted(tensor(baseline.time), tensor(at), 'right'))) as Tensor
}

/**
 * Cox proportional hazards regression (lifelines' `CoxPHFitter` and `CoxTimeVaryingFitter`, R's `coxph` on
 * `Surv(start, stop, event)`): the hazard of a row is a baseline hazard times `exp(x beta)`, and `beta` maximises the
 * partial likelihood over the risk sets `entry < t <= time`. `fit` takes `{ x, time, event, entry, id, strata }`. The
 * fitted model gives hazard ratios, survival curves, the curve of a subject whose covariates change, standard errors and
 * tests, and Harrell's C.
 *
 * @param hyper - `ties`, `ridge`, `solver`, `tol`, `maxIterations` and `level`.
 * @returns The estimator.
 * @reference D. R. Cox, Regression models and life-tables, JRSS B 34 (1972); P. K. Andersen and R. D. Gill, Cox's
 * regression model for counting processes, Annals of Statistics 10 (1982).
 * @index estimator Cox proportional hazards with late entry and time-varying covariates.
 * @example
 * ```ts
 * import { coxRegression } from 'omai-engine/survival'
 * // Two intervals for the subjects whose covariate switches on; entry says where each interval starts.
 * const data = { x: [0, 1, 0, 1, 0, 0], entry: [0, 2, 0, 1, 0, 0], time: [2, 6, 1, 3, 4, 5], event: [0, 1, 0, 1, 1, 1], id: [0, 0, 1, 1, 2, 3] }
 * const fit = coxRegression().fit(data)
 * fit.params.converged // => true
 * fit.survival([[0]], [0]).shape // => [1, 1]
 * const watched = coxRegression().withObservables({ fit: { 'solver/coefficients': true } }).fit(data)
 * watched.observed['solver/coefficients'].values.length > 1 // => true
 * ```
 */
export function coxRegression(hyper: Partial<CoxRegressionHyper> = {}): CoxRegressionEstimator {
  checkOptions('cox-regression', hyper, {
    ties: ['efron', 'breslow'],
    ridge: 'number',
    solver: 'any',
    tol: 'number',
    maxIterations: 'number',
    level: 'number',
  })
  return observable<
    CoxRegressionHyper,
    CoxRegressionState,
    CoxRegressionParams,
    CoxRegressionVerbs,
    never,
    CoxAnswers,
    CoxFitChannels,
    CoxPredictChannels
  >(
    {
      name: 'cox-regression',
      kind: 'other',
      defaults: DEFAULTS,
      hyperSpace: () => dict({ ties: choice(['efron', 'breslow'], { default: 'efron' }), solver: smoothSolvers.space }),
      algorithm: (data, h, key) => algorithmOf(data, h, key) as unknown as Algorithm<CoxRegressionState, never>,
      maxSteps: (h) => h.maxIterations,
      params: paramsOf,
      channels: { fit: COX_FIT, predict: COX_PREDICT },
      // Computed from the coefficients only when their channel is on.
      contract: (data) =>
        defineContract({
          'solver/riskMeans': derived<CoxRegressionState>({
            description: COX_FIT['solver/riskMeans'].description,
            compute: (s) => riskMeansOf(coxDataOf(data), s.coefficients),
          }),
          'solver/baseline': derived<CoxRegressionState>({
            description: COX_FIT['solver/baseline'].description,
            compute: (s) => baselineOf(coxDataOf(data), s.coefficients).flatMap((b) => [...b.cumulativeHazard]),
          }),
          'solver/martingale': derived<CoxRegressionState>({
            description: COX_FIT['solver/martingale'].description,
            compute: (s) => {
              const cox = coxDataOf(data)
              return martingaleResiduals(cox, { beta: s.coefficients, baseline: baselineOf(cox, s.coefficients) })
            },
          }),
        }) as never,
      chain: (par) => (x, step) => {
        const design = step('design', () => queriesOf(x, par.coef.length))
        const score = step('predicted', () => matmul(design(), tensor(par.coef)) as Tensor<'float64'>)
        const ratio = step('hazardRatio', () => exp(score()) as Tensor<'float64'>)
        return {
          answers: { predicted: score, hazardRatio: ratio },
          channels: {
            'query/score': score,
            'query/contributions': step(
              'query/contributions',
              () => mul(design(), tensor(par.coef)) as Tensor<'float64'>,
            ),
            'query/hazardRatio': ratio,
          },
        }
      },
      verbs: (par, _h, chain) => {
        const cumulativeHazard = (x: TensorLike, times?: ArrayLike<number>, stratum?: number): Tensor =>
          mul(expandDims(chain(x).answers.hazardRatio(), 1), hazardAt(par, times, stratum)) as Tensor
        return {
          nFeaturesIn: par.coef.length,
          predict: (x) => chain(x).answers.predicted(),
          hazardRatio: (x) => chain(x).answers.hazardRatio(),
          cumulativeHazard,
          survival: (x, times, stratum) => exp(neg(cumulativeHazard(x, times, stratum))) as Tensor,
          survivalChanging: (path, times, stratum) =>
            tensor(
              coxPredictSurvivalChanging(
                { beta: par.coef, baseline: par.baseline },
                path,
                times,
                stratum ?? par.baseline[0]?.stratum ?? 0,
              ),
            ),
          score: (data) => {
            const d = data as unknown as CoxRegressionData
            const entry = d.entry === undefined ? {} : { entry: d.entry }
            return concordanceIndex(d.time, d.event, chain(d.x).answers.predicted(), entry).concordance
          },
        }
      },
      // a solver given by its kind alone takes that solver's defaults for the rest
      update: (h, changes) => ({ ...h, ...changes, solver: smoothSolverConfig(changes.solver ?? h.solver) }),
      records: (s, data, h): readonly Exposition[] => {
        const par = paramsOf(s, data, h)
        if (par.standardError.some((v) => !Number.isFinite(v))) return []
        return [
          coefficientTable({
            names: par.names,
            estimates: par.coef,
            standardErrors: par.standardError,
            intervals: par.lower.map((lo, j): [number, number] => [lo, par.upper[j] ?? Number.NaN]),
            pValues: par.pValue,
            level: par.level,
          }),
        ]
      },
    },
    { ...DEFAULTS, ...hyper, solver: smoothSolverConfig(hyper.solver ?? DEFAULTS.solver) },
  ) as unknown as CoxRegressionEstimator
}
