/**
 * The graphical lasso (Friedman, Hastie and Tibshirani, 2008; as in scikit-learn): a sparse precision matrix estimated
 * by an L1-penalised Gaussian log-likelihood, whose zeros represent conditional independences between variables.
 * Solved by coordinate descent column by column as a traced `Algorithm`, with the objective, the solver and an
 * estimator on the iterative base.
 */

import { maxOf, OmaiError, penaltyOf } from '../base/index.ts'
import { regularisationPath } from '../exposition/index.ts'
import {
  ExplainedEstimatorClass,
  type Fitted,
  featureNamesOf,
  type IterativeFitted,
  type LearnData,
  matrixView,
  observable,
} from '../learn/index.ts'
import { linalg } from '../numerics/index.ts'
import { lassoCoordinateDescent } from '../optim/index.ts'
import { dict, int, real } from '../space/index.ts'
import { empiricalCovariance } from '../stats/index.ts'
import { asTensor, item, type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  toleranceStop,
  traceTarget,
} from '../trace/index.ts'
import { covarianceChain } from './_chains.ts'
import {
  type CovarianceModel,
  GRAPHICAL_LASSO_FIT,
  type GraphicalLassoFitChannels,
  MAHALANOBIS_PREDICT,
  type MahalanobisAnswers,
  type MahalanobisPredictChannels,
} from './channels.ts'
import { type CovarianceParams, type CovarianceVerbs, covarianceVerbs, mahalanobisRecord } from './shrinkage.ts'

/** The state of the graphical lasso: the covariance and precision estimates, the duality gap and the objective. */
export interface GraphicalLassoState {
  readonly covariance: number[][]
  readonly precision: number[][]
  readonly gap: number
  readonly objective: number
}

/**
 * The L1 penalty of the graphical lasso: one number for every off-diagonal entry (scikit-learn's `alpha`), or a
 * symmetric matrix with one penalty per entry (the `rho` matrix of the R package `glasso`; the diagonal is ignored).
 */
export type GraphicalLassoPenalty = number | readonly (readonly number[])[]

/** The penalty of entry `(a, b)`. */
function penaltyAt(alpha: GraphicalLassoPenalty, a: number, b: number): number {
  return typeof alpha === 'number' ? alpha : (alpha[a]?.[b] ?? 0)
}

/**
 * The graphical lasso objective `-log det(Theta) + tr(S Theta) + alpha |Theta|_1` off the diagonal (scikit-learn's
 * convention; with a penalty matrix the L1 term is `sum_ab alpha_ab |Theta_ab|`).
 *
 * @param s - The empirical covariance `[p][p]`.
 * @param precision - The precision matrix `[p][p]`.
 * @param alpha - The L1 penalty: a number, or a penalty per entry.
 * @returns The objective value.
 * @example
 * ```ts
 * import { graphicalLassoObjective } from 'omai-engine/covariance'
 * graphicalLassoObjective([[1, 0], [0, 1]], [[1, 0], [0, 1]], 0.1) // => 2
 * ```
 */
export function graphicalLassoObjective(
  s: readonly (readonly number[])[],
  precision: readonly (readonly number[])[],
  alpha: GraphicalLassoPenalty,
): number {
  const p = s.length
  let trace = 0
  let l1 = 0
  for (let a = 0; a < p; a++)
    for (let b = 0; b < p; b++) {
      trace += (s[a]?.[b] ?? 0) * (precision[b]?.[a] ?? 0)
      if (a !== b) l1 += penaltyOf(penaltyAt(alpha, a, b), Math.abs(precision[a]?.[b] ?? 0))
    }
  return -item(linalg.slogdet(precision as number[][]).logabsdet) + trace + l1
}

/** sklearn's `_dual_gap`: tr(S Theta) - p + alpha |Theta|_1 off the diagonal. */
function dualGap(
  s: readonly (readonly number[])[],
  precision: readonly (readonly number[])[],
  alpha: GraphicalLassoPenalty,
): number {
  const p = s.length
  let gap = -p
  for (let a = 0; a < p; a++)
    for (let b = 0; b < p; b++) {
      gap += (s[a]?.[b] ?? 0) * (precision[b]?.[a] ?? 0)
      if (a !== b) gap += penaltyOf(penaltyAt(alpha, a, b), Math.abs(precision[a]?.[b] ?? 0))
    }
  return gap
}

/** The smallest penalty a per-entry penalty matrix is floored at: a zero entry is left effectively unpenalised. */
const PENALTY_FLOOR = 1e-12

/** A penalty matrix checked (square of the right size, symmetric, non-negative). */
function checkPenalty(alpha: GraphicalLassoPenalty, p: number, who: string): void {
  if (typeof alpha === 'number') {
    if (!(alpha >= 0)) throw new OmaiError('value', `${who}: alpha must be non-negative`)
    return
  }
  if (alpha.length !== p || alpha.some((r) => r.length !== p))
    throw new OmaiError('shape', `${who}: the penalty matrix must be ${p} x ${p}`)
  for (let a = 0; a < p; a++)
    for (let b = 0; b < p; b++) {
      const v = alpha[a]?.[b] ?? 0
      if (a !== b && !(v >= 0)) throw new OmaiError('value', `${who}: penalties must be non-negative`)
      if (a < b && Math.abs(v - (alpha[b]?.[a] ?? 0)) > 1e-12 * Math.max(1, Math.abs(v)))
        throw new OmaiError('value', `${who}: the penalty matrix must be symmetric`)
    }
}

function activeEdges(precision: readonly (readonly number[])[]): number {
  const p = precision.length
  let edges = 0
  for (let a = 0; a < p; a++) for (let b = a + 1; b < p; b++) if (Math.abs(precision[a]?.[b] ?? 0) > 1e-10) edges++
  return edges
}

/** Options of {@link graphicalLassoAlgorithm}. */
export interface GraphicalLassoAlgorithmOptions {
  /** Tolerance on the duality gap (default 1e-4). */
  readonly tol?: number
  /** Tolerance on the inner coordinate-descent lasso solver (default 1e-4). */
  readonly enetTol?: number
  /**
   * A warm start: the covariance estimate of a neighbouring problem (the previous penalty on a path, as scikit-learn's
   * `cov_init`). Its off-diagonal is scaled by 0.95 and its diagonal replaced by the data's, as scikit-learn does.
   */
  readonly start?: { readonly covariance: readonly (readonly number[])[] }
}

/** What {@link graphicalLassoAlgorithm} writes. */
export interface GraphicalLassoChannels {
  readonly gap: RealSteps
  readonly objective: RealSteps
  readonly edges: RealSteps
  readonly precision: TensorSteps<'float64'>
  readonly covariance: TensorSteps<'float64'>
}

/**
 * The channels of {@link graphicalLassoAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { graphicalLassoChannels } from 'omai-engine/covariance'
 * Object.keys(graphicalLassoChannels) // => ['gap', 'objective', 'edges', 'precision', 'covariance']
 * ```
 */
export const graphicalLassoChannels: ChannelTable<GraphicalLassoChannels> = {
  gap: stepChannels.real('the primal-dual gap', 'lower'),
  objective: stepChannels.real('the L1-penalised negative log-likelihood objective', 'lower'),
  edges: stepChannels.real('the number of active off-diagonal edges in the precision matrix'),
  precision: stepChannels.float64('the sparse precision matrix', 'p', 'p'),
  covariance: stepChannels.float64('the estimated covariance matrix', 'p', 'p'),
}

/**
 * The graphical lasso (Friedman, Hastie and Tibshirani 2008; sklearn's `graphical_lasso` with coordinate descent) as a
 * traced {@link Algorithm}: each step sweeps the columns, solving each column's lasso in the Gram form through
 * `optim`'s lasso coordinate descent (the Gram matrix factored by Cholesky), and records the duality gap, objective
 * and number of active off-diagonal edges.
 *
 * With `alpha` a matrix every entry has its own penalty (the weighted lasso of each column is the same lasso on columns
 * rescaled by the penalty, so the inner solver is unchanged); a zero entry is floored at 1e-12. With a scalar `alpha` of
 * zero the maximum likelihood estimate (the inverse of `s`) is returned, as scikit-learn does.
 *
 * @param s - The empirical covariance `[p][p]` (or any covariance matrix: the "precomputed" entry).
 * @param alpha - The L1 penalty: a number, or a symmetric matrix of penalties per entry.
 * @param options - Tolerance on the duality gap (`1e-4`), the inner lasso tolerance (`1e-4`) and a warm start.
 * @returns The algorithm.
 * @index algorithm Graphical lasso sparse precision matrix.
 * @example
 * ```ts
 * import { graphicalLassoAlgorithm } from 'omai-engine/covariance'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const out = runAlgorithm(graphicalLassoAlgorithm([[1, 0.5], [0.5, 1]], 0.6), { maxSteps: 20 })
 * out.state.precision[0]?.[1] // => 0
 * ```
 */
export function graphicalLassoAlgorithm(
  s: readonly (readonly number[])[],
  alpha: GraphicalLassoPenalty,
  options: GraphicalLassoAlgorithmOptions = {},
): Algorithm<GraphicalLassoState, keyof GraphicalLassoChannels> {
  const p = s.length
  const tol = options.tol ?? 1e-4
  checkPenalty(alpha, p, 'graphicalLasso')
  const unpenalised = alpha === 0
  const weighted = typeof alpha !== 'number'
  return {
    name: 'graphical-lasso',
    config: { alpha: typeof alpha === 'number' ? alpha : 'matrix', tol },
    schema: channels({
      metrics: {
        gap: { description: graphicalLassoChannels.gap.description, direction: 'lower', quantity: 'stationarity' },
        objective: {
          description: graphicalLassoChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        edges: { description: graphicalLassoChannels.edges.description },
      },
      tensors: {
        precision: { role: 'param', description: graphicalLassoChannels.precision.description, shape: ['p', 'p'] },
        covariance: { role: 'state', description: graphicalLassoChannels.covariance.description, shape: ['p', 'p'] },
      },
    }),
    init: () => {
      if (unpenalised) {
        const precision = toArray(linalg.inv(s as number[][])) as number[][]
        return { covariance: s.map((r) => [...r]), precision, gap: Number.POSITIVE_INFINITY, objective: Number.NaN }
      }
      const base = options.start?.covariance ?? s
      const covariance = s.map((r, a) => r.map((v, b) => (a === b ? v : 0.95 * (base[a]?.[b] ?? 0))))
      const precision = toArray(linalg.pinv(covariance)) as number[][]
      return {
        covariance,
        precision,
        gap: Number.POSITIVE_INFINITY,
        objective: graphicalLassoObjective(s, precision, alpha),
      }
    },
    step: (st) => {
      if (unpenalised)
        return {
          covariance: st.covariance,
          precision: st.precision,
          gap: dualGap(s, st.precision, 0),
          objective: graphicalLassoObjective(s, st.precision, 0),
        }
      const cov = st.covariance.map((r) => [...r])
      const prec = st.precision.map((r) => [...r])
      for (let idx = 0; idx < p; idx++) {
        const others = Array.from({ length: p }, (_, j) => j).filter((j) => j !== idx)
        const sub = others.map((a) => others.map((b) => cov[a]?.[b] ?? 0))
        const row = others.map((j) => s[idx]?.[j] ?? 0)
        const start = others.map((j) => -((prec[j]?.[idx] ?? 0) / ((prec[idx]?.[idx] ?? 0) + 1000 * Number.EPSILON)))
        // 0.5 w^T S11 w - s12^T w + alpha |w|_1 = 0.5 |L^T w - L^-1 s12|^2 + alpha |w|_1 + const, S11 = L L^T.
        const l = toArray(linalg.cholesky(sub)) as number[][]
        const design = others.map((_, a) => others.map((__, b) => l[b]?.[a] ?? 0))
        const target = toFlat(linalg.solveTriangular(l, row, { lower: true }))
        // A penalty per entry: the lasso on columns divided by the penalties, with the penalty 1, solves it.
        const scale = weighted ? others.map((j) => Math.max(penaltyAt(alpha, idx, j), PENALTY_FLOOR)) : []
        const coefs = toFlat(
          lassoCoordinateDescent(
            weighted ? design.map((r) => r.map((v, k) => v / (scale[k] ?? 1))) : design,
            target,
            weighted ? 1 : (alpha as number),
            {
              x0: weighted ? start.map((v, k) => v * (scale[k] ?? 1)) : start,
              tol: options.enetTol ?? 1e-4,
              maxIterations: 1000,
            },
          ).coef,
        ).map((v, k) => (weighted ? v / (scale[k] ?? 1) : v))
        const diag =
          1 / ((cov[idx]?.[idx] ?? 0) - others.reduce((a, j, k) => a + (cov[j]?.[idx] ?? 0) * (coefs[k] ?? 0), 0))
        ;(prec[idx] as number[])[idx] = diag
        for (const [k, j] of others.entries()) {
          ;(prec[j] as number[])[idx] = -diag * (coefs[k] ?? 0)
          ;(prec[idx] as number[])[j] = -diag * (coefs[k] ?? 0)
        }
        const newRow = sub.map((r) => r.reduce((a, v, k) => a + v * (coefs[k] ?? 0), 0))
        for (const [k, j] of others.entries()) {
          ;(cov[idx] as number[])[j] = newRow[k] ?? 0
          ;(cov[j] as number[])[idx] = newRow[k] ?? 0
        }
      }
      return {
        covariance: cov,
        precision: prec,
        gap: dualGap(s, prec, alpha),
        objective: graphicalLassoObjective(s, prec, alpha),
      }
    },
    done: (st, t) => {
      if (t > 0 && !Number.isFinite(st.gap)) return 'diverged'
      return Math.abs(st.gap) < tol ? 'converged' : undefined
    },
    reason: (st, _t, status) => {
      if (status === 'diverged') return 'the duality gap is not finite'
      return status === 'converged'
        ? toleranceStop('the duality gap is below tolerance', Math.abs(st.gap), tol)
        : undefined
    },
    observe: (st): ObservationOf<GraphicalLassoChannels> => ({
      metrics: Number.isFinite(st.gap)
        ? { gap: st.gap, objective: st.objective, edges: activeEdges(st.precision) }
        : { edges: activeEdges(st.precision) },
      tensors: {
        precision: { role: 'param', value: st.precision.flat(), shape: [p, p] },
        covariance: { role: 'state', value: st.covariance.flat(), shape: [p, p] },
      },
    }),
    serialise: (st) => stateToJson(st),
    deserialise: (j) => stateFromJson(j) as GraphicalLassoState,
  }
}

/**
 * Solve the graphical lasso from an empirical covariance matrix.
 *
 * @param s - The empirical covariance `[p, p]` (any covariance or correlation matrix: the precomputed entry).
 * @param alpha - The non-negative L1 penalty, or a symmetric matrix of penalties per entry.
 * @param options - Tolerances, a warm start (`start`) and the iteration cap (default 100).
 * @returns The covariance, precision, final duality gap, objective and iteration count.
 * @example
 * ```ts
 * import { graphicalLasso } from 'omai-engine/covariance'
 * graphicalLasso([[1, 0.5], [0.5, 1]], 0.6).precision[0]?.[1] // => 0
 * ```
 */
export function graphicalLasso(
  s: TensorLike,
  alpha: GraphicalLassoPenalty,
  options: GraphicalLassoAlgorithmOptions & { readonly maxIter?: number } & TraceTarget = {},
): GraphicalLassoState & { readonly nIter: number } {
  const rows = toArray(asTensor(s)) as number[][]
  checkPenalty(alpha, rows.length, 'graphicalLasso')
  const out = runAlgorithm(graphicalLassoAlgorithm(rows, alpha, options), {
    maxSteps: options.maxIter ?? 100,
    ...traceTarget(options),
  })
  return { ...out.state, nIter: out.steps }
}

/** Hyperparameters of the graphical lasso estimator. */
export interface GraphicalLassoHyper {
  /** The L1 penalty (default 0.01). */
  readonly alpha?: number
  /** Duality-gap convergence tolerance (default 1e-4). */
  readonly tol?: number
  /** Inner coordinate-descent lasso tolerance (default 1e-4). */
  readonly enetTol?: number
  /** Maximum coordinate-descent sweeps (default 100). */
  readonly maxIter?: number
  /** Penalties of the exposition's regularisation path (default 8, log-spaced from the largest off-diagonal entry). */
  readonly pathPenalties?: readonly number[]
  /**
   * Whether the data `x` is itself the `[p, p]` covariance (or correlation) matrix, as scikit-learn's `graphical_lasso`
   * takes it (default false: `x` holds samples). The location is then zero and the exposition has no Mahalanobis scores.
   */
  readonly precomputed?: boolean
}

/** The column means of the data, or zeros for a precomputed covariance. */
function locationOf(data: LearnData, precomputed: boolean | undefined, d: number): number[] {
  if (precomputed === true) return new Array<number>(d).fill(0)
  const m = matrixView(data.x, 'graphicalLasso', { minSamples: 2 })
  return Array.from({ length: m.d }, (_, j) => {
    let t = 0
    for (let i = 0; i < m.n; i++) t += m.data[i * m.d + j] ?? 0
    return t / m.n
  })
}

/** The empirical covariance of the data, or the data themselves when the covariance is precomputed. */
function covarianceOfData(data: LearnData, precomputed: boolean | undefined): number[][] {
  if (precomputed !== true) {
    matrixView(data.x, 'graphicalLasso', { minSamples: 2 })
    return toArray(empiricalCovariance(data.x)) as number[][]
  }
  const rows = toArray(asTensor(data.x)) as number[][]
  if (rows.length < 2 || rows.some((r) => r.length !== rows.length))
    throw new OmaiError('shape', 'graphicalLasso: a precomputed covariance must be a square matrix of at least 2 x 2')
  return rows
}

/** Fitted parameters of the graphical lasso estimator. */
export type GraphicalLassoParams = CovarianceParams & {
  readonly gap: number
  readonly objective: number
}

/** A fitted graphical lasso estimator. */
export type FittedGraphicalLasso = IterativeFitted<GraphicalLassoParams, CovarianceVerbs>

/**
 * The graphical lasso estimator (sklearn.covariance.GraphicalLasso) on the iterative base: a sparse precision matrix,
 * traced sweep by sweep. Its exposition is a `regularisationPath` of the off-diagonal partial correlations over a
 * penalty grid (the edges of the precision-matrix graph entering as the penalty falls) and an `anomalyScores` record of
 * squared Mahalanobis distances. With `precomputed: true` the data is the covariance matrix itself.
 *
 * @param hyper - The penalty, tolerances, iteration cap and the regularisation path's penalties.
 * @returns The iterative estimator.
 * @index estimator Sparse precision matrix by graphical lasso.
 * @example
 * ```ts
 * import { graphicalLassoEstimator } from 'omai-engine/covariance'
 * const x = [[1, 1, 0], [-1, -1, 0], [1, 1, 1], [-1, -1, -1]]
 * graphicalLassoEstimator({ alpha: 0.5 }).fit({ x }).params.precision[0]?.[2] // => 0
 * ```
 */
export function graphicalLassoEstimator(
  hyper: GraphicalLassoHyper = {},
): CovarianceModel<
  GraphicalLassoHyper,
  GraphicalLassoState,
  GraphicalLassoParams,
  CovarianceVerbs,
  GraphicalLassoFitChannels
> {
  return observable<
    GraphicalLassoHyper,
    GraphicalLassoState,
    GraphicalLassoParams,
    CovarianceVerbs,
    never,
    MahalanobisAnswers,
    GraphicalLassoFitChannels,
    MahalanobisPredictChannels
  >({
    name: 'graphical-lasso',
    kind: 'density',
    defaults: {
      alpha: hyper.alpha ?? 0.01,
      tol: hyper.tol ?? 1e-4,
      enetTol: hyper.enetTol ?? 1e-4,
      maxIter: hyper.maxIter ?? 100,
      ...(hyper.pathPenalties === undefined ? {} : { pathPenalties: hyper.pathPenalties }),
      ...(hyper.precomputed === undefined ? {} : { precomputed: hyper.precomputed }),
    },
    hyperSpace: (h) =>
      dict({
        alpha: real(1e-4, 1, { log: true, default: h.alpha ?? 0.01, label: 'penalty' }),
        maxIter: int(1, 500, { default: h.maxIter ?? 100, label: 'sweeps' }),
      }),
    algorithm: (data, h) => {
      const s = covarianceOfData(data, h.precomputed)
      const alpha = h.alpha ?? 0.01
      if (!(alpha >= 0)) throw new OmaiError('value', 'graphicalLasso: alpha must be non-negative')
      return graphicalLassoAlgorithm(s, alpha, {
        ...(h.tol === undefined ? {} : { tol: h.tol }),
        ...(h.enetTol === undefined ? {} : { enetTol: h.enetTol }),
      })
    },
    maxSteps: (h) => h.maxIter ?? 100,
    params: (st, data, h) => {
      const location = locationOf(data, h.precomputed, st.covariance.length)
      return {
        location,
        covariance: st.covariance,
        precision: st.precision,
        shrinkage: 0,
        gap: st.gap,
        objective: st.objective,
      }
    },
    channels: { fit: GRAPHICAL_LASSO_FIT, predict: MAHALANOBIS_PREDICT },
    chain: covarianceChain,
    verbs: covarianceVerbs,
    records: (st, data, h) => {
      const s = covarianceOfData(data, h.precomputed)
      const d = s.length
      const alpha = h.alpha ?? 0.01
      const opts = {
        ...(h.tol === undefined ? {} : { tol: h.tol }),
        ...(h.enetTol === undefined ? {} : { enetTol: h.enetTol }),
      }
      const location = locationOf(data, h.precomputed, d)
      const names = featureNamesOf(data, d)
      const pairs: [number, number][] = []
      for (let a = 0; a < d; a++) for (let b = a + 1; b < d; b++) pairs.push([a, b])
      const largest = Math.max(maxOf(pairs.map(([a, b]) => Math.abs(s[a]?.[b] ?? 0))), 1e-12)
      const penalties = h.pathPenalties ?? Array.from({ length: 8 }, (_, i) => largest * 10 ** (-2 * (i / 7)))
      const path = penalties.map((pen) => {
        const pState = runAlgorithm(graphicalLassoAlgorithm(s, pen, opts), { maxSteps: h.maxIter ?? 100 }).state
        const coef = pairs.map(
          ([a, b]) =>
            -(pState.precision[a]?.[b] ?? 0) /
            Math.sqrt((pState.precision[a]?.[a] ?? 1) * (pState.precision[b]?.[b] ?? 1)),
        )
        return { coef, gap: pState.gap }
      })
      const params: CovarianceParams = {
        location,
        covariance: st.covariance,
        precision: st.precision,
        shrinkage: 0,
      }
      return [
        regularisationPath({
          penalties: [...penalties],
          features: pairs.map(([a, b]) => `${names[a]}~${names[b]}`),
          coefficients: path.map((r) => r.coef),
          active: path.map((r) => r.coef.flatMap((v, j) => (Math.abs(v) > 1e-10 ? [j] : []))),
          gaps: path.map((r) => r.gap),
          chosen: alpha,
        }),
        ...(h.precomputed === true ? [] : [mahalanobisRecord('graphicalLasso', data.x, params)]),
      ]
    },
  })
}

/**
 * The graphical lasso as a scikit-learn-style class wrapper.
 *
 * @example
 * ```ts
 * import { GraphicalLasso } from 'omai-engine/covariance'
 * const x = [[1, 1, 0], [-1, -1, 0], [1, 1, 1], [-1, -1, -1]]
 * new GraphicalLasso({ alpha: 0.5 }).fit(x).model.params.precision[0]?.[2] // => 0
 * ```
 */
export class GraphicalLasso extends ExplainedEstimatorClass<
  GraphicalLassoHyper,
  Fitted<GraphicalLassoParams> & CovarianceVerbs
> {
  /**
   * Make an unfitted graphical lasso model.
   *
   * @param hyper - The hyperparameters of {@link graphicalLassoEstimator}.
   */
  constructor(hyper: GraphicalLassoHyper = {}) {
    super(graphicalLassoEstimator(hyper))
  }
}
