/**
 * Models for counts with too many zeros. A zero-inflated model mixes a point mass at zero (probability `pi`, a logistic
 * regression) with a count distribution (Poisson or negative binomial with log mean `x beta`), so a zero can come from
 * either part; a hurdle model has `pi` as the probability of any zero and a zero-truncated count distribution for the
 * positive counts, so the two parts do not share zeros (statsmodels' `ZeroInflatedPoisson`, `ZeroInflatedNegativeBinomialP`
 * and `HurdleCountModel`, R's `pscl`). `countModelAlgorithm` maximises the likelihood with any solver of the slot (Newton by
 * default; analytic gradient, Hessian by central differences) or, for the zero-inflated model, by EM (`countSolvers`);
 * `zeroInflated` and `hurdle` are the estimators on the iterative base, with the counts part, the inflation part, the
 * fitted law of each count (`predictDistribution`) and Wald tables of both.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type Distribution,
  families,
  hurdle as hurdleLaw,
  negativeBinomial,
  poisson,
  zeroInflated as zeroInflatedLaw,
} from '../dists/index.ts'
import type { CoefficientTable, Exposition } from '../exposition/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  observable,
  type RegressorAnswers,
  sampleWeightsOf,
  targetVector,
  withDefaultScore,
} from '../learn/index.ts'
import { ddot, dgemv, dnrm2, dpotrf, dpotrs } from '../numerics/linalg/index.ts'
import { digamma, expit, lgamma } from '../numerics/special/index.ts'
import {
  analyticObjective,
  familySolvers,
  minimizeScalar,
  type SmoothProblem,
  type SolverReached,
  type VectorParams,
} from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { dict, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  div,
  equal,
  exp,
  fromStorage,
  full,
  item,
  log,
  matmul,
  mul,
  neg,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type ModeSpec,
  type ModeTable,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { contributionsOf, rowsTensor } from './_chains.ts'
import { infNorm, newtonAt, type SlotState, slotAlgorithm } from './_slot.ts'
import {
  COUNT_FIT,
  COUNT_PREDICT,
  type CountFitChannels,
  type CountPredictChannels,
  type LinearEstimator,
} from './channels.ts'
import { rowScores, vectorTensor } from './design.ts'
import { waldTable } from './inference.ts'
import { fitLinear, linearModelDefaults } from './model.ts'

/** The count distribution of the non-degenerate part. */
export type CountFamily = 'poisson' | 'negative-binomial'

/** Whether zeros come from a mixture (zero-inflated) or from a separate hurdle. */
export type CountModelKind = 'zero-inflated' | 'hurdle'

/** Which features drive the zero part: only a constant, all features, or the listed feature indices. */
export type Inflation = 'constant' | 'all' | readonly number[]

/** A count problem: features, counts, weights, and the features of the zero part. */
export interface CountProblem {
  readonly n: number
  /** Count-part design `[n, p]` with the intercept last. */
  readonly x: Float64Array
  readonly p: number
  /** Zero-part design `[n, q]` with the intercept last. */
  readonly z: Float64Array
  readonly q: number
  readonly y: Float64Array
  readonly w: Float64Array
  /** The feature indices (not counting the intercept) that enter the zero part. */
  readonly zeroFeatures: readonly number[]
}

/** Read a count problem. */
export function countProblemOf(data: LearnData, inflation: Inflation, who: string): CountProblem {
  const m = matrixView(data.x, who)
  const y = targetVector(data.y ?? [], who, m.n)
  for (const v of y)
    if (!(v >= 0) || !Number.isInteger(v)) throw new OmaiError('value', `${who}: counts must be non-negative integers`)
  const zeroFeatures =
    inflation === 'constant' ? [] : inflation === 'all' ? Array.from({ length: m.d }, (_, j) => j) : [...inflation]
  for (const j of zeroFeatures)
    if (!Number.isInteger(j) || j < 0 || j >= m.d)
      throw new OmaiError('value', `${who}: inflation feature ${j} is not a column`)
  const p = m.d + 1
  const q = zeroFeatures.length + 1
  const x = new Float64Array(m.n * p)
  const z = new Float64Array(m.n * q)
  for (let i = 0; i < m.n; i++) {
    for (let j = 0; j < m.d; j++) x[i * p + j] = m.data[i * m.d + j] ?? 0
    x[i * p + m.d] = 1
    zeroFeatures.forEach((j, k) => {
      z[i * q + k] = m.data[i * m.d + j] ?? 0
    })
    z[i * q + q - 1] = 1
  }
  return { n: m.n, x, p, z, q, y, w: sampleWeightsOf(data.weights, m.n, who), zeroFeatures }
}

/** A count density at one observation: its log, its zero probability, and their derivatives in the predictors. */
interface CountTerms {
  readonly logf: number
  readonly dEta: number
  readonly dLnAlpha: number
  readonly logf0: number
  readonly dEta0: number
  readonly dLnAlpha0: number
}

const lg = (x: number): number => item(lgamma(x))
const dg = (x: number): number => item(digamma(x))

function countTerms(family: CountFamily, y: number, eta: number, lnAlpha: number): CountTerms {
  const mu = Math.exp(Math.min(eta, 700))
  if (family === 'poisson')
    return { logf: y * eta - mu - lg(y + 1), dEta: y - mu, dLnAlpha: 0, logf0: -mu, dEta0: -mu, dLnAlpha0: 0 }
  // Negative binomial with variance mu + alpha mu^2: r = 1 / alpha.
  const r = Math.exp(-lnAlpha)
  const logRatio = Math.log(r / (r + mu))
  const logf = lg(y + r) - lg(r) - lg(y + 1) + r * logRatio + y * Math.log(mu / (r + mu))
  return {
    logf,
    dEta: (r * (y - mu)) / (r + mu),
    dLnAlpha: -r * (dg(y + r) - dg(r) + logRatio + (mu - y) / (r + mu)),
    logf0: r * logRatio,
    dEta0: (-r * mu) / (r + mu),
    dLnAlpha0: -r * (logRatio + mu / (r + mu)),
  }
}

const logistic = (v: number): number => (v >= 0 ? 1 / (1 + Math.exp(-v)) : Math.exp(v) / (1 + Math.exp(v)))

/** The negative log-likelihood of a count model and its gradient at parameters `[beta (p), gamma (q), lnAlpha?]`. */
export function countModelObjective(
  problem: CountProblem,
  kind: CountModelKind,
  family: CountFamily,
  theta: ArrayLike<number>,
): { readonly objective: number; readonly gradient: Float64Array } {
  const { n, p, q, y, w } = problem
  const beta = Array.from({ length: p }, (_, j) => theta[j] ?? 0)
  const gamma = Array.from({ length: q }, (_, j) => theta[p + j] ?? 0)
  const lnAlpha = family === 'negative-binomial' ? (theta[p + q] ?? 0) : 0
  const etaMu = dgemv(problem.x, n, p, beta)
  const etaZ = dgemv(problem.z, n, q, gamma)
  const dMu = new Float64Array(n)
  const dZ = new Float64Array(n)
  let dAlpha = 0
  let ll = 0
  for (let i = 0; i < n; i++) {
    const wi = w[i] ?? 0
    const yi = y[i] ?? 0
    const pi = logistic(etaZ[i] ?? 0)
    const t = countTerms(family, yi, etaMu[i] ?? 0, lnAlpha)
    let li: number
    let gMu: number
    let gZ: number
    let gA: number
    if (kind === 'zero-inflated') {
      if (yi === 0) {
        const f0 = Math.exp(t.logf0)
        const p0 = pi + (1 - pi) * f0
        li = Math.log(Math.max(p0, 1e-300))
        gZ = (pi * (1 - pi) * (1 - f0)) / p0
        gMu = ((1 - pi) * f0 * t.dEta0) / p0
        gA = ((1 - pi) * f0 * t.dLnAlpha0) / p0
      } else {
        li = Math.log(Math.max(1 - pi, 1e-300)) + t.logf
        gZ = -pi
        gMu = t.dEta
        gA = t.dLnAlpha
      }
    } else if (yi === 0) {
      li = Math.log(Math.max(pi, 1e-300))
      gZ = 1 - pi
      gMu = 0
      gA = 0
    } else {
      // Zero-truncated count: log f(y) - log(1 - f(0)).
      const f0 = Math.exp(t.logf0)
      const oneMinus = Math.max(-Math.expm1(t.logf0), 1e-300)
      li = Math.log(Math.max(1 - pi, 1e-300)) + t.logf - Math.log(oneMinus)
      gZ = -pi
      gMu = t.dEta + (f0 * t.dEta0) / oneMinus
      gA = t.dLnAlpha + (f0 * t.dLnAlpha0) / oneMinus
    }
    ll += wi * li
    dMu[i] = wi * gMu
    dZ[i] = wi * gZ
    dAlpha += wi * gA
  }
  const gx = dgemv(problem.x, n, p, dMu, true)
  const gz = dgemv(problem.z, n, q, dZ, true)
  const gradient = new Float64Array(theta.length)
  for (let j = 0; j < p; j++) gradient[j] = -(gx[j] ?? 0)
  for (let j = 0; j < q; j++) gradient[p + j] = -(gz[j] ?? 0)
  if (family === 'negative-binomial') gradient[p + q] = -dAlpha
  return { objective: -ll, gradient }
}

/** Options of {@link countModelAlgorithm}. */
export interface CountModelOptions {
  readonly kind?: CountModelKind
  readonly family?: CountFamily
  /** Stop when the largest gradient entry (per unit weight) falls below this (default 1e-8). */
  readonly tol?: number
  /** The solver, a value of `countSolvers.space` (default Newton at `tol`; `{ kind: 'em' }` for the zero-inflated EM). */
  readonly solver?: SpaceValue
  /** The run's key (for the stochastic solver's batches). */
  readonly key?: Key
  /**
   * Where to start: the count coefficients (intercept last), the zero-part coefficients (intercept last), then ln alpha
   * (negative binomial). The default is a moment estimate.
   */
  readonly start?: readonly number[] | null | undefined
}

/** The state of {@link countModelAlgorithm}. */
export type CountModelState = SlotState & {
  /** The count coefficients (intercept last), the zero-part coefficients (intercept last), then ln alpha (negative binomial). */
  readonly theta: number[]
  /** The negative log-likelihood. */
  readonly objective: number
  readonly gradient: number
  readonly evaluations: number
  readonly stalled: boolean
  /** The posterior probability that each observation is a structural zero at the iterate (1 at every zero of a hurdle). */
  readonly structuralProbability: number[]
}

/**
 * The zero-inflated or hurdle objective as a smooth problem for the solver slot: the negative log-likelihood per unit
 * weight in the count coefficients, the zero-part coefficients (intercepts last) and ln alpha (negative binomial), with
 * its analytic gradient; the Newton mode differences the gradient for the curvature.
 *
 * @param problem - The data.
 * @param options - Zero-inflated or hurdle, and Poisson or negative binomial.
 * @returns The objective and the start.
 * @example
 * ```ts
 * import { countModelSmoothProblem, countProblemOf } from 'omai-engine/linear'
 * const x = [[0.1], [0.4], [0.9], [1.3], [1.8], [2.2], [2.6], [3.1], [0.2], [1.1], [2.9], [1.6]]
 * const y = [0, 0, 1, 0, 3, 2, 0, 5, 0, 2, 6, 0]
 * countModelSmoothProblem(countProblemOf({ x, y }, 'constant', 'demo')).x0.length // => 3
 * ```
 */
export function countModelSmoothProblem(problem: CountProblem, options: CountModelOptions = {}): SmoothProblem {
  const kind = options.kind ?? 'zero-inflated'
  const family = options.family ?? 'poisson'
  const { p, q } = problem
  const m = p + q + (family === 'negative-binomial' ? 1 : 0)
  const total = problem.w.reduce((a, b) => a + b, 0)
  const evaluate = (theta: number[]): { objective: number; grad: Float64Array } => {
    const e = countModelObjective(problem, kind, family, theta)
    return { objective: e.objective / total, grad: Float64Array.from(e.gradient, (g) => g / total) }
  }
  const start = (): number[] => {
    const positives = Array.from(problem.y).filter((v) => v > 0)
    const meanPositive = positives.length > 0 ? positives.reduce((a, b) => a + b, 0) / positives.length : 1
    const share = Math.min(0.9, Math.max(0.1, 1 - positives.length / problem.n))
    const theta = new Array<number>(m).fill(0)
    theta[p - 1] = Math.log(Math.max(meanPositive, 0.1))
    theta[p + q - 1] = Math.log(share / (1 - share)) - (kind === 'zero-inflated' ? 1 : 0)
    return theta
  }
  return {
    objective: analyticObjective({
      value: (t) => evaluate(Array.from(t)).objective,
      gradient: (t) => evaluate(Array.from(t)).grad,
    }),
    x0: options.start == null ? start() : startOf(options.start, m),
  }
}

const startOf = (start: readonly number[], m: number): number[] => {
  if (start.length !== m || !start.every(Number.isFinite))
    throw new OmaiError('value', `countModel: start needs ${m} finite parameters, got ${start.length}`)
  return [...start]
}

/** What the solvers of {@link countSolvers} are built over: the data, and which model and count family it is. */
export interface CountModelProblem {
  /** Where the solver starts, laid out as {@link CountModelOptions.start} (a moment estimate when absent). */
  readonly start?: readonly number[] | null | undefined
  readonly data: CountProblem
  readonly kind: CountModelKind
  readonly family: CountFamily
}

/**
 * The E-step of the zero-inflated model: the posterior probability that each observation is a structural zero, given
 * the parameters. A positive count cannot be one (0); a zero is one with probability
 * `pi / (pi + (1 - pi) f(0))`, where `pi` is the zero part's probability and `f(0)` the count part's chance of a zero.
 *
 * @param problem - The data.
 * @param family - Poisson or negative binomial count part.
 * @param theta - The parameters `[beta (p), gamma (q), ln alpha?]`, intercepts last, as the solvers hold them.
 * @returns The posterior probability for each observation.
 * @example
 * ```ts
 * import { countProblemOf, countStructuralProbability } from 'omai-engine/linear'
 * const problem = countProblemOf({ x: [[0], [1]], y: [0, 3] }, 'constant', 'demo')
 * // Mean 1 and a structural zero with probability 1/2: 1 / (1 + exp(-1)).
 * const z = countStructuralProbability(problem, 'poisson', [0, 0, 0])
 * Math.round(1000 * (z[0] ?? 0)) / 1000 // => 0.731
 * z[1] // => 0
 * ```
 */
export function countStructuralProbability(
  problem: CountProblem,
  family: CountFamily,
  theta: ArrayLike<number>,
): number[] {
  const { n, p, q } = problem
  const t = Float64Array.from(theta)
  const mu = exp(fromStorage(dgemv(problem.x, n, p, t.slice(0, p)), [n], 'float64'))
  const pi = expit(fromStorage(dgemv(problem.z, n, q, t.slice(p, p + q)), [n], 'float64'))
  // The chance of a zero from the count part: exp(-mu), or (1 + alpha mu)^(-1/alpha) with r = 1 / alpha.
  const r = Math.exp(-(t[p + q] ?? 0))
  const f0 = family === 'poisson' ? exp(neg(mu)) : exp(mul(r, log(div(r, add(mu, r)))))
  const posterior = div(pi, add(pi, mul(sub(1, pi), f0)))
  return Array.from(toFlat(where(equal(fromStorage(problem.y, [n], 'float64'), 0), posterior, 0)))
}

/** The state of the EM mode: the iterate with its objective and gradient, and the E-step at it. */
type EmState = SolverReached & {
  readonly structuralProbability: number[]
  /** The E-M iterations done (read by the slot as the evaluation count). */
  readonly nfev: number
}

const WHO_EM = 'zeroInflated (em)'

/**
 * The M-step of the zero-inflated model given the structural probabilities `z`: the zero part is the logistic regression
 * of `z` on its features (a fractional response, weights `w`; a closed form for a constant), the count part the
 * Poisson or negative binomial regression of `y` with weights `w (1 - z)`. For the negative binomial the coefficients
 * are fitted at the current dispersion and then the dispersion at the new means (an expectation conditional
 * maximisation step: the likelihood still never decreases).
 */
function emUpdate(data: CountProblem, family: CountFamily, theta: Float64Array, z: readonly number[]): Float64Array {
  const { n, p, q } = data
  const d = p - 1
  const next = Float64Array.from(theta)
  const zT = fromStorage(Float64Array.from(z), [n], 'float64')
  const wT = fromStorage(data.w, [n], 'float64')
  const yT = fromStorage(data.y, [n], 'float64')
  if (q === 1) {
    const share = ddot(data.w, z) / data.w.reduce((a, b) => a + b, 0)
    const clipped = Math.min(1 - 1e-12, Math.max(1e-12, share))
    next[p] = Math.log(clipped / (1 - clipped))
  } else {
    const features = take(fromStorage(data.z, [n, q], 'float64'), arange(q - 1), 1)
    const start = { coef: Array.from(theta.slice(p, p + q - 1)), intercept: theta[p + q - 1] ?? 0 }
    const zero = fitLinear(
      { x: features, y: zT, weights: wT },
      linearModelDefaults({ family: 'binomial' }),
      { start },
      WHO_EM,
    )
    next.set(zero.params.coef, p)
    next[p + q - 1] = zero.params.intercept
  }
  const v = mul(wT, sub(1, zT))
  const lnAlpha = theta[p + q] ?? 0
  // With no features the weighted mean is the estimate of the mean, for either family.
  const counts = d === 0 ? undefined : take(fromStorage(data.x, [n, p], 'float64'), arange(d), 1)
  const count =
    counts === undefined
      ? { coef: [] as number[], intercept: Math.log(Math.max(item(sum(mul(v, yT))) / item(sum(v)), 1e-300)) }
      : fitLinear(
          { x: counts, y: yT, weights: v },
          linearModelDefaults({
            family: family === 'poisson' ? 'poisson' : 'negative-binomial',
            nbAlpha: Math.exp(lnAlpha),
          }),
          { start: { coef: Array.from(theta.slice(0, d)), intercept: theta[d] ?? 0 } },
          WHO_EM,
        ).params
  next.set(count.coef, 0)
  next[d] = count.intercept
  if (family === 'negative-binomial') {
    const mu =
      counts === undefined
        ? full([n], Math.exp(count.intercept))
        : exp(add(matmul(counts, fromStorage(Float64Array.from(count.coef), [d], 'float64')), count.intercept))
    const best = minimizeScalar(
      (la: number) => -item(families.negativeBinomial(Math.exp(la)).logLikelihood(yT, mu, 1, v)),
      {
        bounds: [Math.log(1e-8), Math.log(100)],
      },
    )
    next[p + q] = best.x
  }
  return next
}

const emMode: ModeSpec<CountModelProblem, EmState, VectorParams> = {
  description:
    'expectation-maximisation: the E-step gives the posterior probability that each zero is structural, the M-step a logistic regression of those probabilities and a weighted Poisson or negative binomial regression; the likelihood never decreases (zero-inflated models only)',
  space: dict({}),
  make: (problem): Algorithm<EmState> => {
    if (problem.kind !== 'zero-inflated')
      throw new OmaiError(
        'value',
        "countSolvers: 'em' is for the zero-inflated model; a hurdle model has no latent zeros",
      )
    const { data, family } = problem
    const smooth = countModelSmoothProblem(data, { kind: 'zero-inflated', family, start: problem.start })
    const total = data.w.reduce((a, b) => a + b, 0)
    const at = (x: Float64Array, step: number, nfev: number): EmState => {
      const e = countModelObjective(data, 'zero-inflated', family, x)
      return {
        x,
        value: e.objective / total,
        grad: Float64Array.from(e.gradient, (g) => g / total),
        step,
        structuralProbability: countStructuralProbability(data, family, x),
        nfev,
      }
    }
    return {
      name: 'zero-inflated-em',
      config: { family } as Json,
      init: () => at(Float64Array.from(smooth.x0 as number[]), 0, 0),
      step: (s) => {
        const next = emUpdate(data, family, s.x, s.structuralProbability)
        return at(next, dnrm2(next.map((v, i) => v - (s.x[i] ?? 0))), s.nfev + 1)
      },
      serialise: (s) => stateToJson(s),
      deserialise: (j) => stateFromJson(j) as EmState,
    }
  },
  params: (s) => ({ x: Array.from(s.x) }),
}

/**
 * The ways to fit a zero-inflated or hurdle count model: `{ kind: 'em' }` (the zero-inflated model only: Lambert's
 * expectation-maximisation, one E-step and one M-step per iteration, with the posterior probability that each zero
 * is structural logged as `structuralProbability`) beside every generic solver of `smoothSolvers` on the likelihood.
 *
 * @index table Solvers of the count models: zero-inflated EM beside Newton and the smooth solvers.
 * @example
 * ```ts
 * import { countSolvers } from 'omai-engine/linear'
 * countSolvers.names.includes('em') // => true
 * countSolvers.modeOf({ kind: 'newton' }).name // => 'newton'
 * ```
 */
export const countSolvers: ModeTable<CountModelProblem, VectorParams> = familySolvers(
  { em: emMode },
  (problem: CountModelProblem) =>
    countModelSmoothProblem(problem.data, { kind: problem.kind, family: problem.family, start: problem.start }),
  { label: 'solver', description: 'how the likelihood of the count model is maximised', default: 'newton' },
)

/** A solver given by name becomes the configuration `{ kind }`; a name that is not in {@link countSolvers} is refused. */
function solverOf(solver: SpaceValue | undefined, tol: number): SpaceValue {
  if (solver === undefined) return newtonAt(tol)
  if (typeof solver !== 'string') return solver
  if (!countSolvers.names.includes(solver))
    throw new OmaiError('value', `countModelAlgorithm: no solver '${solver}' (${countSolvers.names.join(', ')})`)
  return { kind: solver }
}

/** What {@link countModelAlgorithm} writes. */
export interface CountModelChannels {
  readonly objective: RealSteps
  readonly gradient: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly parameters: TensorSteps<'float64'>
  readonly structuralProbability: TensorSteps<'float64'>
}

/**
 * The channels of {@link countModelAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { countModelChannels } from 'omai-engine/linear'
 * Object.keys(countModelChannels).length // => 6
 * ```
 */
export const countModelChannels: ChannelTable<CountModelChannels> = {
  objective: stepChannels.real('the negative log-likelihood per unit weight', 'lower'),
  gradient: stepChannels.real('the largest gradient entry', 'lower'),
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
  ),
  step: stepChannels.real('the length of the last step'),
  parameters: stepChannels.float64('count, zero-part and dispersion parameters', 'parameters'),
  structuralProbability: stepChannels.float64(
    'the posterior probability that each observation is a structural zero (1 at every zero of a hurdle)',
    'rows',
  ),
}

/**
 * Zero-inflated or hurdle count regression as a traced algorithm: damped Newton steps on the negative log-likelihood
 * (analytic gradient, Hessian by central differences of it). It logs `objective`, `gradient` and the tensor
 * `parameters`.
 *
 * @param problem - The data.
 * @param options - Zero-inflated or hurdle, Poisson or negative binomial, and the tolerance.
 * @returns The algorithm.
 * @index algorithm Zero-inflated or hurdle count regression, stepped.
 * @example
 * ```ts
 * import { countModelAlgorithm, countProblemOf } from 'omai-engine/linear'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0.1], [0.4], [0.9], [1.3], [1.8], [2.2], [2.6], [3.1], [0.2], [1.1], [2.9], [1.6]]
 * const y = [0, 0, 1, 0, 3, 2, 0, 5, 0, 2, 6, 0]
 * const problem = countProblemOf({ x, y }, 'constant', 'demo')
 * runAlgorithm(countModelAlgorithm(problem), { maxSteps: 100 }).status // => 'converged'
 * ```
 */
export function countModelAlgorithm(
  problem: CountProblem,
  options: CountModelOptions = {},
): Algorithm<CountModelState, keyof CountModelChannels> {
  const kind = options.kind ?? 'zero-inflated'
  const family = options.family ?? 'poisson'
  const tol = options.tol ?? 1e-8
  const m = problem.p + problem.q + (family === 'negative-binomial' ? 1 : 0)
  const solver = solverOf(options.solver, tol)
  return slotAlgorithm<CountModelState, CountModelProblem>({
    name: `${kind}-${family}`,
    config: { kind, family, tol, solver } as Json,
    schema: {
      metrics: {
        objective: {
          description: countModelChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        gradient: {
          description: countModelChannels.gradient.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
      },
      tensors: {
        parameters: { role: 'param', description: countModelChannels.parameters.description, shape: [m] },
        structuralProbability: {
          role: 'state',
          description: countModelChannels.structuralProbability.description,
          shape: [problem.n],
        },
      },
    },
    table: countSolvers,
    problem: { data: problem, kind, family, start: options.start ?? null },
    solver,
    ...(options.key === undefined ? {} : { key: options.key }),
    tol,
    view: (r, evaluations, stalled) => ({
      theta: Array.from(r.x),
      objective: r.value,
      gradient: infNorm(r.grad),
      evaluations,
      stalled,
      structuralProbability:
        'structuralProbability' in r
          ? [...(r as EmState).structuralProbability]
          : kind === 'hurdle'
            ? Array.from(toFlat(where(equal(fromStorage(problem.y, [problem.n], 'float64'), 0), 1, 0)))
            : countStructuralProbability(problem, family, r.x),
    }),
    observe: (s): ObservationOf<CountModelChannels> => ({
      metrics: { objective: s.objective, gradient: s.gradient },
      tensors: {
        parameters: { role: 'param', value: s.theta, shape: [m] },
        structuralProbability: { role: 'state', value: s.structuralProbability, shape: [problem.n] },
      },
    }),
  })
}

/** The hyperparameters of {@link zeroInflated} and {@link hurdle}. */
export interface CountModelHyper {
  readonly family: CountFamily
  /** Which features drive the zero part (default only a constant, as statsmodels). */
  readonly inflation: Inflation
  readonly tol: number
  readonly maxIter: number
  /** How the likelihood is maximised: a value of `countSolvers.space` (default Newton; `{ kind: 'em' }` is EM). */
  readonly solver: SpaceValue
  /** Where the solver starts, laid out as {@link CountModelOptions.start} (`null`: a moment estimate). */
  readonly start: readonly number[] | null
}

/** The fitted parameters of the count models. */
export type CountModelParams = {
  readonly kind: CountModelKind
  readonly family: CountFamily
  /** The count-part slopes. */
  readonly coef: number[]
  readonly intercept: number
  /** The zero-part slopes, for the features in `zeroFeatures`. */
  readonly zeroCoef: number[]
  readonly zeroIntercept: number
  readonly zeroFeatures: number[]
  /** The negative binomial dispersion alpha (zero for Poisson). */
  readonly alpha: number
  readonly logLikelihood: number
  /** The covariance of all parameters (inverse observed information), `[m][m]`. */
  readonly covariance: number[][]
  readonly iterations: number
  readonly converged: boolean
}

/** What a fitted count model offers. */
export interface CountModelVerbs {
  readonly nFeaturesIn: number
  /** The mean count. */
  readonly predict: (x: TensorLike) => Tensor
  /** The probability of the zero part (a structural zero for zero-inflated, any zero for a hurdle). */
  readonly predictInflation: (x: TensorLike) => Tensor
  /** The mean `mu` of the count distribution before zero-inflation or truncation. */
  readonly predictCount: (x: TensorLike) => Tensor
  /** The probability of observing a zero. */
  readonly predictZero: (x: TensorLike) => Tensor
  /**
   * The fitted law of the count for each row: the zero-inflated mixture or the hurdle law over a Poisson or negative
   * binomial with mean `mu` and the row's zero probability, so `prob`, `cdf`, `mean`, `variance` and `sample` follow.
   */
  readonly predictDistribution: (x: TensorLike) => Distribution
  readonly featureImportances: number[]
  readonly score: (data: LearnData) => number
}

/** Parameters and information from the final state. */
function paramsOf(
  problem: CountProblem,
  h: CountModelHyper,
  kind: CountModelKind,
  s: CountModelState,
): CountModelParams {
  const { p, q } = problem
  const m = s.theta.length
  const grad = (t: ArrayLike<number>): Float64Array => countModelObjective(problem, kind, h.family, t).gradient
  const info = new Float64Array(m * m)
  for (let j = 0; j < m; j++) {
    const step = 1e-5 * Math.max(1, Math.abs(s.theta[j] ?? 0))
    const up = [...s.theta]
    const dn = [...s.theta]
    up[j] = (up[j] ?? 0) + step
    dn[j] = (dn[j] ?? 0) - step
    const gu = grad(up)
    const gd = grad(dn)
    for (let i = 0; i < m; i++) info[i * m + j] = ((gu[i] ?? 0) - (gd[i] ?? 0)) / (2 * step)
  }
  for (let i = 0; i < m; i++)
    for (let j = 0; j < i; j++) {
      const v = 0.5 * ((info[i * m + j] ?? 0) + (info[j * m + i] ?? 0))
      info[i * m + j] = v
      info[j * m + i] = v
    }
  const chol = dpotrf(info, m)
  const covariance = Array.from({ length: m }, () => new Array<number>(m).fill(Number.NaN))
  if (chol.info === 0)
    for (let c = 0; c < m; c++) {
      const e = new Float64Array(m)
      e[c] = 1
      const col = dpotrs(chol.factor, e, m)
      for (let r = 0; r < m; r++) (covariance[r] as number[])[c] = col[r] ?? 0
    }
  return {
    kind,
    family: h.family,
    coef: s.theta.slice(0, p - 1),
    intercept: s.theta[p - 1] ?? 0,
    zeroCoef: s.theta.slice(p, p + q - 1),
    zeroIntercept: s.theta[p + q - 1] ?? 0,
    zeroFeatures: [...problem.zeroFeatures],
    alpha: h.family === 'negative-binomial' ? Math.exp(s.theta[p + q] ?? 0) : 0,
    logLikelihood: -countModelObjective(problem, kind, h.family, s.theta).objective,
    covariance,
    iterations: s.evaluations,
    converged: s.gradient <= h.tol,
  }
}

function tablesOf(p: CountModelParams): CoefficientTable[] {
  const d = p.coef.length
  const m = d + 1 + p.zeroFeatures.length + 1 + (p.family === 'negative-binomial' ? 1 : 0)
  const cov = Float64Array.from(
    { length: m * m },
    (_, idx) => p.covariance[Math.floor(idx / m)]?.[idx % m] ?? Number.NaN,
  )
  const names = [
    ...Array.from({ length: d }, (_, j) => `count:x${j}`),
    'count:intercept',
    ...p.zeroFeatures.map((j) => `zero:x${j}`),
    'zero:intercept',
    ...(p.family === 'negative-binomial' ? ['ln alpha'] : []),
  ]
  const estimates = [
    ...p.coef,
    p.intercept,
    ...p.zeroCoef,
    p.zeroIntercept,
    ...(p.family === 'negative-binomial' ? [Math.log(p.alpha)] : []),
  ]
  return [waldTable(names, estimates, cov)]
}

const COUNT_DEFAULTS: CountModelHyper = {
  family: 'poisson',
  inflation: 'constant',
  tol: 1e-8,
  maxIter: 200,
  solver: newtonAt(1e-8),
  start: null,
}

/** A zero-inflated or hurdle count model on the observable base. */
export type CountEstimator = LinearEstimator<
  CountModelHyper,
  CountModelState,
  CountModelParams,
  CountModelVerbs,
  CountFitChannels,
  CountPredictChannels
>

/**
 * The query chain of the two count models: the linear predictor of each part, what each feature added to it, and the
 * laws of the two parts.
 */
function countChain(par: CountModelParams, who: string): Chain<RegressorAnswers, CountPredictChannels> {
  const d = par.coef.length
  const f0 = (mu: number): number =>
    par.family === 'poisson' ? Math.exp(-mu) : (1 + par.alpha * mu) ** (-1 / par.alpha)
  return (x, step) => {
    const rows = step('design', () => matrixView(x, who, { nFeatures: d }))
    const zeroRows = step('zeroDesign', () => take(rowsTensor(rows()), par.zeroFeatures, 1) as Tensor<'float64'>)
    const score = step(
      'query/score',
      () => vectorTensor(rowScores(rows(), par.coef, par.intercept)) as Tensor<'float64'>,
    )
    const zeroScore = step('query/zero-score', () => {
      const m = rows()
      const out = new Float64Array(m.n)
      for (let i = 0; i < m.n; i++) {
        let ez = par.zeroIntercept
        par.zeroFeatures.forEach((j, k) => {
          ez += (m.data[i * d + j] ?? 0) * (par.zeroCoef[k] ?? 0)
        })
        out[i] = ez
      }
      return fromStorage(out, [m.n], 'float64') as Tensor<'float64'>
    })
    const inflation = step('query/inflation', () => {
      return fromStorage(
        Float64Array.from(zeroScore().data as Float64Array, logistic),
        [rows().n],
        'float64',
      ) as Tensor<'float64'>
    })
    const count = step('query/count', () => {
      return fromStorage(
        Float64Array.from(score().data as Float64Array, Math.exp),
        [rows().n],
        'float64',
      ) as Tensor<'float64'>
    })
    const combined = (of: (mu: number, pi: number) => number): Tensor<'float64'> => {
      const mu = count().data as Float64Array
      const pi = inflation().data as Float64Array
      return fromStorage(
        Float64Array.from(mu, (v, i) => of(v, pi[i] ?? 0)),
        [mu.length],
        'float64',
      ) as Tensor<'float64'>
    }
    const predicted = step('predicted', () =>
      combined((v, pi) => (par.kind === 'zero-inflated' ? (1 - pi) * v : ((1 - pi) * v) / (1 - f0(v)))),
    )
    return {
      answers: { predicted },
      channels: {
        'query/score': score,
        'query/contributions': step('query/contributions', () => contributionsOf(rows(), par.coef)),
        'query/zero-score': zeroScore,
        'query/zero-contributions': step('query/zero-contributions', () => {
          return mul(zeroRows(), vectorTensor(par.zeroCoef)) as Tensor<'float64'>
        }),
        'query/inflation': inflation,
        'query/count': count,
        'query/zero': step('query/zero', () =>
          combined((v, pi) => (par.kind === 'zero-inflated' ? pi + (1 - pi) * f0(v) : pi)),
        ),
      },
    }
  }
}

function countEstimator(kind: CountModelKind, hyper: Partial<CountModelHyper>): CountEstimator {
  const who = kind === 'hurdle' ? 'hurdle' : 'zeroInflated'
  return observable<
    CountModelHyper,
    CountModelState,
    CountModelParams,
    CountModelVerbs,
    never,
    RegressorAnswers,
    CountFitChannels,
    CountPredictChannels
  >(
    {
      name: kind,
      kind: 'regressor',
      defaults: COUNT_DEFAULTS,
      hyperSpace: (h) => dict({ tol: real(1e-12, 1e-3, { log: true, default: h.tol }), solver: countSolvers.space }),
      algorithm: (data, h, key) =>
        countModelAlgorithm(countProblemOf(data, h.inflation, who), {
          kind,
          family: h.family,
          tol: h.tol,
          solver: h.solver,
          start: h.start,
          key,
        }),
      maxSteps: (h) => h.maxIter,
      params: (s, data, h) => paramsOf(countProblemOf(data, h.inflation, who), h, kind, s),
      channels: { fit: COUNT_FIT, predict: COUNT_PREDICT },
      chain: (par) => countChain(par, who),
      verbs: (par, _h, chain) => {
        const d = par.coef.length
        const base = {
          nFeaturesIn: d,
          predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
          predictInflation: (x: TensorLike): Tensor => chain(x).channels['query/inflation'](),
          predictCount: (x: TensorLike): Tensor => chain(x).channels['query/count'](),
          predictZero: (x: TensorLike): Tensor => chain(x).channels['query/zero'](),
          predictDistribution: (x: TensorLike): Distribution => {
            const query = chain(x)
            const muT = query.channels['query/count']()
            const piT = query.channels['query/inflation']()
            // Negative binomial with variance mu + alpha mu^2: n = 1 / alpha successes, success probability n / (n + mu).
            const count =
              par.family === 'poisson'
                ? poisson(muT)
                : negativeBinomial(1 / par.alpha, div(1 / par.alpha, add(muT, 1 / par.alpha)))
            return par.kind === 'zero-inflated'
              ? zeroInflatedLaw(count, { probs: piT })
              : hurdleLaw(count, { probs: piT })
          },
          featureImportances: par.coef.map(Math.abs),
        }
        return { ...base, score: withDefaultScore('regressor', base).score ?? ((): number => Number.NaN) }
      },
      records: (s, data, h): readonly Exposition[] =>
        tablesOf(paramsOf(countProblemOf(data, h.inflation, who), h, kind, s)),
    },
    { ...COUNT_DEFAULTS, ...hyper },
  )
}

/**
 * The zero-inflated count regression (statsmodels' `ZeroInflatedPoisson` and `ZeroInflatedNegativeBinomialP`): with
 * probability `pi = logistic(z gamma)` a count is a structural zero, otherwise it follows a Poisson or negative binomial
 * (variance `mu + alpha mu^2`) with log mean `x beta`. By default `pi` depends on a constant only; `inflation: 'all'`
 * or a list of feature indices adds regressors. `predict` is the mean `(1 - pi) mu`; `predictInflation`,
 * `predictCount` and `predictZero` expose the parts.
 *
 * @param hyper - `family`, `inflation`, `tol`, `maxIter`.
 * @returns The estimator.
 * @reference D. Lambert, Zero-inflated Poisson regression, with an application to defects in manufacturing,
 * Technometrics 34 (1992).
 * @index estimator Zero-inflated count regression.
 * @example
 * ```ts
 * import { zeroInflated } from 'omai-engine/linear'
 * const x = [[0.1], [0.4], [0.9], [1.3], [1.8], [2.2], [2.6], [3.1], [0.2], [1.1], [2.9], [1.6]]
 * const y = [0, 0, 1, 0, 3, 2, 0, 5, 0, 2, 6, 0]
 * const f = zeroInflated().fit({ x, y })
 * (f.params.coef[0] ?? 0) > 0 // => true
 * ```
 */
export function zeroInflated(hyper: Partial<CountModelHyper> = {}): CountEstimator {
  return countEstimator('zero-inflated', hyper)
}

/**
 * The hurdle count regression (statsmodels' `HurdleCountModel`, R's `pscl::hurdle`): `P(y = 0) = pi` from a logistic
 * regression on whether the count is zero, and the positive counts follow a zero-truncated Poisson or negative binomial
 * with log mean `x beta`. The two parts have no parameters in common, so zeros cannot come from the count part.
 *
 * @param hyper - `family`, `inflation` (the features of the zero part), `tol`, `maxIter`.
 * @returns The estimator.
 * @index estimator Hurdle regression for counts with excess zeros.
 * @example
 * ```ts
 * import { hurdle } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0.1], [0.4], [0.9], [1.3], [1.8], [2.2], [2.6], [3.1], [0.2], [1.1], [2.9], [1.6]]
 * const y = [0, 0, 1, 0, 3, 2, 0, 5, 0, 2, 6, 0]
 * const f = hurdle().fit({ x, y })
 * (toFlat(f.predictZero([[1]]))[0] ?? 1) < 1 // => true
 * ```
 */
export function hurdle(hyper: Partial<CountModelHyper> = {}): CountEstimator {
  return countEstimator('hurdle', hyper)
}
