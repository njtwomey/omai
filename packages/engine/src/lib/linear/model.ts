/**
 * The one penalised GLM estimator that every named linear model configures: a response family (Gaussian, binomial,
 * Poisson, gamma, inverse Gaussian, Tweedie, negative binomial) with a link, an elastic-net penalty and a solver.
 * `linearModel` and its class, plus the shared fit, verbs, coefficient table and tunable penalty space the other linear
 * methods build on.
 */

// TODO: SAG and SAGA solvers (optim has them); ordinal (ordinal.ts) and mixed models (mixed.ts).
import { OmaiError } from '../base/index.ts'
import type { DispersionFamily, Link, LinkName } from '../dists/families/index.ts'
import type { Distribution } from '../dists/index.ts'
import { families } from '../dists/index.ts'
import {
  type Chain,
  ExplainedEstimatorClass,
  type ExplainedValue,
  type FitOptions,
  type FitReport,
  type Fitted,
  featureNamesOf,
  fromView,
  type LearnData,
  type NoChannels,
  type ObservableDirectEstimator,
  observableExplained,
  type PredictChain,
  takeColumns,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { type CoefficientTable, coefficientTable, type Exposition } from '../exposition/index.ts'
import { glmSolvers, nnls, writeSolverRecord } from '../optim/index.ts'
import { bool, choice, dict, real, type Space, type SpaceValue } from '../space/index.ts'
import {
  div,
  fromStorage,
  mul,
  primalOf,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  toVector,
  zeros,
} from '../tensor/index.ts'
import { steps } from '../trace/index.ts'
import { affineSteps } from './_chains.ts'
import {
  GLM_FIT,
  type GlmAnswers,
  type GlmFitChannels,
  LINEAR_PREDICT,
  type LinearPredictChannels,
} from './channels.ts'
import {
  centre as centreDesign,
  type Design,
  designOf,
  designPredictor,
  interceptFor,
  rowScores,
  vectorTensor,
} from './design.ts'
import { leverage } from './diagnostics.ts'
import { glmCovariance, waldTable } from './inference.ts'
import { penaltyFactorsOf } from './penalty-factor.ts'
import {
  chooseSolver,
  type GlmDesignProblem,
  type GlmSolution,
  type GlmStepRecord,
  type LinearSolver,
  solveGlm,
} from './solvers.ts'

/** The response families of the GLM core. */
export type FamilyName =
  | 'gaussian'
  | 'binomial'
  | 'poisson'
  | 'gamma'
  | 'inverse-gaussian'
  | 'tweedie'
  | 'negative-binomial'

/** Hyperparameters of {@link linearModel}. */
export interface LinearModelHyper {
  readonly family: FamilyName
  /** The link (default the family's canonical or usual one). */
  readonly link?: LinkName
  /** The Tweedie power (default 1.5). */
  readonly power: number
  /** The negative binomial's ancillary alpha (default 1). */
  readonly nbAlpha: number
  /** The penalty strength (scikit-learn's per-sample scaling). */
  readonly alpha: number
  /** The L1 share of the penalty (0 ridge, 1 lasso). */
  readonly l1Ratio: number
  readonly fitIntercept: boolean
  /**
   * A named solver, or a configuration of `glmSolvers.space` for a model without an L1 part: `{ kind: 'lbfgs' }`,
   * `{ kind: 'newton' }`, a stochastic `{ kind: 'gradient', optimiser: { kind: 'adam' }, batch: 32 }`, and so on; or
   * coordinate descent, `{ kind: 'coordinateDescent' }` (see `solveGlm`). A mode's name alone is that mode, and any
   * other solver is refused. With an L1 part (`alpha * l1Ratio > 0`) only `'lbfgs'` (OWL-QN then), `'owlqn'` and coordinate
   * descent run; `newton`, `bfgs`, `conjugateGradient`, `gradientDescent` and the rest of `glmSolvers` throw, as they
   * cannot minimise a non-smooth penalty.
   */
  readonly solver: LinearSolver | SpaceValue
  readonly maxIterations: number
  /** Solver tolerance (default per solver). */
  readonly tol?: number
  /**
   * A non-negative weight per coefficient on the penalty (glmnet's `penalty.factor`): coefficient j is penalised by
   * `alpha f_j (l1Ratio |b_j| + (1 - l1Ratio) b_j^2 / 2)`. 0 leaves it unpenalised, `Infinity` leaves the feature out
   * (its coefficient is 0). Default all 1.
   */
  readonly penaltyFactor?: readonly number[]
  /**
   * Keep every coefficient non-negative (scikit-learn's `positive`), by Lawson-Hanson least squares: the Gaussian
   * family with its identity link, without an L1 part (default false).
   */
  readonly positive?: boolean
  /**
   * Shrink towards these coefficients, not zero (L2-SP): the penalty is on `beta - centre`, the intercept stays free.
   * Any family.
   */
  readonly centre?: readonly number[]
}

/** Parameters of a fitted linear model. */
export type LinearModelParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The dispersion phi (sigma^2 for least squares). */
  readonly scale: number
  readonly solver: string
  readonly reason: string
  readonly iterations: number
  readonly converged: boolean
  readonly objective: number
}

/** Verbs of a fitted linear model. */
export interface LinearModelVerbs {
  /** The mean response g^{-1}(x beta + b + offset); the offset is zero unless given. */
  readonly predict: (x: TensorLike, options?: PredictOptions) => Tensor
  /** The linear predictor x beta + b + offset. */
  readonly decisionFunction: (x: TensorLike, options?: PredictOptions) => Tensor
  /** The family's distribution of the response at each row. */
  readonly predictDistribution: (x: TensorLike, options?: PredictOptions) => Distribution
  /** The response family of the model (its variance function, deviance and laws). */
  readonly family: DispersionFamily
  /** The link of the model. */
  readonly link: Link
  /** Binomial family only: the probabilities of classes 0 and 1 at each row, `[n, 2]` (scikit-learn's `predict_proba`). */
  readonly predictProba?: (x: TensorLike) => Tensor
  /** Binomial family only: the classes `[0, 1]`, the column order of `predictProba`. */
  readonly classes?: readonly number[]
  readonly nFeaturesIn: number
  readonly featureImportances: number[]
}

/** What the prediction verbs of a generalised linear model take beside the features. */
export interface PredictOptions {
  /** A known offset `[m]` added to the linear predictor of each new row (log exposure for counts); default none. */
  readonly offset?: TensorLike
}

/** A fitted linear model. */
export type FittedLinearModel = Fitted<LinearModelParams> & LinearModelVerbs

/** The family and link a configuration names. */
export function familyOf(h: Pick<LinearModelHyper, 'family' | 'link' | 'power' | 'nbAlpha'>): {
  readonly family: DispersionFamily
  readonly link: Link
} {
  const link = h.link === undefined ? undefined : families.linkByName(h.link)
  const family = (() => {
    switch (h.family) {
      case 'gaussian':
        return families.gaussian()
      case 'binomial':
        return families.binomial()
      case 'poisson':
        return families.poisson()
      case 'gamma':
        return families.gamma(link ?? families.log())
      case 'inverse-gaussian':
        return families.inverseGaussian(link ?? families.log())
      case 'tweedie':
        return families.tweedie(h.power)
      case 'negative-binomial':
        return families.negativeBinomial(h.nbAlpha)
    }
  })()
  // scikit-learn's Gamma and inverse Gaussian regressors use the log link; others use the family's default.
  const fallback = h.family === 'gamma' || h.family === 'inverse-gaussian' ? families.log() : family.defaultLink
  return { family, link: link ?? fallback }
}

/** The fit of a linear model with what its explanation needs. */
export interface LinearFit {
  readonly params: LinearModelParams
  readonly solution: GlmSolution
  readonly design: Design
  readonly names: readonly string[]
  /** Coefficients with errors when the model is unpenalised, estimates only otherwise (the intercept last). */
  readonly table: CoefficientTable
  /** The fitted mean response of each training row. */
  readonly mean: ArrayLike<number>
  /**
   * The IRLS weights of the rows at the fit, when the model is unpenalised and has more rows than coefficients: what
   * its covariance and leverages come from.
   */
  readonly working?: ArrayLike<number>
}

/**
 * Fit the penalised GLM core and build its coefficient table: the shared fit behind every named linear model.
 *
 * @param data - Features, targets and weights.
 * @param h - The configuration.
 * @param options - Randomness and tracing, and a warm start.
 * @param who - The caller, for errors.
 * @returns The fit.
 */
export function fitLinear(
  data: LearnData,
  h: LinearModelHyper,
  options: FitOptions & {
    readonly start?: { readonly coef: ArrayLike<number>; readonly intercept: number }
    /** As `SolveOptions.onStep`, with a coefficient for every feature. */
    readonly onStep?: (t: number, step: GlmStepRecord) => void
  },
  who: string,
): LinearFit {
  const raw = designOf(data, who, { offset: true })
  const { family, link } = familyOf(h)
  if (!(h.alpha >= 0) || !(h.l1Ratio >= 0 && h.l1Ratio <= 1))
    throw new OmaiError('value', `${who}: alpha must be >= 0 and l1Ratio in [0, 1]`)
  // A feature with an infinite penalty factor is left out of the model: fit on the others, put a zero back.
  const factors = penaltyFactorsOf(h.penaltyFactor, raw.x.d, who, true)
  const kept = factors === undefined ? undefined : Array.from(factors.keys()).filter((j) => Number.isFinite(factors[j]))
  const dropped = kept !== undefined && kept.length < raw.x.d
  // Shrinking towards a centre c is fitting beta - c with x c added to the offset.
  const shift = h.centre === undefined ? undefined : centreOf(h.centre, raw.x.d, factors, who)
  const full: Design = shift === undefined ? raw : { ...raw, offset: designPredictor(raw, shift, 0) }
  const design: Design = dropped ? { ...full, x: takeColumns(full.x, kept) } : full
  const factor = factors === undefined ? undefined : Float64Array.from(kept ?? [], (j) => factors[j] ?? 1)
  const problem: GlmDesignProblem = {
    design,
    family,
    link,
    alpha: h.alpha,
    l1Ratio: h.l1Ratio,
    fitIntercept: h.fitIntercept,
    ...(factor === undefined ? {} : { penaltyFactor: factor }),
  }
  const chosen =
    h.positive === true
      ? { solver: 'nnls', reason: 'non-negative coefficients' }
      : h.solver === 'auto'
        ? chooseSolver(problem)
        : {
            solver: typeof h.solver === 'string' ? h.solver : String((h.solver as Record<string, unknown>)['kind']),
            reason: 'chosen by the caller',
          }
  const start =
    options.start === undefined || shift === undefined
      ? options.start
      : {
          coef: Array.from(options.start.coef, (v, j) => v - (shift[kept?.[j] ?? j] ?? 0)),
          intercept: options.start.intercept,
        }
  // The solver works on the kept features, about the centre: a step is put back among all the features as the fit is.
  const { onStep } = options
  let watched = false
  const stepped = (t: number, step: GlmStepRecord): void => {
    watched = true
    const all = expand(Array.from(step.coef), kept, raw.x.d)
    const coef = shift === undefined ? all : all.map((v, j) => v + (shift[j] ?? 0))
    onStep?.(t, { ...step, coef })
  }
  const solution =
    h.positive === true
      ? nonNegativeFit(problem, who)
      : solveGlm(problem, {
          ...(onStep === undefined ? {} : { onStep: stepped }),
          solver: typeof h.solver === 'string' ? chosen.solver : h.solver,
          maxIterations: h.maxIterations,
          ...(h.tol === undefined ? {} : { tol: h.tol }),
          ...(start === undefined ? {} : { start }),
          ...(options.key === undefined ? {} : { key: options.key }),
          ...(options.parent === undefined ? {} : { parent: options.parent }),
        })
  // A solve that takes no steps (the non-negative one, or a start already at the solution) is watched at its end.
  if (onStep !== undefined && !watched) stepped(Math.max(0, solution.history.length - 1), solution)
  const fitted = expand(Array.from(solution.coef), kept, raw.x.d)
  const coef = shift === undefined ? fitted : fitted.map((v, j) => v + (shift[j] ?? 0))
  const eta = designPredictor(raw, coef, solution.intercept)
  const mu = link.inverse(vectorTensor(eta))
  const muFlat = toFlat(primalOf(mu))
  const p = (dropped ? (kept?.length ?? 0) : coef.length) + (h.fitIntercept ? 1 : 0)
  const dfResid = Math.max(design.x.n - p, 1)
  const variance = toFlat(primalOf(family.variance(mu)))
  let pearson = 0
  for (let i = 0; i < raw.x.n; i++)
    pearson += ((design.w[i] ?? 0) * ((design.y[i] ?? 0) - (muFlat[i] ?? 0)) ** 2) / (variance[i] ?? 1)
  const fixedScale = family.name === 'binomial' || family.name === 'poisson' || family.name.startsWith('negative')
  const scale = fixedScale ? 1 : pearson / dfResid
  const names = [...featureNamesOf(data, raw.x.d), ...(h.fitIntercept ? ['intercept'] : [])]
  const estimates = [...coef, ...(h.fitIntercept ? [solution.intercept] : [])]
  let table: CoefficientTable
  let ranOff = false
  let working: number[] | undefined
  if (h.alpha === 0 && !dropped && h.positive !== true && design.x.n > p) {
    working = toFlat(primalOf(family.irlsWeights(mu, link, vectorTensor(design.w))))
    const cov = glmCovariance(design, working, scale, h.fitIntercept)
    // A fit that ran off to infinity (separable classes) has no covariance: it keeps its estimates alone, and is not
    // converged whatever its deviance did, since no finite maximum exists.
    ranOff = !cov.every(Number.isFinite)
    table = ranOff
      ? coefficientTable({ names, estimates })
      : waldTable(names, estimates, cov, family.name === 'gaussian' ? { df: dfResid } : {})
  } else table = coefficientTable({ names, estimates })
  return {
    params: {
      coef,
      intercept: solution.intercept,
      scale,
      solver: solution.solver,
      reason: chosen.reason,
      iterations: solution.iterations,
      converged: solution.converged && !ranOff,
      objective: solution.objective,
    },
    solution: dropped || shift !== undefined ? { ...solution, coef: Float64Array.from(coef) } : solution,
    design: raw,
    names,
    table,
    mean: muFlat,
    ...(working === undefined ? {} : { working }),
  }
}

/**
 * Write the diagnostic channels of a finished fit that are switched on: the residuals, and for an unpenalised fit the
 * leverages (the hat diagonal of the design under the IRLS weights), the studentised residuals and Cook's distances,
 * as statsmodels' `OLSInfluence` and `GLMInfluence`.
 *
 * @param report - The fit's report.
 * @param fit - The fit.
 * @param h - The configuration it was fitted with.
 * @returns Nothing.
 */
export function writeFitDiagnostics(report: FitReport<GlmFitChannels>, fit: LinearFit, h: LinearModelHyper): void {
  const write = report.at(0)
  const { design, mean, working, params } = fit
  const residuals = (): ResidualVector => sub(vectorTensor(design.y), vectorTensor(mean)) as ResidualVector
  write('fit/residuals', residuals)
  // The hat diagonal, computed once for whichever of the two channels asks first.
  let found: ResidualVector | undefined
  const hat = (weights: ArrayLike<number>): ResidualVector => {
    found ??= vectorTensor(
      leverage(fromView(design.x), { weights: vectorTensor(weights), fitIntercept: h.fitIntercept }),
    ) as ResidualVector
    return found
  }
  write('fit/leverage', () => (working === undefined ? null : hat(working)))
  write('fit/influence', () => {
    if (working === undefined) return null
    const own = hat(working)
    const spare = sub(1, own)
    const pearson = mul(sqrt(vectorTensor(design.w)), residuals())
    const spread = mul(mul(familyOf(h).family.variance(vectorTensor(mean)), params.scale), spare)
    const studentised = div(pearson, sqrt(spread)) as ResidualVector
    const cooksDistance = div(mul(square(studentised), own), mul(sum(own), spare)) as ResidualVector
    return { studentised, cooksDistance }
  })
}

type ResidualVector = Tensor<'float64'>

/** The centre of the penalty as one number per feature, zero for the features left out of the model. */
function centreOf(centre: readonly number[], d: number, factors: ArrayLike<number> | undefined, who: string): number[] {
  if (centre.length !== d || !centre.every(Number.isFinite))
    throw new OmaiError('value', `${who}: centre needs a finite number for each of the ${d} features`)
  return centre.map((c, j) => (Number.isFinite(factors?.[j] ?? 1) ? c : 0))
}

/**
 * Least squares with non-negative coefficients: Lawson-Hanson on the centred design, a ridge penalty entering as the
 * extra rows sqrt(alpha f_j sum w) e_j.
 */
function nonNegativeFit(problem: GlmDesignProblem, who: string): GlmSolution {
  const { design, family, link, alpha, l1Ratio, fitIntercept, penaltyFactor } = problem
  if (family.name !== 'gaussian' || link.name !== 'identity' || alpha * l1Ratio > 0)
    throw new OmaiError('value', `${who}: positive needs the gaussian family, the identity link and no L1 penalty`)
  const c = centreDesign(design, fitIntercept)
  const { n, d } = design.x
  const total = design.w.reduce((a, b) => a + b, 0)
  const rows = alpha > 0 ? n + d : n
  const a = new Float64Array(rows * d)
  const b = new Float64Array(rows)
  a.set(c.x)
  b.set(c.y)
  if (alpha > 0) for (let j = 0; j < d; j++) a[(n + j) * d + j] = Math.sqrt(alpha * (penaltyFactor?.[j] ?? 1) * total)
  const solved = nnls(fromStorage(a, [rows, d], 'float64'), vectorTensor(b))
  const coef = Float64Array.from(toFlat(solved.x))
  const objective = solved.residualNorm ** 2 / (2 * total)
  return {
    coef,
    intercept: fitIntercept ? interceptFor(c, coef) : 0,
    solver: 'nnls',
    iterations: solved.iterations,
    converged: solved.converged,
    objective,
    history: [objective],
  }
}

/** Coefficients of the kept features put back among `d` features, zero for those left out. */
function expand(coef: number[], kept: readonly number[] | undefined, d: number): number[] {
  if (kept === undefined || kept.length === d) return coef
  const out = zeros([d])
  const flat = Array.from(toFlat(out))
  kept.forEach((j, k) => {
    flat[j] = coef[k] ?? 0
  })
  return flat
}

/**
 * The query chain of a generalised linear model: the linear predictor (with the offset, when one is given), the mean
 * response and, for the binomial family, the two class probabilities.
 *
 * @param p - The fitted parameters.
 * @param h - The configuration: its family and link.
 * @param who - The caller, for errors.
 * @returns The chain: each step computed when first asked for.
 * @example
 * ```ts
 * import { glmChain, linearModelDefaults } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * import { steps } from 'omai-engine/trace'
 * const p = { coef: [2], intercept: 1, scale: 1, solver: 'qr', reason: '', iterations: 1, converged: true, objective: 0 }
 * const chain = glmChain(p, linearModelDefaults({}), 'demo')([[3]], steps())
 * toFlat(chain.answers.predicted()) // => [7]
 * ```
 */
export function glmChain(
  p: LinearModelParams,
  h: LinearModelHyper,
  who: string,
): Chain<GlmAnswers, LinearPredictChannels, PredictOptions> {
  const { link } = familyOf(h)
  return (x, step, options = {}) => {
    const { rows, contributions } = affineSteps(x, step, p.coef, p.intercept, who)
    const score = step('query/score', (): Tensor<'float64'> => {
      const linear = rowScores(rows(), p.coef, p.intercept)
      if (options.offset === undefined) return vectorTensor(linear) as Tensor<'float64'>
      const offset = toVector(options.offset, `${who}: offset`)
      if (offset.length !== linear.length)
        throw new OmaiError('shape', `${who}: ${offset.length} offsets for ${linear.length} rows`)
      return vectorTensor(linear.map((v, i) => v + (offset[i] ?? 0))) as Tensor<'float64'>
    })
    const predicted = step('predicted', (): Tensor => vectorTensor(toFlat(primalOf(link.inverse(score())))))
    return {
      answers: {
        predicted,
        ...(h.family === 'binomial'
          ? { proba: step('proba', (): Tensor => stack([sub(1, predicted()), predicted()], 1) as Tensor) }
          : {}),
      },
      channels: { 'query/score': score, 'query/contributions': contributions },
    }
  }
}

/** The verbs of a fitted linear model, from its parameters; `chain` is the model's query chain. */
export function linearVerbs(
  p: LinearModelParams,
  h: LinearModelHyper,
  who: string,
  chain?: (x: TensorLike, options?: PredictOptions) => PredictChain<GlmAnswers, LinearPredictChannels>,
): LinearModelVerbs {
  const { family, link } = familyOf(h)
  const described = glmChain(p, h, who)
  const read = chain ?? ((x: TensorLike, options?: PredictOptions) => described(x, steps(), options))
  const eta = (x: TensorLike, options: PredictOptions = {}): Tensor => read(x, options).channels['query/score']()
  const predict = (x: TensorLike, options: PredictOptions = {}): Tensor => read(x, options).answers.predicted()
  return {
    predict,
    decisionFunction: eta,
    predictDistribution: (x, options) => family.distribution(link.inverse(eta(x, options)), p.scale),
    family,
    link,
    ...(h.family === 'binomial'
      ? { predictProba: (x: TensorLike): Tensor => read(x).answers.proba?.() as Tensor, classes: [0, 1] }
      : {}),
    nFeaturesIn: p.coef.length,
    featureImportances: p.coef.map(Math.abs),
  }
}

/** A generalised linear model on the direct observable surface. */
export type LinearModelEstimator = ObservableDirectEstimator<
  LinearModelHyper,
  ExplainedValue<LinearModelParams, LinearModelVerbs>,
  GlmAnswers,
  GlmFitChannels,
  LinearPredictChannels,
  NoChannels,
  NoChannels,
  PredictOptions
>

/** Defaults of {@link linearModel}. */
export function linearModelDefaults(hyper: Partial<LinearModelHyper>): LinearModelHyper {
  return {
    family: hyper.family ?? 'gaussian',
    ...(hyper.link === undefined ? {} : { link: hyper.link }),
    power: hyper.power ?? 1.5,
    nbAlpha: hyper.nbAlpha ?? 1,
    alpha: hyper.alpha ?? 0,
    l1Ratio: hyper.l1Ratio ?? 0,
    fitIntercept: hyper.fitIntercept ?? true,
    solver: hyper.solver ?? 'auto',
    maxIterations: hyper.maxIterations ?? 1000,
    ...(hyper.tol === undefined ? {} : { tol: hyper.tol }),
    ...(hyper.penaltyFactor === undefined ? {} : { penaltyFactor: hyper.penaltyFactor }),
    ...(hyper.positive === undefined ? {} : { positive: hyper.positive }),
    ...(hyper.centre === undefined ? {} : { centre: hyper.centre }),
  }
}

/**
 * Whether a solver configuration names a mode of `glmSolvers` that has no L1 part. Coordinate descent is a mode of the
 * table and also the solver of the elastic net, so it keeps the L1 share beside it.
 */
const inSolverTable = (config: SpaceValue): boolean => {
  const kind = String((config as Record<string, unknown>)['kind'])
  return kind !== 'coordinateDescent' && glmSolvers.names.includes(kind)
}

/**
 * What writes each step of a GLM solve to a fit's channels, or `undefined` when none of them is switched on, so that the
 * solver is then not watched at all.
 *
 * @param report - The fit's report.
 * @returns The `onStep` to give {@link fitLinear}, or `undefined` when only `solver/objective` (or nothing) is on.
 * @example
 * ```ts
 * import { glmStepWriter } from 'omai-engine/linear'
 * import { untimed } from 'omai-engine/trace'
 * const written: string[] = []
 * const report = {
 *   wants: (name: string) => name === 'solver/coefficients' || name === 'solver/step',
 *   at: () => (name: string) => {
 *     written.push(name)
 *   },
 *   span: untimed,
 * }
 * // With none of the solver's own channels on, the solve is not watched at all.
 * glmStepWriter({ ...report, wants: (name: string) => name === 'solver/objective' }) // => undefined
 * glmStepWriter(report)?.(0, { coef: [1, 2], intercept: 0.5, length: 0.1 })
 * written // => ['solver/coefficients', 'solver/intercept', 'solver/step']
 * ```
 */
export function glmStepWriter(
  report: FitReport<GlmFitChannels>,
): ((t: number, step: GlmStepRecord) => void) | undefined {
  const names = Object.keys(GLM_FIT) as (keyof GlmFitChannels & string)[]
  const perStep = (name: string): boolean => name.startsWith('solver/') && name !== 'solver/objective'
  if (!names.some((name) => perStep(name) && report.wants(name))) return undefined
  return (t, step) => {
    const write = report.at(t)
    const { coef, intercept, length, lr, gradNorm, record } = step
    write('solver/coefficients', () => vectorTensor(Float64Array.from(coef)) as Tensor<'float64'>)
    write('solver/intercept', () => intercept)
    if (gradNorm !== undefined) write('solver/gradNorm', () => gradNorm())
    if (length !== undefined) write('solver/step', () => length)
    if (lr !== undefined) write('solver/lr', () => lr)
    if (record !== undefined) writeSolverRecord(write, record())
  }
}

/** The tunable penalty of a linear model. */
export function penaltySpace(defaults: { readonly alpha: number; readonly l1Ratio?: number }): Space {
  return dict({
    alpha: real(1e-4, 10, { log: true, default: defaults.alpha, label: 'penalty strength' }),
    ...(defaults.l1Ratio === undefined
      ? {}
      : { l1Ratio: real(0, 1, { default: defaults.l1Ratio, label: 'L1 share' }) }),
    fitIntercept: bool({ default: true }),
  })
}

/**
 * The one penalised GLM estimator every named linear model configures (docs/structure.md 5.1): a family (Gaussian,
 * binomial, Poisson, gamma, inverse Gaussian, Tweedie, negative binomial) with a link, an elastic-net penalty
 * alpha (l1Ratio |beta|_1 + (1 - l1Ratio) |beta|^2 / 2) on the per-sample deviance, and a solver (chosen
 * automatically with its reason, or named: Cholesky, QR, SVD, IRLS, coordinate descent, L-BFGS, OWL-QN).
 * `predictDistribution` is the family's distribution with the fitted dispersion. Exposition: the coefficient table
 * (with Wald standard errors, p-values and intervals when unpenalised).
 *
 * `withObservables` can report what the fit did with each row: `fit/residuals` (`y - mu`) and, for an unpenalised fit,
 * `fit/leverage` and `fit/influence` (studentised residuals and Cook's distance), as statsmodels' `OLSInfluence` and
 * `GLMInfluence`. {@link olsInfluence} and {@link glmInfluence} give the same from data and a fit, with more measures.
 *
 * A penalty with an L1 part is non-smooth, so a smooth solver of `glmSolvers` (`newton`, `bfgs`, `conjugateGradient`,
 * `gradientDescent`, by name or as `{ kind }`) is refused for it, and the message names `'lbfgs'` (OWL-QN) and
 * `'coordinateDescent'`.
 *
 * @param hyper - Family, link, penalty, intercept, solver and iteration limits.
 * @returns The estimator.
 * @throws OmaiError `value` at `fit` when the solver is unknown or cannot solve the problem: a mode of `glmSolvers` other
 *   than `lbfgs` with an L1 penalty, or coordinate descent given knobs with one.
 * @index estimator One penalised GLM estimator; logistic, ridge and lasso are configurations of it.
 * @example
 * ```ts
 * import { linearModel } from 'omai-engine/linear'
 * import { type Tensor, toArray, toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3]]
 * const ols = linearModel({ family: 'gaussian' }).fit({ x, y: [1, 3, 5, 7] })
 * toArray(ols.predict([[4]])) // => [9]
 * // Logistic regression is the same estimator with a binomial family (and a small penalty here).
 * const logistic = linearModel({ family: 'binomial', alpha: 0.01 }).fit({ x, y: [0, 0, 1, 1] })
 * // What each row did to an unpenalised fit: the last row sits far out and off the line.
 * const rows = linearModel().withObservables({ fit: { 'fit/leverage': true, 'fit/influence': true } })
 * const seen = rows.fit({ x: [[1], [2], [3], [4], [10]], y: [1, 2, 3, 4, 2] }).observed
 * // Both are null for a penalised fit; this one has no penalty.
 * toFlat(seen['fit/leverage'] as Tensor).map((h) => Math.round(h * 100) / 100) // => [0.38, 0.28, 0.22, 0.2, 0.92]
 * const cooks = toFlat(seen['fit/influence']?.cooksDistance as Tensor)
 * cooks.indexOf(Math.max(...cooks)) // => 4
 * (toArray(logistic.predict([[3]])) as number[])[0] > 0.5 // => true
 * // The binomial family gives the probabilities of both classes, as a classifier's predictProba.
 * logistic.predictProba?.([[3]]).shape // => [1, 2]
 * ```
 */
export function linearModel(hyper: Partial<LinearModelHyper> = {}): LinearModelEstimator {
  checkOptions('linear-model', hyper, {
    family: ['gamma', 'gaussian', 'poisson', 'tweedie', 'negative-binomial', 'binomial', 'inverse-gaussian'],
    link: ['identity', 'sqrt', 'log', 'logit', 'probit', 'cloglog', 'loglog', 'cauchit', 'inverse', 'inverseSquared'],
    power: 'number',
    nbAlpha: 'number',
    alpha: 'number',
    l1Ratio: 'number',
    fitIntercept: 'boolean',
    solver: 'any',
    maxIterations: 'number',
    tol: 'number',
    penaltyFactor: 'any',
    positive: 'boolean',
    centre: 'any',
  })
  return observableExplained<
    LinearModelHyper,
    LinearModelParams,
    LinearModelVerbs,
    GlmAnswers,
    GlmFitChannels,
    LinearPredictChannels,
    PredictOptions
  >(
    {
      name: 'linear-model',
      kind: 'regressor',
      defaults: linearModelDefaults({}),
      channels: { fit: GLM_FIT, predict: LINEAR_PREDICT },
      hyperSpace: (h): Space =>
        dict({
          family: choice(
            ['gaussian', 'binomial', 'poisson', 'gamma', 'inverse-gaussian', 'tweedie', 'negative-binomial'],
            {
              default: h.family,
            },
          ),
          alpha: real(0, 10, { default: h.alpha, label: 'penalty strength' }),
          fitIntercept: bool({ default: h.fitIntercept }),
          // A configuration of `glmSolvers` solves smooth problems only, so it comes without an L1 share. 'auto', the
          // named solvers and coordinate descent are not values of that space: there is no solver knob while one of them
          // is chosen.
          ...(typeof h.solver === 'string' || !inSolverTable(h.solver)
            ? { l1Ratio: real(0, 1, { default: h.l1Ratio, label: 'L1 share' }) }
            : { solver: { ...glmSolvers.space, default: glmSolvers.modeOf(h.solver).name } }),
        }),
      fit: (data, h, options, report) => {
        const onStep = glmStepWriter(report)
        const f = fitLinear(data, h, onStep === undefined ? options : { ...options, onStep }, 'linearModel')
        f.solution.history.forEach((value, t) => {
          report.at(t)('solver/objective', () => value)
        })
        writeFitDiagnostics(report, f, h)
        const exposition: Exposition[] = [f.table]
        return { params: f.params, exposition }
      },
      chain: (p, h) => glmChain(p, h, 'linearModel'),
      verbs: (p, h, chain) => linearVerbs(p, h, 'linearModel', chain),
    },
    linearModelDefaults(hyper),
  )
}

/** {@link linearModel} as a class: `new LinearModel({ family: 'poisson' }).fit(x, y).predict(x)`. */
export class LinearModel extends ExplainedEstimatorClass<LinearModelHyper, FittedLinearModel> {
  /**
   * @param hyper - As {@link linearModel}.
   */
  constructor(hyper: Partial<LinearModelHyper> = {}) {
    super(linearModel(hyper))
  }
}
