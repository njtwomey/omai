/**
 * GAMLSS (Rigby and Stasinopoulos 2005): every parameter of a distribution (location, scale, shape) is an additive
 * predictor with its own smooth terms and smoothing parameters. The model is an extended model whose family has one
 * predictor per parameter (`gamlssExtended`: normal, gamma, negative binomial, Student-t, log-normal), fitted in one of
 * three modes. `newton` is the generic extended iteration (a converged penalised Newton fit at each trial smoothing
 * parameter, the Laplace marginal likelihood minimised by Newton steps). `cg` is the Cole-Green algorithm: one joint
 * penalised Newton step on all coefficients per iteration, using the cross derivatives between the parameters, with the
 * smoothing parameters re-chosen on each working model. `rs` is the Rigby-Stasinopoulos algorithm: the parameters are
 * updated in turn, each by one penalised Newton step on its own block with the others held fixed (cross derivatives
 * ignored), the smoothing parameters of the block chosen on the working model. At fixed smoothing parameters all three
 * reach the same penalised maximum. In `rs` the smoothing parameters of each parameter's block are chosen by the
 * marginal likelihood of that block's working Gaussian model on every cycle (the local maximum likelihood of Rigby and
 * Stasinopoulos, logged per cycle as the tensor `extended/logLambda`), in `cg` by that of the joint working model. The global
 * deviance is minus twice the log-likelihood and `gaic` penalises it by `k` times the effective degrees of freedom;
 * `centiles` reads the fitted centile curves off the fitted distribution; quantile residuals (randomised for discrete
 * responses) and their worm-plot data check it.
 */

import { maxOf, OmaiError } from '../base/index.ts'
import { dgemv } from '../numerics/linalg/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { nelderMead } from '../optim/index.ts'
import { type Key, key as makeKey, uniform } from '../random/index.ts'
import {
  asTensor,
  fromStorage,
  full,
  item,
  stack,
  type Tensor,
  type TensorLike,
  toFlat,
  toVector,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceTarget,
  withContract,
} from '../trace/index.ts'
import {
  EXTENDED_DEFAULTS,
  type ExtendedFitResult,
  type ExtendedHyper,
  type ExtendedModel,
  type ExtendedPath,
  type ExtendedState,
  evaluateExtended,
  extendedAlgorithm,
  extendedContract,
  invertSafely,
  predictExtended,
  predictorsAt,
  startingLogLambda,
} from './extended.ts'
import { assemblePenalty, type PenaltyStructure, penaltyLogDet } from './penalised.ts'

/** How a GAMLSS model is fitted. */
export type GamlssMode = 'newton' | 'cg' | 'rs'

/** The paths {@link gamlssAlgorithm} logs: those of the extended iteration and the global deviance. */
export type GamlssPath = ExtendedPath | 'gamlss/globalDeviance'

/** The contract of {@link gamlssAlgorithm}. */
export const gamlssContract: Contract<ExtendedState, GamlssPath> = defineContract({
  ...extendedContract,
  'gamlss/globalDeviance': scalar({ description: 'minus twice the log-likelihood', direction: 'lower' }),
})

/** The hyperparameters of {@link gamlssAlgorithm}. */
export interface GamlssHyper extends ExtendedHyper {
  /** `newton` (default), `cg` (Cole-Green) or `rs` (Rigby-Stasinopoulos). */
  readonly mode: GamlssMode
  /** Convergence tolerance on the relative change of the penalised log-likelihood in `cg` and `rs` (default 1e-8). */
  readonly tol: number
  /**
   * Where `cg` and `rs` begin. `start` (default) is the family's starting values with the starting smoothing parameters,
   * so cycle 0 is an ordinary cycle of the classical algorithm. `fitted` is the converged joint fit at the starting smoothing
   * parameters (the extended iteration's own start): a better start for a family whose starting values are poor, but the
   * classical cycles then only polish a fit that the generic iteration has already made, and on a hard draw that fit can end
   * at a worse point (a Student-t degrees of freedom of 4e10) than the cycles from `start` reach.
   */
  readonly init?: 'start' | 'fitted'
}

/** The defaults of {@link GamlssHyper}. */
export const GAMLSS_DEFAULTS: GamlssHyper = { ...EXTENDED_DEFAULTS, mode: 'newton', tol: 1e-8, maxIterations: 100 }

const LOG_LAMBDA = { lower: -20, upper: 25 } as const

/** The damping of the information, relative to its diagonal, tried in turn when the plain Newton step of a cycle finds no improvement. */
const NEWTON_DAMPING: readonly number[] = [0, 1e-2, 1, 1e2, 1e4]

/** A copy of the information `[p, p]` with `damping` times each diagonal entry of the block `[from, to)` (and at least 1e-8 times) added to it. */
function damped(information: Float64Array, p: number, from: number, to: number, damping: number): Float64Array {
  const out = Float64Array.from(information)
  for (let i = from; i < to; i++)
    out[i * p + i] = (out[i * p + i] ?? 0) + damping * Math.max(Math.abs(out[i * p + i] ?? 0), 1e-8)
  return out
}

/** The penalty blocks and terms of a structure restricted to coefficients `[from, to)`, reindexed from zero. */
function restrict(structure: PenaltyStructure, from: number, to: number): { sub: PenaltyStructure; index: number[] } {
  const index: number[] = []
  structure.blocks.forEach((b, r) => {
    if (b.offset >= from && b.offset + b.size <= to) index.push(r)
  })
  const position = new Map(index.map((r, i) => [r, i]))
  return {
    sub: {
      p: to - from,
      blocks: index.map((r) => {
        const b = structure.blocks[r] as PenaltyStructure['blocks'][number]
        return { ...b, offset: b.offset - from }
      }),
      terms: structure.terms
        .filter((t) => t.offset >= from && t.offset + t.size <= to)
        .map((t) => ({ ...t, offset: t.offset - from, blocks: t.blocks.map((b) => position.get(b) as number) })),
    },
    index,
  }
}

/** `-F`: the penalised log-likelihood of `beta` at smoothing parameters `logLambda`. */
function penalisedValue(
  model: ExtendedModel,
  beta: Float64Array,
  logLambda: readonly number[],
  aux: readonly number[],
): number {
  const ev = model.likelihood.evaluate(beta, aux)
  if (!Number.isFinite(ev.logLik)) return Number.NEGATIVE_INFINITY
  const S = assemblePenalty(model.structure, logLambda)
  const Sb = dgemv(S, beta.length, beta.length, beta)
  let q = 0
  for (let i = 0; i < beta.length; i++) q += (beta[i] ?? 0) * (Sb[i] ?? 0)
  return ev.logLik - 0.5 * q
}

/**
 * The Newton target of the coefficients `[from, to)` at smoothing parameters `rho`, with the others fixed: the maximiser
 * of the quadratic approximation of the penalised log-likelihood, `(D + S)^-1 (D beta + g)` on the block (the full
 * Newton step when the block is everything), and the Laplace criterion of that working model, whose minimum over `rho`
 * chooses the smoothing parameters.
 */
function workingModel(
  p: number,
  from: number,
  to: number,
  beta: Float64Array,
  gradient: Float64Array,
  information: Float64Array,
  sub: PenaltyStructure,
  rho: readonly number[],
): { target: Float64Array; value: number } {
  const w = to - from
  const D = new Float64Array(w * w)
  for (let i = 0; i < w; i++) for (let j = 0; j < w; j++) D[i * w + j] = information[(from + i) * p + from + j] ?? 0
  // The block's Newton step also moves against the other blocks only through their fixed values (RS ignores the cross terms).
  const S = assemblePenalty(sub, rho)
  const A = Float64Array.from(D, (v, i) => v + (S[i] ?? 0))
  const { inverse, logDet } = invertSafely(A, w)
  const bk = Float64Array.from({ length: w }, (_, i) => beta[from + i] ?? 0)
  const rhs = Float64Array.from(dgemv(D, w, w, bk), (v, i) => v + (gradient[from + i] ?? 0))
  const target = dgemv(inverse, w, w, rhs)
  const move = Float64Array.from(target, (v, i) => v - (bk[i] ?? 0))
  const Dm = dgemv(D, w, w, move)
  const St = dgemv(S, w, w, target)
  let q = 0
  for (let i = 0; i < w; i++)
    q +=
      (gradient[from + i] ?? 0) * (move[i] ?? 0) -
      0.5 * (move[i] ?? 0) * (Dm[i] ?? 0) -
      0.5 * (target[i] ?? 0) * (St[i] ?? 0)
  const { logDet: logS, nullDim } = penaltyLogDet(sub, rho, { exact: true })
  return { target, value: -q + 0.5 * logDet - 0.5 * logS - (nullDim / 2) * Math.log(2 * Math.PI) }
}

/** Minimise the working criterion over the log smoothing parameters of a block by the simplex. */
function chooseRho(evaluate: (rho: readonly number[]) => number, start: readonly number[]): number[] {
  const m = start.length
  if (m === 0) return []
  const x0 = start.map((v) => Math.min(Math.max(v, LOG_LAMBDA.lower), LOG_LAMBDA.upper))
  const simplex = [x0, ...x0.map((v, r) => x0.map((u, c) => (c === r ? v + (v + 2 > LOG_LAMBDA.upper ? -2 : 2) : u)))]
  const result = nelderMead(
    (x) => {
      const value = evaluate(Array.from(toFlat(x as Value)))
      return asTensor(Number.isFinite(value) ? value : 1e300)
    },
    x0,
    { xatol: 1e-4, fatol: 1e-9, initialSimplex: simplex, bounds: LOG_LAMBDA, maxEvaluations: 300 * m },
  )
  return Array.from(toFlat(result.x as Value))
}

/** What {@link gamlssAlgorithm} writes. */
export interface GamlssChannels {
  readonly 'extended/logLik': RealSteps
  readonly 'extended/penalisedLogLik': RealSteps
  readonly 'extended/criterion': RealSteps
  readonly 'extended/gradNorm': RealSteps
  readonly 'extended/edf': RealSteps
  readonly 'gamlss/globalDeviance': RealSteps
  readonly 'extended/coef': TensorSteps<'float64'>
  readonly 'extended/logLambda': TensorSteps<'float64'>
}

/**
 * The channels of {@link gamlssAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { gamlssChannels } from 'omai-engine/gam'
 * Object.keys(gamlssChannels).length // => 8
 * ```
 */
export const gamlssChannels: ChannelTable<GamlssChannels> = {
  'extended/logLik': stepChannels.real(extendedContract['extended/logLik'].description),
  'extended/penalisedLogLik': stepChannels.real(extendedContract['extended/penalisedLogLik'].description),
  'extended/criterion': stepChannels.real(extendedContract['extended/criterion'].description, 'lower'),
  'extended/gradNorm': stepChannels.real(extendedContract['extended/gradNorm'].description, 'lower'),
  'extended/edf': stepChannels.real(extendedContract['extended/edf'].description),
  'gamlss/globalDeviance': stepChannels.real(gamlssContract['gamlss/globalDeviance'].description, 'lower'),
  'extended/coef': stepChannels.float64(extendedContract['extended/coef'].description, 'coefficients'),
  'extended/logLambda': stepChannels.float64(extendedContract['extended/logLambda'].description, 'penalties'),
}

/**
 * The GAMLSS fit as an algorithm. `newton` is the extended iteration with the global deviance logged; `cg` and `rs` are
 * the two classical algorithms, one iteration per step (see the file summary), each step ending with a step-halving line
 * search on the penalised log-likelihood, so the penalised log-likelihood never falls. The state is an `ExtendedState`
 * and serialises.
 *
 * @param model - The model from `extendedModel` with a `gamlssExtended` family.
 * @param hyper - The mode, the criterion (`reml` or `fixed`), starting or fixed smoothing parameters, tolerance, cap.
 * @param key - The run's key.
 * @returns The algorithm.
 * @throws OmaiError `value` for method `fixed` without `sp`.
 * @concept distributional-regression
 * @reference R. A. Rigby and D. M. Stasinopoulos, Generalized additive models for location, scale and shape (JRSS C 54,
 *   2005).
 * @index algorithm GAMLSS fit, stepped.
 * @example
 * ```ts
 * import { GAMLSS_DEFAULTS, extendedModel, gamlssAlgorithm, s } from 'omai-engine/gam'
 * import { families } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 59])
 * const y = x.map((r, i) => Math.sin(4 * (r[0] ?? 0)) + (0.2 + 0.3 * (r[0] ?? 0)) * Math.sin(i * 12.9898))
 * const model = extendedModel(x, y, families.gamlssExtended('normal'), [[s(0, { k: 6 })], [s(0, { k: 4 })]])
 * runAlgorithm(gamlssAlgorithm(model, { ...GAMLSS_DEFAULTS, mode: 'rs' }), { maxSteps: 60 }).state.converged // => true
 * ```
 */
export function gamlssAlgorithm(
  model: ExtendedModel,
  hyper: GamlssHyper = GAMLSS_DEFAULTS,
  key: Key = makeKey(0),
): Algorithm<ExtendedState, keyof GamlssChannels> {
  // The extended iteration names paths this one never writes: it is taken with its names left open.
  const base: Algorithm<ExtendedState> = extendedAlgorithm(model, hyper, key)
  // What a step logs: the extended iteration's paths, at the sizes of this model, and the global deviance.
  const schema = withContract(base.schema ?? channels({}), {
    'gamlss/globalDeviance': gamlssContract['gamlss/globalDeviance'],
  })
  const logDeviance = (ctx: { log: (path: 'gamlss/globalDeviance', v: number) => void }, s: ExtendedState): void => {
    ctx.log('gamlss/globalDeviance', -2 * s.logLik)
  }
  if (hyper.mode === 'newton') {
    return {
      ...base,
      name: 'gamlss-newton',
      schema,
      step: (s, ctx) => {
        const next = base.step(s, ctx)
        logDeviance(ctx, next)
        return next
      },
    }
  }
  const { structure, likelihood } = model
  const p = likelihood.p
  const m = structure.blocks.length
  const reml = hyper.method === 'reml'
  const rs = hyper.mode === 'rs'
  const aux = hyper.aux ?? model.aux.map((a) => a.start)
  // RS cycles over the linear predictors; a model that does not list them is updated as one block, as CG does (with
  // no groups at all a step would change nothing and the fit would report converged at its start).
  const groups =
    rs && model.predictors.length > 0
      ? model.predictors.map((pr) => ({ from: pr.offset, to: pr.offset + pr.width }))
      : [{ from: 0, to: p }]
  // What a state holds besides the coefficients and the smoothing parameters, at one point.
  const summarise = (
    beta: Float64Array,
    rho: readonly number[],
  ): {
    ev: ReturnType<typeof likelihood.evaluate>
    after: number
    sb: Float64Array
    edfCoef: Float64Array
    criterion: number
  } => {
    const ev = likelihood.evaluate(beta, aux)
    const after = penalisedValue(model, beta, rho, aux)
    const S = assemblePenalty(structure, rho)
    const A = Float64Array.from(ev.information, (v, i) => v + (S[i] ?? 0))
    const { inverse, logDet } = invertSafely(A, p)
    const edfCoef = new Float64Array(p)
    for (let i = 0; i < p; i++) {
      let t = 0
      for (let j = 0; j < p; j++) t += (inverse[i * p + j] ?? 0) * (ev.information[j * p + i] ?? 0)
      edfCoef[i] = t
    }
    const { logDet: logS, nullDim } = penaltyLogDet(structure, rho, { exact: true })
    const sb = dgemv(S, p, p, beta)
    let pen = 0
    for (let i = 0; i < p; i++) pen += (beta[i] ?? 0) * (sb[i] ?? 0)
    const criterion = -ev.logLik + 0.5 * pen + 0.5 * logDet - 0.5 * logS - (nullDim / 2) * Math.log(2 * Math.PI)
    return { ev, after, sb, edfCoef, criterion }
  }
  const stateOf = (
    beta: Float64Array,
    rho: readonly number[],
    iteration: number,
    converged: boolean,
  ): ExtendedState => {
    const { ev, after, sb, edfCoef, criterion } = summarise(beta, rho)
    return {
      iteration,
      beta: Array.from(beta),
      logLambda: [...rho],
      aux: [...aux],
      logLik: ev.logLik,
      penalisedLogLik: after,
      criterion,
      gradNorm: Math.max(0, maxOf(Array.from(ev.gradient, (g, i) => Math.abs(g - (sb[i] ?? 0))))),
      edf: edfCoef.reduce((x, y) => x + y, 0),
      edfCoef: Array.from(edfCoef),
      converged,
    }
  }
  return {
    ...base,
    name: `gamlss-${hyper.mode}`,
    schema,
    reason: (_s, _t, status) =>
      status === 'diverged'
        ? 'the log-likelihood is not finite'
        : `the penalised log-likelihood and the smoothing parameters stopped changing (tol ${hyper.tol})`,
    // The classical algorithms begin at the family's starting values, not at the converged joint fit of the extended iteration.
    init:
      hyper.init === 'fitted'
        ? base.init
        : () => {
            const rho = startingLogLambda(model, hyper.sp, aux).map((x) =>
              Math.min(Math.max(x, LOG_LAMBDA.lower), LOG_LAMBDA.upper),
            )
            return stateOf(Float64Array.from(model.start), rho, 0, false)
          },
    step: (s, ctx) => {
      const before = penalisedValue(model, Float64Array.from(s.beta), s.logLambda, aux)
      // One cycle of the algorithm, with the smoothing parameters of each block moved the fraction `move` of the way from where
      // they were to the ones its working model chooses (0 keeps them).
      const cycle = (move: number): { beta: Float64Array<ArrayBuffer>; rho: number[] } => {
        let beta = Float64Array.from(s.beta)
        const rho = [...s.logLambda]
        for (const { from, to } of groups) {
          const ev = likelihood.evaluate(beta, aux)
          const { sub, index } = restrict(structure, from, to)
          if (move > 0 && reml && index.length > 0) {
            const chosen = chooseRho(
              (r) => workingModel(p, from, to, beta, ev.gradient, ev.information, sub, r).value,
              index.map((r) => rho[r] ?? 0),
            )
            index.forEach((r, i) => {
              const from0 = s.logLambda[r] ?? 0
              rho[r] = from0 + move * ((chosen[i] ?? from0) - from0)
            })
          }
          const blockRho = index.map((r) => rho[r] ?? 0)
          const startValue = penalisedValue(model, beta, rho, aux)
          // The plain Newton step first, with the step-halving line search. When no length of it improves the penalised
          // log-likelihood (the information far from the optimum is a poor model of the surface: a start at the family's
          // starting values), the information is damped on its diagonal (Levenberg-Marquardt) until a step does.
          let accepted: Float64Array<ArrayBuffer> | undefined
          for (const damping of NEWTON_DAMPING) {
            const information = damping === 0 ? ev.information : damped(ev.information, p, from, to, damping)
            const { target } = workingModel(p, from, to, beta, ev.gradient, information, sub, blockRho)
            let a = 1
            for (let tries = 0; tries < (damping === 0 ? 30 : 8); tries++) {
              const next = Float64Array.from(beta)
              for (let i = 0; i < to - from; i++)
                next[from + i] = (beta[from + i] ?? 0) + a * ((target[i] ?? 0) - (beta[from + i] ?? 0))
              const value = penalisedValue(model, next, rho, aux)
              if (Number.isFinite(value) && value >= startValue - 1e-12 * (Math.abs(startValue) + 1)) {
                accepted = next
                break
              }
              a /= 2
            }
            if (accepted !== undefined) break
          }
          if (accepted !== undefined) beta = accepted
        }
        return { beta, rho }
      }
      let { beta, rho } = cycle(1)
      // The smoothing parameters a cycle chooses from a working model far from the optimum can be wild (a power that the
      // data barely inform asks for almost no penalty), and the line search only compares fits at the new parameters, so
      // the fit can fall off a cliff and not come back. The cycle is therefore held to the Laplace criterion of the whole
      // model, the objective of the Newton iteration: if it ends above where it started, the smoothing parameters move
      // half, a quarter and none of the way to the chosen ones, and the first cycle that does not raise it is taken (the
      // lowest of them when none does).
      if (reml && m > 0 && Number.isFinite(s.criterion)) {
        const limit = s.criterion + 1e-8 * (Math.abs(s.criterion) + 1)
        let best = summarise(beta, rho).criterion
        for (const move of [0.5, 0.25, 0]) {
          if (best <= limit) break
          const tried = cycle(move)
          const criterion = summarise(tried.beta, tried.rho).criterion
          if (criterion < best || Number.isNaN(best)) {
            ;({ beta, rho } = tried)
            best = criterion
          }
        }
      }
      const { after } = summarise(beta, rho)
      const dRho = rho.reduce((acc, v, r) => Math.max(acc, Math.abs(v - (s.logLambda[r] ?? 0))), 0)
      const converged =
        s.iteration > 0 &&
        Math.abs(after - before) <= hyper.tol * (Math.abs(after) + 0.1) &&
        (!reml || dRho < 0.05 || m === 0)
      const next = stateOf(beta, rho, s.iteration + 1, converged)
      ctx.log('extended/logLik', next.logLik)
      ctx.log('extended/penalisedLogLik', next.penalisedLogLik)
      ctx.log('extended/criterion', next.criterion)
      ctx.log('extended/gradNorm', next.gradNorm)
      ctx.log('extended/edf', next.edf)
      ctx.log('extended/coef', next.beta)
      if (m > 0) ctx.log('extended/logLambda', next.logLambda)
      logDeviance(ctx, next)
      return next
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ExtendedState,
  }
}

/** A fitted GAMLSS model: the extended fit and the global deviance. */
export interface GamlssFit extends ExtendedFitResult {
  /** Minus twice the log-likelihood. */
  readonly globalDeviance: number
  /** The effective degrees of freedom of each term of each parameter, labelled `parameter: term`. */
  readonly edfByTerm: Readonly<Record<string, number>>
  /** The smoothing parameters `lambda` of each penalty, labelled by parameter and term. */
  readonly smoothing: Readonly<Record<string, number[]>>
}

/**
 * Fit a GAMLSS model in the chosen mode. After the iteration the state is polished by the converged penalised fit at
 * the chosen smoothing parameters (so the coefficients are the exact penalised maximum whichever mode found the
 * smoothing parameters), and the posterior covariance and effective degrees of freedom come from the penalised
 * observed information.
 *
 * @param model - The model.
 * @param hyper - The hyperparameters.
 * @param key - The run's key.
 * @param options - `tracer`, `policy` and `parent` to record the run.
 * @returns The fit.
 * @concept distributional-regression
 * @example
 * ```ts
 * import { GAMLSS_DEFAULTS, extendedModel, fitGamlss, s } from 'omai-engine/gam'
 * import { families } from 'omai-engine/dists'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 59])
 * const y = x.map((r, i) => Math.sin(4 * (r[0] ?? 0)) + (0.2 + 0.3 * (r[0] ?? 0)) * Math.sin(i * 12.9898))
 * const model = extendedModel(x, y, families.gamlssExtended('normal'), [[s(0, { k: 6 })], [s(0, { k: 4 })]])
 * fitGamlss(model, { ...GAMLSS_DEFAULTS, mode: 'cg' }).globalDeviance < 0 // => true
 * ```
 */
export function fitGamlss(
  model: ExtendedModel,
  hyper: GamlssHyper = GAMLSS_DEFAULTS,
  key: Key = makeKey(0),
  options: TraceTarget = {},
): GamlssFit {
  const result = runAlgorithm(gamlssAlgorithm(model, hyper, key), {
    key,
    maxSteps: hyper.maxIterations,
    ...traceTarget(options),
  })
  const state = result.state
  const evaluation = evaluateExtended(model, state.logLambda, state.aux, {
    warm: Float64Array.from(state.beta),
    gradient: false,
    ...(hyper.solver === undefined ? {} : { solver: hyper.solver }),
    key,
  })
  const final: ExtendedState = {
    ...state,
    beta: Array.from(evaluation.fit.beta),
    logLik: evaluation.fit.logLik,
    penalisedLogLik: evaluation.fit.logLik - 0.5 * evaluation.fit.penalty,
    criterion: evaluation.value,
    edf: evaluation.edf,
    edfCoef: Array.from(evaluation.edfCoef),
  }
  const edfByTerm: Record<string, number> = {}
  for (const t of model.terms) {
    let a = 0
    for (let j = 0; j < t.width; j++) a += evaluation.edfCoef[t.offset + j] ?? 0
    edfByTerm[`${t.predictor}: ${t.label}`] = a
  }
  const smoothing: Record<string, number[]> = {}
  model.structure.blocks.forEach((b, r) => {
    const term = model.terms.find((t) => t.offset === b.offset)
    const label = `${term?.predictor ?? '?'}: ${term?.label ?? b.offset}`
    const list = smoothing[label] ?? []
    list.push(Math.exp(evaluation.logLambda[r] ?? 0))
    smoothing[label] = list
  })
  return {
    state: final,
    converged: state.converged,
    evaluation,
    covariance: evaluation.covariance,
    edfTerms: model.terms.map((t) => edfByTerm[`${t.predictor}: ${t.label}`] ?? 0),
    eta: predictorsAt(model, Float64Array.from(final.beta)),
    globalDeviance: -2 * final.logLik,
    edfByTerm,
    smoothing,
  }
}

/**
 * The (randomised) quantile residuals of a fitted distributional model, `Phi^-1(F(y_i))` with the fitted distribution
 * of each observation: normal if the model is right. For a discrete response `F(y_i)` is replaced by a uniform draw on
 * `[F(y_i - 1), F(y_i)]` (Dunn and Smyth), from the key.
 *
 * @param model - The model (its family must carry a `distribution`).
 * @param fit - The fit.
 * @param y - The response `[n]`.
 * @param key - The key for the randomisation.
 * @returns The residuals `[n]`.
 * @throws OmaiError `value` if the family has no distribution.
 * @concept distributional-regression
 * @example
 * ```ts
 * import { GAMLSS_DEFAULTS, extendedModel, fitGamlss, quantileResiduals, s } from 'omai-engine/gam'
 * import { families } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 59])
 * const y = x.map((r, i) => Math.sin(4 * (r[0] ?? 0)) + 0.3 * Math.sin(i * 12.9898))
 * const model = extendedModel(x, y, families.gamlssExtended('normal'), [[s(0, { k: 6 })], []])
 * quantileResiduals(model, fitGamlss(model), y, key(0)).length // => 60
 * ```
 */
export function quantileResiduals(
  model: ExtendedModel,
  fit: ExtendedFitResult,
  y: TensorLike,
  key: Key,
  options: { readonly discrete?: boolean } = {},
): Float64Array {
  const yFlat = toVector(y, 'quantileResiduals')
  const family = model.family
  if (family?.distribution === undefined)
    throw new OmaiError('value', 'quantileResiduals: the family has no distribution')
  const n = yFlat.length
  const dist = family.distribution(fit.eta, fit.state.aux)
  const yv = fromStorage(Float64Array.from(yFlat), [n], 'float64')
  const upper = Array.from(toFlat(dist.cdf(yv)))
  let u = upper
  if (options.discrete === true) {
    const lower = Array.from(
      toFlat(
        dist.cdf(
          fromStorage(
            Float64Array.from(yFlat, (v) => v - 1),
            [n],
            'float64',
          ),
        ),
      ),
    )
    const r = Array.from(toFlat(uniform(key, [n])))
    u = upper.map((hi, i) => (lower[i] ?? 0) + (r[i] ?? 0.5) * (hi - (lower[i] ?? 0)))
  }
  return Float64Array.from(u, (v) => item(ndtri(Math.min(Math.max(v, 1e-12), 1 - 1e-12))))
}

/** The data of a worm plot: the deviations of the ordered residuals from the normal quantiles, with the band. */
export interface WormPlot {
  /** The theoretical normal quantiles `[n]`, increasing. */
  readonly quantile: Float64Array
  /** The ordered residual minus its theoretical quantile `[n]`. */
  readonly deviation: Float64Array
  /** The half-width of the approximate 95% band at each quantile. */
  readonly band: Float64Array
}

/**
 * The data of a worm plot (van Buuren and Fredriks): the detrended normal QQ plot of the quantile residuals, with
 * the approximate 95% pointwise band `1.96 sqrt(p (1 - p) / n) / phi(z)`. A model that fits has its worm inside the
 * band; a level offset says the mean is off, a slope the variance, a U shape skewness, an S shape kurtosis.
 *
 * @param residuals - Quantile residuals.
 * @returns The worm.
 * @concept distributional-regression
 * @example
 * ```ts
 * import { wormPlot } from 'omai-engine/gam'
 * wormPlot([0.5, -1, 0.2, 1.1, -0.3]).quantile.length // => 5
 * ```
 */
export function wormPlot(residuals: TensorLike): WormPlot {
  const residualsFlat = toVector(residuals, 'wormPlot')
  const n = residualsFlat.length
  const sorted = Float64Array.from(residualsFlat).sort()
  const quantile = new Float64Array(n)
  const deviation = new Float64Array(n)
  const band = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const p = (i + 0.5) / n
    const z = item(ndtri(p))
    quantile[i] = z
    deviation[i] = (sorted[i] ?? 0) - z
    band[i] = (1.96 * Math.sqrt((p * (1 - p)) / n)) / (Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI))
  }
  return { quantile, deviation, band }
}

/**
 * The generalised Akaike information criterion of a fitted GAMLSS model: the global deviance plus `k` times the
 * effective degrees of freedom of all parameters (`k = 2` is AIC, `k = log n` is BIC; Rigby and Stasinopoulos use it to
 * choose between distributions, terms and smoothness). Smaller is better.
 *
 * @param fit - A fit from {@link fitGamlss}.
 * @param k - The penalty per degree of freedom (default 2).
 * @returns `globalDeviance + k edf`.
 * @concept distributional-regression
 * @index function GAIC of a fitted GAMLSS: global deviance plus k times the effective degrees of freedom.
 * @example
 * ```ts
 * import { GAMLSS_DEFAULTS, extendedModel, fitGamlss, gaic, s } from 'omai-engine/gam'
 * import { families } from 'omai-engine/dists'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 59])
 * const y = x.map((r, i) => Math.sin(4 * (r[0] ?? 0)) + 0.3 * Math.sin(i * 12.9898))
 * const fit = fitGamlss(extendedModel(x, y, families.gamlssExtended('normal'), [[s(0, { k: 6 })], []]), GAMLSS_DEFAULTS)
 * gaic(fit, 2) - fit.globalDeviance - 2 * fit.state.edf // => 0
 * ```
 */
export function gaic(fit: GamlssFit, k = 2): number {
  return fit.globalDeviance + k * fit.state.edf
}

/**
 * The fitted centile curves of a GAMLSS model: the quantile of the fitted distribution at each of the `levels`, for every
 * row of `x` (the parameters at `x` from the model's linear predictors, then the family's quantile function). For the
 * Box-Cox Cole-Green family these are the LMS centile curves of a growth chart.
 *
 * @param model - The model (its family must carry a `distribution`).
 * @param fit - The fit.
 * @param x - Covariates `[m, d]`.
 * @param levels - Probabilities in (0, 1), e.g. `[0.03, 0.5, 0.97]`.
 * @returns The centiles `[m, L]`, one column per level.
 * @throws OmaiError `value` if the family has no distribution.
 * @concept distributional-regression
 * @index function Fitted centile curves of a GAMLSS model at new covariates.
 * @example
 * ```ts
 * import { GAMLSS_DEFAULTS, centiles, extendedModel, fitGamlss, s } from 'omai-engine/gam'
 * import { families } from 'omai-engine/dists'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 59])
 * const y = x.map((r, i) => Math.sin(4 * (r[0] ?? 0)) + 0.3 * Math.sin(i * 12.9898))
 * const model = extendedModel(x, y, families.gamlssExtended('normal'), [[s(0, { k: 6 })], []])
 * centiles(model, fitGamlss(model, GAMLSS_DEFAULTS), [[0.2], [0.8]], [0.1, 0.5, 0.9]).shape // => [2, 3]
 * ```
 */
export function centiles(model: ExtendedModel, fit: ExtendedFitResult, x: TensorLike, levels: TensorLike): Tensor {
  const family = model.family
  if (family?.distribution === undefined) throw new OmaiError('value', 'centiles: the family has no distribution')
  const grid = asTensor(x)
  const m = grid.shape[0] ?? 0
  const dist = family.distribution(predictExtended(model, fit, grid).eta, fit.state.aux)
  const p = Array.from(toFlat(asTensor(levels)))
  for (const level of p)
    if (!(level > 0 && level < 1)) throw new OmaiError('value', `centiles: level ${level} is not in (0, 1)`)
  return stack(
    p.map((level) => dist.ppf(full([m], level))),
    1,
  ) as Tensor
}
