/**
 * The penalised fits of the performance iteration and of the outer iteration against what a penalised likelihood fit must satisfy,
 * on eight small models (Gaussian, binomial and Poisson, one and two penalties per term, REML and GCV). At the end of a fit the
 * coefficients are a stationary point of the penalised log likelihood at the smoothing parameters it reports, X'(y - mu) = S_lambda
 * beta (the three families have canonical links), with S_lambda = sum_r exp(log lambda_r) S_r; the effective degrees of freedom are the
 * trace of (X'WX + S_lambda)^(-1) X'WX at the weights of the fit, those of the terms plus the intercept's one; the Gaussian deviance
 * is the residual sum of squares and its scale the deviance over n - edf; the penalised deviance is the deviance plus
 * beta' S_lambda beta. The outer iteration's criterion falls at every step, and the two iterations meet on a Gaussian model. The
 * golden tests hold the fits to mgcv.
 */

import { describe, expect, it } from 'vitest'
import { binomial, poisson } from '../dists/families/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import { reshape, tensor, toFlat } from '../tensor/index.ts'
import { iterate } from '../trace/index.ts'
import {
  fitGam,
  fitGamOuter,
  GAM_DEFAULTS,
  type GamHyper,
  type GamProblem,
  type GamState,
  gamAlgorithm,
  gamOuterAlgorithm,
  gamProblem,
  gram,
  s,
  selectLogLambda,
  te,
} from './index.ts'

const at = <T>(xs: ArrayLike<T>, i: number): T => xs[i] as T
const frac = (v: number): number => v - Math.floor(v)
/** A deterministic pseudo-random number in [0, 1) for row i and column j. */
const u = (i: number, j: number): number => frac(Math.sin(i * 12.9898 + j * 78.233 + 1.7) * 43758.5453)

type Kind = 'gauss' | 'logit' | 'pois'

function sample(n: number, kind: Kind): { x: number[][]; y: number[] } {
  const x = Array.from({ length: n }, (_, i) => [u(i, 0), u(i, 1)])
  const y = x.map((r, i) => {
    const f = Math.sin(2 * Math.PI * (r[0] ?? 0)) + 3 * ((r[1] ?? 0) - 0.5) ** 2
    if (kind === 'gauss') return f + 0.4 * (u(i, 9) - 0.5)
    if (kind === 'pois') return Math.floor(Math.exp(0.5 * f) * 2 * u(i, 8))
    return u(i, 9) < 1 / (1 + Math.exp(-1.5 * f)) ? 1 : 0
  })
  return { x, y }
}

const two = [s(0, { k: 8 }), s(1, { k: 8 })]
const tensorProduct = [te([0, 1], { k: [5, 5] })]

interface Fit {
  readonly problem: GamProblem
  readonly state: GamState
  readonly criteria: number[]
  readonly kind: Kind
  readonly n: number
}

function run(n: number, kind: Kind, terms: GamHyper['terms'], extra: Partial<GamHyper> = {}, outer = false): Fit {
  const { x, y } = sample(n, kind)
  const family = kind === 'logit' ? binomial() : kind === 'pois' ? poisson() : GAM_DEFAULTS.family
  const hyper: GamHyper = {
    ...GAM_DEFAULTS,
    family,
    terms,
    ...(outer ? { iteration: 'outer' as const } : {}),
    ...extra,
  }
  const problem = gamProblem(x, y, hyper)
  const algorithm = outer ? gamOuterAlgorithm(problem, hyper) : gamAlgorithm(problem, hyper)
  // The first state is the start; every later one is the state after a step.
  const states = Array.from(iterate(algorithm, { maxSteps: hyper.maxIterations }), (item) => item.state)
  return {
    problem,
    state: states.at(-1) as GamState,
    criteria: states.slice(1).map((state) => state.criterion),
    kind,
    n,
  }
}

/** The penalty sum_r exp(log lambda_r) S_r as a p x p matrix. */
function penaltyOf(problem: GamProblem, logLambda: readonly number[]): number[] {
  const p = problem.design.p
  const S = Array.from({ length: p * p }, () => 0)
  for (const [r, block] of problem.structure.blocks.entries())
    for (let a = 0; a < block.size; a++)
      for (let b = 0; b < block.size; b++)
        S[(block.offset + a) * p + block.offset + b] =
          at(S, (block.offset + a) * p + block.offset + b) +
          Math.exp(at(logLambda, r)) * at(block.matrix, a * block.size + b)
  return S
}

/** The mean and the weight (the variance function, for the canonical link) of each observation at the linear predictor. */
function meanAndWeight(kind: Kind, eta: number): { mu: number; w: number } {
  if (kind === 'gauss') return { mu: eta, w: 1 }
  if (kind === 'logit') {
    const mu = 1 / (1 + Math.exp(-eta))
    return { mu, w: mu * (1 - mu) }
  }
  return { mu: Math.exp(eta), w: Math.exp(eta) }
}

/** What follows from the fit itself: the linear predictor, the stationary-point residual, the weighted Gram, and the penalty. */
function analyse(fit: Fit) {
  const { problem, state } = fit
  const { n, p, X } = problem.design
  const beta = Array.from(state.beta)
  const eta = Array.from({ length: n }, (_, i) => beta.reduce((a, b, j) => a + at(X, i * p + j) * b, 0))
  const parts = eta.map((e) => meanAndWeight(fit.kind, e))
  const y = Array.from(problem.y)
  const S = penaltyOf(problem, state.logLambda)
  const Sbeta = Array.from({ length: p }, (_, a) => beta.reduce((acc, b, j) => acc + at(S, a * p + j) * b, 0))
  const score = Array.from({ length: p }, (_, j) =>
    y.reduce((a, yi, i) => a + at(X, i * p + j) * (yi - at(parts, i).mu), 0),
  )
  const xtwx = Array.from({ length: p * p }, (_, k) => {
    const a = Math.floor(k / p)
    const b = k % p
    return parts.reduce((acc, part, i) => acc + at(X, i * p + a) * at(X, i * p + b) * part.w, 0)
  })
  return { n, p, beta, eta, parts, y, S, Sbeta, score, xtwx }
}

describe.each([
  ['Gaussian with two smooths, REML', () => run(200, 'gauss', two), 1e-7],
  ['Gaussian with two smooths, GCV', () => run(200, 'gauss', two, { method: 'gcv' }), 1e-7],
  ['a tensor-product smooth with two penalties', () => run(200, 'gauss', tensorProduct), 1e-7],
  ['binomial with two smooths', () => run(300, 'logit', two), 1e-4],
  ['Poisson with two smooths', () => run(200, 'pois', two), 1e-4],
  ['outer iteration: Gaussian with two smooths', () => run(200, 'gauss', two, {}, true), 1e-6],
  ['outer iteration: Poisson with two smooths', () => run(200, 'pois', two, {}, true), 1e-4],
  ['outer iteration: a tensor-product smooth', () => run(200, 'gauss', tensorProduct, {}, true), 1e-6],
] as const)('%s', (_name, build, tolerance) => {
  const fit = build()
  const a = analyse(fit)

  it('the coefficients are a stationary point of the penalised likelihood at the smoothing parameters it reports', () => {
    const size = Math.max(...a.score.map(Math.abs), ...a.Sbeta.map(Math.abs))
    for (let j = 0; j < a.p; j++)
      expect(Math.abs(at(a.score, j) - at(a.Sbeta, j)), `coefficient ${j}`).toBeLessThanOrEqual(
        tolerance * Math.max(1, size),
      )
  })

  it('the deviances, the scale and the effective degrees of freedom are those of the definition', () => {
    const { state } = fit
    if (fit.kind === 'gauss') {
      const rss = a.y.reduce((acc, yi, i) => acc + (yi - at(a.eta, i)) ** 2, 0)
      expect(Math.abs(state.deviance - rss)).toBeLessThanOrEqual(1e-8 * rss)
    }
    const quadratic = a.beta.reduce((acc, b, j) => acc + b * at(a.Sbeta, j), 0)
    expect(Math.abs(state.penalisedDeviance - state.deviance - quadratic)).toBeLessThanOrEqual(
      tolerance * Math.max(1, state.deviance),
    )
    // The trace of the influence matrix (X'WX + S)^(-1) X'WX at the weights of the fit.
    const system = a.xtwx.map((v, k) => v + at(a.S, k))
    const inverse = Array.from(toFlat(inv(reshape(tensor(system), [a.p, a.p]))))
    let trace = 0
    for (let r = 0; r < a.p; r++)
      for (let c = 0; c < a.p; c++) trace += at(inverse, r * a.p + c) * at(a.xtwx, c * a.p + r)
    expect(Math.abs(state.edf - trace)).toBeLessThanOrEqual(Math.max(tolerance, 1e-6) * trace * 10)
    expect(Math.abs(state.edf - 1 - state.edfTerms.reduce((acc, v) => acc + v, 0))).toBeLessThan(1e-9)
    if (fit.kind === 'gauss')
      expect(Math.abs(state.scale - state.deviance / (a.n - state.edf))).toBeLessThanOrEqual(1e-9 * state.scale)
    else expect(state.scale).toBe(1)
  })
})

describe('the outer iteration', () => {
  it.each([
    ['Gaussian', () => run(200, 'gauss', two, {}, true)],
    ['Poisson', () => run(200, 'pois', two, {}, true)],
    ['tensor product', () => run(200, 'gauss', tensorProduct, {}, true)],
  ] as const)('%s: the criterion falls at every step', (_name, build) => {
    const { criteria } = build()
    expect(criteria.length).toBeGreaterThan(1)
    for (let i = 1; i < criteria.length; i++)
      expect(at(criteria, i), `step ${i + 1}`).toBeLessThanOrEqual(
        at(criteria, i - 1) + 1e-8 * Math.max(1, Math.abs(at(criteria, i - 1))),
      )
  })

  it('and the performance iteration reach the same smoothing parameters and effective degrees of freedom on a Gaussian model', () => {
    const inner = run(200, 'gauss', two).state
    const outer = run(200, 'gauss', two, {}, true).state
    for (const [i, v] of inner.logLambda.entries()) expect(Math.abs(v - at(outer.logLambda, i))).toBeLessThan(1e-3)
    expect(Math.abs(inner.edf - outer.edf)).toBeLessThan(1e-3)
  })
})

describe('the fit helpers return the state the algorithms end in', () => {
  it('fitGam and fitGamOuter end where the stepped algorithms do', () => {
    const { x, y } = sample(120, 'gauss')
    const hyper: GamHyper = { ...GAM_DEFAULTS, terms: two }
    const problem = gamProblem(x, y, hyper)
    const direct = fitGam(problem, hyper).state
    const stepped = run(120, 'gauss', two).state
    expect(direct.logLambda).toEqual(stepped.logLambda)
    expect(direct.beta).toEqual(stepped.beta)
    const outerHyper = { ...hyper, iteration: 'outer' as const }
    const outerDirect = fitGamOuter(gamProblem(x, y, outerHyper), outerHyper).state
    const outerStepped = run(120, 'gauss', two, {}, true).state
    expect(outerDirect.logLambda).toEqual(outerStepped.logLambda)
    expect(outerDirect.beta).toEqual(outerStepped.beta)
  })
})

describe('the smoothing parameters chosen on a fixed Gram', () => {
  const { x, y } = sample(80, 'gauss')
  const hyper: GamHyper = { ...GAM_DEFAULTS, terms: two }
  const problem = gamProblem(x, y, hyper)
  const g = gram(problem.design.X, 80, problem.design.p, new Float64Array(80).fill(1), Float64Array.from(y))

  for (const method of ['reml', 'gcv'] as const) {
    it(`selectLogLambda by ${method} reaches the same minimum of the criterion from other starting points`, () => {
      const chosen = selectLogLambda(g, problem.structure, [0, 0], method)
      for (const start of [
        [-4, -4],
        [2, -6],
      ]) {
        const other = selectLogLambda(g, problem.structure, start, method)
        expect(Math.abs(other.value - chosen.value), `${method} from ${start}`).toBeLessThanOrEqual(
          1e-5 * Math.max(1, Math.abs(chosen.value)),
        )
      }
      expect(chosen.evaluations).toBeGreaterThan(0)
    })
  }
})
