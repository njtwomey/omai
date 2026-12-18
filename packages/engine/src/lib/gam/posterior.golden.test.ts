import { learnGolden, num, str } from '../../testing/learn.ts'
import { binomial, gaussian, poisson } from '../dists/families/index.ts'
import { foldIn, type Key, key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { toFlat } from '../tensor/index.ts'
import { fitContext } from './inference.ts'
import { fitGam, GAM_DEFAULTS, type GamHyper, type GamProblem } from './pirls.ts'
import { gamPosteriorTarget, posteriorSampler } from './posterior.ts'

const FAMILIES = { gaussian: gaussian(), poisson: poisson(), binomial: binomial() } as const

// The chain of posteriorSampler, driven step by step, against the exact coefficient posterior: the normal distribution
// of the Gaussian model, and moments by numerical integration for the Poisson and binomial models with two coefficients.
function chain(inputs: readonly Tensor[], p: Readonly<Record<string, unknown>>): { draws: number[][]; dim: number } {
  const [design, penalty, y] = inputs as [Tensor, Tensor, Tensor]
  const [n = 0, cols = 0] = design.shape
  const k = penalty.shape[0] ?? 0
  const family = FAMILIES[str(p, 'family') as keyof typeof FAMILIES]
  const hyper: GamHyper = { ...GAM_DEFAULTS, family, method: 'fixed', sp: [1], scale: num(p, 'scale'), tol: 1e-12 }
  const problem: GamProblem = {
    design: { n, p: cols, nFeatures: 1, X: Float64Array.from(toFlat(design)), terms: [], nPenalties: 1 },
    structure: {
      p: cols,
      blocks: [{ offset: cols - k, size: k, term: 0, matrix: Float64Array.from(toFlat(penalty)) }],
      terms: [],
    },
    y: Float64Array.from(toFlat(y)),
    prior: new Float64Array(n).fill(1),
    family,
    link: family.defaultLink,
    knownScale: num(p, 'scale'),
  }
  const { state } = fitGam(problem, hyper)
  const target = gamPosteriorTarget(problem, state)
  const method = str(p, 'method') as 'hmc' | 'metropolis'
  const algorithm = posteriorSampler(target, state.beta, { covariance: fitContext(problem, state).vp, method })
  const root: Key = key(7)
  let s = algorithm.init({} as never)
  const warmup = 300
  const total = warmup + num(p, 'draws')
  const draws: number[][] = []
  for (let i = 0; i < total; i++) {
    s = algorithm.step(s, { key: foldIn(root, i), log: () => {} } as never)
    if (i >= warmup) draws.push(Array.from(s.state.position))
  }
  return { draws, dim: cols }
}

const moments = (draws: readonly number[][], dim: number): { mean: number[]; sd: number[]; corr: number } => {
  const m = draws.length
  const mean = Array.from({ length: dim }, (_, j) => draws.reduce((a, d) => a + (d[j] ?? 0), 0) / m)
  const sd = mean.map((mu, j) => Math.sqrt(draws.reduce((a, d) => a + ((d[j] ?? 0) - mu) ** 2, 0) / (m - 1)))
  const cov01 = draws.reduce((a, d) => a + ((d[0] ?? 0) - (mean[0] ?? 0)) * ((d[1] ?? 0) - (mean[1] ?? 0)), 0) / (m - 1)
  return { mean, sd, corr: cov01 / ((sd[0] ?? 1) * (sd[1] ?? 1)) }
}

// A model and a method have one chain; its mean, spread and correlation are each a case of the fixture.
const done = new Map<string, ReturnType<typeof moments>>()

learnGolden('posteriorSampler against the exact coefficient posterior', 'gam/posterior', {
  posterior: (inputs, p) => {
    const id = `${str(p, 'family')}/${str(p, 'method')}`
    if (!done.has(id)) {
      const { draws, dim } = chain(inputs, p)
      done.set(id, moments(draws, dim))
    }
    const got = done.get(id) as ReturnType<typeof moments>
    return { mean: got.mean, sd: got.sd, corr: [got.corr] }
  },
})
