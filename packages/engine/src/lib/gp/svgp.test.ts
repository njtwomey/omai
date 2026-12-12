// The variational Gaussian process against its references: the exact GP (the bound at the optimal q is the exact log
// marginal likelihood when Z = X, and the predictions are the exact ones), the sparse VFE bound (a lower bound that
// tightens with the inducing points), the minibatch estimate (unbiased), the Bernoulli posterior (EP, Laplace and a long
// NUTS run) and the gradients of the bound in every parameter by finite differences.
import { describe, expect, it } from 'vitest'
import { gradCheck } from '../autodiff/index.ts'
import { rbfKernel, scaleKernel, sumKernel, theta as thetaOf, whiteNoiseKernel, withTheta } from '../kernels/index.ts'
import { gaussHermite } from '../numerics/quadrature/index.ts'
import { logNdtr } from '../numerics/special/index.ts'
import { foldIn, key, normal, subsample, uniform } from '../random/index.ts'
import { nuts, target } from '../sampling/index.ts'
import {
  add,
  concat,
  linspace,
  matmul,
  mean,
  mul,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { metricSeries, runAlgorithm, stateFromJson, stateToJson, tensorSeries } from '../trace/index.ts'
import {
  expectedLogLik,
  gpClassifier,
  gpRegression,
  logMarginalLikelihood,
  observationMoments,
  type SvgpLikelihood,
  type SvgpProblem,
  sparseBound,
  sqrtVariational,
  svgp,
  svgpAlgorithm,
  svgpElbo,
  svgpInducingFactor,
  svgpLikelihoodConfig,
  svgpLikelihoods,
  svgpMarginals,
  svgpOptimalQ,
  svgpQuadrature,
  svgpTerms,
} from './index.ts'

const kernel = scaleKernel(rbfKernel({ lengthScale: 0.8 }), 1.5)
const x = [[-2], [-1.2], [-0.5], [0.1], [0.9], [1.7], [2.4]]
const y = [-0.8, -0.5, 0.2, 0.6, 0.3, -0.4, -0.9]
const noise = 0.09
const xs = [[-1], [0], [1.2], [3]]
const gaussian = svgpLikelihoods.make({ kind: 'gaussian', noise })

/** The largest absolute difference between two arrays. */
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>): number =>
  Math.max(...Array.from(a, (v, i) => Math.abs(v - (b[i] as number))))

/** n points on [-3, 3] from a key with a smooth target and a little noise. */
function regressionData(n: number, seed: number): { readonly x: Value; readonly y: Value } {
  const k = key(seed)
  const inputs = uniform(foldIn(k, 0), [n, 1], { low: -3, high: 3 })
  return { x: inputs, y: add(sin(reshape(inputs, [n])), mul(normal(foldIn(k, 1), [n]), 0.15)) }
}

const problemOf = (
  likelihood: SvgpLikelihood,
  z: Value,
  whiten: boolean,
  options: { readonly jitter?: number; readonly kernel?: typeof kernel } = {},
): SvgpProblem => ({
  kernel: options.kernel ?? kernel,
  likelihood,
  likelihoodParams: likelihood.initial(),
  z,
  whiten,
  jitter: options.jitter ?? 1e-6,
  rule: svgpQuadrature(20),
})

describe('the bound at the closed-form optimum (a)', () => {
  const exact = logMarginalLikelihood(kernel, x, y, { alpha: noise }).value

  for (const whiten of [true, false]) {
    it(`is the exact log marginal likelihood when Z = X (${whiten ? 'whitened' : 'plain'}), to 1e-8`, () => {
      const q = svgpOptimalQ(kernel, x, y, x, noise, { whiten, jitter: 1e-10 })
      const r = svgpElbo({
        kernel,
        likelihood: gaussian,
        x,
        y,
        z: x,
        mean: q.mean,
        covariance: q.covariance,
        whiten,
        jitter: 1e-10,
      })
      expect(Math.abs(r.elbo - exact)).toBeLessThan(1e-8)
    })

    it(`gives the exact GP's predictive mean and variance there (${whiten ? 'whitened' : 'plain'}), to 1e-6`, () => {
      const q = svgpOptimalQ(kernel, x, y, x, noise, { whiten, jitter: 1e-10 })
      const marginals = svgpMarginals(problemOf(gaussian, tensor(x), whiten, { jitter: 1e-10 }), q, xs)
      const reference = gpRegression.with({ kernel, alpha: noise, optimise: false }).fit({ x, y }, { explain: false })
      const { mean: m, std } = reference.predictWithStd(xs)
      expect(maxDiff(toFlat(marginals.mean), toFlat(m))).toBeLessThan(1e-6)
      expect(maxDiff(toFlat(sqrt(marginals.variance)), toFlat(std))).toBeLessThan(1e-6)
    })
  }

  it('is reached by one natural-gradient step of rate one on all the data, plain or whitened', () => {
    const reference = gpRegression.with({ kernel, alpha: noise, optimise: false }).fit({ x, y }, { explain: false })
    for (const whiten of [true, false]) {
      const fitted = svgp
        .with({
          kernel,
          jitter: 1e-10,
          likelihood: svgpLikelihoodConfig({ kind: 'gaussian', noise }),
          inducing: x,
          whiten,
          batch: 0,
          natural: true,
          naturalRate: 1,
          optimiseKernel: false,
          optimiseInducing: false,
          optimiseLikelihood: false,
          maxIter: 3,
        })
        .fit({ x, y }, { explain: false })
      expect(maxDiff(toFlat(fitted.predict(xs)), toFlat(reference.predict(xs)))).toBeLessThan(1e-6)
      expect(Math.abs(fitted.params.elbo - exact)).toBeLessThan(1e-6)
    }
  })

  it('is reached by Adam in a few hundred steps (the mean and standard deviation to 1e-4)', () => {
    const reference = gpRegression.with({ kernel, alpha: noise, optimise: false }).fit({ x, y }, { explain: false })
    const fitted = svgp
      .with({
        kernel,
        jitter: 1e-10,
        likelihood: svgpLikelihoodConfig({ kind: 'gaussian', noise }),
        inducing: x,
        batch: 0,
        learningRate: 0.05,
        optimiseKernel: false,
        optimiseInducing: false,
        optimiseLikelihood: false,
        maxIter: 600,
      })
      .fit({ x, y }, { explain: false })
    expect(maxDiff(toFlat(fitted.predict(xs)), toFlat(reference.predict(xs)))).toBeLessThan(1e-4)
    expect(maxDiff(toFlat(fitted.predictWithStd(xs).std), toFlat(reference.predictWithStd(xs).std))).toBeLessThan(1e-4)
    expect(Math.abs(fitted.params.elbo - exact)).toBeLessThan(1e-5)
  })

  it('also learns the noise and the kernel: the bound passes that of the starting hyperparameters and stays below the exact optimum', () => {
    const data = regressionData(40, 3)
    const start = svgp
      .with({
        kernel: scaleKernel(rbfKernel({ lengthScale: 2 }), 1),
        inducing: 8,
        batch: 0,
        learningRate: 0.05,
        maxIter: 1,
      })
      .fit(data, { explain: false, key: key(1) })
    const fitted = svgp
      .with({
        kernel: scaleKernel(rbfKernel({ lengthScale: 2 }), 1),
        inducing: 8,
        batch: 0,
        learningRate: 0.05,
        maxIter: 400,
      })
      .fit(data, { explain: false, key: key(1) })
    const optimum = gpRegression
      .with({ kernel: sumKernel(scaleKernel(rbfKernel({ lengthScale: 2 }), 1), whiteNoiseKernel({ noiseLevel: 0.1 })) })
      .fit(data, { explain: false })
    expect(fitted.params.elbo).toBeGreaterThan(start.params.elbo + 5)
    expect(fitted.params.elbo).toBeLessThan(optimum.params.logMarginalLikelihood + 1e-6)
  })
})

describe('a lower bound that tightens (b)', () => {
  const data = regressionData(32, 11)
  const rows = toArray(data.x) as number[][]
  const targets = Array.from(toFlat(data.y))
  const exact = logMarginalLikelihood(kernel, rows, targets, { alpha: noise }).value
  const bound = (z: Value, whiten = true): number => {
    const q = svgpOptimalQ(kernel, data.x, data.y, z, noise, { whiten, jitter: 1e-8 })
    return svgpElbo({
      kernel,
      likelihood: gaussian,
      x: data.x,
      y: data.y,
      z,
      mean: q.mean,
      covariance: q.covariance,
      whiten,
      jitter: 1e-8,
    }).elbo
  }

  it('agrees with the sparse VFE bound at its optimum for any inducing inputs', () => {
    const z = uniform(key(5), [6, 1], { low: -3, high: 3 })
    expect(Math.abs(bound(z) - sparseBound('vfe', kernel, data.x, data.y, z, noise, 1e-8))).toBeLessThan(1e-8)
  })

  it('is below the exact log marginal likelihood for random inducing inputs, plain and whitened', () => {
    for (let seed = 0; seed < 5; seed++) {
      const z = uniform(key(100 + seed), [4 + seed, 1], { low: -3, high: 3 })
      expect(bound(z, true)).toBeLessThan(exact)
      expect(bound(z, false)).toBeLessThan(exact)
    }
  })

  it('rises with the number of inducing points (the first M of the random inputs, so the sets are nested) and reaches the exact value at M = N', () => {
    const sizes = [2, 4, 8, 16, 32]
    const values = sizes.map((m) => bound(sliceAxis(data.x, 0, 0, m)))
    for (let i = 1; i < values.length; i++) expect(values[i] as number).toBeGreaterThan(values[i - 1] as number)
    expect(Math.abs((values[values.length - 1] as number) - exact)).toBeLessThan(1e-4)
    expect(exact - (values[0] as number)).toBeGreaterThan(1)
  })

  it('stays below the exact value after a stochastic fit with few inducing points', () => {
    const fitted = svgp
      .with({
        kernel,
        likelihood: svgpLikelihoodConfig({ kind: 'gaussian', noise }),
        inducing: 5,
        batch: 16,
        learningRate: 0.05,
        maxIter: 150,
        optimiseKernel: false,
        optimiseLikelihood: false,
      })
      .fit({ x: rows, y: targets }, { explain: false, key: key(7) })
    expect(fitted.params.elbo).toBeLessThan(exact)
    expect(fitted.params.elbo).toBeGreaterThan(exact - 30)
  })
})

describe('minibatching (c)', () => {
  const z = tensor([[-1.5], [0], [1.5], [3]])
  const m = tensor([0.2, -0.3, 0.5, 0.1])
  const factor = tensor([
    [0.9, 0, 0, 0],
    [0.1, 0.8, 0, 0],
    [-0.2, 0.1, 1.1, 0],
    [0.05, 0.05, 0.1, 0.7],
  ])
  const labels = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1]
  const inputs = reshape(linspace(-3, 3, 12), [12, 1])
  const labelTensor = tensor(labels)
  const logit = svgpLikelihoods.make({ kind: 'bernoulli', link: 'logit' })
  const problem = problemOf(logit, z, true)
  const q = sqrtVariational(m, factor)
  const full = toFlat(svgpTerms(problem, q, inputs, labelTensor).elbo)[0] as number
  const batchBound = (indices: Value, scale: number): number =>
    toFlat(svgpTerms(problem, q, take(inputs, indices), take(labelTensor, indices), scale).elbo)[0] as number

  it('has a bound on all the points that is the sum over chunks of the points (to 1e-12)', () => {
    const halves = [tensor([0, 1, 2, 3, 4, 5]), tensor([6, 7, 8, 9, 10, 11])]
    const ell = halves.map(
      (i) => toFlat(svgpTerms(problem, q, take(inputs, i), take(labelTensor, i)).expectedLogLik)[0] as number,
    )
    const kl = toFlat(svgpTerms(problem, q, inputs, labelTensor).kl)[0] as number
    expect(Math.abs((ell[0] as number) + (ell[1] as number) - kl - full)).toBeLessThan(1e-12)
  })

  it('has the minibatch bound as an unbiased estimator: the mean over every batch of two of six points is the full bound (1e-12)', () => {
    const six = reshape(linspace(-3, 2, 6), [6, 1])
    const sixLabels = tensor([0, 1, 1, 0, 1, 0])
    const whole = toFlat(svgpTerms(problem, q, six, sixLabels).elbo)[0] as number
    let total = 0
    let count = 0
    for (let i = 0; i < 6; i++)
      for (let j = i + 1; j < 6; j++) {
        const idx = tensor([i, j])
        total += toFlat(svgpTerms(problem, q, take(six, idx), take(sixLabels, idx), 3).elbo)[0] as number
        count++
      }
    expect(count).toBe(15)
    expect(Math.abs(total / count - whole)).toBeLessThan(1e-12)
  })

  it('has the mean of many random batches within four standard errors of the full bound', () => {
    const draws = 1500
    let sum1 = 0
    let sum2 = 0
    for (let i = 0; i < draws; i++) {
      const v = batchBound(subsample(foldIn(key(21), i), 12, 3), 4)
      sum1 += v
      sum2 += v * v
    }
    const mu = sum1 / draws
    const sd = Math.sqrt((sum2 - draws * mu * mu) / (draws - 1))
    expect(Math.abs(mu - full)).toBeLessThan((4 * sd) / Math.sqrt(draws))
    // The estimator is noisy: a single batch is far from the full bound, the average is not.
    expect(sd).toBeGreaterThan(0.1)
  })
})

describe('a Bernoulli likelihood (d)', () => {
  const bk = scaleKernel(rbfKernel({ lengthScale: 1.2 }), 4)
  const bx = toFlat(linspace(-3, 3, 14)).map((v) => [v])
  const by = [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1]
  const base = {
    kernel: bk,
    likelihood: svgpLikelihoodConfig({ kind: 'bernoulli', link: 'probit' }),
    inducing: bx,
    batch: 0,
    optimiseKernel: false,
    optimiseInducing: false,
  }
  const natural = svgp
    .with({ ...base, natural: true, naturalRate: 0.5, maxIter: 80 })
    .fit({ x: bx, y: by }, { explain: false })
  const latent = natural.latent(bx)

  it('agrees with expectation propagation on the latent mean and spread to 0.03 (probit)', () => {
    const ep = gpClassifier
      .with({ kernel: bk, method: 'ep', likelihood: 'probit', optimise: false, tol: 1e-10 })
      .fit({ x: bx, y: by }, { explain: false })
    const reference = ep.latent(bx)
    expect(maxDiff(toFlat(latent.mean), toFlat(reference.mean))).toBeLessThan(0.03)
    expect(maxDiff(toFlat(sqrt(latent.variance)), toFlat(sqrt(reference.variance)))).toBeLessThan(0.03)
  })

  it('has the Laplace mode further from its mean than EP is, and every method on the same side of zero', () => {
    const laplace = gpClassifier
      .with({ kernel: bk, method: 'laplace', likelihood: 'probit', optimise: false, tol: 1e-10 })
      .fit({ x: bx, y: by }, { explain: false })
    const l = toFlat(laplace.latent(bx).mean)
    const v = toFlat(latent.mean)
    expect(maxDiff(v, l)).toBeLessThan(0.45)
    expect(v.every((value, i) => Math.sign(value) === Math.sign(l[i] as number))).toBe(true)
  })

  it('is reached by Adam as by natural gradients: same bound, same mean (to 1e-3)', () => {
    const adam = svgp
      .with({ ...base, natural: false, learningRate: 0.05, maxIter: 1500 })
      .fit({ x: bx, y: by }, { explain: false })
    expect(maxDiff(toFlat(adam.latent(bx).mean), toFlat(latent.mean))).toBeLessThan(1e-3)
    expect(Math.abs(adam.params.elbo - natural.params.elbo)).toBeLessThan(1e-3)
  })

  it('predicts probabilities: P(y = 1) rises with the latent mean and stays in (0, 1)', () => {
    const p = toFlat(natural.predict(bx))
    expect(p.every((v) => v > 0 && v < 1)).toBe(true)
    expect(p[13] as number).toBeGreaterThan(p[0] as number)
    expect(natural.observation(bx).variance.shape).toEqual([14])
  })

  it('agrees with a long NUTS run on the whitened latent function: the mean to 0.08, the spread within 15% ', () => {
    const Lz = svgpInducingFactor(bk, bx, 1e-6)
    const sign = tensor(by.map((v) => 2 * v - 1))
    const posterior = target(
      (v: Value) =>
        sub(sum(logNdtr(mul(sign, reshape(matmul(Lz, reshape(v, [14, 1])), [14])))), mul(sum(square(v)), 0.5)),
      14,
    )
    const chains = nuts(posterior, { key: key(0), numChains: 2, numWarmup: 400, numDraws: 800 })
    const f = matmul(reshape(chains.draws, [-1, 14]), transpose(Lz))
    const meanF = toFlat(mean(f, 0))
    const sdF = toFlat(sqrt(mean(square(sub(f, mean(f, 0))), 0)))
    expect(maxDiff(toFlat(latent.mean), meanF)).toBeLessThan(0.08)
    // Variational inference is narrower than the posterior; the gap is a few per cent here.
    const ratio = toFlat(sqrt(latent.variance)).map((s, i) => s / (sdF[i] as number))
    expect(Math.min(...ratio)).toBeGreaterThan(0.9)
    expect(Math.max(...ratio)).toBeLessThan(1.1)
  }, 60_000)
})

describe('gradients of the bound (e)', () => {
  const z0 = tensor([[-1], [0.2], [1.5]])
  const m0 = tensor([0.2, -0.1, 0.3])
  const L0 = tensor([
    [1, 0, 0],
    [0.2, 0.8, 0],
    [-0.1, 0.1, 1.2],
  ])
  const inputs = tensor([[-1.8], [-0.6], [0.4], [1.1], [2.2]])
  const sets: ReadonlyArray<readonly [string, SvgpLikelihood, number[]]> = [
    ['gaussian', svgpLikelihoods.make({ kind: 'gaussian', noise: 0.3 }), [0.1, -0.4, 0.9, 0.5, -0.2]],
    ['bernoulli probit', svgpLikelihoods.make({ kind: 'bernoulli', link: 'probit' }), [0, 1, 1, 0, 1]],
    ['bernoulli logit', svgpLikelihoods.make({ kind: 'bernoulli', link: 'logit' }), [0, 1, 1, 0, 1]],
    ['poisson', svgpLikelihoods.make({ kind: 'poisson' }), [0, 2, 3, 1, 4]],
    ['student-t', svgpLikelihoods.make({ kind: 'studentT', df: 4, scale: 0.7 }), [0.1, -0.4, 2.9, 0.5, -0.2]],
    ['ordinal', svgpLikelihoods.make({ kind: 'ordinal', levels: 4 }), [0, 1, 3, 2, 1]],
  ]

  for (const [name, likelihood, observations] of sets)
    for (const whiten of [true, false])
      it(`matches finite differences in m, L, theta, Z and the likelihood's parameters (${name}, ${whiten ? 'whitened' : 'plain'})`, () => {
        const initial = likelihood.initial()
        const names = Object.keys(initial)
        const p = thetaOf(kernel).shape[0] ?? 0
        const lengths = [3, 9, p, 3, ...names.map((n) => toFlat(initial[n] as Value).length)]
        const packed = concat([
          m0,
          reshape(L0, [9]),
          thetaOf(kernel),
          reshape(z0, [3]),
          ...names.map((n) => reshape(initial[n] as Value, [-1])),
        ])
        const f = (v: Value): Value => {
          let at = 0
          const take = (n: number): Value => {
            const part = sliceAxis(v, 0, at, at + n)
            at += n
            return part
          }
          const [mv, Lv, thetaV, zv] = [take(3), take(9), take(p), take(3)]
          const lik = Object.fromEntries(
            names.map((n, i) => [n, reshape(take(lengths[4 + i] as number), (initial[n] as Value).shape)]),
          )
          const problem: SvgpProblem = {
            kernel: withTheta(kernel, thetaV),
            likelihood,
            likelihoodParams: lik,
            z: reshape(zv, [3, 1]),
            whiten,
            jitter: 1e-6,
            rule: gaussHermite(12),
          }
          return mul(
            svgpTerms(problem, sqrtVariational(mv, reshape(Lv, [3, 3])), inputs, tensor(observations), 2.5).elbo,
            -1,
          )
        }
        const report = gradCheck(f, packed, { rtol: 1e-5, atol: 1e-7, vmap: false })
        expect(report.failures).toEqual([])
      })
})

describe('the likelihoods', () => {
  const rule = gaussHermite(24)
  const mu = tensor([0.4, -1.1, 0.0])
  const variance = tensor([0.3, 1.2, 0.05])

  it('has a closed-form Gaussian expectation that equals its quadrature', () => {
    const quadratureOnly: SvgpLikelihood = { ...gaussian, expectedLogLik: undefined } as unknown as SvgpLikelihood
    const observed = tensor([0.5, 0.1, -0.7])
    const closed = expectedLogLik(gaussian, observed, mu, variance, gaussian.initial(), rule)
    const numeric = expectedLogLik(quadratureOnly, observed, mu, variance, gaussian.initial(), rule)
    expect(maxDiff(toFlat(closed), toFlat(numeric))).toBeLessThan(1e-12)
  })

  it('has the Poisson expectation y mu - exp(mu + v / 2) - log y! by quadrature', () => {
    const poisson = svgpLikelihoods.make({ kind: 'poisson' })
    const counts = [0, 2, 5]
    const lgamma = [0, Math.log(2), Math.log(120)]
    const e = toFlat(expectedLogLik(poisson, tensor(counts), mu, variance, {}, rule))
    const m = toFlat(mu)
    const v = toFlat(variance)
    const closed = counts.map(
      (c, i) => c * (m[i] as number) - Math.exp((m[i] as number) + (v[i] as number) / 2) - (lgamma[i] as number),
    )
    expect(maxDiff(e, closed)).toBeLessThan(1e-9)
  })

  it('has probabilities that sum to one: the ordinal categories, and the Bernoulli labels', () => {
    const ordinal = svgpLikelihoods.make({ kind: 'ordinal', levels: 5 })
    const f = reshape(tensor([-1.3, 0.2, 2.1]), [3, 1])
    const total = [0, 1, 2, 3, 4]
      .map((k) => toFlat(ordinal.logProb(tensor([k, k, k]), f, ordinal.initial())).map(Math.exp))
      .reduce((a, b) => a.map((v, i) => v + (b[i] as number)))
    expect(maxDiff(total, [1, 1, 1])).toBeLessThan(1e-12)
    const logit = svgpLikelihoods.make({ kind: 'bernoulli', link: 'logit' })
    const both = [0, 1].map((k) => toFlat(logit.logProb(tensor([k, k, k]), f, {})).map(Math.exp))
    expect(maxDiff(toFlat(add(tensor(both[0] as number[]), tensor(both[1] as number[]))), [1, 1, 1])).toBeLessThan(
      1e-12,
    )
  })

  it('integrates the observation moments by the law of total variance: Gaussian noise adds to the latent variance', () => {
    const m = observationMoments(gaussian, mu, variance, gaussian.initial(), rule)
    expect(maxDiff(toFlat(m.mean), toFlat(mu))).toBeLessThan(1e-12)
    expect(maxDiff(toFlat(m.variance), toFlat(add(variance, noise)))).toBeLessThan(1e-12)
    const poisson = svgpLikelihoods.make({ kind: 'poisson' })
    const counts = observationMoments(poisson, tensor([0.3]), tensor([0.2]), {}, rule)
    // Lognormal rate: the mean exp(mu + v / 2) and the variance mean + mean^2 (exp(v) - 1).
    const mean0 = Math.exp(0.3 + 0.1)
    expect(Math.abs((toFlat(counts.mean)[0] as number) - mean0)).toBeLessThan(1e-9)
    expect(Math.abs((toFlat(counts.variance)[0] as number) - (mean0 + mean0 ** 2 * (Math.exp(0.2) - 1)))).toBeLessThan(
      1e-9,
    )
  })

  it('fills the knobs a configuration leaves out with their defaults', () => {
    const lik = svgpLikelihoods.make({ kind: 'gaussian' })
    expect(lik.natural(lik.initial())['variance']?.[0]).toBeCloseTo(0.1, 12)
    expect(
      svgpLikelihoods.make({ kind: 'ordinal' }).natural(svgpLikelihoods.make({ kind: 'ordinal' }).initial())[
        'cutpoints'
      ],
    ).toEqual([-0.5, 0.5])
    expect(svgpLikelihoodConfig({ kind: 'studentT', df: 3 })).toEqual({ df: 3, scale: 1, kind: 'studentT' })
  })

  it('refuses observations the likelihood cannot have', () => {
    expect(() => svgpLikelihoods.make({ kind: 'bernoulli' }).check([0, 2])).toThrow(/0 or 1/)
    expect(() => svgpLikelihoods.make({ kind: 'poisson' }).check([1.5])).toThrow(/counts/)
    expect(() => svgpLikelihoods.make({ kind: 'ordinal', levels: 3 }).check([3])).toThrow(/categories/)
    expect(() =>
      svgp
        .with({ likelihood: svgpLikelihoodConfig({ kind: 'bernoulli' }), normalizeY: true })
        .fit({ x, y: [0, 1, 0, 1, 0, 1, 0] }, { explain: false }),
    ).toThrow(/normalizeY/)
  })
})

describe('fits with other likelihoods', () => {
  const n = 60
  const inputs = toFlat(linspace(-3, 3, n)).map((v) => [v])
  const truth = inputs.map(([v]) => Math.sin(v as number))
  const fit = (config: Record<string, unknown>, targets: number[], steps = 300) =>
    svgp
      .with({
        kernel: scaleKernel(rbfKernel({ lengthScale: 1 }), 1),
        inducing: 12,
        batch: 30,
        learningRate: 0.05,
        maxIter: steps,
        ...config,
      })
      .fit({ x: inputs, y: targets }, { explain: false, key: key(4) })

  it('recovers a smooth rate from counts (Poisson, log link)', () => {
    const k = key(8)
    const counts = Array.from(toFlat(uniform(k, [n]))).map((u, i) => {
      // Inverse-CDF draw of a Poisson count from a uniform, with the rate exp(sin x).
      const rate = Math.exp(truth[i] as number)
      let c = 0
      let p = Math.exp(-rate)
      let cdf = p
      while (u > cdf && c < 50) {
        c += 1
        p *= rate / c
        cdf += p
      }
      return c
    })
    const fitted = fit({ likelihood: svgpLikelihoodConfig({ kind: 'poisson' }) }, counts)
    const latent = toFlat(fitted.latent(inputs).mean)
    const error = Math.sqrt(latent.reduce((a, v, i) => a + (v - (truth[i] as number)) ** 2, 0) / n)
    expect(error).toBeLessThan(0.45)
    expect(toFlat(fitted.predict(inputs)).every((v) => v > 0)).toBe(true)
  })

  it('is less moved by outliers with a Student-t likelihood than with a Gaussian one', () => {
    const targets = truth.map((v, i) => (i % 9 === 4 ? v + 6 : v))
    const gaussianFit = fit({ likelihood: svgpLikelihoodConfig({ kind: 'gaussian', noise: 0.1 }) }, targets)
    const robustFit = fit({ likelihood: svgpLikelihoodConfig({ kind: 'studentT', df: 3, scale: 0.2 }) }, targets)
    const rmse = (f: typeof gaussianFit): number => {
      const m = toFlat(f.latent(inputs).mean)
      return Math.sqrt(m.reduce((a, v, i) => a + (v - (truth[i] as number)) ** 2, 0) / n)
    }
    expect(rmse(robustFit)).toBeLessThan(rmse(gaussianFit))
    expect(rmse(robustFit)).toBeLessThan(0.5)
  })

  it('learns ordered categories: the predicted mean category follows the data', () => {
    const levels = truth.map((v) => (v < -0.5 ? 0 : v < 0.5 ? 1 : 2))
    const fitted = fit({ likelihood: svgpLikelihoodConfig({ kind: 'ordinal', levels: 3 }) }, levels)
    const mean = toFlat(fitted.predict(inputs))
    const hits = mean.filter((v, i) => Math.round(v) === levels[i]).length
    expect(hits / n).toBeGreaterThan(0.85)
    expect(fitted.params.likelihood['logGaps']).toHaveLength(1)
  })
})

describe('natural-gradient steps with a likelihood that is not log-concave', () => {
  it('reaches the same bound at any rate: a step that would lower it is halved', () => {
    // A smooth curve with three gross outliers, under a Student-t that is close to Gaussian (30 degrees of freedom).
    const grid = toFlat(linspace(-5, 5, 30))
    const inputs = [...grid, -2, 1, 3.5].map((v) => [v])
    const targets = [...grid.map((v, i) => Math.sin(v) + 0.2 * v + 0.15 * Math.sin(17 * i)), 2.5, -2.4, 2.8]
    const bound = (naturalRate: number): number => {
      const run = runAlgorithm(
        svgpAlgorithm(
          { x: inputs, y: targets },
          {
            kernel: scaleKernel(rbfKernel({ lengthScale: 1.2 }), 1),
            likelihood: svgpLikelihoodConfig({ kind: 'studentT', df: 30, scale: 0.15 }),
            inducing: inputs,
            batch: 0,
            optimiseKernel: false,
            optimiseInducing: false,
            optimiseLikelihood: false,
            natural: true,
            naturalRate,
            tol: 0,
          },
        ),
        { maxSteps: 60, key: key(0) },
      )
      return run.state.elbo
    }
    const careful = bound(0.2)
    for (const rate of [0.5, 1]) expect(bound(rate)).toBeCloseTo(careful, 1)
  })
})

describe('the algorithm and the estimator', () => {
  const data = regressionData(48, 5)

  it('runs as a session: the bound climbs on the tape, the hyperparameters and inducing inputs move, the probe is a grid', () => {
    const est = svgp.with({
      inducing: 6,
      batch: 16,
      learningRate: 0.05,
      maxIter: 120,
      kernel: scaleKernel(rbfKernel({ lengthScale: 2 }), 1),
    })
    const s = est.session(data, { key: key(1), logs: 'all' })
    s.advance({ steps: 4 })
    const grid = s.probe(4, 'model/posterior', { resolution: 9 }) as { kind: string; mean: number[] }
    expect(grid.kind).toBe('posteriorGrid')
    expect(grid.mean).toHaveLength(9)
    s.advance()
    expect(s.t).toBe(120)
    const run = s.run()
    const elbo = metricSeries(run, 'svgp/elbo').values
    const early = elbo.slice(0, 10).reduce((a, b) => a + b, 0) / 10
    const late = elbo.slice(-10).reduce((a, b) => a + b, 0) / 10
    expect(late).toBeGreaterThan(early + 10)
    for (const path of ['svgp/expectedLogLik', 'svgp/kl']) expect(metricSeries(run, path).values).toHaveLength(120)
    for (const path of ['svgp/hyper', 'svgp/likelihood', 'svgp/inducing'])
      expect(tensorSeries(run, path)).toHaveLength(120)
    expect(s.fittedAt(0).params.z).not.toEqual(s.fittedAt(s.t).params.z)
    expect(s.fittedAt(0).params.theta).not.toEqual(s.fittedAt(s.t).params.theta)
  })

  it('keeps what it is told to hold: the inducing inputs, the kernel and the likelihood', () => {
    const _start = svgp.with({ inducing: 5, maxIter: 1 }).fit(data, { explain: false, key: key(2) })
    const held = svgp
      .with({ inducing: 5, maxIter: 20, optimiseInducing: false, optimiseKernel: false, optimiseLikelihood: false })
      .fit(data, { explain: false, key: key(2) })
    expect(held.params.z).toEqual(
      svgp.with({ inducing: 5, maxIter: 0 }).fit(data, { explain: false, key: key(2) }).params.z,
    )
    expect(held.params.theta).toEqual(Array.from(toFlat(thetaOf(svgp.hyper.kernel))))
    expect(held.params.likelihood).toEqual(
      svgp.with({ maxIter: 0 }).fit(data, { explain: false, key: key(2) }).params.likelihood,
    )
  })

  it('is deterministic for a key and resumes from a serialised state to the same place', () => {
    const algorithm = svgpAlgorithm(data, { inducing: 5, batch: 12, learningRate: 0.05 })
    const whole = runAlgorithm(algorithm, { seed: 3, maxSteps: 8 })
    const half = runAlgorithm(algorithm, { seed: 3, maxSteps: 4 })
    const json = JSON.parse(JSON.stringify(stateToJson(half.state)))
    const resumed = runAlgorithm(algorithm, { seed: 3, maxSteps: 4, start: { state: stateFromJson(json), step: 4 } })
    expect(toFlat(resumed.state.m)).toEqual(toFlat(whole.state.m))
    expect(toFlat(resumed.state.z)).toEqual(toFlat(whole.state.z))
    expect(toFlat(resumed.state.theta)).toEqual(toFlat(whole.state.theta))
  })

  it('moves q by natural-gradient steps while the optimiser moves the hyperparameters', () => {
    const fitted = svgp
      .with({
        inducing: 6,
        batch: 24,
        natural: true,
        naturalRate: 0.2,
        learningRate: 0.05,
        maxIter: 80,
        kernel: scaleKernel(rbfKernel({ lengthScale: 2 }), 1),
      })
      .fit(data, { explain: false, key: key(6) })
    const start = svgp
      .with({
        inducing: 6,
        batch: 24,
        natural: true,
        naturalRate: 0.2,
        learningRate: 0.05,
        maxIter: 1,
        kernel: scaleKernel(rbfKernel({ lengthScale: 2 }), 1),
      })
      .fit(data, { explain: false, key: key(6) })
    expect(fitted.params.elbo).toBeGreaterThan(start.params.elbo + 5)
    expect(fitted.params.theta).not.toEqual(start.params.theta)
  })

  it('revives from JSON and stops `converged` once the smoothed bound settles', () => {
    const est = svgp.with({ inducing: 5, batch: 0, learningRate: 0.05, tol: 1e-6, maxIter: 3000 })
    const s = est.session(data, { key: key(2), logs: 'off' })
    s.advance()
    expect(s.status).toBe('converged')
    expect(s.t).toBeLessThan(3000)
    const fitted = est.fit(data, { explain: false, key: key(2) })
    const again = est.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(again.predict(xs))).toEqual(toFlat(fitted.predict(xs)))
  })

  it('has the unwhitened and the whitened parameterisations reach the same bound with natural gradients', () => {
    const base = {
      kernel,
      likelihood: svgpLikelihoodConfig({ kind: 'bernoulli', link: 'probit' }),
      inducing: 4,
      batch: 0,
      natural: true,
      naturalRate: 0.5,
      optimiseKernel: false,
      optimiseInducing: false,
      maxIter: 60,
    }
    const labels = Array.from(toFlat(data.y)).map((v) => (v > 0 ? 1 : 0))
    const a = svgp.with({ ...base, whiten: true }).fit({ x: data.x, y: labels }, { explain: false, key: key(1) })
    const b = svgp.with({ ...base, whiten: false }).fit({ x: data.x, y: labels }, { explain: false, key: key(1) })
    expect(Math.abs(a.params.elbo - b.params.elbo)).toBeLessThan(1e-3)
  })

  it('offers the bound on any dataset as a verb', () => {
    const fitted = svgp.with({ inducing: 5, batch: 0, maxIter: 30 }).fit(data, { explain: false, key: key(1) })
    expect(Math.abs(fitted.bound(data) - fitted.params.elbo)).toBeLessThan(1e-9)
  })
})
