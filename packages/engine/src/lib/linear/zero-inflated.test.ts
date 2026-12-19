import { describe, expect, it } from 'vitest'
import { arange, reshape, sum, toFlat } from '../tensor/index.ts'
import { encodeState, Log, metricSeries, runAlgorithm, tensorSeries } from '../trace/index.ts'
import {
  type CountFamily,
  type CountModelKind,
  countModelAlgorithm,
  countModelObjective,
  countProblemOf,
  countSolvers,
  countStructuralProbability,
  hurdle,
  zeroInflated,
} from './zero-inflated.ts'

const n = 80
const x = Array.from({ length: n }, (_, i) => [Math.sin(i * 1.3) * 1.2, Math.cos(i * 0.7)])
const y = x.map((r, i) => {
  if (Math.sin(i * 12.9) > 0.35) return 0
  const mu = Math.exp(0.7 + 0.4 * (r[0] ?? 0))
  return Math.max(0, Math.round(mu + 1.5 * Math.sin(i * 7.7)))
})

describe('count model likelihood', () => {
  for (const kind of ['zero-inflated', 'hurdle'] as CountModelKind[])
    for (const family of ['poisson', 'negative-binomial'] as CountFamily[])
      it(`has the gradient of its finite differences (${kind}, ${family})`, () => {
        const problem = countProblemOf({ x, y }, [0], 'test')
        const theta = [0.3, -0.2, 0.5, -0.4, 0.6, ...(family === 'negative-binomial' ? [-0.3] : [])]
        const e = countModelObjective(problem, kind, family, theta)
        const h = 1e-6
        theta.forEach((_, j) => {
          const up = [...theta]
          const dn = [...theta]
          up[j] = (up[j] ?? 0) + h
          dn[j] = (dn[j] ?? 0) - h
          const fd =
            (countModelObjective(problem, kind, family, up).objective -
              countModelObjective(problem, kind, family, dn).objective) /
            (2 * h)
          expect(e.gradient[j]).toBeCloseTo(fd, 4)
        })
      })

  it('rejects counts that are not non-negative integers', () => {
    expect(() => countProblemOf({ x: [[1], [2]], y: [1, -1] }, 'constant', 'test')).toThrow(/counts/)
    expect(() => countProblemOf({ x: [[1], [2]], y: [1, 1.5] }, 'constant', 'test')).toThrow(/counts/)
  })
})

describe('the EM solver of the zero-inflated model', () => {
  // The tape keeps summaries of tensors unless asked for the values.
  const full = {
    'solver/objective': Log(),
    'solver/parameters': Log({ detail: 'full' }),
    'solver/structuralProbability': Log({ detail: 'full' }),
  }
  const problem = countProblemOf({ x, y }, [0], 'test')
  const logistic = (v: number): number => 1 / (1 + Math.exp(-v))

  it('has the posterior probability of a structural zero as its E-step', () => {
    const poissonTheta = [0.3, -0.2, 0.5, -0.4, 0.6]
    const z = countStructuralProbability(problem, 'poisson', poissonTheta)
    const nbTheta = [...poissonTheta, -0.3]
    const zNb = countStructuralProbability(problem, 'negative-binomial', nbTheta)
    const alpha = Math.exp(-0.3)
    x.forEach((r, i) => {
      const mu = Math.exp(0.3 * (r[0] ?? 0) - 0.2 * (r[1] ?? 0) + 0.5)
      const pi = logistic(-0.4 * (r[0] ?? 0) + 0.6)
      if ((y[i] ?? 0) > 0) {
        expect(z[i]).toBe(0)
        expect(zNb[i]).toBe(0)
      } else {
        expect(z[i]).toBeCloseTo(pi / (pi + (1 - pi) * Math.exp(-mu)), 12)
        expect(zNb[i]).toBeCloseTo(pi / (pi + (1 - pi) * (1 + alpha * mu) ** (-1 / alpha)), 12)
      }
    })
  })

  it('solves the weighted score equations of both parts in its M-step', () => {
    const algorithm = countModelAlgorithm(problem, { solver: { kind: 'em' } })
    const before = runAlgorithm(algorithm, { maxSteps: 0 }).state
    const after = runAlgorithm(algorithm, { maxSteps: 1 }).state
    const z = before.structuralProbability ?? []
    expect(z.length).toBe(n)
    const [b0, b1, b2, g0, g1] = after.theta
    const countScore = [0, 0, 0]
    const zeroScore = [0, 0]
    x.forEach((r, i) => {
      const mu = Math.exp((b0 ?? 0) * (r[0] ?? 0) + (b1 ?? 0) * (r[1] ?? 0) + (b2 ?? 0))
      const pi = logistic((g0 ?? 0) * (r[0] ?? 0) + (g1 ?? 0))
      const resid = (1 - (z[i] ?? 0)) * ((y[i] ?? 0) - mu)
      countScore[0] = (countScore[0] ?? 0) + resid * (r[0] ?? 0)
      countScore[1] = (countScore[1] ?? 0) + resid * (r[1] ?? 0)
      countScore[2] = (countScore[2] ?? 0) + resid
      zeroScore[0] = (zeroScore[0] ?? 0) + ((z[i] ?? 0) - pi) * (r[0] ?? 0)
      zeroScore[1] = (zeroScore[1] ?? 0) + ((z[i] ?? 0) - pi)
    })
    for (const s of [...countScore, ...zeroScore]) expect(Math.abs(s)).toBeLessThan(1e-6)
  })

  it('never lowers the likelihood and logs the posterior probabilities at every step', () => {
    const f = zeroInflated({ inflation: [0], solver: { kind: 'em' }, maxIterations: 25, tol: 1e-12 })
    const s = f.session({ x, y }, { logs: full })
    s.advance()
    const run = s.run()
    const objective = metricSeries(run, 'solver/objective').values
    expect(objective.length).toBeGreaterThan(20)
    for (let k = 1; k < objective.length; k++)
      expect(objective[k] ?? 0).toBeLessThanOrEqual((objective[k - 1] ?? 0) + 1e-12)
    expect(objective.at(-1) ?? 0).toBeLessThan((objective[0] ?? 0) - 1e-3)
    const probs = tensorSeries(run, 'solver/structuralProbability')
    expect(probs.length).toBe(objective.length)
    for (const e of probs) {
      expect(e.shape).toEqual([n])
      const v = e.values ?? []
      expect(v.length).toBe(n)
      y.forEach((c, i) => {
        if (c > 0) expect(v[i]).toBe(0)
        else expect(v[i]).toBeGreaterThan(0)
      })
    }
    // The last record is the E-step at the last iterate, and the iterates move.
    const finalTheta = tensorSeries(run, 'solver/parameters').at(-1)?.values ?? []
    expect(probs.at(-1)?.values).toEqual(countStructuralProbability(problem, 'poisson', finalTheta))
    expect(probs[0]?.values).not.toEqual(probs.at(-1)?.values)
  })

  const overdispersed = y.map((v, i) => (i % 4 === 1 ? v * 3 + 2 : v))
  const cases: readonly (readonly [string, CountFamily, 'constant' | readonly number[], readonly number[]])[] = [
    ['Poisson, constant inflation', 'poisson', 'constant', y],
    ['Poisson, inflation on a feature', 'poisson', [0], y],
    ['negative binomial, constant inflation', 'negative-binomial', 'constant', overdispersed],
  ]
  for (const [name, family, inflation, counts] of cases)
    it(`reaches the maximum that Newton's method reaches (${name})`, () => {
      const reference = zeroInflated({ family, inflation }).fit({ x, y: counts })
      const em = zeroInflated({ family, inflation, solver: { kind: 'em' }, tol: 1e-6, maxIterations: 600 }).fit({
        x,
        y: counts,
      })
      expect(em.params.converged).toBe(true)
      expect(em.params.iterations).toBeGreaterThan(3)
      expect(em.params.logLikelihood).toBeCloseTo(reference.params.logLikelihood, 6)
      em.params.coef.forEach((v, j) => {
        expect(v).toBeCloseTo(reference.params.coef[j] ?? Number.NaN, 3)
      })
      expect(em.params.intercept).toBeCloseTo(reference.params.intercept, 3)
      expect(em.params.zeroIntercept).toBeCloseTo(reference.params.zeroIntercept, 3)
      em.params.zeroCoef.forEach((v, j) => {
        expect(v).toBeCloseTo(reference.params.zeroCoef[j] ?? Number.NaN, 3)
      })
      if (family === 'negative-binomial') expect(em.params.alpha / reference.params.alpha).toBeCloseTo(1, 3)
    })

  it('is chosen by name, and a hurdle model or an unknown name is refused', () => {
    const byName = runAlgorithm(countModelAlgorithm(problem, { solver: 'em' }), { maxSteps: 3 }).state
    const byKind = runAlgorithm(countModelAlgorithm(problem, { solver: { kind: 'em' } }), { maxSteps: 3 }).state
    expect(byName.theta).toEqual(byKind.theta)
    expect(() => countModelAlgorithm(problem, { solver: 'em-algorithm' })).toThrow(/no solver/)
    expect(() => hurdle({ solver: { kind: 'em' } }).fit({ x, y })).toThrow(/no latent zeros/)
    // Intercept only: from pi = 0.5, mu = 1 the first iterate is (0.366, 2.049), and it ends where Newton does.
    const counts = [0, 0, 0, 0, 0, 1, 2, 2, 3, 5]
    const none = counts.map(() => [] as number[])
    const em = countModelAlgorithm(countProblemOf({ x: none, y: counts }, 'constant', 'demo'), {
      solver: { kind: 'em' },
      start: [0, 0],
    })
    const [mu, pi] = runAlgorithm(em, { maxSteps: 1 }).state.theta as [number, number]
    expect(1 / (1 + Math.exp(-pi))).toBeCloseTo(0.366, 3)
    expect(Math.exp(mu)).toBeCloseTo(2.049, 3)
    const fitted = zeroInflated({ solver: { kind: 'em' }, start: [0, 0] }).fit({ x: none, y: counts }).params
    expect(1 / (1 + Math.exp(-fitted.zeroIntercept))).toBeCloseTo(0.447, 3)
    expect(Math.exp(fitted.intercept)).toBeCloseTo(2.353, 3)
    expect(fitted.logLikelihood).toBeCloseTo(-15.04, 2)
    expect(() => zeroInflated({ start: [1] }).fit({ x: none, y: counts })).toThrow(/start needs 2/)
    expect(countSolvers.names).toContain('em')
  })

  it('logs the posterior probability under any solver: Newton too, and 1 at every zero of a hurdle', () => {
    const newton = zeroInflated({ inflation: [0] }).session({ x, y }, { logs: full })
    newton.advance()
    const last = tensorSeries(newton.run(), 'solver/structuralProbability').at(-1)?.values ?? []
    const theta = tensorSeries(newton.run(), 'solver/parameters').at(-1)?.values ?? []
    expect(last).toEqual(countStructuralProbability(problem, 'poisson', theta))
    const gate = hurdle({ inflation: [0] }).session({ x, y }, { logs: full })
    gate.advance()
    const v = tensorSeries(gate.run(), 'solver/structuralProbability').at(-1)?.values ?? []
    expect(v).toEqual(y.map((c) => (c === 0 ? 1 : 0)))
  })
})

describe('zero-inflated and hurdle estimators', () => {
  it('fits a hurdle model whose zero part is the share of zeros and whose count part solves the truncated score equation', () => {
    const f = hurdle({ tol: 1e-10 }).fit({ x, y })
    expect(f.params.converged).toBe(true)
    const share = y.filter((v) => v === 0).length / n
    expect(1 / (1 + Math.exp(-f.params.zeroIntercept))).toBeCloseTo(share, 8)
    // Intercept score of the zero-truncated Poisson: sum over positive counts of y - mu / (1 - exp(-mu)) = 0.
    const mu = toFlat(f.predictCount(x))
    let score = 0
    y.forEach((v, i) => {
      if (v > 0) score += v - (mu[i] ?? 0) / (1 - Math.exp(-(mu[i] ?? 0)))
    })
    expect(Math.abs(score)).toBeLessThan(1e-6)
    // The hurdle's probability of a zero is the zero part alone.
    expect(toFlat(f.predictZero([[0, 0]]))[0]).toBeCloseTo(share, 8)
  })

  it('has a zero-inflated zero probability above the count part and a mean below it', () => {
    const f = zeroInflated().fit({ x, y })
    expect(f.params.converged).toBe(true)
    const pi = toFlat(f.predictInflation([[0.5, 0.5]]))[0] ?? 0
    const mu = toFlat(f.predictCount([[0.5, 0.5]]))[0] ?? 0
    expect(toFlat(f.predictZero([[0.5, 0.5]]))[0]).toBeCloseTo(pi + (1 - pi) * Math.exp(-mu), 12)
    expect(toFlat(f.predict([[0.5, 0.5]]))[0]).toBeCloseTo((1 - pi) * mu, 12)
    expect(f.params.alpha).toBe(0)
    expect(f.params.covariance.length).toBe(4)
  })

  it('adds a dispersion that does not lower the likelihood, and lets the zero part depend on features', () => {
    const zi = zeroInflated({ inflation: 'all' }).fit({ x, y })
    const nb = zeroInflated({ family: 'negative-binomial' }).fit({ x, y })
    const poisson = zeroInflated().fit({ x, y })
    expect(nb.params.alpha).toBeGreaterThan(0)
    expect(zi.params.zeroCoef).toHaveLength(2)
    // Poisson is the limit alpha -> 0 of the negative binomial, so the likelihood can only be matched or improved.
    expect(nb.params.logLikelihood).toBeGreaterThan(poisson.params.logLikelihood - 1e-3)
    expect(zi.params.logLikelihood).toBeGreaterThan(poisson.params.logLikelihood - 1e-9)
    // Three fits of a mixture model: a few seconds alone, so the full suite, which runs many files at once, needs room.
  }, 60_000)

  for (const kind of ['zero-inflated', 'hurdle'] as CountModelKind[])
    for (const family of ['poisson', 'negative-binomial'] as CountFamily[])
      it(`predicts the law of each count: its log-likelihood is the fitted one, its moments the verbs (${kind}, ${family})`, () => {
        const make = kind === 'hurdle' ? hurdle : zeroInflated
        // Extra spread for the negative binomial, so that its dispersion is well inside its range.
        const counts = family === 'poisson' ? y : y.map((v, i) => (i % 4 === 1 ? v * 3 + 2 : v))
        const f = make({ family, inflation: [0] }).fit({ x, y: counts })
        if (family === 'negative-binomial') expect(f.params.alpha).toBeGreaterThan(0.05)
        const law = f.predictDistribution(x)
        expect(law.batchShape).toEqual([n])
        const logLik = toFlat(law.logProb(counts)).reduce((a, b) => a + b, 0)
        expect(logLik).toBeCloseTo(f.params.logLikelihood, 8)
        const zero = toFlat(f.predictZero(x))
        const mean = toFlat(f.predict(x))
        const p0 = toFlat(law.prob(0))
        const m = toFlat(law.mean())
        for (let i = 0; i < n; i += 9) {
          expect(p0[i]).toBeCloseTo(zero[i] ?? Number.NaN, 12)
          expect(m[i]).toBeCloseTo(mean[i] ?? Number.NaN, 10)
        }
        // The law is a pmf: each row sums to one over a long range of counts.
        const total = toFlat(sum(law.prob(reshape(arange(0, 80), [80, 1])), 0))
        for (let i = 0; i < n; i += 9) expect(total[i]).toBeCloseTo(1, 8)
        // A hurdle has no zero from its count part: its zero probability is the gate itself.
        if (kind === 'hurdle') expect(p0[3]).toBeCloseTo(toFlat(f.predictInflation(x))[3] ?? Number.NaN, 12)
      })

  it('treats integer weights as repeated rows', () => {
    const w = x.map((_, i) => (i % 3 === 0 ? 2 : 1))
    const a = zeroInflated({ tol: 1e-10 }).fit({ x, y, weights: w })
    const b = zeroInflated({ tol: 1e-10 }).fit({
      x: x.flatMap((r, i) => (w[i] === 2 ? [r, r] : [r])),
      y: y.flatMap((v, i) => (w[i] === 2 ? [v, v] : [v])),
    })
    expect(a.params.intercept).toBeCloseTo(b.params.intercept, 6)
    expect(a.params.logLikelihood).toBeCloseTo(b.params.logLikelihood, 6)
  })

  it('resumes from a serialised state and reports Wald tables', () => {
    const alg = countModelAlgorithm(countProblemOf({ x, y }, 'constant', 'test'))
    const full = runAlgorithm(alg, { maxSteps: 4 })
    const first = runAlgorithm(alg, { maxSteps: 2 })
    const rest = runAlgorithm(alg, {
      maxSteps: 2,
      start: { state: encodeState(alg, first.state), step: first.steps, serialised: true },
    })
    expect(rest.state.theta).toEqual(full.state.theta)
    const table = zeroInflated().fit({ x, y }).exposition[0]
    expect(table?.kind).toBe('coefficientTable')
    if (table?.kind === 'coefficientTable')
      expect(table.names).toEqual(['count:x0', 'count:x1', 'count:intercept', 'zero:intercept'])
  })
})
