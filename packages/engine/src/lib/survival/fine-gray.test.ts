import { describe, expect, it } from 'vitest'
import { smoothSolverConfig } from '../optim/index.ts'
import { key, normal, uniform } from '../random/index.ts'
import {
  asTensor,
  div,
  exp,
  less,
  log,
  matmul,
  mul,
  neg,
  pow,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  toArray,
  toFlat,
  where,
} from '../tensor/index.ts'
import {
  coxData,
  coxPh,
  cumulativeIncidence,
  fineGray,
  fineGrayData,
  fineGrayPredictIncidence,
  fineGrayProblem,
} from './index.ts'

const time = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
const cause = [1, 2, 1, 0, 1, 2, 0, 1, 2, 1, 0, 1]
const x = [
  [0.2, 1],
  [0.9, 0],
  [0.4, 1],
  [1.3, 0],
  [0.1, 1],
  [1.1, 1],
  [0.7, 0],
  [1.6, 0],
  [0.3, 1],
  [0.8, 0],
  [1.2, 1],
  [0.5, 0],
]

/**
 * The weighted partial log-likelihood straight from the definition: at each failure time of cause 1, the risk set is
 * everyone still under observation (weight 1) and everyone who failed from another cause earlier (weight G(t) / G(T_j),
 * G the Kaplan-Meier curve of the censoring times).
 */
function brute(beta: number[]): number {
  const censoringSurvival = (t: number): number => {
    let s = 1
    for (const u of [...new Set(time.filter((_, i) => cause[i] === 0))].sort((a, b) => a - b)) {
      if (u > t) break
      const atRisk = time.filter((v) => v >= u).length
      const censored = time.filter((v, i) => v === u && cause[i] === 0).length
      s *= 1 - censored / atRisk
    }
    return s
  }
  const eta = x.map((row) => row.reduce((a, v, j) => a + v * (beta[j] as number), 0))
  let total = 0
  for (const tk of [...new Set(time.filter((_, i) => cause[i] === 1))].sort((a, b) => a - b)) {
    const failed = time.flatMap((v, i) => (v === tk && cause[i] === 1 ? [i] : []))
    let riskSum = 0
    time.forEach((v, j) => {
      const weight = v >= tk ? 1 : cause[j] !== 0 && cause[j] !== 1 ? censoringSurvival(tk) / censoringSurvival(v) : 0
      riskSum += weight * Math.exp(eta[j] as number)
    })
    for (const i of failed) total += eta[i] as number
    total -= failed.length * Math.log(riskSum)
  }
  return total
}

describe('the weighted partial likelihood', () => {
  const data = fineGrayData(time, cause, x)
  const problem = fineGrayProblem(data)

  it('agrees with the definition, loop by loop, at several coefficients', () => {
    for (const beta of [
      [0, 0],
      [0.3, -0.4],
      [-0.5, 0.8],
    ]) {
      expect(problem.logLikelihood(beta)).toBeCloseTo(brute(beta), 10)
    }
  })

  it('has subject scores that sum to the gradient of the log-likelihood', () => {
    const beta = [0.3, -0.4]
    const total = toFlat(sum(problem.scores(beta), 0))
    ;[0, 1].forEach((j) => {
      const up = beta.map((b, i) => (i === j ? b + 1e-6 : b))
      const down = beta.map((b, i) => (i === j ? b - 1e-6 : b))
      expect(total[j]).toBeCloseTo((problem.logLikelihood(up) - problem.logLikelihood(down)) / 2e-6, 5)
    })
  })

  it('has information that is the negative second difference of the log-likelihood', () => {
    const beta = [0.2, 0.1]
    const info = problem.information(beta)
    const h = 1e-4
    const second =
      (problem.logLikelihood([0.2 + h, 0.1]) -
        2 * problem.logLikelihood(beta) +
        problem.logLikelihood([0.2 - h, 0.1])) /
      (h * h)
    expect(info[0]).toBeCloseTo(-second, 4)
  })
})

describe('reductions to known estimators', () => {
  it('is the Cox model with Breslow ties when nobody is censored and there is one cause', () => {
    const t = [1, 2, 3, 4, 5, 6, 7, 8]
    const z = [0.2, 0.9, 0.4, 1.3, 0.1, 1.1, 0.7, 1.6]
    const fg = fineGray(
      fineGrayData(
        t,
        t.map(() => 1),
        z,
      ),
    )
    const cox = coxPh(
      coxData(
        t,
        t.map(() => 1),
        z,
      ),
      { ties: 'breslow' },
    )
    expect(fg.beta[0]).toBeCloseTo(cox.beta[0] as number, 8)
    expect(fg.logLikelihood).toBeCloseTo(cox.logLikelihood, 8)
  })

  it('has a baseline at beta zero whose product-limit form is the Aalen-Johansen cumulative incidence, censoring and all', () => {
    const t = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    const c = [1, 2, 1, 0, 1, 2, 0, 1, 2, 1, 0, 1, 0, 2]
    const data = fineGrayData(
      t,
      c,
      t.map((v) => [v / 10]),
    )
    const baseline = fineGrayProblem(data).baseline([0])
    const incidence = cumulativeIncidence(t, c).incidence[0] as readonly number[]
    const times = cumulativeIncidence(t, c).time
    let survival = 1
    baseline.cumulativeHazard.forEach((h, k) => {
      survival *= 1 - (h - (k === 0 ? 0 : (baseline.cumulativeHazard[k - 1] as number)))
      const at = times.findLastIndex((s) => s <= (baseline.time[k] as number))
      expect(1 - survival).toBeCloseTo(incidence[at] as number, 12)
    })
  })
})

// A sample from the Fine-Gray model itself: with theta = exp(x beta) the subdistribution of cause 1 is
// F1(t | x) = 1 - (1 - p (1 - exp(-t)))^theta, cause 2 is exponential, and censoring is exponential and independent.
function simulate(n: number, beta: number[], seed: number): { time: number[]; cause: number[]; x: number[][] } {
  const p = 0.6
  const z = normal(key(seed + 1), [n, beta.length])
  const u = uniform(key(seed + 2), [n, 3])
  const column = (j: number): Tensor => sum(sliceAxis(u, 1, j, j + 1), 1) as Tensor
  const theta = exp(matmul(z, asTensor(beta)))
  const pOne = sub(1, pow(1 - p, theta))
  const timeOne = neg(log(sub(1, div(sub(1, pow(sub(1, mul(column(1), pOne)), div(1, theta))), p))))
  const isOne = less(column(0), pOne)
  const failure = where(isOne, timeOne, neg(log(sub(1, column(1)))))
  const censoring = div(neg(log(sub(1, column(2)))), 0.12)
  const censored = less(censoring, failure)
  return {
    time: Array.from(toFlat(where(censored, censoring, failure))),
    cause: Array.from(toFlat(where(censored, 0, where(isOne, 1, 2)))),
    x: toArray(z) as number[][],
  }
}

describe('recovery and inference', () => {
  const truth = [0.8, -0.5]
  const sample = simulate(400, truth, 21)
  const data = fineGrayData(sample.time, sample.cause, sample.x, { names: ['a', 'b'] })
  const fit = fineGray(data)

  it('recovers the coefficients of simulated data within three standard errors', () => {
    expect(fit.converged).toBe(true)
    expect(fit.nEvents + fit.nCompeting + fit.nCensored).toBe(400)
    fit.coefficients.forEach((c, j) => {
      expect(Math.abs(c.coefficient - (truth[j] as number))).toBeLessThan(3 * c.standardError)
      expect(Math.abs(c.z)).toBeGreaterThan(5)
      expect(c.subdistributionHazardRatio).toBeCloseTo(Math.exp(c.coefficient), 12)
    })
    expect(fit.coefficients.map((c) => c.name)).toEqual(['a', 'b'])
    expect(fit.wald.pValue).toBeLessThan(1e-10)
  })

  it('has a robust covariance of the same order as the model covariance, and subject scores that sum to zero at the fit', () => {
    fit.covariance.forEach((row, j) => {
      const ratio = (row[j] as number) / ((fit.modelCovariance[j] as number[])[j] as number)
      expect(ratio).toBeGreaterThan(0.3)
      expect(ratio).toBeLessThan(3)
    })
    const total = toFlat(sum(fineGrayProblem(data).scores(fit.beta), 0))
    expect(Math.max(...Array.from(total, Math.abs))).toBeLessThan(1e-6)
  })

  it('predicts a cumulative incidence that rises with time and with the risk, from zero before the first failure', () => {
    const grid = [0, 0.5, 1, 2, 4, 8]
    const low = fineGrayPredictIncidence(fit, [-1, 0], grid)
    const high = fineGrayPredictIncidence(fit, [1, 0], grid)
    expect(low[0]).toBe(0)
    low.slice(1).forEach((v, i) => {
      expect(v).toBeGreaterThanOrEqual(low[i] as number)
    })
    high.forEach((v, i) => {
      expect(v).toBeGreaterThanOrEqual(low[i] as number)
    })
    // Near the end, the incidence is near the share of subjects who fail from the cause: about 0.6 at the mean risk.
    expect(fineGrayPredictIncidence(fit, [0, 0], [50])[0]).toBeGreaterThan(0.45)
    expect(fineGrayPredictIncidence(fit, [0, 0], [50])[0]).toBeLessThan(0.75)
  })

  it('reaches the same coefficients with another solver of the slot', () => {
    const other = fineGray(data, { solver: smoothSolverConfig({ kind: 'lbfgs', gradTol: 1e-9 }), maxIterations: 200 })
    fit.beta.forEach((b, j) => {
      expect(other.beta[j]).toBeCloseTo(b, 5)
    })
  })

  it('shrinks the coefficients with a ridge penalty, and fits the other cause by changing the cause of interest', () => {
    const ridge = fineGray(data, { ridge: 1 })
    expect(Math.abs(ridge.beta[0] as number)).toBeLessThan(Math.abs(fit.beta[0] as number))
    const second = fineGray(fineGrayData(sample.time, sample.cause, sample.x, { cause: 2 }))
    expect(second.cause).toBe(2)
    expect(second.nEvents).toBe(fit.nCompeting)
    // Cause 2 is more likely when theta is small, so the sign of the first coefficient flips.
    expect(second.beta[0]).toBeLessThan(0)
  })
})

describe('input checks', () => {
  it('refuses mismatched lengths, a negative cause, an unseen cause of interest and a negative ridge', () => {
    expect(() => fineGrayData([1, 2, 3], [1, 2], [[1], [2], [3]])).toThrow(/causes/)
    expect(() => fineGrayData([1, 2, 3], [1, -1, 0], [[1], [2], [3]])).toThrow(/cause 1/)
    expect(() => fineGrayData([1, 2, 3], [1, 2, 0], [[1], [2], [3]], { cause: 3 })).toThrow(/never seen/)
    expect(() => fineGrayData([1, 2, 3], [1, 2, 0], [[1], [2]])).toThrow(/covariate rows/)
    expect(() => fineGrayProblem(fineGrayData([1, 2, 3], [1, 2, 1], [[1], [2], [3]]), { ridge: -1 })).toThrow(/ridge/)
  })
})
