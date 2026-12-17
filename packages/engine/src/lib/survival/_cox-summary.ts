/**
 * Private to the survival domain: everything a fitted Cox model says at its coefficients (errors from the observed
 * information, the three tests, the concordance and Breslow's baseline hazard), shared by `coxPh` and
 * `coxRegression`.
 */

import { chiSquareTest, inverseSpd, normPpf, normSf, quadraticForm, rowsOfMatrix } from './_util.ts'
import { concordanceIndex } from './concordance.ts'
import type { CoxCoefficient, CoxData, CoxFit, CoxProblem } from './cox.ts'
import { breslowBaseline } from './cox-loss.ts'

/** Everything a fitted Cox model says at its coefficients: errors, tests, concordance and the baseline hazard. */
export function summariseCox(
  data: CoxData,
  problem: CoxProblem,
  beta: readonly number[],
  level: number,
): Omit<CoxFit, 'ties' | 'iterations' | 'converged' | 'status'> {
  const p = problem.p
  const n = data.sample.n
  const info = problem.information(beta)
  const inv = inverseSpd(info, p)
  const covariance = inv === undefined ? new Float64Array(p * p).fill(Number.NaN) : inv
  const z = normPpf(0.5 + level / 2)
  const coefficients: CoxCoefficient[] = beta.map((b, j) => {
    const se = Math.sqrt(covariance[j * p + j] ?? Number.NaN)
    const stat = b / se
    return {
      name: data.names[j] ?? `x${j}`,
      coefficient: b,
      standardError: se,
      z: stat,
      pValue: 2 * normSf(Math.abs(stat)),
      hazardRatio: Math.exp(b),
      lower: b - z * se,
      upper: b + z * se,
      hazardRatioLower: Math.exp(b - z * se),
      hazardRatioUpper: Math.exp(b + z * se),
    }
  })
  const logLikelihood = problem.logLikelihood(beta)
  const zeros = new Array<number>(p).fill(0)
  const nullLogLikelihood = problem.logLikelihood(zeros)
  const infoNull = problem.information(zeros)
  const invNull = inverseSpd(infoNull, p)
  const scoreNull = problem.score(zeros)
  const eta = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    let s = 0
    for (let j = 0; j < p; j++) s += (data.x[i * p + j] ?? 0) * (beta[j] ?? 0)
    eta[i] = s
  }
  let concordance = Number.NaN
  try {
    const entry = data.entry === undefined ? {} : { entry: data.entry }
    concordance = concordanceIndex(data.sample.time, data.sample.event, eta, entry).concordance
  } catch {
    concordance = Number.NaN
  }
  let nEvents = 0
  for (let i = 0; i < n; i++) nEvents += data.sample.event[i] ?? 0
  return {
    coefficients,
    beta,
    covariance: rowsOfMatrix(covariance, p),
    logLikelihood,
    nullLogLikelihood,
    likelihoodRatio: chiSquareTest(
      'Likelihood-ratio test',
      2 * (logLikelihood - nullLogLikelihood),
      p,
      'partial likelihood',
    ),
    wald: chiSquareTest('Wald test', quadraticForm(beta, info, p), p, 'observed information'),
    score: chiSquareTest(
      'Score (log-rank) test',
      invNull === undefined ? Number.NaN : quadraticForm(scoreNull, invNull, p),
      p,
      'score at zero',
    ),
    concordance,
    baseline: breslowBaseline(eta, data.sample.time, data.sample.event, {
      strata: data.strata,
      ...(data.entry === undefined ? {} : { entry: data.entry }),
    }),
    n,
    nSubjects: data.id === undefined ? n : new Set(data.id).size,
    nEvents,
    names: data.names,
  }
}
