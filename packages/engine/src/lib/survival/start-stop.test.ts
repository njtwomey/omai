import { describe, expect, it } from 'vitest'
import { runAlgorithm } from '../trace/index.ts'
import * as S from './index.ts'

// Rows (id, entry, time, event, z, w): z is fixed, w switches on for some subjects, and two subjects enter late.
const ROWS: readonly (readonly number[])[] = [
  [0, 0, 2, 0, 0.5, 0],
  [0, 2, 6, 1, 0.5, 1],
  [1, 0, 1, 0, -1, 0],
  [1, 1, 3, 1, -1, 1],
  [2, 0, 4, 1, 1.2, 0],
  [3, 0, 5, 1, -0.3, 0],
  [4, 2, 7, 0, 0.8, 0],
  [5, 1, 3, 1, 1.5, 0],
  [6, 0, 3, 0, -0.7, 0],
  [6, 3, 8, 1, -0.7, 1],
  [7, 3, 9, 0, 0.1, 1],
  [8, 0, 6, 1, 0.9, 1],
  [9, 0, 2, 1, -0.2, 0],
  [10, 4, 5, 1, 0.4, 0],
  [11, 0, 1, 0, -1.5, 0],
  [11, 1, 10, 0, -1.5, 1],
]

const column = (j: number): number[] => ROWS.map((row) => row[j] as number)
const DATA = {
  id: column(0),
  entry: column(1),
  time: column(2),
  event: column(3),
  x: ROWS.map((row) => [row[4] as number, row[5] as number]),
}
const cox = (): S.CoxData => S.coxData(DATA.time, DATA.event, DATA.x, { entry: DATA.entry, id: DATA.id })

// lifelines 0.30.3, CoxTimeVaryingFitter().fit(rows, id_col, event_col, start_col='start', stop_col='stop') on ROWS
// (Efron ties). Its baseline is at the mean covariates; here it is moved to covariates of zero.
const LIFELINES = {
  beta: [0.25666975203003894, -0.8766638789816945],
  standardError: [0.46164804666320003, 0.8267268915839509],
  logLikelihood: -15.968109534950695,
  times: [2, 3, 4, 5, 6, 8],
  cumulativeHazard: [
    0.12807191386555383, 0.3975297317806099, 0.5770660528872247, 0.9531953170222662, 1.562336967175919,
    2.50760688485093,
  ],
}

const close = (got: readonly number[], want: readonly number[], digits = 8): void => {
  expect(got.length).toBe(want.length)
  got.forEach((v, i) => {
    expect(v).toBeCloseTo(want[i] as number, digits)
  })
}

describe('Cox regression on start-stop rows', () => {
  it("gives lifelines CoxTimeVaryingFitter's coefficients, errors, likelihood and baseline", () => {
    const fit = S.coxPh(cox())
    close(fit.beta, LIFELINES.beta)
    close(
      fit.coefficients.map((c) => c.standardError),
      LIFELINES.standardError,
    )
    expect(fit.logLikelihood).toBeCloseTo(LIFELINES.logLikelihood, 8)
    expect(fit.baseline[0]?.time).toEqual(LIFELINES.times)
    close(fit.baseline[0]?.cumulativeHazard ?? [], LIFELINES.cumulativeHazard)
    expect([fit.n, fit.nSubjects, fit.nEvents]).toEqual([16, 12, 9])
  })

  it('is unchanged by entry times of zero, and by cutting a follow-up where nothing changes', () => {
    const time = [5, 8, 3, 9, 6, 2, 7]
    const event = [1, 1, 0, 1, 1, 1, 0]
    const x = [0.2, -1, 0.7, 0.1, 1.3, 0.9, -0.4]
    const plain = S.coxPh(S.coxData(time, event, x))
    const zero = S.coxPh(S.coxData(time, event, x, { entry: time.map(() => 0) }))
    close(zero.beta, plain.beta, 12)
    expect(zero.logLikelihood).toBeCloseTo(plain.logLikelihood, 12)
    // Subject 1 in three rows and subject 3 in two: the same follow-up.
    const cut = S.coxData(
      [5, 2.5, 6, 8, 3, 4, 9, 6, 2, 7],
      [1, 0, 0, 1, 0, 0, 1, 1, 1, 0],
      [0.2, -1, -1, -1, 0.7, 0.1, 0.1, 1.3, 0.9, -0.4],
      { entry: [0, 0, 2.5, 6, 0, 0, 4, 0, 0, 0], id: [0, 1, 1, 1, 2, 3, 3, 4, 5, 6] },
    )
    const split = S.coxPh(cut)
    close(split.beta, plain.beta, 10)
    expect(split.logLikelihood).toBeCloseTo(plain.logLikelihood, 10)
    close(split.baseline[0]?.cumulativeHazard ?? [], plain.baseline[0]?.cumulativeHazard ?? [], 10)
    expect(split.concordance).toBeCloseTo(plain.concordance, 12)
    expect(split.nSubjects).toBe(7)
  })

  it('reaches the same coefficients along the penalty path as its penalty vanishes', () => {
    const path = S.coxPath(cox(), { lambdas: [0.1, 0.01, 1e-9], tol: 1e-12 })
    // The path takes Breslow ties, so it ends at coxPh with Breslow ties.
    close(path.coefs.at(-1) ?? [], S.coxPh(cox(), { ties: 'breslow' }).beta, 5)
  })

  it('cross-validates by subject, so splitting the rows changes no score', () => {
    const n = 30
    const x = Array.from({ length: n }, (_, i) => [Math.sin(i * 1.7), Math.cos(i * 2.3)])
    const time = x.map((row, i) => 1 + ((i * 7) % 11) + (row[0] as number) * -0.5 + 0.6)
    const event = x.map((_, i) => (i % 4 === 0 ? 0 : 1))
    const whole = S.cvCoxPath(S.coxData(time, event, x), { folds: 3, nLambda: 8 })
    const ids = Array.from({ length: n }, (_, i) => i)
    const cuts = time.map((t) => t / 2)
    const halves = S.coxData([...cuts, ...time], [...ids.map(() => 0), ...event], [...x, ...x], {
      entry: [...ids.map(() => 0), ...cuts],
      id: [...ids, ...ids],
    })
    const split = S.cvCoxPath(halves, { folds: 3, nLambda: 8 })
    close(split.mean, whole.mean, 6)
  })

  it('refuses intervals that overlap and entries that are not before their time', () => {
    expect(() => S.coxData([4, 6], [0, 1], [1, 2], { entry: [0, 3], id: [0, 0] })).toThrow(/two rows at once/)
    expect(() => S.coxData([4, 6], [0, 1], [1, 2], { entry: [0, 6] })).toThrow(/must be in \[0, time\)/)
    expect(() => S.startStopRows({ time: [4] }, { id: [0], time: [2], x: [1] })).toThrow(/no covariate value/)
    expect(() => S.startStopRows({ time: [4] }, { id: [1], time: [0], x: [1] })).toThrow(/of subject 1/)
  })

  it('takes residuals over each row only', () => {
    const fit = S.coxPh(cox())
    const residuals = S.martingaleResiduals(cox(), fit)
    // Events less expected events sum to zero.
    expect(residuals.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 8)
  })
})

describe('start-stop rows and changing covariates', () => {
  it('splits at the changes within the follow-up and keeps fixed covariates', () => {
    const rows = S.startStopRows(
      { time: [8, 5], event: [1, 0], entry: [1, 0], x: [[10], [20]] },
      { id: [0, 0, 0, 1, 1], time: [0, 3, 9, 0, 2], x: [1, 2, 3, 4, 5] },
    )
    expect(Array.from(rows.id.data)).toEqual([0, 0, 1, 1])
    expect(Array.from(rows.entry.data)).toEqual([1, 3, 0, 2])
    expect(Array.from(rows.time.data)).toEqual([3, 8, 2, 5])
    expect(Array.from(rows.event.data)).toEqual([0, 1, 0, 0])
    expect(rows.x.shape).toEqual([4, 2])
    expect(Array.from(rows.x.data)).toEqual([10, 1, 10, 2, 20, 4, 20, 5])
  })

  it('follows the baseline hazard with the covariates in force', () => {
    const fit = S.coxPh(cox())
    const times = [1, 2, 4, 6, 8]
    const off = S.coxPredictSurvival(fit, [0.5, 0], times)
    close(S.coxPredictSurvivalChanging(fit, { from: [0], x: [[0.5, 0]] }, times), off, 12)
    const changed = S.coxPredictSurvivalChanging(
      fit,
      {
        from: [0, 4],
        x: [
          [0.5, 0],
          [0.5, 1],
        ],
      },
      times,
    )
    // Unchanged up to the switch at 4; after it the hazard increments are those of the switched covariates.
    close(changed.slice(0, 3), off.slice(0, 3), 12)
    const on = S.coxPredictSurvival(fit, [0.5, 1], times)
    expect(changed[4]).toBeCloseTo((off[2] as number) * ((on[4] as number) / (on[2] as number)), 12)
  })
})

describe('late entry in the other estimators', () => {
  it('counts a subject in Kaplan-Meier and Nelson-Aalen only once it has entered', () => {
    const km = S.kaplanMeier(DATA.time, DATA.event, { entry: DATA.entry })
    km.time.forEach((t, k) => {
      const atRisk = DATA.time.filter((end, i) => (DATA.entry[i] as number) < t && t <= end).length
      expect(km.atRisk[k]).toBe(atRisk)
    })
    const na = S.nelsonAalen(DATA.time, DATA.event, { entry: DATA.entry })
    expect(na.atRisk).toEqual(km.atRisk)
    const run = S.kaplanMeierAlgorithm(DATA.time, DATA.event, { entry: DATA.entry })
    const state = runAlgorithm(run, { seed: 0, maxSteps: DATA.time.length }).state
    expect(state.survival).toBeCloseTo(km.survival.at(-1) as number, 12)
  })
})
