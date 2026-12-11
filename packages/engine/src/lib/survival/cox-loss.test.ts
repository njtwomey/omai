import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../autodiff/index.ts'
import { xy } from '../data/index.ts'
import { fit, Linear } from '../nn/index.ts'
import { sgd } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { tensor, toFlat, type Value } from '../tensor/index.ts'
import { coxData, coxPh, coxProblem } from './cox.ts'
import { breslowBaseline, coxLoss, coxLossObjective, coxLossPlan, coxScoreDerivatives } from './cox-loss.ts'

// Twelve subjects with tied times, censorings and two strata (hand-chosen, no random draw).
const time = [2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 10]
const event = [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1]
const x = [0.3, -0.5, 1.1, 0.2, -1.2, 0.8, 0.0, 0.9, -0.3, 1.5, -0.7, 0.4]
const strata = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
const events = 9

const value = (v: Value): number => toFlat(v)[0] ?? Number.NaN

describe('coxLoss', () => {
  for (const ties of ['breslow', 'efron'] as const) {
    it(`is the objective of coxProblem scaled to a mean per event (${ties})`, () => {
      const data = coxData(time, event, x)
      const beta = 0.7
      const eta = tensor(x.map((v) => v * beta))
      const problem = coxProblem(data, { ties })
      const objective = value(problem.objective(tensor([beta])))
      expect(value(coxLoss(eta, coxLossPlan(time, event), { ties }))).toBeCloseTo((objective * 12) / events, 12)
    })
  }

  it('matches coxProblem with strata', () => {
    const data = coxData(time, event, x, { strata })
    const problem = coxProblem(data, { ties: 'efron' })
    const eta = tensor(x.map((v) => -0.4 * v))
    const loss = value(coxLoss(eta, coxLossPlan(time, event, { strata })))
    expect(loss).toBeCloseTo((value(problem.objective(tensor([-0.4]))) * 12) / events, 12)
  })

  it('has the analytic gradient of the score with the risk-set weights', () => {
    // Two subjects with events at 1 and 2: the loss is log(e0 + e1) - eta0 + log(e1) - eta1 (all divided by 2).
    const plan = coxLossPlan([1, 2], [1, 1])
    const eta = [0.3, -0.2]
    const g = valueAndGrad((e: Value) => coxLoss(e, plan))(tensor(eta))
    const e0 = Math.exp(eta[0] ?? 0)
    const e1 = Math.exp(eta[1] ?? 0)
    expect(value(g.value)).toBeCloseTo((Math.log(e0 + e1) - (eta[0] ?? 0) + (eta[1] ?? 0) - (eta[1] ?? 0)) / 2, 12)
    const grad = toFlat(g.grad as Value)
    expect(grad[0]).toBeCloseTo((e0 / (e0 + e1) - 1) / 2, 12)
    expect(grad[1]).toBeCloseTo(e1 / (e0 + e1) / 2, 12)
  })

  it('has a gradient that agrees with central differences and sums to zero over the scores', () => {
    const plan = coxLossPlan(time, event, { strata })
    const eta = x.map((v) => 0.5 * v)
    const grad = toFlat(valueAndGrad((e: Value) => coxLoss(e, plan))(tensor(eta)).grad as Value)
    for (const i of [0, 4, 9]) {
      const up = eta.map((v, j) => (j === i ? v + 1e-6 : v))
      const down = eta.map((v, j) => (j === i ? v - 1e-6 : v))
      const numeric = (value(coxLoss(tensor(up), plan)) - value(coxLoss(tensor(down), plan))) / 2e-6
      expect(grad[i]).toBeCloseTo(numeric, 7)
    }
    // Adding a constant to every score of a stratum changes nothing, so the gradient sums to zero in each stratum.
    expect(grad.slice(0, 6).reduce((a, b) => a + b, 0)).toBeCloseTo(0, 12)
    expect(grad.slice(6).reduce((a, b) => a + b, 0)).toBeCloseTo(0, 12)
  })

  it('is invariant to a shift of the scores, and stable for large ones', () => {
    const plan = coxLossPlan(time, event)
    const eta = x.map((v) => v)
    const base = value(coxLoss(tensor(eta), plan))
    expect(value(coxLoss(tensor(eta.map((v) => v + 800)), plan))).toBeCloseTo(base, 9)
  })

  it('rejects a wrong number of scores and a sample without events', () => {
    expect(() => coxLoss(tensor([0, 1]), coxLossPlan([1, 2, 3], [1, 0, 1]))).toThrow(/2 scores for 3/)
    expect(() => coxLossPlan([1, 2], [0, 0])).toThrow(/at least one event/)
  })
})

describe('breslowBaseline', () => {
  it('is the baseline of coxPh at its linear predictor, stratum by stratum', () => {
    const data = coxData(time, event, x, { strata })
    const fit = coxPh(data, { ties: 'breslow' })
    const eta = x.map((v) => v * (fit.beta[0] ?? 0))
    const baseline = breslowBaseline(eta, time, event, { strata })
    expect(baseline.length).toBe(2)
    for (const [s, b] of baseline.entries()) {
      expect(b.time).toEqual(fit.baseline[s]?.time)
      for (const [k, h] of b.cumulativeHazard.entries())
        expect(h).toBeCloseTo(fit.baseline[s]?.cumulativeHazard[k] ?? Number.NaN, 12)
    }
  })

  it('is the Nelson-Aalen estimate at zero scores', () => {
    const [b] = breslowBaseline([0, 0, 0, 0], [1, 2, 3, 4], [1, 1, 0, 1])
    expect(b?.time).toEqual([1, 2, 4])
    expect(b?.cumulativeHazard[0]).toBeCloseTo(1 / 4, 14)
    expect(b?.cumulativeHazard[1]).toBeCloseTo(1 / 4 + 1 / 3, 14)
    expect(b?.cumulativeHazard[2]).toBeCloseTo(1 / 4 + 1 / 3 + 1, 14)
  })
})

describe('coxLossObjective', () => {
  it('equals coxLoss on the columns of the target and is 0 for a batch without events', () => {
    const target = tensor(time.map((t, i) => [t, event[i] ?? 0]))
    const eta = tensor(x.map((v) => [v]))
    const objective = coxLossObjective({ ties: 'breslow' })
    expect(value(objective(eta, target))).toBeCloseTo(
      value(coxLoss(tensor(x), coxLossPlan(time, event), { ties: 'breslow' })),
      14,
    )
    expect(value(objective(eta, tensor(time.map((t) => [t, 0]))))).toBe(0)
  })

  it('trains a linear model with nn.fit towards the coxPh coefficient', () => {
    const target = tensor(time.map((t, i) => [t, event[i] ?? 0]))
    const model = new Linear(1, 1, { key: key(0), bias: false })
    const result = fit(model, xy(tensor(x.map((v) => [v])), target), {
      loss: coxLossObjective({ ties: 'efron' }),
      optimizer: sgd({ learningRate: 0.5 }),
      epochs: 60,
      batchSize: 12,
    })
    expect(result.losses.at(-1)).toBeLessThan(result.losses[0] ?? 0)
    const optimum = coxPh(coxData(time, event, x)).beta[0] ?? 0
    expect(Math.abs((toFlat(model.params['weight'] as Value)[0] ?? 0) - optimum)).toBeLessThan(0.2)
  })
})

describe('coxScoreDerivatives', () => {
  it('is the log-likelihood and the gradient that autodiff gives for the Breslow loss, with strata and ties', () => {
    const plan = coxLossPlan(time, event, { strata })
    const eta = x.map((v) => 0.6 * v)
    const d = coxScoreDerivatives(eta, plan)
    const auto = valueAndGrad((e: Value) => coxLoss(e, plan, { ties: 'breslow' }))(tensor(eta))
    expect(d.logLikelihood).toBeCloseTo(-value(auto.value) * events, 11)
    for (const [i, g] of toFlat(auto.grad as Value).entries()) expect(d.gradient[i]).toBeCloseTo(-g * events, 11)
  })

  it('has the diagonal of the Hessian that central differences of the gradient give', () => {
    const plan = coxLossPlan(time, event, { strata })
    const eta = x.map((v) => 0.4 * v)
    const d = coxScoreDerivatives(eta, plan)
    for (const i of [0, 3, 7, 10]) {
      const up =
        coxScoreDerivatives(
          eta.map((v, j) => (j === i ? v + 1e-5 : v)),
          plan,
        ).gradient[i] ?? 0
      const down =
        coxScoreDerivatives(
          eta.map((v, j) => (j === i ? v - 1e-5 : v)),
          plan,
        ).gradient[i] ?? 0
      expect(d.weight[i]).toBeCloseTo(-(up - down) / 2e-5, 6)
    }
  })

  it('has martingale residuals that sum to zero within each stratum and a gradient of zero scores by hand', () => {
    const plan = coxLossPlan([1, 2, 3], [1, 1, 1])
    const d = coxScoreDerivatives([0, 0, 0], plan)
    // Risk sets of 3, 2 and 1: the residuals are 1 - 1/3, 1 - 1/3 - 1/2 and 1 - 1/3 - 1/2 - 1.
    expect(Array.from(d.gradient)).toEqual([2 / 3, 1 / 6, -5 / 6].map((v) => expect.closeTo(v, 12)))
    expect(d.gradient.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 12)
  })
})
