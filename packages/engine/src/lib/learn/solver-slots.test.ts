import { describe, expect, it } from 'vitest'
import { smoothSolverConfig } from '../optim/index.ts'
import { toFlat } from '../tensor/index.ts'
import { betaCalibration, plattScaling } from './calibration.ts'
import { entropyMinimisation } from './semi-supervised.ts'
import { bagData, labelProportionClassifier, meanMapClassifier, puClassifier } from './weak-supervision.ts'

// A model is an objective and the solver a slot (review P2-D6, P2-11, P2-14): the weakly and semi-supervised linear
// models take any solver of smoothSolvers, the budget their end names is the one given, and the Newton fits of Platt
// and beta calibration end with a status in their parameters.
type Events = readonly {
  readonly type: string
  readonly runId: string
  readonly status?: string
  readonly reason?: string
}[]
const endOf = (fitted: unknown): Events[number] | undefined => {
  const events = (fitted as { run: { events: Events } }).run.events
  const root = events.find((e) => e.type === 'run')?.runId
  return events.find((e) => e.type === 'end' && e.runId === root)
}
const bfgs = smoothSolverConfig({ kind: 'bfgs' })
const xs = [[-2], [-1.8], [2], [1.9], [-2.1], [2.2], [-1.9], [2.1]]
const bags = bagData(xs, [0, 0, 0, 0, 1, 1, 1, 1], {
  proportions: [
    [0.75, 0.25],
    [0.25, 0.75],
  ],
})
const semi = { x: [[-3], [-2.5], [-2], [2], [2.5], [3], [-1.9], [1.9]], y: [0, -1, -1, -1, -1, 1, -1, -1] }
const pu = { x: [[2], [2.5], [3], [-2], [-2.5], [-3], [2.2], [-2.2]], y: [1, 1, 0, 0, 0, 0, 0, 0] }

describe('the solver is a slot', () => {
  it('each model takes a solver of smoothSolvers and lists it in its space', () => {
    const models = [
      { est: puClassifier({ prior: 0.4 }), data: pu },
      { est: labelProportionClassifier({ l2: 0.01 }), data: bags },
      { est: meanMapClassifier({ l2: 0.1 }), data: bags },
      { est: entropyMinimisation(), data: semi },
    ]
    for (const { est, data } of models) {
      expect(Object.keys((est.hyperSpace as { spaces: object }).spaces)).toContain('solver')
      const byDefault = toFlat(est.fit(data).predict([[-3], [3]]))
      const byBfgs = toFlat(
        est
          .with({ solver: bfgs })
          .fit(data)
          .predict([[-3], [3]]),
      )
      expect(byBfgs).toEqual(byDefault)
    }
  })

  it('a fit stopped by its budget names the budget the user gave', () => {
    const end = endOf(entropyMinimisation({ maxIterations: 3 }).fit(semi))
    expect(end?.status).toBe('completed')
    expect(end?.reason).toContain('(3)')
  })
})

describe('the Newton fits of the calibration maps end with a status', () => {
  it('Platt scaling and beta calibration say they converged', () => {
    const platt = plattScaling([-2, -1, 1, 2, 0.5, -0.5], [0, 0, 1, 1, 0, 1])
    expect(platt.params.status).toBe('converged')
    expect(platt.params.iterations).toBeGreaterThan(0)
    const beta = betaCalibration([0.1, 0.3, 0.6, 0.9, 0.2, 0.8], [0, 0, 1, 1, 1, 0])
    expect(beta.params.status).toBe('converged')
  })

  it('a separable fit to the labels returns the steep map it reached, with the words of its stop', () => {
    const map = plattScaling([-2, -1, 1, 2], [0, 0, 1, 1], { targets: 'labels' })
    expect(map.params.a).toBeLessThan(-5)
    expect(map.params.iterations).toBeLessThanOrEqual(100)
    expect(typeof map.params.reason).toBe('string')
  })
})
