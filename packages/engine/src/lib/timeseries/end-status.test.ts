import { describe, expect, it } from 'vitest'
import { fittedEnd } from '../estimator/members.ts'
import { runAlgorithm } from '../trace/index.ts'
import * as T from './index.ts'

const s = Array.from({ length: 64 }, (_, i) => Math.sin(i / 3) + ((i * 7) % 5) / 10)

describe('the end-status rule in time series', () => {
  it('counts and partial anytime runs end completed, with the reason', () => {
    const stamp = runAlgorithm(T.stampAlgorithm(s, 8, { percentage: 0.1 }), { maxSteps: 100000 })
    expect(stamp.status).toBe('completed')
    const scrump = runAlgorithm(T.scrumpAlgorithm(s, 8, { percentage: 0.1 }), { maxSteps: 100000 })
    expect(scrump.status).toBe('completed')
    const innovations = runAlgorithm(T.innovationsAlgorithm(T.autocovariance(s, 5)), { maxSteps: 100 })
    expect(innovations.status).toBe('completed')
    const order = runAlgorithm(T.arOrderAlgorithm(s, 4, 'aic'), { maxSteps: 100 })
    expect(order.status).toBe('completed')
  })

  it("params.converged is the run's own verdict", () => {
    const constant = Array.from({ length: 24 }, () => 7)
    const theta = T.thetaForecaster().fit({ x: constant })
    expect(fittedEnd(theta)?.status).toBe('diverged')
    expect(theta.params.converged).toBe(false)
    const wave = Array.from({ length: 60 }, (_, i) => (i % 20 < 10 ? 1 : -1) + 0.3 * Math.sin(i * 1.7))
    const markov = T.markovSwitchingForecaster().fit({ x: wave })
    const end = fittedEnd(markov)
    expect(markov.params.converged).toBe(end?.status === 'converged')
    if (end?.status === 'converged') expect(end.reason).toMatch(/gain of an EM step fell below/)
  })
})
