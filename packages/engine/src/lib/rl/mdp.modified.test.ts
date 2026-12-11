import { describe, expect, it } from 'vitest'
import { randomMdpEnv } from '../../testing/rl-tabular.ts'
import { iterate, runAlgorithm } from '../trace/index.ts'
import {
  mdpFromEnv,
  modifiedPolicyIterationAlgorithm,
  policyEvaluation,
  policyIterationAlgorithm,
  valueIteration,
  valueIterationAlgorithm,
} from './mdp.ts'

const mdp = mdpFromEnv(randomMdpEnv(3, 5, 3), 0.9)
const closeTo = (a: ArrayLike<number>, b: ArrayLike<number>, digits: number): void => {
  expect(a.length).toBe(b.length)
  for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i] ?? Number.NaN, digits)
}

describe('modifiedPolicyIterationAlgorithm', () => {
  it('alternates an improvement with m sweeps and reports what each step did', () => {
    const states = Array.from(
      iterate(modifiedPolicyIterationAlgorithm(mdp, { m: 3 }), { maxSteps: 10 }),
      (r) => r.state,
    )
    const first = states[0]
    expect([first?.phase, first?.iteration, first?.changed, first?.delta]).toEqual(['evaluate', 0, 5, Infinity])
    const seen = states.slice(1).map((s) => (s.phase === 'improve' ? 'I' : String(s.sweeps)))
    expect(seen).toEqual(['I', '1', '2', '3', 'I', '1', '2', '3', 'I', '1'])
    expect(states[10]?.iteration).toBe(10)
  })

  it('with one sweep is value iteration: after k cycles the values are those of k backups', () => {
    const vi = Array.from(iterate(valueIterationAlgorithm(mdp), { maxSteps: 6 }), (r) => r.state)
    const mpi = Array.from(iterate(modifiedPolicyIterationAlgorithm(mdp, { m: 1 }), { maxSteps: 12 }), (r) => r.state)
    for (let k = 1; k <= 6; k++) closeTo(mpi[2 * k]?.V ?? [], vi[k]?.V ?? [], 12)
  })

  it('with many sweeps is policy iteration: the same policies, each evaluated exactly', () => {
    const m = 400
    const pi = Array.from(iterate(policyIterationAlgorithm(mdp), { maxSteps: 4 }), (r) => r.state)
    // Starting from the values of the starting policy makes the first improvement the same as policy iteration's.
    const start = policyEvaluation(mdp, pi[0]?.policy ?? [])
    const mpi = Array.from(
      iterate(modifiedPolicyIterationAlgorithm(mdp, { m, init: start }), { maxSteps: 4 * (m + 1) }),
      (r) => r.state,
    )
    for (let k = 1; k < pi.length; k++) {
      const improved = mpi[(k - 1) * (m + 1) + 1]
      expect(improved?.phase).toBe('improve')
      expect(Array.from(improved?.policy ?? [])).toEqual(Array.from(pi[k]?.policy ?? []))
      // After the m sweeps the values are those of the improved policy (the run ends at the improvement that changes nothing).
      const swept = mpi[k * (m + 1)]
      if (swept !== undefined) closeTo(swept.V, pi[k]?.V ?? [], 10)
      else expect(improved?.changed).toBe(0)
    }
  })

  it('converges to the optimal values and policy for every m, and from a warm start at once', () => {
    const optimal = valueIteration(mdp)
    for (const m of [1, 2, 5, 20]) {
      const run = runAlgorithm(modifiedPolicyIterationAlgorithm(mdp, { m }), { maxSteps: 5000 })
      expect(run.status, `m = ${m}`).toBe('converged')
      closeTo(run.state.V, optimal.V, 8)
      expect(Array.from(run.state.policy)).toEqual(optimal.policy)
    }
    const warm = runAlgorithm(
      modifiedPolicyIterationAlgorithm(mdp, { m: 2, init: optimal.V, policy: optimal.policy }),
      {
        maxSteps: 50,
      },
    )
    expect(warm.status).toBe('converged')
    expect(warm.state.iteration).toBeLessThan(8)
    expect(warm.state.changed).toBe(0)
  })

  it('refuses an m that is not a positive integer and inputs of the wrong size', () => {
    expect(() => modifiedPolicyIterationAlgorithm(mdp, { m: 0 })).toThrow(/positive integer/)
    expect(() => modifiedPolicyIterationAlgorithm(mdp, { m: 1.5 })).toThrow(/positive integer/)
    expect(() => modifiedPolicyIterationAlgorithm(mdp, { m: 2, policy: [0] })).toThrow(/5 entries/)
    expect(() => modifiedPolicyIterationAlgorithm(mdp, { m: 2, init: [0, 0] })).toThrow(/5 entries/)
  })
})
