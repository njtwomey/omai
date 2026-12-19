import { describe, it, vi } from 'vitest'
import { expectMatches, loadFixture } from '../../testing/golden.ts'
import { makeCliffWalking, makeFrozenLake, makeTaxi } from '../environments/index.ts'
import { tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import type { Env } from './env.ts'
import {
  mdpFromEnv,
  modifiedPolicyIterationAlgorithm,
  occupancyMeasure,
  policyEvaluation,
  policyIteration,
  qFromV,
  valueIteration,
} from './mdp.ts'

// Learning runs take seconds alone; the timeout only guards against a heavily loaded machine.
vi.setConfig({ testTimeout: 60_000 })

function build(p: Readonly<Record<string, unknown>>): Env<number, number, number> {
  if (p['env'] === 'CliffWalking-v1') return makeCliffWalking({ isSlippery: p['is_slippery'] === true })
  if (p['env'] === 'Taxi-v4') return makeTaxi()
  return makeFrozenLake(p['map_name'] === '8x8' ? { mapName: '8x8' } : {})
}

describe('tabular MDP solutions against numpy Bellman equations on gymnasium tables', () => {
  for (const c of loadFixture('rl/mdp').cases) {
    it(c.name, () => {
      const gamma = c.params['gamma'] as number
      const mdp = mdpFromEnv(build(c.params), gamma)
      const nA = mdp.nActions
      const uniform = Array.from({ length: mdp.nStates }, () => new Array<number>(nA).fill(1 / nA))
      let got: number[] | number[][]
      switch (c.fn) {
        case 'valueIteration':
          got = valueIteration(mdp, { tol: 1e-13 }).V
          break
        case 'qFromV':
          got = qFromV(mdp, valueIteration(mdp, { tol: 1e-13 }).V)
          break
        case 'policyEvaluation':
          got = policyEvaluation(mdp, (c.params['policy'] as number[] | undefined) ?? uniform)
          break
        default:
          got = occupancyMeasure(mdp, uniform).state
      }
      expectMatches(tensor(got), c.output, c.rtol, c.atol, c.name)
    })
  }

  it('policy iteration reaches the value-iteration fixed point', () => {
    for (const c of loadFixture('rl/mdp').cases.filter((x) => x.fn === 'valueIteration')) {
      const gamma = c.params['gamma'] as number
      // Policy iteration needs a terminating start policy when gamma = 1, and Taxi's 500-state exact evaluations are
      // slow; value iteration covers both.
      if (gamma === 1 || c.params['env'] === 'Taxi-v4') continue
      const mdp = mdpFromEnv(build(c.params), gamma)
      expectMatches(tensor(policyIteration(mdp).V), c.output, 1e-9, 1e-9, c.name)
    }
  })

  it('modified policy iteration reaches the value-iteration fixed point', () => {
    for (const c of loadFixture('rl/mdp').cases.filter((x) => x.fn === 'valueIteration')) {
      const gamma = c.params['gamma'] as number
      // As above: gamma = 1 needs a terminating start policy, and Taxi is left to value iteration.
      if (gamma === 1 || c.params['env'] === 'Taxi-v4') continue
      const mdp = mdpFromEnv(build(c.params), gamma)
      const run = runAlgorithm(modifiedPolicyIterationAlgorithm(mdp, { m: 50, tol: 1e-13 }), { maxSteps: 10_000 })
      expectMatches(tensor(Array.from(run.state.V)), c.output, 1e-9, 1e-9, c.name)
    }
  })
})
