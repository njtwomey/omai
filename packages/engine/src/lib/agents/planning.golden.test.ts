import { describe, expect, it, vi } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { makeCliffWalking, makeFrozenLake, makeTaxi } from '../environments/index.ts'
import { key } from '../random/index.ts'
import type { Env } from '../rl/index.ts'
import { type Tensor, tensor, toArray } from '../tensor/index.ts'
import { policyIterationAgent, valueIterationAgent } from './planning.ts'

// The planners solve the model in init; Taxi's 500 states take a second or two on a loaded machine.
vi.setConfig({ testTimeout: 60_000 })

function build(p: Readonly<Record<string, unknown>>): Env<number, number, number> {
  if (p['env'] === 'CliffWalking-v1') return makeCliffWalking({ isSlippery: p['is_slippery'] === true })
  if (p['env'] === 'Taxi-v4') return makeTaxi()
  return makeFrozenLake(p['map_name'] === '8x8' ? { mapName: '8x8' } : {})
}

// The rl/mdp fixture holds V* and Q* of each gymnasium table, by numpy's value iteration to 1e-13.
const fixtures = loadFixture('rl/mdp').cases
const qOf = (name: string): number[][] => {
  const c = fixtures.find((x) => x.name === name)
  if (c === undefined) throw new Error(`no fixture ${name}`)
  return toArray(decode(c.output) as Tensor) as number[][]
}

describe("the planner agents' greedy policies against gymnasium's tables", () => {
  for (const c of fixtures.filter((x) => x.fn === 'valueIteration')) {
    const gamma = c.params['gamma'] as number
    const problem = c.name.split('/')[0] as string
    // Policy iteration needs a terminating start policy at gamma = 1, and Taxi is left to value iteration.
    const planners =
      gamma === 1 || c.params['env'] === 'Taxi-v4' ? ['valueIteration'] : ['valueIteration', 'policyIteration']
    for (const planner of planners) {
      it(`${problem}/${planner}`, () => {
        const env = build(c.params)
        const make = planner === 'valueIteration' ? valueIterationAgent : policyIterationAgent
        const agent = make(env, { gamma, tol: 1e-13 })
        const state = agent.init(key(0))
        expectMatches(tensor([...state.V]), c.output, 1e-9, 1e-9, c.name)
        // Every greedy action is optimal: its value is the best in Q*, so ties may go either way.
        const Q = qOf(`${problem}/Q`)
        const gaps = Q.map((row, s) => Math.max(...row) - (row[agent.greedy(state, s)] ?? Number.NaN))
        expect(Math.max(...gaps)).toBeLessThan(1e-8)
      })
    }
  }
})
