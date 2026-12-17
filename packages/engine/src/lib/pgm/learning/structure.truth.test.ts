import { describe, expect, it } from 'vitest'
import { generate, tableRows } from '../../data/index.ts'
import { bayesNetSamples } from '../../datasets/index.ts'
import { key } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { observedRun } from '../../trace/index.ts'
import * as P from '../index.ts'
import * as L from './index.ts'

/** Rows drawn from a textbook network, and the network they came from. */
const study = (network: string, samples: number, seed = 0) => {
  const { data, truth } = generate(bayesNetSamples, { key: key(seed), knobs: { network, samples } })
  return { rows: tableRows(data), bn: truth.extra?.['network'] as P.BayesNet }
}
const distance = (g: P.Dag | L.Pdag, bn: P.BayesNet): number =>
  L.structuralHammingDistance('kind' in g && g.kind === 'pdag' ? g : L.cpdag(g as P.Dag), L.cpdag(bn))

describe('structure learning against textbook networks', () => {
  it('hill climbing records its distance to the truth, from the whole truth at the start to one arc of Asia', () => {
    const { rows, bn } = study('asia', 10_000, 1)
    const run = observedRun(
      L.hillClimbAlgorithm(rows, { truth: bn }),
      L.hillClimbChannels,
      { shd: true },
      { maxSteps: 100 },
    )
    const shd = Array.from(toFlat(run.observed.shd.values))
    expect(shd[0]).toBe(8)
    expect(shd.at(-1)).toBeLessThanOrEqual(1)
    const learned = L.hillClimb(rows, { truth: bn })
    expect(shd.at(-1)).toBe(distance(learned.dag, bn))
    expect(run.status).toBe('converged')
    // The truth does not steer the search.
    expect(L.hillClimb(rows).dag).toEqual(learned.dag)
  })

  it('the PC algorithm finds the class of the burglary and Asia networks from enough rows', () => {
    const burglary = study('burglary', 10_000)
    expect(distance(L.pc(burglary.rows).cpdag, burglary.bn)).toBe(0)
    const asia = study('asia', 10_000, 1)
    expect(distance(L.pc(asia.rows).cpdag, asia.bn)).toBeLessThanOrEqual(1)
  })

  it('more rows bring the burglary network closer', () => {
    const at = (samples: number): number => {
      const { rows, bn } = study('burglary', samples)
      return distance(L.pc(rows).cpdag, bn)
    }
    expect(at(500)).toBeGreaterThan(at(10_000))
  })

  it('a truth over other variables is refused', () => {
    const { rows } = study('asia', 50)
    expect(() => L.hillClimbAlgorithm(rows, { truth: P.textbookNetworks.make({ kind: 'student' }) })).toThrow(
      /variables of the data/,
    )
  })
})
