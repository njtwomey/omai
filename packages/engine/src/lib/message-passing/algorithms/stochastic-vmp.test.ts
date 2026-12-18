import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { decodeState, runAlgorithm, stateFromJson, stateToJson } from '../../trace/index.ts'
import { compileGraph, type FactorGraphSpec } from '../core/index.ts'
import { beliefOf, marginalsOf } from '../engine/index.ts'
import { defaultOperators } from '../operators/index.ts'
import { vmpAlgorithm } from './named.ts'
import {
  partitionGraph,
  type StochasticVmpState,
  stochasticVmpAlgorithm,
  stochasticVmpLocals,
  sviGraphRate,
} from './stochastic-vmp.ts'

const ops = defaultOperators()
const GROUPS = 12
const PER = 3
const TAU_THETA = 2
const TAU_Y = 4
const PRIOR_PRECISION = 0.05

/** A Gaussian hierarchy: a global mean mu, an effect theta_j per group, and PER observations per group. */
function hierarchy(): FactorGraphSpec {
  const e = toFlat(normal(key(7), [GROUPS * PER]))
  const shift = toFlat(normal(key(8), [GROUPS]))
  const groups = [...shift.keys()]
  return {
    variables: [
      { name: 'mu', family: { kind: 'gaussian' } },
      ...groups.map((j) => ({ name: `theta${j}`, family: { kind: 'gaussian' as const } })),
      ...groups.flatMap((j) =>
        [...e.slice(j * PER, (j + 1) * PER).keys()].map((i) => ({
          name: `y${j}_${i}`,
          family: { kind: 'gaussian' as const },
          observed: 1.5 + 0.8 * (shift[j] as number) + (e[j * PER + i] as number) * 0.5,
        })),
      ),
    ],
    factors: [
      { operator: 'prior', args: ['mu'], params: { eta: [0, PRIOR_PRECISION] } },
      ...groups.flatMap((j) => [
        { operator: 'gaussian', args: [`theta${j}`, 'mu'], params: { precision: TAU_THETA } },
        ...[...Array(PER).keys()].map((i) => ({
          operator: 'gaussian',
          args: [`y${j}_${i}`, `theta${j}`],
          params: { precision: TAU_Y },
        })),
      ]),
    ],
  }
}

const graph = compileGraph(hierarchy(), ops)
const mu = g_index('mu')
function g_index(name: string): number {
  return graph.index.get(name) as number
}

describe('the graph is split into a global and rows', () => {
  const p = partitionGraph(graph, ['mu'])
  it('has a row per group and one global factor (the prior)', () => {
    expect(p.rows.length).toBe(GROUPS)
    expect(p.globalFactors).toEqual([0])
    expect(p.rows.every((r) => r.variables.length === 1 && r.factors.length === 1 + PER)).toBe(true)
    expect(p.globals).toEqual([mu])
  })
  it('refuses what it cannot split', () => {
    expect(() => partitionGraph(graph, ['nope'])).toThrow(/is not a variable of the graph/)
    expect(() => partitionGraph(graph, ['y0_0'])).toThrow(/is observed/)
  })
  it('with every latent global the observations are the rows: one data factor each, the links among globals stay global', () => {
    const all = partitionGraph(graph, ['mu', ...[...Array(GROUPS).keys()].map((j) => `theta${j}`)])
    expect(all.rows.length).toBe(GROUPS * PER)
    expect(all.rows.every((r) => r.variables.length === 0 && r.factors.length === 1)).toBe(true)
    // the prior of mu and the GROUPS factors theta_j | mu
    expect(all.globalFactors.length).toBe(1 + GROUPS)
    const noData = compileGraph(
      {
        variables: [{ name: 'm', family: { kind: 'gaussian' } }],
        factors: [{ operator: 'prior', args: ['m'], params: { eta: [0, 1] } }],
      },
      ops,
    )
    expect(() => partitionGraph(noData, ['m'])).toThrow(/no rows to sample/)
  })
})

describe('the rate schedules', () => {
  it('are (t + tau)^-kappa, the constant 1 / tau and one', () => {
    expect(sviGraphRate('robbins-monro', 0, 1, 0.7)).toBe(1)
    expect(sviGraphRate('robbins-monro', 7, 1, 0.5)).toBeCloseTo(1 / Math.sqrt(8), 14)
    expect(sviGraphRate('robbins-monro', 0, 0.25, 0.7)).toBe(1)
    expect(sviGraphRate('constant', 5, 4, 0.7)).toBe(0.25)
    expect(sviGraphRate('unit', 5, 4, 0.7)).toBe(1)
  })
})

describe('stochastic variational message passing over a Gaussian hierarchy', () => {
  const batchFixed = (() => {
    const r = runAlgorithm(vmpAlgorithm(graph, { tol: 1e-14, maxSweeps: 500 }), { maxSteps: 500 })
    expect(r.status).toBe('converged')
    return r.state
  })()
  const exactMu = (() => {
    // The exact posterior of mu: the thetas integrate out, each group's mean of observations has precision tauY PER and
    // a prior precision around mu of tauTheta, so a group gives the mean of its observations a precision
    // 1 / (1 / tauTheta + 1 / (tauY PER)); the posterior precision is the prior's plus GROUPS times it.
    const ys = graph.variables.filter((v) => v.name.startsWith('y')).map((v) => v.observed as number)
    const means = [...Array(GROUPS).keys()].map(
      (j) => ys.slice(j * PER, (j + 1) * PER).reduce((a, b) => a + b, 0) / PER,
    )
    const w = 1 / (1 / TAU_THETA + 1 / (TAU_Y * PER))
    const precision = PRIOR_PRECISION + GROUPS * w
    return { mean: (w * means.reduce((a, b) => a + b, 0)) / precision, precision }
  })()

  it('batch variational message passing has the exact mean of the global and a narrower spread', () => {
    const m = marginalsOf(graph, batchFixed)['mu'] as Record<string, number>
    expect(m['mean']).toBeCloseTo(exactMu.mean, 8)
    expect(m['precision']).toBeGreaterThan(exactMu.precision)
  })

  it('with the whole data, rate one and one local sweep a step is one sweep of the batch algorithm, exactly', () => {
    const alg = stochasticVmpAlgorithm(graph, { globals: ['mu'], schedule: 'unit', localSweeps: 1, elboEvery: 0 })
    const s1 = runAlgorithm(alg, { maxSteps: 1, seed: 0 }).state
    // The same sweep as a custom order of the batch algorithm: the messages of the global factors, the local messages in factor
    // order, then the messages to the global variable.
    const priorEdges = [[0, 0]] as [number, number][]
    const local = graph.factors.flatMap((f) =>
      f.ports.flatMap((p, q): [number, number][] => (p.edge >= 0 && p.variable !== mu ? [[f.index, q]] : [])),
    )
    const toGlobal =
      graph.variables[mu]?.edges.map(
        (e) => [graph.edges[e]?.factor as number, graph.edges[e]?.port as number] as [number, number],
      ) ?? []
    const one = runAlgorithm(
      vmpAlgorithm(graph, { schedule: 'custom', order: [...priorEdges, ...local, ...toGlobal], maxSweeps: 1 }),
      {
        maxSteps: 1,
      },
    ).state
    expect(marginalsOf(graph, s1)).toEqual(marginalsOf(graph, one))
    expect([...beliefOf(graph, s1.messages, mu)]).toEqual([...beliefOf(graph, one.messages, mu)])
  })

  it('with the whole data and rate one it reaches the batch fixed point in a few steps', () => {
    const r = runAlgorithm(
      stochasticVmpAlgorithm(graph, { globals: ['mu'], schedule: 'unit', localSweeps: 1, elboEvery: 0, tol: 1e-12 }),
      { maxSteps: 200, seed: 0 },
    )
    expect(r.status).toBe('converged')
    const a = beliefOf(graph, r.state.messages, mu)
    const b = beliefOf(graph, batchFixed.messages, mu)
    expect(a[0]).toBeCloseTo(b[0] as number, 8)
    expect(a[1]).toBeCloseTo(b[1] as number, 8)
  })

  it('on minibatches of 3 rows it converges to the batch fixed point: natural parameters within 2% after 4000 steps', () => {
    const r = runAlgorithm(
      stochasticVmpAlgorithm(graph, { globals: ['mu'], batch: 3, localSweeps: 1, elboEvery: 0, tau: 1, kappa: 0.75 }),
      { maxSteps: 4000, seed: 3 },
    )
    const a = beliefOf(graph, r.state.messages, mu)
    const b = beliefOf(graph, batchFixed.messages, mu)
    expect(Math.abs((a[1] as number) / (b[1] as number) - 1)).toBeLessThan(0.02)
    expect(Math.abs((a[0] as number) / (b[0] as number) - 1)).toBeLessThan(0.02)
    expect(r.state.batch.length).toBe(3)
  })

  it('the local beliefs of every row at the end are the batch ones, within the same tolerance', () => {
    const r = runAlgorithm(
      stochasticVmpAlgorithm(graph, { globals: ['mu'], batch: 3, localSweeps: 1, elboEvery: 0, kappa: 0.75 }),
      { maxSteps: 4000, seed: 3 },
    )
    const done = stochasticVmpLocals(graph, ['mu'], r.state, 3)
    const a = marginalsOf(graph, done)
    const b = marginalsOf(graph, batchFixed)
    for (let j = 0; j < GROUPS; j++) {
      expect(Math.abs((a[`theta${j}`]?.['mean'] as number) - (b[`theta${j}`]?.['mean'] as number))).toBeLessThan(0.02)
      expect(a[`theta${j}`]?.['variance'] as number).toBeCloseTo(b[`theta${j}`]?.['variance'] as number, 10)
    }
  })

  it('the full-data bound rises toward the batch bound', () => {
    const r = runAlgorithm(
      stochasticVmpAlgorithm(graph, { globals: ['mu'], batch: 3, localSweeps: 2, elboEvery: 50 }),
      {
        maxSteps: 1500,
        seed: 5,
      },
    )
    const early = runAlgorithm(
      stochasticVmpAlgorithm(graph, { globals: ['mu'], batch: 3, localSweeps: 2, elboEvery: 1 }),
      {
        maxSteps: 1,
        seed: 5,
      },
    )
    const final = (r.state as StochasticVmpState).elbo
    expect(Number.isFinite(final)).toBe(true)
    expect(final).toBeGreaterThan((early.state as StochasticVmpState).elbo)
  })

  it('the same seed gives the same run, a different one a different batch, and a state serialises and resumes', () => {
    const alg = stochasticVmpAlgorithm(graph, { globals: ['mu'], batch: 3, localSweeps: 1, elboEvery: 0 })
    const a = runAlgorithm(alg, { maxSteps: 30, seed: 1 }).state
    const b = runAlgorithm(alg, { maxSteps: 30, seed: 1 }).state
    const c = runAlgorithm(alg, { maxSteps: 30, seed: 2 }).state
    expect(beliefOf(graph, a.messages, mu)).toEqual(beliefOf(graph, b.messages, mu))
    expect(beliefOf(graph, a.messages, mu)).not.toEqual(beliefOf(graph, c.messages, mu))
    const restored = decodeState(alg, stateToJson(a)) as StochasticVmpState
    expect(restored.t).toBe(30)
    expect(stateFromJson(stateToJson(a))).toBeDefined()
  })

  it('a graph whose latents are all global has no local pass: the locals of a run are the run itself, and its belief is exact', () => {
    const allGlobal = compileGraph(
      {
        variables: [
          { name: 'm', family: { kind: 'gaussian' } },
          { name: 'y1', family: { kind: 'gaussian' }, observed: 1 },
          { name: 'y2', family: { kind: 'gaussian' }, observed: 3 },
        ],
        factors: [
          { operator: 'prior', args: ['m'], params: { eta: [0, 0.05] } },
          { operator: 'gaussian', args: ['y1', 'm'], params: { precision: 1 } },
          { operator: 'gaussian', args: ['y2', 'm'], params: { precision: 1 } },
        ],
      },
      ops,
    )
    const r = runAlgorithm(
      stochasticVmpAlgorithm(allGlobal, { globals: ['m'], batch: 0, schedule: 'unit', elboEvery: 0 }),
      { maxSteps: 5, seed: 0 },
    )
    expect(stochasticVmpLocals(allGlobal, ['m'], r.state)).toBe(r.state)
    const belief = marginalsOf(allGlobal, r.state)['m']
    expect(belief?.['mean'] as number).toBeCloseTo(4 / 2.05, 10)
    expect(belief?.['variance'] as number).toBeCloseTo(1 / 2.05, 10)
  })

  it('refuses a global with no prior and a bad batch', () => {
    const noPrior = compileGraph(
      {
        variables: [
          { name: 'm', family: { kind: 'gaussian' } },
          { name: 'a', family: { kind: 'gaussian' } },
          { name: 'ya', family: { kind: 'gaussian' }, observed: 1 },
        ],
        factors: [
          { operator: 'gaussian', args: ['a', 'm'], params: { precision: 1 } },
          { operator: 'gaussian', args: ['ya', 'a'], params: { precision: 1 } },
        ],
      },
      ops,
    )
    expect(() => stochasticVmpAlgorithm(noPrior, { globals: ['m'] })).toThrow(/m has no factor of its own/)
    expect(() => stochasticVmpAlgorithm(graph, { globals: ['mu'], batch: -1 })).toThrow(/count of rows/)
    expect(() => stochasticVmpAlgorithm(graph, { globals: ['mu'], localSweeps: 0 })).toThrow(/localSweeps/)
  })
})
