import { describe, expect, it } from 'vitest'
import { inv } from '../../numerics/linalg/index.ts'
import { fromStorage, toFlat } from '../../tensor/index.ts'
import { decodeState, runAlgorithm, stateFromJson, stateToJson } from '../../trace/index.ts'
import { compileGraph, type FactorGraphSpec, type FactorSpec } from '../core/index.ts'
import { marginalsOf } from '../engine/index.ts'
import { defaultOperators } from '../operators/index.ts'
import { vmpAlgorithm } from './named.ts'
import { gaussianBlocks, structuredMarginals, structuredVmpAlgorithm } from './structured.ts'

const ops = defaultOperators()
const gauss = (name: string) => ({ name, family: { kind: 'gaussian' as const } })
const inverse = (a: readonly number[], n: number): number[] =>
  toFlat(inv(fromStorage(Float64Array.from(a), [n, n], 'float64')))
const matvec = (a: readonly number[], x: readonly number[]): number[] =>
  x.map((_, i) => x.reduce((s, v, j) => s + (a[i * x.length + j] as number) * v, 0))

/** A Gaussian with unit variances and correlation rho, shifted to `mean`, as one `gaussian-joint` factor. */
const bivariate = (rho: number, mean: readonly [number, number]): FactorGraphSpec => {
  const d = 1 - rho * rho
  const J = [1 / d, -rho / d, -rho / d, 1 / d]
  return {
    variables: [gauss('a'), gauss('b')],
    factors: [{ operator: 'gaussian-joint', args: ['a', 'b'], params: { h: matvec(J, mean), J } }],
  }
}

const sd = (m: ReturnType<typeof marginalsOf>, name: string): number => Math.sqrt(m[name]?.['variance'] as number)

describe('structured variational message passing: a correlated bivariate Gaussian', () => {
  for (const rho of [0.3, 0.8, -0.95]) {
    it(`rho ${rho}: mean field has sd ratio sqrt(1 - rho^2), one group recovers the covariance to 1e-8`, () => {
      const g = compileGraph(bivariate(rho, [1, -2]), ops)
      // A start message of N(0, 1) on both ports: the variational rule reads the mean of the other variable, which a flat message has not.
      const initial = [
        { factor: 0, port: 0, eta: [0, 1] },
        { factor: 0, port: 1, eta: [0, 1] },
      ]
      const mf = runAlgorithm(vmpAlgorithm(g, { tol: 1e-13, maxSweeps: 2000, initial }), { maxSteps: 2000 })
      const m = marginalsOf(g, mf.state)
      // Closed form: the mean-field precision of each variable is the diagonal of the precision, 1 / (1 - rho^2).
      expect(sd(m, 'a')).toBeCloseTo(Math.sqrt(1 - rho * rho), 8)
      expect(sd(m, 'b')).toBeCloseTo(Math.sqrt(1 - rho * rho), 8)
      expect(m['a']?.['mean']).toBeCloseTo(1, 7)
      expect(m['b']?.['mean']).toBeCloseTo(-2, 7)

      const st = runAlgorithm(structuredVmpAlgorithm(g, { groups: [['a', 'b']] }), { maxSteps: 20 })
      expect(st.status).toBe('converged')
      const joint = structuredMarginals(st.state)[0]
      expect(joint?.variables).toEqual(['a', 'b'])
      const exact = [1, rho, rho, 1]
      for (const [i, v] of exact.entries()) expect(Math.abs((joint?.covariance[i] as number) - v)).toBeLessThan(1e-8)
      expect(Math.abs((joint?.mean[0] as number) - 1)).toBeLessThan(1e-8)
      expect(Math.abs((joint?.mean[1] as number) + 2)).toBeLessThan(1e-8)
      // The marginals every other factor sees are the group's.
      const sm = marginalsOf(g, st.state)
      expect(sd(sm, 'a')).toBeCloseTo(1, 8)
    })
  }

  it('groups discovered from the gaussian-joint factor are the same group', () => {
    const g = compileGraph(bivariate(0.8, [0, 0]), ops)
    expect(gaussianBlocks(g)).toEqual([['a', 'b']])
    const auto = runAlgorithm(structuredVmpAlgorithm(g), { maxSteps: 20 })
    const named = runAlgorithm(structuredVmpAlgorithm(g, { groups: [['a', 'b']] }), { maxSteps: 20 })
    expect(structuredMarginals(auto.state)).toEqual(structuredMarginals(named.state))
  })

  it('with no group it is variational message passing: the same beliefs to the last digit', () => {
    const g = compileGraph(
      {
        variables: [gauss('x'), gauss('y'), { name: 'o', family: { kind: 'gaussian' }, observed: 1.5 }],
        factors: [
          { operator: 'prior', args: ['x'], params: { eta: [0, 0.5] } },
          { operator: 'gaussian', args: ['y', 'x'], params: { precision: 3 } },
          { operator: 'gaussian', args: ['o', 'y'], params: { precision: 2 } },
        ],
      },
      ops,
    )
    const a = runAlgorithm(vmpAlgorithm(g), { maxSteps: 100 })
    const b = runAlgorithm(structuredVmpAlgorithm(g, { groups: [] }), { maxSteps: 100 })
    expect(marginalsOf(g, b.state)).toEqual(marginalsOf(g, a.state))
    expect(b.steps).toBe(a.steps)
  })
})

/** x0 - x1 - x2: two pairwise potentials and a prior on each variable; the precision matrix is the sum, written out below. */
const chain: FactorGraphSpec = {
  variables: [gauss('x0'), gauss('x1'), gauss('x2')],
  factors: [
    { operator: 'gaussian-joint', args: ['x0', 'x1'], params: { h: [0, 0], J: [3, -2, -2, 3] } },
    { operator: 'gaussian-joint', args: ['x1', 'x2'], params: { h: [0, 0], J: [3, -2.5, -2.5, 3] } },
    { operator: 'prior', args: ['x0'], params: { eta: [1, 0.5] } },
    { operator: 'prior', args: ['x1'], params: { eta: [-0.5, 0.5] } },
    { operator: 'prior', args: ['x2'], params: { eta: [2, 0.5] } },
  ],
}
// The precision matrix and information vector of the chain, by hand.
const J3 = [3.5, -2, 0, -2, 6.5, -2.5, 0, -2.5, 3.5]
const h3 = [1, -0.5, 2]

describe('structured variational message passing: a chain of three, partly grouped', () => {
  const g = compileGraph(chain, ops)
  const variances = (groups: readonly (readonly string[])[]): number[] => {
    const r = runAlgorithm(structuredVmpAlgorithm(g, { groups, tol: 1e-13, maxSweeps: 2000 }), { maxSteps: 2000 })
    expect(r.status).toBe('converged')
    const m = marginalsOf(g, r.state)
    return ['x0', 'x1', 'x2'].map((n) => m[n]?.['variance'] as number)
  }
  const exactMean = matvec(inverse(J3, 3), h3)
  const exactVar = [0, 1, 2].map((i) => inverse(J3, 3)[i * 3 + i] as number)

  it('mean field: the variance of each variable is one over its precision, the means are exact', () => {
    const v = variances([])
    for (let i = 0; i < 3; i++) expect(v[i]).toBeCloseTo(1 / (J3[i * 3 + i] as number), 8)
    const r = runAlgorithm(vmpAlgorithm(g, { tol: 1e-13, maxSweeps: 2000 }), { maxSteps: 2000 })
    const m = marginalsOf(g, r.state)
    for (let i = 0; i < 3; i++) expect(m[`x${i}`]?.['mean'] as number).toBeCloseTo(exactMean[i] as number, 7)
  })

  it('groups {x0, x1} and {x2}: the block {x0, x1} keeps its correlation, x2 stays mean field (the closed form of the blocks)', () => {
    const v = variances([['x0', 'x1']])
    // The precision of the block {x0, x1} is the top-left 2 x 2 of J3; its covariance is the inverse of that block.
    const block = inverse([3.5, -2, -2, 6.5], 2)
    expect(v[0]).toBeCloseTo(block[0] as number, 8)
    expect(v[1]).toBeCloseTo(block[3] as number, 8)
    expect(v[2]).toBeCloseTo(1 / 3.5, 8)
    const mf = variances([])
    // Between mean field and exact for each variable of the block, and x2 is as narrow as in mean field.
    for (const i of [0, 1]) {
      expect(v[i] as number).toBeGreaterThan(mf[i] as number)
      expect(v[i] as number).toBeLessThan(exactVar[i] as number)
    }
    expect(v[2]).toBeCloseTo(mf[2] as number, 10)
    const r = runAlgorithm(structuredVmpAlgorithm(g, { groups: [['x0', 'x1']], tol: 1e-13, maxSweeps: 2000 }), {
      maxSteps: 2000,
    })
    const j = structuredMarginals(r.state)[0]
    expect(j?.mean[0] as number).toBeCloseTo(exactMean[0] as number, 7)
    expect(j?.mean[1] as number).toBeCloseTo(exactMean[1] as number, 7)
    expect(j?.covariance[1] as number).toBeCloseTo(block[1] as number, 8)
  })

  it('all three in one group: the exact covariance, and the grouping that includes more is never narrower', () => {
    const v = variances([['x0', 'x1', 'x2']])
    for (let i = 0; i < 3; i++) expect(v[i]).toBeCloseTo(exactVar[i] as number, 8)
    const partial = variances([['x1', 'x2']])
    const block = inverse([6.5, -2.5, -2.5, 3.5], 2)
    expect(partial[1]).toBeCloseTo(block[0] as number, 8)
    expect(partial[2]).toBeCloseTo(block[3] as number, 8)
    expect(partial[0]).toBeCloseTo(1 / 3.5, 8)
  })
})

describe('structured variational message passing: other operators and refusals', () => {
  it('a group joined by an ordinary Gaussian factor (probed for its cross precision) equals the exact posterior', () => {
    // a ~ N(0, 2), b | a ~ N(a, 1/4), o ~ N(b, 1/2) with o = 1: the precision is the sum of the three terms.
    const factors: FactorSpec[] = [
      { operator: 'prior', args: ['a'], params: { eta: [0, 0.5] } },
      { operator: 'gaussian', args: ['b', 'a'], params: { precision: 4 } },
      { operator: 'gaussian', args: ['o', 'b'], params: { precision: 2 } },
    ]
    const g = compileGraph(
      { variables: [gauss('a'), gauss('b'), { name: 'o', family: { kind: 'gaussian' }, observed: 1 }], factors },
      ops,
    )
    const r = runAlgorithm(structuredVmpAlgorithm(g, { groups: [['a', 'b']] }), { maxSteps: 20 })
    const J = [4.5, -4, -4, 6]
    const j = structuredMarginals(r.state)[0]
    const exactCov = inverse(J, 2)
    const exactMean = matvec(exactCov, [0, 2])
    for (let i = 0; i < 4; i++) expect(j?.covariance[i] as number).toBeCloseTo(exactCov[i] as number, 10)
    for (let i = 0; i < 2; i++) expect(j?.mean[i] as number).toBeCloseTo(exactMean[i] as number, 10)
  })

  it('a factor that ties two grouped variables and reads another random variable outside is refused with its name', () => {
    const g = compileGraph(
      {
        variables: [gauss('a'), gauss('b'), { name: 'tau', family: { kind: 'gamma' } }],
        factors: [
          { operator: 'gaussian-gamma-precision', args: ['a', 'b', 'tau'] },
          { operator: 'prior', args: ['b'], params: { eta: [0, 1] } },
          { operator: 'prior', args: ['tau'], params: { eta: [1, -1] } },
        ],
      },
      ops,
    )
    expect(() => structuredVmpAlgorithm(g, { groups: [['a', 'b']] })).toThrow(
      /ties 2 variables of one group and also reads tau/,
    )
  })

  it('names the variable that cannot be grouped', () => {
    const g = compileGraph(
      {
        variables: [
          gauss('a'),
          { name: 'o', family: { kind: 'gaussian' }, observed: 1 },
          { name: 'p', family: { kind: 'gamma' } },
        ],
        factors: [
          { operator: 'gaussian', args: ['o', 'a'], params: { precision: 1 } },
          { operator: 'prior', args: ['p'], params: { eta: [1, -1] } },
        ],
      },
      ops,
    )
    expect(() => structuredVmpAlgorithm(g, { groups: [['a', 'o']] })).toThrow(/o is observed/)
    expect(() => structuredVmpAlgorithm(g, { groups: [['a', 'p']] })).toThrow(/p is a gamma variable/)
    expect(() => structuredVmpAlgorithm(g, { groups: [['a', 'zzz']] })).toThrow(/unknown variable zzz/)
  })

  it('its state serialises and a run resumes from it', () => {
    const g = compileGraph(bivariate(0.8, [1, 1]), ops)
    const alg = structuredVmpAlgorithm(g, { tol: 1e-12 })
    const one = runAlgorithm(alg, { maxSteps: 1 })
    const restored = decodeState(alg, stateToJson(one.state) as never)
    const resumed = runAlgorithm(alg, { maxSteps: 10, from: { state: restored as never, t: 1 } } as never)
    const whole = runAlgorithm(alg, { maxSteps: 10 })
    expect(structuredMarginals(resumed.state as never)).toEqual(structuredMarginals(whole.state))
    expect(stateFromJson(stateToJson(one.state))).toBeDefined()
  })
})
