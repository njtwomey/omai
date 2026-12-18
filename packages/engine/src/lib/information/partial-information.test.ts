import { describe, expect, it } from 'vitest'
import {
  add,
  div,
  fromStorage,
  item,
  mul,
  reshape,
  sum,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { observedRun, runAlgorithm } from '../trace/index.ts'
import * as I from './index.ts'
import { brojaChannels } from './partial-information.ts'

const bits = (xs: readonly number[]): number[] => xs.map((x) => Math.round(x * 1e6) / 1e6)
const atomsOf = (r: I.PartialInformation): number[] => [r.redundancy, r.uniqueFirst, r.uniqueSecond, r.synergy]
const truthOf = (a: I.PidAtoms): number[] => [a.redundancy, a.uniqueFirst, a.uniqueSecond, a.synergy]
const gates: readonly I.PidGateName[] = ['and', 'xor', 'copy', 'unique', 'redundant']

/** A table [3, 2, 3] with every kind of dependence among the two sources and the target. */
const table = [
  [
    [3, 1, 2],
    [2, 5, 1],
  ],
  [
    [1, 4, 2],
    [2, 2, 6],
  ],
  [
    [5, 1, 1],
    [1, 3, 2],
  ],
]
const measures: readonly I.PidMeasure[] = ['williamsBeer', 'mmi', 'broja']

describe('the partial information decomposition of the logic gates', () => {
  it('gives the decompositions of Williams and Beer and of Bertschinger and others', () => {
    for (const name of gates) {
      const gate = I.pidGate(name)
      const wb = I.partialInformation(gate.joint)
      const broja = I.partialInformation(gate.joint, { measure: 'broja' })
      for (const [k, x] of truthOf(gate.williamsBeer).entries()) expect(atomsOf(wb)[k]).toBeCloseTo(x, 9)
      // The alternating minimisation stops within about a hundred-thousandth of a bit of the optimum.
      for (const [k, x] of truthOf(gate.broja).entries()) expect(atomsOf(broja)[k]).toBeCloseTo(x, 4)
    }
  })

  it('tells the measures apart on the copy gate, where Williams-Beer finds redundancy and BROJA unique parts', () => {
    const { joint } = I.pidGate('copy')
    expect(bits(atomsOf(I.partialInformation(joint, { measure: 'williamsBeer' })))).toEqual([1, 0, 0, 1])
    expect(bits(atomsOf(I.partialInformation(joint, { measure: 'mmi' })))).toEqual([1, 0, 0, 1])
    expect(bits(atomsOf(I.partialInformation(joint, { measure: 'broja' })))).toEqual([0, 1, 1, 0])
  })

  it('gives the AND gate the redundancy I(S; T) = h(1/4) - 1/2 and a synergy of half a bit under every measure', () => {
    const { joint } = I.pidGate('and')
    for (const measure of measures) {
      const r = I.partialInformation(joint, { measure })
      expect(r.informationFirst).toBeCloseTo(0.8112781244591328 - 0.5, 12)
      expect(r.informationJoint).toBeCloseTo(0.8112781244591328, 12)
      expect(r.redundancy).toBeCloseTo(0.8112781244591328 - 0.5, 4)
      expect(r.synergy).toBeCloseTo(0.5, 4)
    }
  })
})

describe('partialInformation on a table of counts', () => {
  it('has parts that are not negative and add up to the mutual informations, whatever the measure', () => {
    for (const measure of measures) {
      const r = I.partialInformation(table, { measure })
      expect(r.measure).toBe(measure)
      for (const part of atomsOf(r)) expect(part).toBeGreaterThanOrEqual(-1e-9)
      expect(r.redundancy + r.uniqueFirst).toBeCloseTo(r.informationFirst, 12)
      expect(r.redundancy + r.uniqueSecond).toBeCloseTo(r.informationSecond, 12)
      expect(r.redundancy + r.uniqueFirst + r.uniqueSecond + r.synergy).toBeCloseTo(r.informationJoint, 12)
      expect(r.informationJoint).toBeCloseTo(item(I.mutualInformation(reshape(tensor(table), [6, 3]), { base: 2 })), 12)
    }
  })

  it('bounds every redundancy by the minimum mutual information', () => {
    const mmi = I.partialInformation(table, { measure: 'mmi' })
    const broja = I.partialInformation(table, { measure: 'broja' })
    const wb = I.partialInformation(table, { measure: 'williamsBeer' })
    expect(broja.redundancy).toBeLessThanOrEqual(mmi.redundancy + 1e-9)
    expect(wb.redundancy).toBeLessThanOrEqual(mmi.redundancy + 1e-9)
    expect(mmi.redundancy).toBeCloseTo(Math.min(mmi.informationFirst, mmi.informationSecond), 12)
  })

  it('swaps the unique parts when the sources are swapped and ignores the naming of the target values', () => {
    const p = tensor(table)
    const swapped = transpose(p, [1, 0, 2])
    const renamed = tensor(table.map((row) => row.map((cell) => [cell[2] ?? 0, cell[0] ?? 0, cell[1] ?? 0])))
    for (const measure of measures) {
      const a = I.partialInformation(p, { measure })
      const b = I.partialInformation(swapped, { measure })
      const c = I.partialInformation(renamed, { measure })
      expect(b.redundancy).toBeCloseTo(a.redundancy, 5)
      expect(b.uniqueFirst).toBeCloseTo(a.uniqueSecond, 5)
      expect(b.uniqueSecond).toBeCloseTo(a.uniqueFirst, 5)
      expect(b.synergy).toBeCloseTo(a.synergy, 5)
      expect(c.redundancy).toBeCloseTo(a.redundancy, 5)
      expect(c.synergy).toBeCloseTo(a.synergy, 5)
    }
  })

  it('reports in nats on request and from samples counted into a table', () => {
    const bitsOf = I.partialInformation(table)
    const nats = I.partialInformation(table, { base: Math.E })
    expect(nats.redundancy).toBeCloseTo(bitsOf.redundancy * Math.LN2, 12)
    expect(nats.informationJoint).toBeCloseTo(bitsOf.informationJoint * Math.LN2, 12)
    // The four combinations of two bits twice each, the target their exclusive or: pure synergy.
    const s1 = [0, 0, 1, 1, 0, 0, 1, 1]
    const s2 = [0, 1, 0, 1, 0, 1, 0, 1]
    const target = s1.map((x, i) => x ^ (s2[i] ?? 0))
    const r = I.partialInformation(I.countTable(s1, s2, target))
    expect(bits(atomsOf(r))).toEqual([0, 0, 0, 1])
  })

  it('refuses a table of the wrong rank, negative entries, an unknown measure and a source other than 0 and 1', () => {
    expect(() =>
      I.partialInformation([
        [1, 2],
        [3, 4],
      ]),
    ).toThrow('[source 1, source 2, target]')
    expect(() => I.partialInformation([[[1, -1]]])).toThrow('non-negative')
    expect(() => I.partialInformation(table, { measure: 'nonsense' as I.PidMeasure })).toThrow('unknown measure')
    expect(() => I.specificInformation(table, 2 as 0)).toThrow('0 or 1')
    expect(() => I.pidGate('nand' as I.PidGateName)).toThrow('unknown gate')
  })
})

describe('specificInformation', () => {
  it('averages to the mutual information of the source with the target', () => {
    const p = tensor(table)
    const total = sum(p)
    const pt = toFlat(sum(mul(p, 1 / item(total)), [0, 1]))
    for (const source of [0, 1] as const) {
      const spec = toFlat(I.specificInformation(p, source))
      const average = spec.reduce((a, s, t) => a + s * (pt[t] ?? 0), 0)
      const pair = sum(p, source === 0 ? 1 : 0)
      expect(average).toBeCloseTo(item(I.mutualInformation(pair, { base: 2 })), 12)
    }
  })

  it('has the values of the AND gate by hand', () => {
    // t = 0 (probability 3/4): p(s | t) = (2/3, 1/3) against p(s) = (1/2, 1/2); t = 1: the source is surely 1.
    const spec = toFlat(I.specificInformation(I.pidGate('and').joint, 0))
    expect(spec[0]).toBeCloseTo((2 / 3) * Math.log2(4 / 3) + (1 / 3) * Math.log2(2 / 3), 12)
    expect(spec[1]).toBeCloseTo(1, 12)
  })
})

describe('brojaAlgorithm', () => {
  it('never increases the unique information, drives the marginals to the data and keeps the atoms in order', () => {
    const run = observedRun(
      I.brojaAlgorithm(table),
      brojaChannels,
      { 'pid/unique': true, 'pid/violation': true, 'pid/synergy': true, 'pid/redundancy': true, 'pid/q': true },
      { maxSteps: 2000 },
    )
    const unique = toFlat(run.observed['pid/unique'].values)
    for (let i = 1; i < unique.length; i++)
      expect(unique[i] as number).toBeLessThanOrEqual((unique[i - 1] as number) + 1e-12)
    expect(unique.length).toBeGreaterThan(10)
    const violation = toFlat(run.observed['pid/violation'].values)
    expect(violation.at(-1) as number).toBeLessThan(1e-9)
    const redundancy = toFlat(run.observed['pid/redundancy'].values)
    expect((redundancy.at(-1) as number) - (redundancy[0] as number)).toBeGreaterThanOrEqual(-1e-12)
    // The last distribution is a table with the pairwise marginals of the data.
    const q = run.observed['pid/q'].values.at(-1) as Value
    const p = tensor(table)
    const norm = (x: Value): Value => mul(x, 1 / item(sum(x)))
    for (const axis of [0, 1]) {
      const a = toFlat(sum(norm(q), axis))
      const b = toFlat(sum(norm(p), axis))
      for (const [k, x] of a.entries()) expect(x).toBeCloseTo(b[k] ?? 0, 9)
    }
  })

  it('finds the least unique information: no distribution with the same marginals does better', () => {
    const run = runAlgorithm(I.brojaAlgorithm(table, { tolerance: 1e-10 }), { maxSteps: 5000 })
    const p = tensor(table)
    const norm = mul(p, 1 / item(sum(p)))
    // The start of the algorithm: the sources independent given the target. Mixtures of it with the optimum have the
    // data marginals too, and the objective is convex along them, so none of them can be below the optimum.
    const independent = div(mul(sum(norm, 1, true), sum(norm, 0, true)), sum(norm, [0, 1], true))
    const optimal = fromStorage(run.state.q, [3, 2, 3], 'float64')
    const objective = (q: Value): number => item(I.conditionalMutualInformation(transpose(q, [0, 2, 1])))
    expect(objective(independent)).toBeGreaterThan(run.state.unique)
    for (const weight of [0.01, 0.1, 0.5, 0.9]) {
      const mixed = add(mul(independent, weight), mul(optimal, 1 - weight))
      expect(objective(mixed)).toBeGreaterThanOrEqual(run.state.unique - 1e-9)
    }
  })

  it('stops, serialises and resumes to the same state, and says when it converged', () => {
    const algorithm = I.brojaAlgorithm(table)
    const whole = runAlgorithm(algorithm, { maxSteps: 3000 })
    expect(whole.status).toBe('converged')
    const first = runAlgorithm(algorithm, { maxSteps: 40 })
    const stored = JSON.parse(JSON.stringify(algorithm.serialise?.(first.state)))
    const resumed = runAlgorithm(algorithm, {
      maxSteps: 3000,
      start: { state: stored, step: first.state.iteration, serialised: true },
    })
    expect(resumed.state.iteration).toBe(whole.state.iteration)
    expect(resumed.state.unique).toBeCloseTo(whole.state.unique, 12)
    const run = observedRun(I.brojaAlgorithm(table), brojaChannels, { 'pid/converged': true }, { maxSteps: 3000 })
    expect(run.observed['pid/converged'].values.length).toBe(1)
    expect(run.observed['pid/converged'].values[0]?.iteration).toBe(whole.state.iteration)
  })

  it('refuses a bad tolerance, no sweeps and an empty table', () => {
    expect(() => I.brojaAlgorithm(table, { tolerance: -1 })).toThrow('tolerance')
    expect(() => I.brojaAlgorithm(table, { sweeps: 0 })).toThrow('sweep')
    expect(() => I.brojaAlgorithm([[[0, 0]]])).toThrow('not all zero')
  })
})
