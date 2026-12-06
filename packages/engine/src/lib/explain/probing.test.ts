import { describe, expect, it } from 'vitest'
import { multinomial } from '../linear/index.ts'
import { smoothSolverConfig } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { exp, sum, toArray, toFlat } from '../tensor/index.ts'
import { controlTask, onlineCodelength, probeAccuracy, probeLayers, probeSelectivity, trainProbe } from './index.ts'

// 12 word types, each with a fixed 3-d embedding; the property is whether the type id is even.
const types = Array.from({ length: 240 }, (_, i) => (i * 7) % 12)
const parity = types.map((t) => t % 2)
const readable = types.map((t) => [parity[types.indexOf(t)] ?? 0, 0.3 * Math.sin(t)])

describe('probes', () => {
  it('reads a linearly encoded property and not an absent one', () => {
    const yes = probeAccuracy(readable, parity, { key: key(0) })
    expect(yes.testAccuracy).toBe(1)
    expect(yes.baseline).toBeLessThan(0.7)
    const noise = types.map((_, i) => [Math.sin(i * 12.9898), Math.cos(i * 78.233)])
    const no = probeAccuracy(noise, parity, { key: key(0) })
    expect(no.testAccuracy).toBeLessThan(0.7)
  })
  it('agrees across solvers of the slot', () => {
    const newton = probeAccuracy(readable, parity, { key: key(0) })
    const lbfgs = probeAccuracy(readable, parity, {
      key: key(0),
      solver: smoothSolverConfig({ kind: 'lbfgs', gradTol: 1e-10 }),
    })
    expect(lbfgs.testAccuracy).toBe(newton.testAccuracy)
  })
  it('control labels follow the type and the label frequencies', () => {
    const c = controlTask(types, parity, key(3))
    for (let i = 0; i < types.length; i++) expect(c[i]).toBe(c[types.indexOf(types[i] as number)])
    expect(new Set(c).size).toBeLessThanOrEqual(2)
  })
  it('selectivity is high when the layer carries the property, low when the probe can memorise', () => {
    const good = probeSelectivity(readable, parity, types, { key: key(1) })
    expect(good.task.testAccuracy).toBe(1)
    // The control labels are arbitrary per type, so a 2-d readable axis cannot fit them.
    expect(good.selectivity).toBeGreaterThan(0.2)
    // A one-hot layer lets the probe memorise any labelling of the types: the control is fit as well as the task.
    const oneHot = types.map((ty) => Array.from({ length: 12 }, (_, j) => (j === ty ? 1 : 0)))
    const memo = probeSelectivity(oneHot, parity, types, { key: key(1), alpha: 1e-4 })
    expect(memo.control.testAccuracy).toBeGreaterThan(0.95)
    expect(memo.selectivity).toBeLessThan(good.selectivity - 0.2)
  })
  it('maps accuracy down a stack of layers', () => {
    const early = types.map((_, i) => [Math.sin(i * 12.9898), Math.cos(i * 78.233)])
    const r = probeLayers([early, readable], parity, { key: key(2), types })
    expect(r.accuracy[1]).toBe(1)
    expect(r.accuracy[0] as number).toBeLessThan(0.75)
    expect(r.selectivity?.length).toBe(2)
  })
  it('rejects labels that do not match the rows', () => {
    expect(() => probeAccuracy([[1], [2]], [0], { key: key(0) })).toThrow()
  })
})

describe('trainProbe and onlineCodelength', () => {
  const x = Array.from({ length: 300 }, (_, i) => [i % 3, ((i * 7) % 11) / 11, ((i * 5) % 13) / 13])
  const y = x.map((r) => r[0] as number)

  it('fits a separable problem and agrees with the multinomial regression on its predictions', () => {
    const probe = trainProbe(x, y, { classes: 3, key: key(0) })
    expect(probe.accuracy(x, y)).toBe(1)
    const reference = multinomial({ alpha: 0.01 }).fit({ x, y }, { explain: false })
    const predicted = toFlat(reference.predict(x))
    const own = (toArray(probe.logProbs(x)) as number[][]).map((r) => r.indexOf(Math.max(...r)))
    expect(own).toEqual(predicted)
    expect(probe.weights.shape).toEqual([3, 3])
    expect(probe.bias.shape).toEqual([3])
  })

  it('returns probabilities over all the classes, including one it never saw', () => {
    const rows = y.flatMap((label, i) => (label < 2 ? [i] : []))
    const probe = trainProbe(x, y, { classes: 3, key: key(0) }, rows)
    const p = probe.logProbs(x)
    expect(p.shape).toEqual([300, 3])
    for (const total of toFlat(sum(exp(p), 1))) expect(total).toBeCloseTo(1, 9)
    expect(Math.min(...toFlat(exp(p)))).toBeGreaterThan(0)
  })

  it('refuses labels that do not match the rows', () => {
    expect(() => trainProbe(x, [0, 1], { classes: 2, key: key(0) })).toThrow(/one label/)
  })

  it('codes a readable property in far fewer bits than the uniform code, and an unreadable one in about as many', () => {
    const readable = onlineCodelength(x, y, { classes: 3, key: key(1) })
    expect(readable.uniformBits).toBeCloseTo(300 * Math.log2(3), 9)
    expect(readable.compression).toBeGreaterThan(3)
    expect(readable.perBlock.reduce((a, b) => a + b, 0)).toBeCloseTo(readable.bits, 9)
    const shuffled = y.map((_, i) => y[(i * 37 + 11) % y.length] as number)
    const noise = x.map((_, i) => [Math.sin(i * 12.9898), Math.cos(i * 78.233)])
    const unreadable = onlineCodelength(noise, shuffled, { classes: 3, key: key(1) })
    expect(unreadable.bits).toBeGreaterThan(0.9 * unreadable.uniformBits)
    expect(unreadable.compression).toBeLessThan(1.1)
  })

  it('is reproducible from the key and takes the block ends', () => {
    const a = onlineCodelength(x, y, { classes: 3, key: key(4), blocks: [0.1, 0.5, 1] })
    expect(onlineCodelength(x, y, { classes: 3, key: key(4), blocks: [0.1, 0.5, 1] }).bits).toBe(a.bits)
    expect(a.ends).toEqual([30, 150, 300])
  })
})
