import { describe, expect, it } from 'vitest'
import { normal as normalDist } from '../dists/index.ts'
import { key, normal } from '../random/index.ts'
import {
  importanceEss,
  importanceEstimate,
  importanceSampling,
  logEvidence,
  normaliseLogWeights,
  paretoKHat,
  paretoSmoothedWeights,
  selfNormalisedEstimate,
  weightDiagnostics,
} from './importance.ts'
import { numericTarget, proposalFromDistribution } from './target.ts'

describe('importance weights', () => {
  it('normalise stably and give Kish ESS between 1 and n', () => {
    const w = normaliseLogWeights([1000, 1000, Number.NaN])
    expect(w[0]).toBeCloseTo(0.5, 12)
    expect(w[1]).toBeCloseTo(0.5, 12)
    expect(w[2]).toBe(0)
    expect(importanceEss([0, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY])).toBe(1)
    expect(() => normaliseLogWeights([])).toThrow()
  })

  it('give self-normalised estimates with a standard error that covers the truth', () => {
    // pi = N(1, 1) (unnormalised), q = N(0, 2): E_pi[x] = 1, E_pi[x^2] = 2.
    const t = numericTarget((x) => -0.5 * ((x[0] ?? 0) - 1) ** 2, 1)
    const r = importanceSampling(t, proposalFromDistribution(normalDist(0, 2)), { key: key(1), n: 5000 })
    const x = r.draws.data
    const m = selfNormalisedEstimate(x, r.logWeights)
    expect(Math.abs(m.value - 1)).toBeLessThan(4 * (m.standardError ?? 0))
    const m2 = selfNormalisedEstimate(
      x.map((v) => v * v),
      r.logWeights,
    )
    expect(Math.abs(m2.value - 2)).toBeLessThan(4 * (m2.standardError ?? 0))
    expect(m.ess).toBeCloseTo(r.ess, 8)
    expect(r.ess).toBeGreaterThan(1500)
    expect(() => selfNormalisedEstimate([1, 2], [0])).toThrow()
  })

  it('estimate the evidence with a standard error', () => {
    const t = numericTarget((x) => -0.5 * ((x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2) + 3, 2)
    // q = N(0, 1.5^2 I), written out with batched draws and densities.
    const r = importanceSampling(
      t,
      {
        dim: 2,
        sample: () => new Float64Array(2),
        logProb: () => 0,
        sampleMany: (k, n) => normal(k, [n, 2], { scale: 1.5 }).data,
        logProbMany: (xs) =>
          Float64Array.from({ length: xs.length / 2 }, (_, i) => {
            const a = xs[2 * i] ?? 0
            const b = xs[2 * i + 1] ?? 0
            return -(a * a + b * b) / (2 * 2.25) - Math.log(2 * Math.PI * 2.25)
          }),
      },
      { key: key(2), n: 4000 },
    )
    // Z = e^3 2 pi.
    const truth = 3 + Math.log(2 * Math.PI)
    expect(Math.abs(r.logEvidence.value - truth)).toBeLessThan(4 * (r.logEvidence.standardError ?? 0))
    expect(logEvidence([0]).standardError).toBeNaN()
  })

  it('checks dimensions and sizes', () => {
    const t = numericTarget(() => 0, 2)
    expect(() => importanceSampling(t, proposalFromDistribution(normalDist(0, 1)), { key: key(0), n: 10 })).toThrow()
    expect(() =>
      importanceSampling(
        numericTarget(() => 0, 1),
        proposalFromDistribution(normalDist(0, 1)),
        { key: key(0), n: 0 },
      ),
    ).toThrow()
  })
})

describe('the ordinary importance estimate', () => {
  it('averages the weighted values and reports sd(w f) / sqrt(n) as its error', () => {
    const e = importanceEstimate([1, 2, 3], [0, 0, 0])
    expect(e.value).toBe(2)
    expect(e.standardError).toBeCloseTo(1 / Math.sqrt(3), 12)
    expect(importanceEstimate([1, 1], [Math.log(2), 0]).value).toBeCloseTo(1.5, 12)
  })

  it('recovers E[x^2] = 1 under N(0, 1) from a wider proposal, within its own error', () => {
    const t = numericTarget((x) => -0.5 * (x[0] ?? 0) ** 2 - 0.5 * Math.log(2 * Math.PI), 1)
    const r = importanceSampling(t, proposalFromDistribution(normalDist(0, 2)), { key: key(3), n: 4000 })
    const f = Array.from(r.draws.data, (x) => x * x)
    const e = importanceEstimate(f, r.logWeights)
    expect(Math.abs(e.value - 1)).toBeLessThan(4 * (e.standardError ?? 0))
  })

  it('refuses mismatched lengths and a single draw', () => {
    expect(() => importanceEstimate([1, 2], [0])).toThrow(/2 values for 1 weights/)
    expect(() => importanceEstimate([1], [0])).toThrow(/at least two/)
  })
})

describe('Pareto smoothing and diagnostics', () => {
  it('flags a proposal that is too narrow (heavy-tailed weights) and passes a wide one', () => {
    const t = numericTarget((x) => -0.5 * (x[0] ?? 0) ** 2, 1)
    const narrow = importanceSampling(t, proposalFromDistribution(normalDist(0, 0.4)), { key: key(3), n: 2000 })
    const wide = importanceSampling(t, proposalFromDistribution(normalDist(0, 1.5)), { key: key(4), n: 2000 })
    const bad = weightDiagnostics(narrow.logWeights)
    const good = weightDiagnostics(wide.logWeights)
    expect(bad.paretoK).toBeGreaterThan(0.7)
    expect(bad.reliable).toBe(false)
    expect(good.paretoK).toBeLessThan(0.5)
    expect(good.reliable).toBe(true)
    expect(good.essFraction).toBeGreaterThan(bad.essFraction)
    expect(good.minSampleSize).toBeLessThan(bad.minSampleSize)
  })

  it('smooths the largest weights, keeps their order and normalises', () => {
    const lr = normal(key(5), [500], { scale: 1.2 }).data
    const s = paretoSmoothedWeights(lr)
    const w = s.logWeights.data
    let total = 0
    for (const v of w) total += Math.exp(v)
    expect(total).toBeCloseTo(1, 12)
    // The largest raw ratio still has the largest smoothed weight.
    let iMax = 0
    for (let i = 1; i < lr.length; i++) if ((lr[i] ?? 0) > (lr[iMax] ?? 0)) iMax = i
    for (const v of w) expect(v).toBeLessThanOrEqual((w[iMax] ?? 0) + 1e-12)
    expect(() => paretoSmoothedWeights([1, 2, 3])).toThrow()
    expect(() => paretoKHat([1, 2, 3])).toThrow()
    expect(weightDiagnostics([0, 1, 2]).paretoK).toBeNaN()
  })
})

// The values below were read from the code before the tail was found by selection instead of by sorting every value; the
// weights sit on a grid of 0.2, so values tie at the cut and inside the tail, and the smoothed tail goes to the same indices.
const tiedWeights = [
  2.6, 1, 2, -1, 0.4, -0.4, -1, -1.4000000000000001, -0.4, -0, -1, 0.4, -0.2, 0.2, 1.8, -0.8, 0.6000000000000001, 1,
  -0.2, 1.8, -1.6, 0.6000000000000001, 1.2000000000000002, 0.8, 0.6000000000000001, 0.6000000000000001,
  -0.6000000000000001, -0.6000000000000001, 2.8000000000000003, -0.4, 1, 0.4, 2.6, 0.6000000000000001, -2.6, -0.8, -0.2,
  -1, -2, 0, 0.8, -2, 2.2, -1, -2, -1, -1.8, 0.6000000000000001, 1.6, -0.8, -0.6000000000000001, -0,
  -0.6000000000000001, 0.8, -3.2, -1.4000000000000001, 0, 2, -0.6000000000000001, -0.4, -1.6, -1.8, -0, -0.4, -0,
  1.4000000000000001, 2.6, 0.6000000000000001, -0.6000000000000001, 0.4, 2, 0.6000000000000001, 0.2, 0.4, 1, -1.6,
  1.4000000000000001, -1, 1.2000000000000002, -0.2,
]

describe('the Pareto fits of draws with ties keep their values to the last bit', () => {
  it('k-hat of the draws, both tails, each tail and a given efficiency', () => {
    expect({
      both: paretoKHat(tiedWeights),
      right: paretoKHat(tiedWeights, { tail: 'right' }),
      left: paretoKHat(tiedWeights, { tail: 'left' }),
      rEff: paretoKHat(tiedWeights, { rEff: 0.6 }),
    }).toEqual({ both: Number.NaN, right: -0.2335702418875088, left: Number.NaN, rEff: Number.NaN })
  })
  it('smoothed log weights, k-hat and tail length, and the weight diagnostics', () => {
    const r = paretoSmoothedWeights(tiedWeights)
    expect({ logWeights: Array.from(r.logWeights.data), paretoK: r.paretoK, tailLength: r.tailLength }).toEqual({
      logWeights: [
        -2.779435311333519, -4.23836598223383, -3.300584159739498, -6.23836598223383, -4.838365982233831,
        -5.638365982233831, -6.23836598223383, -6.638365982233831, -5.638365982233831, -5.23836598223383,
        -6.23836598223383, -4.838365982233831, -5.438365982233831, -5.038365982233831, -3.520139795286389,
        -6.038365982233831, -4.638365982233831, -4.23836598223383, -5.438365982233831, -3.411762978248613,
        -6.838365982233831, -4.638365982233831, -4.0624419401397285, -4.43836598223383, -4.638365982233831,
        -4.638365982233831, -5.838365982233831, -5.838365982233831, -2.4383659822338304, -5.638365982233831,
        -4.23836598223383, -4.838365982233831, -2.601944053660874, -4.638365982233831, -7.838365982233831,
        -6.038365982233831, -5.438365982233831, -6.23836598223383, -7.238365982233831, -5.23836598223383,
        -4.43836598223383, -7.238365982233831, -2.929049291800505, -6.23836598223383, -7.238365982233831,
        -6.23836598223383, -7.038365982233831, -4.638365982233831, -3.6270822917773153, -6.038365982233831,
        -5.838365982233831, -5.23836598223383, -5.838365982233831, -4.43836598223383, -8.43836598223383,
        -6.638365982233831, -5.23836598223383, -3.184863334224355, -5.838365982233831, -5.638365982233831,
        -6.838365982233831, -7.038365982233831, -5.23836598223383, -5.638365982233831, -5.23836598223383,
        -3.841178923779131, -2.4383659822338304, -4.638365982233831, -5.838365982233831, -4.838365982233831,
        -3.062210539866267, -4.638365982233831, -5.038365982233831, -4.838365982233831, -4.178462984619037,
        -6.838365982233831, -3.733746221524112, -6.23836598223383, -3.9503951950204534, -5.438365982233831,
      ],
      paretoK: 0.1461072197359065,
      tailLength: 16,
    })
    const s = paretoSmoothedWeights(tiedWeights, { rEff: 0.5 })
    expect({ logWeights: Array.from(s.logWeights.data), paretoK: s.paretoK, tailLength: s.tailLength }).toEqual({
      logWeights: [
        -2.779435311333519, -4.23836598223383, -3.300584159739498, -6.23836598223383, -4.838365982233831,
        -5.638365982233831, -6.23836598223383, -6.638365982233831, -5.638365982233831, -5.23836598223383,
        -6.23836598223383, -4.838365982233831, -5.438365982233831, -5.038365982233831, -3.520139795286389,
        -6.038365982233831, -4.638365982233831, -4.23836598223383, -5.438365982233831, -3.411762978248613,
        -6.838365982233831, -4.638365982233831, -4.0624419401397285, -4.43836598223383, -4.638365982233831,
        -4.638365982233831, -5.838365982233831, -5.838365982233831, -2.4383659822338304, -5.638365982233831,
        -4.23836598223383, -4.838365982233831, -2.601944053660874, -4.638365982233831, -7.838365982233831,
        -6.038365982233831, -5.438365982233831, -6.23836598223383, -7.238365982233831, -5.23836598223383,
        -4.43836598223383, -7.238365982233831, -2.929049291800505, -6.23836598223383, -7.238365982233831,
        -6.23836598223383, -7.038365982233831, -4.638365982233831, -3.6270822917773153, -6.038365982233831,
        -5.838365982233831, -5.23836598223383, -5.838365982233831, -4.43836598223383, -8.43836598223383,
        -6.638365982233831, -5.23836598223383, -3.184863334224355, -5.838365982233831, -5.638365982233831,
        -6.838365982233831, -7.038365982233831, -5.23836598223383, -5.638365982233831, -5.23836598223383,
        -3.841178923779131, -2.4383659822338304, -4.638365982233831, -5.838365982233831, -4.838365982233831,
        -3.062210539866267, -4.638365982233831, -5.038365982233831, -4.838365982233831, -4.178462984619037,
        -6.838365982233831, -3.733746221524112, -6.23836598223383, -3.9503951950204534, -5.438365982233831,
      ],
      paretoK: 0.1461072197359065,
      tailLength: 16,
    })
    expect(weightDiagnostics(tiedWeights)).toEqual({
      n: 80,
      ess: 25.70971945368684,
      essFraction: 0.3213714931710855,
      maxWeight: 0.08954209475716862,
      cv: 1.462324721212793,
      paretoK: 0.1461072197359065,
      minSampleSize: 14.828841388077416,
      reliable: true,
    })
  })
  it('draws with a NaN take the comparator sort, as before: where the NaN lands decides, as it did', () => {
    expect(paretoKHat([...tiedWeights.slice(0, 40), Number.NaN, ...tiedWeights.slice(40)])).toBeNaN()
    expect(() => paretoKHat([...tiedWeights, Number.NaN])).toThrow('all tail values are the same')
    expect(paretoKHat([Number.NaN, ...tiedWeights])).toBeNaN()
  })
})
