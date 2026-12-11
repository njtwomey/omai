import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { gaussianRing } from '../datasets/index.ts'
import { key, normal } from '../random/index.ts'
import { add, concat, equal, full, nonzero, sub, take, tensor, toArray, type Value } from '../tensor/index.ts'
import { type ModeCoverageTruth, modeCoverage } from './generative.ts'

const lik = (x: number, m: number): number => Math.exp(-0.5 * (x - m) ** 2) / Math.sqrt(2 * Math.PI)
const rowsOf = (x: Value): number[] => (toArray(x) as number[][]).map((r) => r[0] as number)

const logProb = (x: Value): Value => tensor(rowsOf(x).map((v) => Math.log(0.5 * lik(v, -3) + 0.5 * lik(v, 3))))

/** Two unit-variance modes at -3 and 3 with equal weight, as a truth. */
const truth: ModeCoverageTruth = {
  logProb,
  posterior: (x) =>
    tensor(
      rowsOf(x).map((v) => {
        const [a, b] = [lik(v, -3), lik(v, 3)]
        return [a / (a + b), b / (a + b)]
      }),
    ),
}

const left = (n: number, seed: number): Value => sub(normal(key(seed), [n, 1]), 3)
const right = (n: number, seed: number): Value => add(normal(key(seed), [n, 1]), 3)
const reference = concat([left(100, 1), right(100, 2)], 0)

describe('modeCoverage', () => {
  it('scores the reference against itself: all but the lowest 1% are high quality and both modes are hit', () => {
    const out = modeCoverage(reference, truth, reference)
    // The 1% quantile of 200 points lies between the 2nd and 3rd lowest, so 198 points are at or above it.
    expect(out.precision).toBeCloseTo(0.99, 12)
    expect(out.hit).toBe(2)
    expect(out.total).toBe(2)
    expect(out.counts.reduce((a, b) => a + b, 0)).toBe(198)
  })

  it('counts a mode as missed when every sample sits in the other one', () => {
    const out = modeCoverage(right(100, 3), truth, reference)
    expect(out.hit).toBe(1)
    expect(out.counts[0]).toBe(0)
    expect(out.counts[1]).toBeGreaterThan(90)
  })

  it('gives zero precision and no hit for samples far from both modes', () => {
    const out = modeCoverage(full([20, 1], 12), truth, reference)
    expect(out.precision).toBe(0)
    expect(out.hit).toBe(0)
    expect(out.counts).toEqual([0, 0])
  })

  it('hits a mode at share times its expected count: 6 of 100 samples against 0.2 x 50', () => {
    const samples = concat([full([6, 1], -3), full([94, 1], 3)], 0)
    expect(modeCoverage(samples, truth, reference).hit).toBe(1)
    // 6 >= 0.1 x 50 = 5 holds, so a smaller share hits both.
    expect(modeCoverage(samples, truth, reference, { share: 0.1 }).hit).toBe(2)
  })

  it('takes the priors from the options when given: a mode expected to be rare needs fewer samples', () => {
    const samples = concat([full([6, 1], -3), full([94, 1], 3)], 0)
    // Default priors are the reference's (about 0.5 each): the left mode would need 10 samples.
    expect(modeCoverage(samples, truth, reference).hit).toBe(1)
    // Expected shares 0.1 and 0.9: the left needs 2 samples, the right 18.
    expect(modeCoverage(samples, truth, reference, { priors: [0.1, 0.9] }).hit).toBe(2)
    // Expected shares 0.9 and 0.1: the left would need 18.
    expect(modeCoverage(samples, truth, reference, { priors: [0.9, 0.1] }).hit).toBe(1)
  })

  it('moves the quality threshold with the quantile: 0 keeps the whole reference, 0.5 about half of it', () => {
    expect(modeCoverage(reference, truth, reference, { quantile: 0 }).precision).toBe(1)
    expect(modeCoverage(reference, truth, reference, { quantile: 0.5 }).precision).toBeCloseTo(0.5, 2)
  })

  it('works on a generated dataset with its truth: a ring of four modes', () => {
    const ring = generate(gaussianRing, { knobs: { n: 240, modes: 4, radius: 3, sd: 0.2 }, key: key(0) })
    const x = ring.data.x as Value
    const all = modeCoverage(x, ring.truth, x)
    expect(all.hit).toBe(4)
    expect(all.total).toBe(4)
    expect(all.precision).toBeGreaterThan(0.97)
    // Only the points of the first mode reach one mode.
    const first = (nonzero(equal(ring.data.y as Value, 0))[0] ?? tensor([])) as Value
    const one = modeCoverage(take(x, first, 0), ring.truth, x)
    expect(one.hit).toBe(1)
    expect(one.precision).toBeGreaterThan(0.9)
  })

  it('refuses a quantile or share outside [0, 1], malformed points, a missing truth and wrong priors', () => {
    expect(() => modeCoverage(reference, truth, reference, { quantile: 1.5 })).toThrow(/quantile/)
    expect(() => modeCoverage(reference, truth, reference, { share: -0.1 })).toThrow(/share/)
    expect(() => modeCoverage(tensor([1, 2, 3]), truth, reference)).toThrow(/samples/)
    expect(() => modeCoverage(reference, truth, full([0, 1], 0))).toThrow(/reference/)
    expect(() => modeCoverage(reference, { logProb }, reference)).toThrow(/posterior/)
    expect(() => modeCoverage(reference, truth, reference, { priors: [1] })).toThrow(/priors/)
  })
})
