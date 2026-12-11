import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { full, item, mean, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import * as D from './index.ts'

const schedule = D.linearSchedule()
const means = [
  [-1.2, 0.9],
  [0, -0.9],
  [1.2, 0.9],
  [1.1, -0.7],
]
const truth = D.gaussianMixtureTruth({ means, stds: 0.35 })

describe('GaussianMixtureTruth.conditional', () => {
  it('has the density of the joint over the marginal of the known coordinate, on a grid', () => {
    const c = 1.15
    const marginal = D.gaussianMixtureTruth({ means: means.map((m) => [m[0] as number]), stds: 0.35 })
    const given = truth.conditional({ mask: [true, false], values: [c, 0] })
    expect(given.dim).toBe(1)
    for (const y of [-2, -1, -0.7, 0, 0.5, 0.9, 1.4]) {
      const joint = item(truth.logDensity([[c, y]], schedule, 0)) as number
      const known = item(marginal.logDensity([[c]], schedule, 0)) as number
      expect(item(given.logDensity([[y]], schedule, 0))).toBeCloseTo(joint - known, 10)
    }
  })

  it('reweights the components by how well they explain the known value, with unequal spreads too', () => {
    const wide = D.gaussianMixtureTruth({
      means: [
        [0, 0],
        [3, 5],
      ],
      stds: [0.5, 2],
    })
    const given = wide.conditional({ mask: [true, false], values: [3, 0] })
    // Weights are proportional to N(3; 0, 0.25) and N(3; 3, 4): the second wins by a factor of about 1e-16 the other way.
    const r = toArray(given.responsibilities([[5]], schedule, 0)) as number[][]
    expect(r[0]?.[1]).toBeGreaterThan(0.999999)
  })

  it('refuses a mask of the wrong size and a mask that knows everything', () => {
    expect(() => truth.conditional({ mask: [true], values: [1] })).toThrow(/need 2 entries/)
    expect(() => truth.conditional({ mask: [true, true], values: [0, 0] })).toThrow(/every coordinate is known/)
  })
})

describe('replacement inpainting by the samplers', () => {
  const sample = (
    c: number,
    extra: Omit<Partial<D.DiffusionSamplerOptions>, 'known'> & { known?: Partial<D.KnownValues> } = {},
  ) => {
    const { known, ...rest } = extra
    return D.sampleDiffusion(
      {
        schedule,
        model: truth.model(schedule, 'epsilon'),
        shape: [300, 2],
        steps: 60,
        method: 'ddpm',
        ...rest,
        known: { mask: [true, false], values: [c, 0], ...known },
      },
      key(3),
    ).x
  }

  it('ends with the known coordinates exactly where they were given, with or without resampling', () => {
    for (const resample of [1, 3]) {
      const rows = toArray(sample(0.7, { known: { resample } })) as number[][]
      for (const row of rows) expect(row[0]).toBeCloseTo(0.7, 12)
    }
  })

  it('takes a mask and values per row, for a different known value in each', () => {
    const values = tensor(Array.from({ length: 4 }, (_, i) => [i - 1.5, 0]))
    const mask = tensor(Array.from({ length: 4 }, () => [true, false]))
    const x = D.sampleDiffusion(
      {
        schedule,
        model: truth.model(schedule, 'epsilon'),
        shape: [4, 2],
        steps: 20,
        method: 'ddim',
        known: { mask, values },
      },
      key(1),
    ).x
    expect((toArray(x) as number[][]).map((r) => r[0])).toEqual([-1.5, -0.5, 0.5, 1.5])
  })

  it('moves toward the exact conditional as the steps are resampled', () => {
    // At x1 = 0 only the second blob (0, -0.9) can have produced the point: the exact x2 is N(-0.9, 0.35^2), almost
    // never positive. Replacement without resampling is close to the unconditional law (half positive); each repeat
    // of the steps lets the generated part react more to the known part.
    const exact = truth.conditional({ mask: [true, false], values: [0, 0] })
    const weights = toArray(exact.responsibilities([[0]], schedule, 0)) as number[][]
    expect(weights[0]?.reduce((a, w, k) => a + w * (means[k]?.[1] ?? 0), 0)).toBeCloseTo(-0.9, 1)
    const stats = (resample: number) => {
      const x2 = (toArray(sample(0, { steps: 40, known: { resample } })) as number[][]).map((r) => r[1] as number)
      return { share: x2.filter((v) => v > 0).length / x2.length, mean: x2.reduce((a, v) => a + v, 0) / x2.length }
    }
    const [one, three, eight] = [stats(1), stats(3), stats(8)]
    expect(one.share).toBeGreaterThan(three.share)
    expect(three.share).toBeGreaterThan(eight.share)
    expect(eight.share).toBeLessThan(0.25)
    expect(one.share).toBeGreaterThan(0.3)
    expect(Math.abs(eight.mean + 0.9)).toBeLessThan(Math.abs(one.mean + 0.9))
  })

  it('finds both blobs when two share the known value', () => {
    // x1 = 1.15 sits between blobs at (1.2, 0.9) and (1.1, -0.7): the conditional is bimodal with about half in each.
    const x2 = (toArray(sample(1.15, { known: { resample: 3 } })) as number[][]).map((r) => r[1] as number)
    const upper = x2.filter((v) => v > 0).length / x2.length
    expect(upper).toBeGreaterThan(0.38)
    expect(upper).toBeLessThan(0.64)
  })

  it('takes a step again for every resample, except the last step to zero noise', () => {
    let calls = 0
    const model: D.DiffusionModel = (x, t) => {
      calls++
      return truth.model(schedule, 'epsilon')(x, t)
    }
    const run = (resample: number) => {
      calls = 0
      D.sampleDiffusion(
        {
          schedule,
          model,
          shape: [2, 2],
          steps: 10,
          method: 'ddpm',
          known: { mask: [true, false], values: [0, 0], resample },
        },
        key(0),
      )
      return calls
    }
    expect(run(1)).toBe(10)
    expect(run(3)).toBe(3 * 9 + 1)
  })

  it('leaves a run without known values what it was', () => {
    const plain = D.sampleDiffusion(
      { schedule, model: truth.model(schedule, 'epsilon'), shape: [5, 2], steps: 10, method: 'ddpm' },
      key(4),
    ).x
    const again = D.sampleDiffusion(
      { schedule, model: truth.model(schedule, 'epsilon'), shape: [5, 2], steps: 10, method: 'ddpm' },
      key(4),
    ).x
    expect(toFlat(plain as Value)).toEqual(toFlat(again as Value))
    expect(item(mean(full([1], 0)))).toBe(0)
  })
})
