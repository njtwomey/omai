import { describe, expect, it } from 'vitest'
import { expectClose } from '../../testing/close.ts'
import { key } from '../random/index.ts'
import { quantile } from '../stats/index.ts'
import { abs, item, max, tensor, toArray } from '../tensor/index.ts'
import * as D from './index.ts'

const schedule = D.linearSchedule()

describe('thresholdX0', () => {
  it('clips to a fixed range as before', () => {
    expect(toArray(D.thresholdX0([[-2, 0.3, 5]], [-1, 1]))).toEqual([[-1, 0.3, 1]])
  })

  it('divides a row by its largest absolute value when that exceeds one, and leaves a row inside [-1, 1] alone', () => {
    const out = toArray(
      D.thresholdX0(
        [
          [1.5, -3, 0],
          [0.2, -0.4, 0.9],
        ],
        { kind: 'dynamic', percentile: 1 },
      ),
    ) as number[][]
    expect(out[0]).toEqual([0.5, -1, 0])
    expect(out[1]).toEqual([0.2, -0.4, 0.9])
  })

  it('takes the scale from the quantile of the absolute values, as numpy does, and clips what lies above it', () => {
    const row = [0.5, -4, 1, 2, -3, 1.5, 0.1, 6]
    const q = quantile(row.map(Math.abs), 0.75)
    const out = (toArray(D.thresholdX0([row], { kind: 'dynamic', percentile: 0.75 })) as number[][])[0] as number[]
    expectClose(
      out,
      row.map((v) => Math.max(-q, Math.min(q, v)) / q),
      1e-12,
    )
    expect(Math.max(...out.map(Math.abs))).toBeCloseTo(1, 12)
  })

  it('floors the scale and works on images: one scale per sample over every other axis', () => {
    const x = tensor([
      [[[0.1, 0.2]], [[0.3, 0.4]]],
      [[[2, 4]], [[1, 0]]],
    ])
    const out = toArray(D.thresholdX0(x, { kind: 'dynamic', percentile: 1, floor: 0.5 })) as number[][][][]
    // Sample 0: the scale is the floor 0.5 (its largest value is 0.4); sample 1: its largest value, 4.
    expect(out[0]).toEqual([[[0.2, 0.4]], [[0.6, 0.8]]])
    expect(out[1]).toEqual([[[0.5, 1]], [[0.25, 0]]])
  })

  it('refuses a percentile written in percent', () => {
    expect(() => D.thresholdX0([[1]], { kind: 'dynamic', percentile: 99.5 })).toThrow(/percentile/)
  })
})

describe('dynamic thresholding in a sampler', () => {
  // A mixture whose data lie outside [-1, 1]: the clean-sample estimate must be pulled in.
  const truth = D.gaussianMixtureTruth({
    means: [
      [3, 2.5],
      [-2.5, 3.5],
    ],
    stds: 0.2,
  })
  const model = truth.model(schedule, 'epsilon')
  const options = { schedule, model, shape: [24, 2], steps: 12, method: 'ddim' } as const

  it('keeps every clean-sample estimate inside [-1, 1], where a static clip only reaches the boundary', () => {
    const dynamic = D.sampleDiffusion({ ...options, clipX0: { kind: 'dynamic', percentile: 0.995 } }, key(1))
    expect(item(max(abs(dynamic.x0Hat)))).toBeLessThanOrEqual(1 + 1e-12)
    expect(item(max(abs(dynamic.x)))).toBeLessThanOrEqual(1 + 1e-9)
  })

  it('is the same as wrapping the model: the option and dynamicThresholding give the same samples', () => {
    const clip = { kind: 'dynamic', percentile: 0.9, floor: 1 } as const
    const viaOption = D.sampleDiffusion({ ...options, clipX0: clip }, key(2)).x
    const viaWrapper = D.sampleDiffusion(
      { ...options, model: D.dynamicThresholding(model, schedule, { percentile: 0.9 }) },
      key(2),
    ).x
    expectClose(viaOption, viaWrapper, 1e-9)
  })

  it('returns the same parameterisation it was given', () => {
    const x = tensor([[0.4, -0.2]])
    const eps = D.dynamicThresholding(truth.model(schedule, 'epsilon'), schedule, { percentile: 1 })(x, 0.5)
    const x0 = D.dynamicThresholding(truth.model(schedule, 'x0'), schedule, { percentile: 1, prediction: 'x0' })(x, 0.5)
    const implied = D.toX0AndNoise('epsilon', eps, x, schedule.alpha(0.5), schedule.sigma(0.5)).x0
    expectClose(implied, x0, 1e-10)
  })
})

describe('fromX0AndNoise', () => {
  it('inverts toX0AndNoise for every prediction', () => {
    const [alpha, sigma] = [0.6, 0.8]
    const [x0, noise] = [tensor([[2, -1]]), tensor([[0.5, 1]])]
    const xt = tensor([[0.6 * 2 + 0.8 * 0.5, 0.6 * -1 + 0.8 * 1]])
    for (const p of ['epsilon', 'x0', 'v', 'score'] as const) {
      const out = D.fromX0AndNoise(p, x0, noise, alpha, sigma)
      const back = D.toX0AndNoise(p, out, xt, alpha, sigma)
      expectClose(back.x0, x0, 1e-12)
      expectClose(back.noise, noise, 1e-12)
    }
  })
})
