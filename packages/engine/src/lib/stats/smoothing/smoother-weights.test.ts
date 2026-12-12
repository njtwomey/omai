import { describe, expect, it } from 'vitest'
import { matmul, toFlat } from '../../tensor/index.ts'
import { nadarayaWatson, smootherWeights } from './smoothers.ts'

describe('smootherWeights', () => {
  it('writes the estimate as a weighted sum of the responses', () => {
    const x = [0, 1, 2, 4]
    const y = [1, 3, 2, 5]
    const smooth = (r: Parameters<typeof nadarayaWatson>[1]) => nadarayaWatson(x, r, [0.5, 3], { bandwidth: 1 })
    const weights = smootherWeights(smooth, 4)
    expect(weights.shape).toEqual([2, 4])
    for (const [i, v] of toFlat(matmul(weights, [[1], [3], [2], [5]])).entries())
      expect(v).toBeCloseTo(toFlat(smooth(y))[i] ?? 0, 12)
  })
})
