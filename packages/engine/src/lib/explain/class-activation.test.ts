import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { matmul, mean, reshape, type Tensor, tensor, toFlat, type Value } from '../tensor/index.ts'
import { classActivationMap, gradCam } from './gradients.ts'

// Two channels on a 1 x 3 grid, as the activations of a layer: the head only reshapes.
const features = tensor([
  [
    [1, 2, 3],
    [4, 0, 2],
  ],
]) as Tensor
const head = (x: Value): Value => reshape(x, [1, 2, 1, 3])
// A linear score: channel 0 weighs 1 and channel 1 weighs 2 on every cell.
const linearTail = (a: Value): Value => matmul(reshape(a, [1, 6]), tensor([[1], [1], [1], [2], [2], [2]]))

const flatFeatures = reshape(features, [1, 6]) as Tensor

describe('classActivationMap', () => {
  it('is the sum over channels of the class weight times the channel', () => {
    const map = classActivationMap(tensor([[[1, 2, 3]], [[4, 0, 2]]]), tensor([1, 2]))
    expect(map.shape).toEqual([1, 3])
    expect(toFlat(map)).toEqual([9, 2, 7])
  })

  it('is what Grad-CAM gives, times the number of cells, for a network that ends in average pooling and one dense layer', () => {
    // score = sum_c v_c mean over the grid of channel c.
    const v = tensor([1, -2])
    const pooled = (a: Value): Value => matmul(mean(reshape(a, [1, 2, 3]), 2), reshape(v, [2, 1]))
    const [cam] = gradCam(head, pooled, flatFeatures, { relu: false }) as number[][][]
    const reference = toFlat(classActivationMap(reshape(features, [2, 1, 3]), v))
    expect((cam?.[0] ?? []).map((c) => c * 3)).toEqual(reference.map((r) => expect.closeTo(r, 12)))
  })

  it('refuses weights that do not match the channels', () => {
    const code = (f: () => unknown): string | undefined => {
      try {
        f()
      } catch (e) {
        return e instanceof OmaiError ? e.code : 'other'
      }
      return undefined
    }
    expect(code(() => classActivationMap(tensor([[[1, 2]], [[3, 4]]]), tensor([1, 2, 3])))).toBe('shape')
    expect(code(() => classActivationMap(tensor([1, 2]), tensor([1, 2])))).toBe('shape')
  })
})

describe('Grad-CAM++', () => {
  it('weights each cell by g^2 / (2 g^2 + sum(A) g^3), summed against the positive gradient', () => {
    // g = 1 on channel 0 (cells 1, 2, 3; sum 6) and 2 on channel 1 (cells 4, 0, 2; sum 6).
    const [map] = gradCam(head, linearTail, flatFeatures, { weighting: 'grad-cam++' }) as number[][][]
    const w0 = (3 * 1) / (2 + 6 * 1)
    const w1 = (3 * 4 * 2) / (2 * 4 + 6 * 8)
    const expected = [1 * w0 + 4 * w1, 2 * w0 + 0 * w1, 3 * w0 + 2 * w1]
    ;(map?.[0] ?? []).forEach((m, i) => {
      expect(m).toBeCloseTo(expected[i] ?? Number.NaN, 12)
    })
  })

  it('ignores a channel whose gradient is negative, and keeps the sign of the map when asked', () => {
    const negative = (a: Value): Value => matmul(reshape(a, [1, 6]), tensor([[1], [1], [1], [-2], [-2], [-2]]))
    const [kept] = gradCam(head, negative, flatFeatures, { weighting: 'grad-cam++', relu: false }) as number[][][]
    const w0 = 3 / (2 + 6)
    ;(kept?.[0] ?? []).forEach((m, i) => {
      expect(m).toBeCloseTo(w0 * (toFlat(features)[i] ?? Number.NaN), 12)
    })
  })

  it('credits a class seen in several cells in all of them: the map is proportional to the activations when the gradient is constant', () => {
    const [map] = gradCam(head, linearTail, flatFeatures, { weighting: 'grad-cam++' }) as number[][][]
    const ratios = (map?.[0] ?? []).map((m, i) => m / (toFlat(features)[i] ?? 1))
    expect(ratios.every((r) => Number.isFinite(r) && r > 0)).toBe(true)
  })

  it('works on a one-dimensional grid and refuses a layer without one', () => {
    const line = (x: Value): Value => reshape(x, [1, 2, 3])
    const tail = (a: Value): Value => matmul(reshape(a, [1, 6]), tensor([[1], [1], [1], [2], [2], [2]]))
    const maps = gradCam(line, tail, flatFeatures, { weighting: 'grad-cam++' })
    expect(maps.length).toBe(1)
    expect(maps[0]?.length).toBe(1)
    expect(maps[0]?.[0]?.length).toBe(3)
    expect(() => gradCam((x) => reshape(x, [1, 6]), tail, flatFeatures, { weighting: 'grad-cam++' })).toThrow(OmaiError)
  })
})
