import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../autodiff/index.ts'
import { key, normal } from '../random/index.ts'
import { add, item, sub, sum, toArray, toFlat, type Value } from '../tensor/index.ts'
import { sigmoidContrastive, sigmoidContrastiveRing } from './contrastive.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const worst = (a: Value, b: Value): number => Math.max(...toFlat(sub(a, b)).map(Math.abs))
const x = n(1, [12, 5])
const y = add(x, n(2, [12, 5]))

describe('the ring form of the sigmoid contrastive loss', () => {
  it('equals the full loss for every number of devices, with and without normalising', () => {
    for (const normalise of [true, false])
      for (const reduction of ['mean', 'sum'] as const) {
        const want = item(sigmoidContrastive(x, y, { normalise, reduction, logitScale: 2.5, bias: -3 }))
        for (const devices of [1, 2, 3, 4, 6, 12]) {
          const ring = sigmoidContrastiveRing(x, y, { devices, normalise, reduction, logitScale: 2.5, bias: -3 })
          expect(item(ring.loss)).toBeCloseTo(want, 12)
        }
      }
  })

  it('splits the loss over devices and steps: the shares add up and step 0 is where the positives are', () => {
    const ring = sigmoidContrastiveRing(x, y, { devices: 4 })
    expect(ring.perDevice.shape).toEqual([4])
    expect(ring.byStep.shape).toEqual([4, 4])
    expect(item(sum(ring.perDevice))).toBeCloseTo(item(ring.loss), 12)
    expect(item(sum(ring.byStep))).toBeCloseTo(item(ring.loss), 12)
    // Each entry of the step table is the brute-force sum of the matching block of the full matrix of terms.
    const full = toArray(sigmoidContrastive(x, y, { reduction: 'none' })) as number[][]
    const blocks = 4
    const size = 3
    for (let s = 0; s < blocks; s++)
      for (let k = 0; k < blocks; k++) {
        let total = 0
        const c = (k + s) % blocks
        for (let i = 0; i < size; i++)
          for (let j = 0; j < size; j++) total += (full[k * size + i] as number[])[c * size + j] as number
        expect(toFlat(ring.byStep)[s * blocks + k]).toBeCloseTo(total / 12, 12)
      }
  })

  it('has the same gradient as the full loss in the embeddings, the scale and the bias', () => {
    const point = [x, y, n(3, []), n(4, [])]
    const loss =
      (ring: boolean, at: number) =>
      (v: Value): Value => {
        const [a, b, t, c] = point.map((p, i) => (i === at ? v : p)) as [Value, Value, Value, Value]
        return ring
          ? sigmoidContrastiveRing(a, b, { devices: 3, logitScale: t, bias: c }).loss
          : sigmoidContrastive(a, b, { logitScale: t, bias: c })
      }
    for (const at of [0, 1, 2, 3]) {
      const full = valueAndGrad(loss(false, at))(point[at] as Value)
      const ring = valueAndGrad(loss(true, at))(point[at] as Value)
      expect(item(ring.value)).toBeCloseTo(item(full.value), 12)
      expect(worst(ring.grad as Value, full.grad as Value)).toBeLessThan(1e-12)
    }
  })

  it('refuses a device count that does not divide the batch', () => {
    expect(() => sigmoidContrastiveRing(x, y, { devices: 5 })).toThrow(/do not divide/)
    expect(() => sigmoidContrastiveRing(x, y, { devices: 0 })).toThrow(/do not divide/)
    expect(() => sigmoidContrastiveRing(x, y, { devices: 2, reduction: 'none' as never })).toThrow(/reduction/)
  })
})
