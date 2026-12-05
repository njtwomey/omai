import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, jvp, vmap } from '../../autodiff/index.ts'
import { erf } from '../../numerics/special/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, cast, mul, sum, tensor, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { geluExact } from './_gelu.ts'

// The exact GELU as one primitive against the chain it replaces, `0.5 x (1 + erf(x / sqrt 2))`: the value to the bit (float64 and
// float32), the gradient against the closed form Phi(x) + x phi(x) and the chain's, the second derivative and vmap through
// `checkPrimitive`, and a gradient taken under another transformation (from operations) equal to the fused one to the bit.

const n = (seed: number, shape: number[], scale = 1): Value => mul(normal(key(seed), shape), scale)
const bits = (v: Value): number[] => Array.from(toFlat(v))
const chain = (v: Value): Value => mul(mul(v, 0.5), add(erf(mul(v, Math.SQRT1_2)), 1))
const special = tensor([0, -0, 1, -1, 3, -3, 6, -6, 40, -40, 1e-300, 1e300, Number.NaN, Infinity, -Infinity])
const worstRelative = (a: number[], b: number[]): number =>
  Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)))) / Math.max(...b.map(Math.abs))

describe('geluExact', () => {
  it('is the chain of operations to the bit', () => {
    for (const x of [n(1, [64, 8], 3), n(2, [200], 0.01), special]) expect(bits(geluExact(x))).toEqual(bits(chain(x)))
  })

  it('takes the chain in float32', () => {
    const x = cast(n(3, [100], 3), 'float32')
    expect(geluExact(x).dtype).toBe('float32')
    expect(bits(geluExact(x))).toEqual(bits(chain(x)))
  })

  it("has the gradient Phi(x) + x phi(x), within the last bits of the chain's", () => {
    const x = n(4, [400], 3)
    const cotangent = n(5, [400])
    const fused = bits(grad((v: Value) => sum(mul(geluExact(v), cotangent)))(x) as Value)
    const chained = bits(grad((v: Value) => sum(mul(chain(v), cotangent)))(x) as Value)
    expect(worstRelative(fused, chained)).toBeLessThan(1e-14)
    const phi = (v: number): number => Math.exp(-0.5 * v * v) / Math.sqrt(2 * Math.PI)
    const cdf = bits(mul(add(erf(mul(x, Math.SQRT1_2)), 1), 0.5))
    const weights = bits(cotangent)
    const closed = bits(x).map((v, i) => (weights[i] as number) * ((cdf[i] as number) + v * phi(v)))
    expect(worstRelative(fused, closed)).toBeLessThan(1e-14)
  })

  it('checkPrimitive to the second order and under vmap', () => {
    const report = checkPrimitive((x: Value) => geluExact(x), [n(6, [12], 2)], { order: 2, rtol: 1e-5, atol: 1e-7 })
    expect(report.failures).toEqual([])
  })

  it('a gradient taken under another transformation (from operations) equals the fused one to the bit', () => {
    const x = n(7, [300], 3)
    const cotangent = n(8, [300])
    const f = (v: Value): Value => sum(mul(geluExact(v), cotangent))
    const viaOperations = jvp((v: Value) => grad(f)(v) as Value, x, zeros([300]) as Value).out
    expect(bits(viaOperations)).toEqual(bits(grad(f)(x) as Value))
  })

  it('batches like a loop, has slope 1/2 at 0 and vanishes far on the negative side', () => {
    const xs = n(9, [4, 6], 2)
    expect(bits(vmap((x: Value) => geluExact(x), [0])(xs))).toEqual(bits(geluExact(xs)))
    const slope = (at: number[]): number[] => bits(grad((v: Value) => sum(geluExact(v)))(tensor(at) as Value) as Value)
    expect(slope([0])[0]).toBeCloseTo(0.5, 15)
    const [far, near] = slope([-40, 40]) as [number, number]
    expect(Math.abs(far)).toBeLessThan(1e-300)
    expect(near).toBeCloseTo(1, 15)
  })
})
