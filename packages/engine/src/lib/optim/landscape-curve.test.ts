import { describe, expect, it } from 'vitest'
import { foldIn, key, uniform } from '../random/index.ts'
import { linspace, square, sub, sum, tensor, toFlat, type Value } from '../tensor/index.ts'
import { adam } from './adaptive.ts'
import { barrier, bezierSlice, fitBezierCurve } from './landscape.ts'
import { scaleByLearningRate } from './transform.ts'

/** The ring valley (|x|^2 - 1)^2: minima on the unit circle, a barrier of height 1 at its centre. */
const ring = (x: Value): Value => square(sub(sum(square(x)), 1))
const a = tensor([-1, 0])
const b = tensor([1, 0])
const grid = linspace(0, 1, 21)
const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))

describe('fitBezierCurve', () => {
  it('without steps returns the start: the midpoint of the ends, or the given control point', () => {
    expect(flat(fitBezierCurve(ring, a, b, { steps: 0, key: key(0) }))).toEqual([0, 0])
    expect(flat(fitBezierCurve(ring, a, b, { steps: 0, key: key(0), init: tensor([0.3, 0.7]) }))).toEqual([0.3, 0.7])
  })

  it('replays the documented draws: plain gradient steps on a bowl follow c - m <- (c - m)(1 - 0.8 t^2 (1 - t)^2)', () => {
    // Both ends at the minimum m: phi(t) - m = 2 t (1 - t) (c - m), so the gradient is 8 t^2 (1 - t)^2 (c - m).
    const m = tensor([1, 2])
    const bowl = (x: Value): Value => sum(square(sub(x, m)))
    const steps = 6
    const got = flat(
      fitBezierCurve(bowl, m, m, { steps, key: key(3), init: tensor([4, -1]), optimizer: scaleByLearningRate(0.1) }),
    )
    let shrink = 1
    for (let s = 0; s < steps; s++) {
      const t = flat(uniform(foldIn(key(3), s), [1]))[0] as number
      shrink *= 1 - 0.8 * t ** 2 * (1 - t) ** 2
    }
    expect(got[0]).toBeCloseTo(1 + 3 * shrink, 12)
    expect(got[1]).toBeCloseTo(2 - 3 * shrink, 12)
  })

  it('converges to the minimum when both ends sit in it', () => {
    const m = tensor([1, 2])
    const bowl = (x: Value): Value => sum(square(sub(x, m)))
    const c = fitBezierCurve(bowl, m, m, {
      steps: 400,
      key: key(0),
      init: tensor([3, 3]),
      optimizer: adam({ learningRate: 0.1 }),
    })
    const [x, y] = flat(c)
    expect(x).toBeCloseTo(1, 6)
    expect(y).toBeCloseTo(2, 6)
  })

  it('bends the path round a barrier: the straight line over the ring valley has barrier 1, the fitted curve under 0.1', () => {
    const line = bezierSlice(ring, a, tensor([0, 0]), b, grid)
    expect(barrier(line)).toBeCloseTo(1, 12)
    const c = fitBezierCurve(ring, a, b, {
      steps: 300,
      key: key(1),
      optimizer: adam({ learningRate: 0.05 }),
      init: tensor([0, 0.5]),
    })
    const curve = bezierSlice(ring, a, c, b, grid)
    expect(barrier(curve)).toBeLessThan(0.1)
    const [first, ...rest] = flat(curve.losses)
    expect(first).toBeCloseTo(0, 12)
    expect(rest.at(-1)).toBeCloseTo(0, 12)
    expect(Math.abs(flat(c)[1] as number)).toBeGreaterThan(1)
  })

  it('is reproducible from the key and takes a tree of parameters', () => {
    const tree = (v: number[]): { w: Value; v: Value } => ({ w: tensor([v[0] as number]), v: tensor([v[1] as number]) })
    const loss = (p: unknown): Value => {
      const { w, v } = p as { w: Value; v: Value }
      return sum(square(sub(w, v)))
    }
    const options = { steps: 20, key: key(5), optimizer: adam({ learningRate: 0.05 }) }
    const first = fitBezierCurve(loss, tree([1, 2]), tree([0, -1]), options)
    const again = fitBezierCurve(loss, tree([1, 2]), tree([0, -1]), options)
    expect(flat(first.w)).toEqual(flat(again.w))
    expect(flat(first.v)).toEqual(flat(again.v))
  })

  it('refuses a negative or fractional number of steps', () => {
    expect(() => fitBezierCurve(ring, a, b, { steps: -1, key: key(0) })).toThrow(/steps/)
    expect(() => fitBezierCurve(ring, a, b, { steps: 1.5, key: key(0) })).toThrow(/steps/)
  })
})
