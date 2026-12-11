import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { svd } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { add, mul, reshape, sum, tensor, toArray, toFlat, transpose, type Value } from '../tensor/index.ts'
import { adamw } from './adaptive.ts'
import {
  muon,
  type NewtonSchulzCoefficients,
  newtonSchulzCubic,
  newtonSchulzOrthogonalise,
  newtonSchulzQuintic,
  scaleByMuon,
} from './orthogonalised.ts'
import { applyUpdates, multiTransform } from './transform.ts'

const rows = (v: Value): number[][] => toArray(v) as number[][]
const singular = (v: Value): number[] => Array.from(toFlat(svd(v).s))

/** U diag(p^steps(s / (|M|_F + 1e-7))) Vh: what the iteration does to the singular values, by the definition. */
function viaSvd(m: Value, steps: number, [a, b, c]: NewtonSchulzCoefficients): number[][] {
  const { u, s, vh } = svd(m)
  const flat = toFlat(m)
  const frobenius = Math.sqrt(Array.from(flat).reduce((acc, v) => acc + v * v, 0)) + 1e-7
  const sigma = Array.from(toFlat(s)).map((v) => {
    let x = v / frobenius
    for (let k = 0; k < steps; k++) x = a * x + b * x ** 3 + c * x ** 5
    return x
  })
  const [uu, vv] = [rows(u), rows(vh)]
  return uu.map((row) =>
    (vv[0] as number[]).map((_, j) =>
      row.reduce((acc, uik, k) => acc + uik * (sigma[k] as number) * ((vv[k] as number[])[j] as number), 0),
    ),
  )
}

describe('newtonSchulzOrthogonalise', () => {
  it('is U p^k(S) V^T of the singular value decomposition, for a wide, a tall and a square matrix', () => {
    for (const [shape, seed] of [
      [[4, 6], 1],
      [[6, 4], 2],
      [[5, 5], 3],
    ] as const) {
      const m = normal(key(seed), [...shape])
      for (const coefficients of [newtonSchulzQuintic, newtonSchulzCubic]) {
        const got = rows(newtonSchulzOrthogonalise(m, 5, coefficients))
        const want = viaSvd(m, 5, coefficients)
        for (const [i, row] of got.entries())
          for (const [j, v] of row.entries()) expect(v).toBeCloseTo((want[i] as number[])[j] as number, 9)
      }
    }
  })

  it('with no steps is the matrix over its Frobenius norm', () => {
    const got = rows(
      newtonSchulzOrthogonalise(
        [
          [3, 0],
          [0, 4],
        ],
        0,
      ),
    )
    expect(got[0]?.[0]).toBeCloseTo(0.6, 6)
    expect(got[1]?.[1]).toBeCloseTo(0.8, 6)
  })

  it('keeps the singular values of the tuned quintic in about [0.7, 1.2] after 5 steps', () => {
    for (const seed of [1, 2, 3]) {
      const s = singular(newtonSchulzOrthogonalise(normal(key(seed), [4, 6])))
      expect(Math.min(...s)).toBeGreaterThan(0.6)
      expect(Math.max(...s)).toBeLessThan(1.3)
    }
  })

  it('lifts a tiny singular value to about 1 in 5 steps with the quintic, where the cubic only reaches 1.5^5 times it', () => {
    const m = [
      [1, 0],
      [0, 0.01],
    ]
    const quintic = singular(newtonSchulzOrthogonalise(m))
    expect(Math.min(...quintic)).toBeGreaterThan(0.6)
    const cubic = singular(newtonSchulzOrthogonalise(m, 5, newtonSchulzCubic))
    expect(Math.min(...cubic)).toBeCloseTo(0.01 * 1.5 ** 5, 2)
  })

  it('takes the cubic to exactly orthogonal: 12 steps leave every singular value at 1 to 6 digits', () => {
    for (const seed of [1, 2, 3]) {
      const s = singular(newtonSchulzOrthogonalise(normal(key(seed), [4, 6]), 12, newtonSchulzCubic))
      for (const v of s) expect(v).toBeCloseTo(1, 6)
    }
  })

  it('does not depend on the scale of the matrix, and commutes with transposition', () => {
    const m = normal(key(4), [3, 5])
    const a = rows(newtonSchulzOrthogonalise(m))
    const b = rows(newtonSchulzOrthogonalise(mul(m, 37)))
    for (const [i, row] of a.entries()) for (const [j, v] of row.entries()) expect(b[i]?.[j]).toBeCloseTo(v, 6)
    // A tall matrix takes the transposed route inside, so the two shapes must agree exactly.
    const flipped = rows(transpose(newtonSchulzOrthogonalise(transpose(m))))
    for (const [i, row] of a.entries()) for (const [j, v] of row.entries()) expect(flipped[i]?.[j]).toBeCloseTo(v, 12)
  })

  it('is differentiable: the gradient of a linear read-out matches a central difference', () => {
    const w = tensor([
      [0.3, -1, 2],
      [0.5, 0.1, -0.7],
    ])
    const f = (x: Value): Value => sum(mul(newtonSchulzOrthogonalise(x), w))
    const point = tensor([
      [1, 0.2, -0.4],
      [0.3, 0.9, 0.5],
    ])
    const g = rows(grad(f)(point))
    const h = 1e-6
    for (const [i, j] of [
      [0, 0],
      [1, 2],
    ] as const) {
      const bump = (d: number): Value =>
        tensor(rows(point).map((row, r) => row.map((v, c) => (r === i && c === j ? v + d : v))))
      const numeric = (Number(toFlat(f(bump(h)))[0]) - Number(toFlat(f(bump(-h)))[0])) / (2 * h)
      expect(g[i]?.[j]).toBeCloseTo(numeric, 6)
    }
  })

  it('refuses vectors, a negative number of steps and coefficients that are not three numbers', () => {
    expect(() => newtonSchulzOrthogonalise([1, 2, 3])).toThrow(/matrix/)
    expect(() => newtonSchulzOrthogonalise([[1, 2]], -1)).toThrow(/steps/)
    expect(() => newtonSchulzOrthogonalise([[1, 2]], 2.5)).toThrow(/steps/)
    expect(() => newtonSchulzOrthogonalise([[1, 2]], 5, [1, 2] as never)).toThrow(/coefficients/)
    expect(() => newtonSchulzOrthogonalise([[1, 2]], 5, [1, Number.NaN, 0])).toThrow(/coefficients/)
  })
})

describe('scaleByMuon and muon', () => {
  const g1 = tensor([
    [1, 0.5, -0.3],
    [0.2, -1, 0.8],
  ])
  const g2 = tensor([
    [-0.4, 0.9, 0.1],
    [0.7, 0.3, -0.6],
  ])

  it('first step, no Nesterov: the update is the orthogonalised gradient and the momentum the gradient', () => {
    const t = scaleByMuon({ nesterov: false })
    const { updates, state } = t.update(g1, t.init(g1))
    const want = rows(newtonSchulzOrthogonalise(g1))
    for (const [i, row] of rows(updates as Value).entries())
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo((want[i] as number[])[j] as number, 12)
    expect(rows(state.momentum as Value)).toEqual(rows(g1))
  })

  it('accumulates momentum as beta m + g and orthogonalises g + beta m with Nesterov', () => {
    const t = scaleByMuon({ momentum: 0.9 })
    const first = t.update(g1, t.init(g1))
    const second = t.update(g2, first.state)
    const m2 = add(mul(g1, 0.9), g2)
    for (const [i, row] of rows(second.state.momentum as Value).entries())
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo(rows(m2)[i]?.[j] as number, 12)
    const want = rows(newtonSchulzOrthogonalise(add(g2, mul(m2, 0.9))))
    for (const [i, row] of rows(second.updates as Value).entries())
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo((want[i] as number[])[j] as number, 12)
  })

  it("scales by max(1, A / B)^(1/2) ('jordan') or 0.2 max(A, B)^(1/2) ('moonlight')", () => {
    const tall = tensor([
      [1, 0.2],
      [0.3, -1],
      [0.5, 0.5],
      [-0.7, 0.1],
    ])
    const wide = tensor([
      [1, 0.2, 0.3, -1],
      [0.5, 0.5, -0.7, 0.1],
    ])
    const base = (m: Value): number[][] => rows(newtonSchulzOrthogonalise(m))
    const cases = [
      [tall, 'jordan', Math.SQRT2],
      [wide, 'jordan', 1],
      [tall, 'moonlight', 0.4],
      [wide, 'moonlight', 0.4],
    ] as const
    for (const [m, scale, factor] of cases) {
      const t = scaleByMuon({ nesterov: false, scale })
      const got = rows(t.update(m, t.init(m)).updates as Value)
      for (const [i, row] of base(m).entries())
        for (const [j, v] of row.entries()) expect(got[i]?.[j]).toBeCloseTo(v * factor, 12)
    }
  })

  it('bounds the spectrum of every update: singular values of the update over the shape factor lie in [0.6, 1.3]', () => {
    for (const seed of [5, 6]) {
      const g = normal(key(seed), [3, 5])
      const t = scaleByMuon()
      const s = singular(t.update(g, t.init(g)).updates as Value)
      expect(Math.min(...s)).toBeGreaterThan(0.6)
      expect(Math.max(...s)).toBeLessThan(1.3)
    }
  })

  it('takes a step of -lr (factor NS + weight decay p), and a schedule of the step count', () => {
    const p = tensor([
      [1, -2, 0.5],
      [0, 0.3, -1],
    ])
    const opt = muon({ learningRate: (step) => 0.1 / (step + 1), weightDecay: 0.2, nesterov: false })
    const state0 = opt.init(p)
    const first = opt.update(g1, state0, p)
    const ns = rows(newtonSchulzOrthogonalise(g1))
    for (const [i, row] of rows(first.updates as Value).entries())
      for (const [j, v] of row.entries())
        expect(v).toBeCloseTo(
          -0.1 * (((ns[i] as number[])[j] as number) + 0.2 * ((rows(p)[i] as number[])[j] as number)),
          12,
        )
    // The second step uses lr 0.05 and the momentum of both gradients.
    const second = opt.update(g2, first.state, p)
    const m2 = add(mul(g1, 0.95), g2)
    const want = rows(newtonSchulzOrthogonalise(m2))
    for (const [i, row] of rows(second.updates as Value).entries())
      for (const [j, v] of row.entries())
        expect(v).toBeCloseTo(
          -0.05 * (((want[i] as number[])[j] as number) + 0.2 * ((rows(p)[i] as number[])[j] as number)),
          12,
        )
    expect(opt.name).toBe('chain(scaleByMuon, addDecayedWeights, scaleByLearningRate)')
  })

  it('flattens the trailing axes of a convolution kernel into columns', () => {
    const kernel = normal(key(7), [4, 2, 3, 3])
    const t = scaleByMuon({ nesterov: false })
    const got = t.update(kernel, t.init(kernel)).updates as Value
    expect(got.shape).toEqual([4, 2, 3, 3])
    // The same numbers as orthogonalising the [4, 18] reshape, since the shape factor is 1 for 4 x 18.
    const reference = Array.from(toFlat(newtonSchulzOrthogonalise(reshape(kernel, [4, 18]))))
    for (const [i, v] of Array.from(toFlat(got)).entries()) expect(v).toBeCloseTo(reference[i] as number, 12)
  })

  it('leaves vectors to Adam through multiTransform and refuses them itself', () => {
    const params = {
      w: tensor([
        [1, 0.2],
        [0.3, -1],
      ]),
      b: tensor([0.5, -0.5]),
    }
    const grads = {
      w: tensor([
        [0.4, -0.2],
        [0.1, 0.9],
      ]),
      b: tensor([0.3, -0.6]),
    }
    expect(() => muon({ learningRate: 0.1 }).update(grads, muon({ learningRate: 0.1 }).init(params), params)).toThrow(
      /multiTransform/,
    )
    const labels = { w: 'matrix', b: 'vector' }
    const mixed = multiTransform({ matrix: muon({ learningRate: 0.1 }), vector: adamw({ learningRate: 0.01 }) }, labels)
    const out = mixed.update(grads, mixed.init(params), params).updates as { w: Value; b: Value }
    const solo = adamw({ learningRate: 0.01 })
    const want = solo.update([grads.b], solo.init([params.b]), [params.b]).updates as Value[]
    for (const [i, v] of Array.from(toFlat(out.b)).entries())
      expect(v).toBeCloseTo(Array.from(toFlat(want[0] as Value))[i] as number, 14)
    expect(out.w.shape).toEqual([2, 2])
  })

  it('refuses a momentum outside [0, 1)', () => {
    expect(() => scaleByMuon({ momentum: 1 })).toThrow(/momentum/)
    expect(() => scaleByMuon({ momentum: -0.1 })).toThrow(/momentum/)
  })

  it('descends a quadratic: the matrix fit of a target loses most of its error in 40 steps', () => {
    const target = tensor([
      [1, -0.5, 0.2],
      [0.3, 0.8, -1],
      [0.6, 0.1, 0.4],
    ])
    const loss = (w: Value): Value => sum(mul(add(w, mul(target, -1)), add(w, mul(target, -1))))
    const opt = muon({ learningRate: 0.05, momentum: 0.8 })
    let w: Value = tensor([
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ])
    let state = opt.init(w)
    const start = Number(toFlat(loss(w))[0])
    for (let i = 0; i < 40; i++) {
      const step = opt.update(grad(loss)(w), state, w)
      state = step.state
      w = applyUpdates(w, step.updates) as Value
    }
    expect(Number(toFlat(loss(w))[0])).toBeLessThan(0.05 * start)
  })
})
