import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../autodiff/index.ts'
import { foldIn, key, normal } from '../../random/index.ts'
import { item, matmul, reshape, sum, tensor, toArray, toFlat, type Value } from '../../tensor/index.ts'
import { maskFeatures } from '../functional/graph.ts'
import { emaUpdate } from './ema.ts'
import { bgrlLoss, graceLoss, graphMaeLoss } from './graph-self-supervised.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
const X = normal(key(1), [8, 4])
const EDGES = [
  [0, 1, 2, 3, 4, 5, 6, 7, 1, 2],
  [1, 2, 3, 4, 5, 6, 7, 0, 0, 1],
]

describe('maskFeatures', () => {
  it('masks whole columns in columns mode: p = 0 and p = 1 are the identity and zeros, and a column is all kept or all zero', () => {
    expect(
      toArray(
        maskFeatures(
          key(0),
          [
            [1, 2],
            [3, 4],
          ],
          0,
        ).x,
      ),
    ).toEqual([
      [1, 2],
      [3, 4],
    ])
    expect(
      toArray(
        maskFeatures(
          key(0),
          [
            [1, 2],
            [3, 4],
          ],
          1,
        ).x,
      ),
    ).toEqual([
      [0, 0],
      [0, 0],
    ])
    const big = normal(key(2), [6, 40])
    const out = maskFeatures(key(3), big, 0.5)
    const hidden = flat(out.mask)
    expect(hidden.length).toBe(40)
    const kept = hidden.reduce((a, b) => a + b, 0)
    expect(kept).toBeGreaterThan(10)
    expect(kept).toBeLessThan(30)
    const [before, after] = [toArray(big) as number[][], toArray(out.x) as number[][]]
    for (const row of after.keys())
      for (let c = 0; c < 40; c++)
        expect(after[row]?.[c] as number).toBeCloseTo(hidden[c] === 1 ? 0 : (before[row]?.[c] as number), 14)
  })

  it('hides exactly round(p N) nodes in rows mode and puts the token in their place', () => {
    const token = tensor([9, 9, 9, 9])
    const out = maskFeatures(key(4), X, 0.375, { mode: 'rows', token })
    const hidden = flat(out.mask)
    expect(hidden.reduce((a, b) => a + b, 0)).toBe(3)
    const [before, after] = [toArray(X) as number[][], toArray(out.x) as number[][]]
    for (const [i, row] of after.entries()) expect(row).toEqual(hidden[i] === 1 ? [9, 9, 9, 9] : before[i])
    // The same key gives the same nodes; another key (usually) others.
    expect(flat(maskFeatures(key(4), X, 0.375, { mode: 'rows' }).mask)).toEqual(hidden)
    expect(() => maskFeatures(key(0), X, 1.5)).toThrow(/in \[0, 1\]/)
    expect(() => maskFeatures(key(0), X, 0.5, { mode: 'rows', token: [1, 2] })).toThrow(/token/)
  })
})

describe('graceLoss', () => {
  /** The loss of the paper written out on plain arrays, with both views equal to `z` (unit rows). */
  function reference(rows: number[][], tau: number): number {
    const z = rows.map((r) => {
      const n = Math.hypot(...r)
      return r.map((v) => v / n)
    })
    const s = (a: number[], b: number[]): number => a.reduce((t, v, i) => t + v * (b[i] as number), 0) / tau
    let total = 0
    for (const i of z.keys()) {
      let denom = 0
      for (const k of z.keys()) {
        denom += Math.exp(s(z[i] as number[], z[k] as number[]))
        if (k !== i) denom += Math.exp(s(z[i] as number[], z[k] as number[]))
      }
      total += -Math.log(Math.exp(s(z[i] as number[], z[i] as number[])) / denom)
    }
    return total / z.length
  }

  it('equals the formula of Zhu et al. written out on arrays, when the views are uncorrupted', () => {
    const rows = toArray(X) as number[][]
    for (const temperature of [0.2, 0.5, 2]) {
      const got = graceLoss(
        (x) => x,
        X,
        EDGES,
        (h) => h,
        { edgeDrop: 0, featureMask: 0, temperature },
        key(0),
      )
      expect(item(got)).toBeCloseTo(reference(rows, temperature), 10)
    }
  })

  it('tends to log(2N - 1) at a very high temperature, where every similarity is the same', () => {
    const got = graceLoss(
      (x) => x,
      X,
      EDGES,
      (h) => h,
      { edgeDrop: 0, featureMask: 0, temperature: 1e7 },
      key(0),
    )
    expect(item(got)).toBeCloseTo(Math.log(15), 4)
  })

  it('corrupts the two views as asked: each view drops its own share of edges and masks its own columns', () => {
    const seen: { edges: number; mass: number }[] = []
    graceLoss(
      (x, e) => {
        seen.push({ edges: e.shape[1] ?? 0, mass: item(sum(x)) })
        return x
      },
      X,
      EDGES,
      (h) => h,
      { edgeDrop: [0, 1], featureMask: [1, 0] },
      key(5),
    )
    expect(seen.length).toBe(2)
    // View one keeps every edge and masks every column; view two drops every edge and keeps the features.
    expect(seen[0]).toEqual({ edges: 10, mass: 0 })
    expect(seen[1]?.edges).toBe(0)
    expect(seen[1]?.mass).toBeCloseTo(item(sum(X)), 12)
  })

  it('is repeatable for a key, differs between keys, passes a gradient to the head and refuses a bad temperature', () => {
    const w = normal(key(6), [4, 3])
    const loss =
      (k: number) =>
      (m: Value): Value =>
        graceLoss(
          (x) => x,
          X,
          EDGES,
          (h) => matmul(h, m),
          { temperature: 0.5 },
          key(k),
        )
    const a = valueAndGrad(loss(7))(w)
    expect(item(a.value)).toBe(item(valueAndGrad(loss(7))(w).value))
    // The corruption is drawn from the key: some other key gives a different value.
    expect([8, 9, 10, 11].some((k) => item(valueAndGrad(loss(k))(w).value) !== item(a.value))).toBe(true)
    expect(flat(a.grad as Value).every(Number.isFinite)).toBe(true)
    expect(flat(a.grad as Value).some((g) => Math.abs(g) > 1e-6)).toBe(true)
    expect(() =>
      graceLoss(
        (x) => x,
        X,
        EDGES,
        (h) => h,
        { temperature: 0 },
        key(0),
      ),
    ).toThrow(/temperature/)
  })
})

describe('graphMaeLoss', () => {
  const token = tensor([0, 0, 0, 0])

  it('is zero for a decoder that returns the features, and 2^gamma for one that returns their negatives', () => {
    const perfect = graphMaeLoss(
      (h) => h,
      () => X,
      X,
      EDGES,
      token,
      { maskRate: 0.5 },
      key(0),
    )
    expect(item(perfect)).toBeLessThan(1e-12)
    const negated = (gamma: number): number =>
      item(
        graphMaeLoss(
          (h) => h,
          () => mulBy(X, -1),
          X,
          EDGES,
          token,
          { maskRate: 0.5, gamma },
          key(0),
        ),
      )
    expect(negated(1)).toBeCloseTo(2, 10)
    expect(negated(2)).toBeCloseTo(4, 10)
    expect(negated(3)).toBeCloseTo(8, 10)
  })

  it('hides round(rate N) nodes behind the token, and re-masking zeroes their embeddings before decoding', () => {
    const tok = tensor([5, 5, 5, 5])
    const run = (remask: boolean): { masked: number; zeroed: number } => {
      let masked = 0
      let zeroed = 0
      graphMaeLoss(
        (x) => {
          masked = flat(x).filter((_, i) => i % 4 === 0 && flat(x)[i] === 5).length
          return x
        },
        (h) => {
          zeroed = (toArray(h) as number[][]).filter((row) => row.every((v) => v === 0)).length
          return h
        },
        X,
        EDGES,
        tok,
        { maskRate: 0.25, remask },
        key(1),
      )
      return { masked, zeroed }
    }
    expect(run(true)).toEqual({ masked: 2, zeroed: 2 })
    expect(run(false)).toEqual({ masked: 2, zeroed: 0 })
  })

  it('is zero when nothing is hidden, has a gradient in the token, and refuses a bad rate or gamma', () => {
    expect(
      item(
        graphMaeLoss(
          (h) => h,
          () => mulBy(X, -1),
          X,
          EDGES,
          token,
          { maskRate: 0 },
          key(0),
        ),
      ),
    ).toBe(0)
    const g = valueAndGrad((t: Value) =>
      graphMaeLoss(
        (h) => h,
        (h) => h,
        X,
        EDGES,
        t,
        { maskRate: 0.5, remask: false },
        key(2),
      ),
    )(tensor([0.3, -0.2, 0.5, 0.1]))
    expect(flat(g.grad as Value).some((v) => Math.abs(v) > 1e-6)).toBe(true)
    expect(() =>
      graphMaeLoss(
        (h) => h,
        (h) => h,
        X,
        EDGES,
        token,
        { maskRate: 2 },
        key(0),
      ),
    ).toThrow(/maskRate/)
    expect(() =>
      graphMaeLoss(
        (h) => h,
        (h) => h,
        X,
        EDGES,
        token,
        { gamma: 0.5 },
        key(0),
      ),
    ).toThrow(/gamma/)
    // The nodes hidden are those of maskFeatures with the documented key.
    const hidden = flat(maskFeatures(foldIn(key(3), 0), X, 0.5, { mode: 'rows', token }).mask)
    expect(hidden.reduce((a, b) => a + b, 0)).toBe(4)
  })
})

function mulBy(x: Value, c: number): Value {
  return reshape(tensor(flat(x).map((v) => v * c)), x.shape)
}

describe('bgrlLoss and emaUpdate', () => {
  it('is -2 when the predictor output and the target are the same on identical views', () => {
    const got = bgrlLoss(
      (x) => x,
      (h) => h,
      (x) => x,
      X,
      EDGES,
      { edgeDrop: 0, featureMask: 0 },
      key(0),
    )
    expect(item(got)).toBeCloseTo(-2, 12)
  })

  it('sends gradient to the online encoder only: the target side is a constant', () => {
    const online = normal(key(7), [4, 3])
    const target = normal(key(8), [4, 3])
    const loss =
      (which: 'online' | 'target') =>
      (w: Value): Value =>
        bgrlLoss(
          (x) => matmul(x, which === 'online' ? w : online),
          (h) => h,
          (x) => matmul(x, which === 'target' ? w : target),
          X,
          EDGES,
          { edgeDrop: 0.3, featureMask: 0.3 },
          key(9),
        )
    const onlineGrad = flat(valueAndGrad(loss('online'))(online).grad as Value)
    const targetGrad = flat(valueAndGrad(loss('target'))(target).grad as Value)
    expect(onlineGrad.some((g) => Math.abs(g) > 1e-6)).toBe(true)
    expect(targetGrad.every((g) => g === 0)).toBe(true)
  })

  it('moves a target towards the online parameters: decay 1 keeps, 0 copies, the middle averages, trees leaf by leaf', () => {
    const target = { a: tensor([0, 10]), b: { c: tensor([[1, 1]]) } }
    const online = { a: tensor([10, 0]), b: { c: tensor([[3, 5]]) } }
    expect(toArray(emaUpdate(target, online, 1).a)).toEqual([0, 10])
    expect(toArray(emaUpdate(target, online, 0).a)).toEqual([10, 0])
    const mid = emaUpdate(target, online, 0.9)
    expect(flat(mid.a).map((v) => Math.round(v * 1e9) / 1e9)).toEqual([1, 9])
    expect(flat(mid.b.c).map((v) => Math.round(v * 1e9) / 1e9)).toEqual([1.2, 1.4])
    expect(() => emaUpdate(target, online, 1.5)).toThrow(/decay/)
    expect(() => emaUpdate(target, { a: online.a, b: { d: online.b.c } } as never, 0.5)).toThrow(/structures/)
  })
})
