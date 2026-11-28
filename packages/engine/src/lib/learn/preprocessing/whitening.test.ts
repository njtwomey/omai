import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import {
  abs,
  add,
  arange,
  cos,
  div,
  matmul,
  mean,
  mul,
  sin,
  stack,
  sub,
  toArray,
  toFlat,
  transpose,
} from '../../tensor/index.ts'
import { kMeansSmote, smotenc } from './oversampling.ts'
import { adasyn, borderlineSmote, smote } from './resampling.ts'
import { whitening } from './whitening.ts'

// x_ij = sin(i (j + 1)) + 0.3 cos(2 i + j), i < 12: the same rows in numpy.
const i = arange(0, 12)
const x = stack(
  [0, 1, 2].map((j) => add(sin(mul(i, j + 1)), mul(cos(add(mul(i, 2), j)), 0.3))),
  1,
)
const covOf = (z: ReturnType<typeof transpose>): number[] => {
  const zc = sub(z, mean(z, 0))
  return toFlat(div(matmul(transpose(zc), zc), 11))
}

describe('whitening', () => {
  it('ZCA is the inverse square root of the covariance (scipy fractional_matrix_power(cov, -0.5))', () => {
    const scipy = [
      [1.2971419336816248, 0.03873652336726083, 0.0797181200273371],
      [0.03873652336726097, 1.9933588483847604, 0.34261091829614493],
      [0.07971812002733705, 0.3426109182961448, 1.3384292780113196],
    ]
    const w = whitening({ method: 'zca' }).fit({ x })
    expect(w.params.matrix.flat()).toEqual(scipy.flat().map((v) => expect.closeTo(v, 10)))
    expect(covOf(w.transform(x))).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1].map((v) => expect.closeTo(v, 10)))
    expect(toFlat(w.inverseTransform(w.transform(x)))).toEqual(toFlat(x).map((v) => expect.closeTo(v, 12)))
  })

  it('Cholesky whitening is inv(L)^T (numpy), and PCA whitening matches scikit-learn PCA(whiten=True) up to sign', () => {
    const chol = whitening({ method: 'cholesky' }).fit({ x })
    expect(chol.params.matrix.flat()).toEqual(
      [
        [1.2900566976762964, 0.011522954959103044, 0.1614113729206163],
        [0, 1.8461540097056062, 0.8270898563397061],
        [0, 0, 1.3838822754245828],
      ]
        .flat()
        .map((v) => expect.closeTo(v, 10)),
    )
    expect(covOf(chol.transform(x))).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1].map((v) => expect.closeTo(v, 10)))
    const pca = whitening({ method: 'pca', nComponents: 2 }).fit({ x })
    const first = toArray(abs(pca.transform((toArray(x) as number[][]).slice(0, 3))))
    expect((first as number[][]).flat()).toEqual(
      [
        [0.3289935012328429, 0.20788038802051698],
        [0.6354449583035153, 0.6007705021021714],
        [0.07542805803170809, 1.0183538882242669],
      ]
        .flat()
        .map((v) => expect.closeTo(v, 10)),
    )
    expect(covOf(pca.transform(x))).toEqual([1, 0, 0, 1].map((v) => expect.closeTo(v, 10)))
  })

  it('epsilon damps the small directions', () => {
    const plain = whitening().fit({ x }).transform(x)
    const damped = whitening({ epsilon: 0.5 }).fit({ x }).transform(x)
    const spread = (z: typeof plain): number =>
      covOf(z)
        .filter((_, k) => k % 4 === 0)
        .reduce((a, b) => a + b, 0)
    expect(spread(damped)).toBeLessThan(spread(plain))
  })
})

describe('SMOTE provenance', () => {
  const data = {
    x: [
      [0, 0],
      [0.1, 0.2],
      [0.3, 0.1],
      [0.2, 0.4],
      [0.5, 0.5],
      [3, 3],
      [3.1, 3],
      [3, 3.3],
      [3.4, 3.1],
      [3.2, 3.5],
      [3.3, 3.3],
      [2.9, 3.4],
      [3.5, 3.6],
      [3.05, 3.2],
      [0.25, 0.3],
    ],
    // One row of each class sits in the other cluster, so ADASYN and borderline SMOTE find rows near the boundary.
    y: [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
  }
  const check = (
    r: { x: unknown; indices: Int32Array; synthetic?: { base: Int32Array; neighbour: Int32Array; gap: Float64Array } },
    xs: number[][],
  ): void => {
    const out = toArray(r.x as never) as number[][]
    const kept = r.indices.filter((v) => v >= 0).length
    const s = r.synthetic
    expect(s).toBeDefined()
    expect(s?.base.length).toBe(out.length - kept)
    for (let t = 0; t < (s?.base.length ?? 0); t++) {
      const b = xs[s?.base[t] ?? 0] as number[]
      const nb = xs[s?.neighbour[t] ?? 0] as number[]
      const g = s?.gap[t] ?? 0
      const row = out[kept + t] as number[]
      expect(row).toEqual(b.map((v, j) => expect.closeTo(v + g * ((nb[j] ?? 0) - v), 12)))
    }
  }
  it('every synthetic row is base + gap (neighbour - base)', () => {
    check(smote({ kNeighbors: 3 }).fitResample(data, { key: key(1) }), data.x)
    check(adasyn({ kNeighbors: 3 }).fitResample(data, { key: key(2) }), data.x)
    check(
      borderlineSmote({ kNeighbors: 3, mNeighbors: 5, kind: 'borderline-2' }).fitResample(data, { key: key(3) }),
      data.x,
    )
    check(kMeansSmote({ kNeighbors: 2, nClusters: 2 }).fitResample(data, { key: key(4) }), data.x)
    const mixed = { x: data.x.map((r, k) => [...r, k % 2]), y: data.y }
    const nc = smotenc({ categorical: [2], kNeighbors: 3 }).fitResample(mixed, { key: key(5) })
    const out = toArray(nc.x) as number[][]
    const kept = nc.indices.filter((v) => v >= 0).length
    for (let t = 0; t < (nc.synthetic?.base.length ?? 0); t++) {
      const b = mixed.x[nc.synthetic?.base[t] ?? 0] as number[]
      const nb = mixed.x[nc.synthetic?.neighbour[t] ?? 0] as number[]
      const g = nc.synthetic?.gap[t] ?? 0
      expect((out[kept + t] as number[])[0]).toBeCloseTo((b[0] ?? 0) + g * ((nb[0] ?? 0) - (b[0] ?? 0)), 12)
    }
  })
})
