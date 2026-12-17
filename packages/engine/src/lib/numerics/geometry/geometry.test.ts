import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import { checkPrimitive, grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  cast,
  concat,
  greater,
  item,
  mul,
  reshape,
  round,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import * as G from './index.ts'

const arr = (t: Tensor): number[][] => {
  const f = toFlat(t)
  const c = t.shape[1] ?? 1
  return Array.from({ length: t.shape[0] ?? 0 }, (_, i) => f.slice(i * c, i * c + c))
}

describe('polygons and hulls against shapely and scipy', () => {
  for (const c of loadFixture('numerics/geometry/polygons').cases) {
    it(c.name, () => {
      const t = c.inputs.map((v) => decode(v) as Tensor)
      const a = t[0] as Tensor
      const actual: Value | number[] | number =
        c.fn === 'area'
          ? G.polygonArea(a)
          : c.fn === 'centroid'
            ? G.polygonCentroid(a)
            : c.fn === 'perimeter'
              ? G.polygonPerimeter(a)
              : c.fn === 'pointInPolygon'
                ? G.pointInPolygon(a, t[1] as Tensor)
                : c.fn === 'clipArea'
                  ? G.polygonArea(G.polygonClip(a, t[1] as Tensor))
                  : c.fn === 'hull2'
                    ? [...G.convexHull(a)].sort((x, y) => x - y)
                    : c.fn === 'hull2Area'
                      ? G.polygonArea(G.convexHull(a).map((i) => arr(a)[i] as number[]))
                      : c.fn === 'hull3'
                        ? [...G.convexHull3(a).vertices]
                        : c.fn === 'hull3Volume'
                          ? G.convexHull3(a).volume
                          : c.fn === 'hull3Area'
                            ? G.convexHull3(a).area
                            : G.polygonArea(G.minkowskiSum(a, t[1] as Tensor))
      expectMatches(
        typeof actual === 'number' || Array.isArray(actual) ? tensor(actual) : actual,
        c.output,
        c.rtol,
        c.atol,
        c.name,
      )
    })
  }
})

describe('distances against scipy.spatial.distance', () => {
  for (const c of loadFixture('numerics/geometry/distances').cases) {
    it(c.name, () => {
      const t = c.inputs.map((v) => decode(v) as Tensor)
      const p = c.params
      const metric = p['metric'] as G.DistanceMetric
      const actual =
        c.fn === 'cdist'
          ? G.cdist(t[0] as Tensor, t[1] as Tensor, metric, p['p'] === undefined ? {} : { p: p['p'] as number })
          : c.fn === 'pdist'
            ? G.pdist(t[0] as Tensor, metric)
            : c.fn === 'cdistWeighted'
              ? G.cdist(t[0] as Tensor, t[1] as Tensor, 'minkowski', { p: 3, w: t[2] as Tensor })
              : G.squareform(t[0] as Tensor)
      expectMatches(actual, c.output, c.rtol, c.atol, c.name)
    })
  }
})

describe('transforms against scipy and skimage', () => {
  for (const c of loadFixture('numerics/geometry/transforms').cases) {
    it(c.name, () => {
      const t = c.inputs.map((v) => decode(v) as Tensor)
      const q = (i: number): G.Rotation => G.rotationFromQuat(toFlat(t[i] as Tensor))
      const p = c.params
      const actual: Value | number[] | number[][] =
        c.fn === 'asMatrix'
          ? q(0).asMatrix()
          : c.fn === 'asRotvec'
            ? q(0).asRotvec()
            : c.fn === 'apply'
              ? q(0).apply(t[1] as Tensor)
              : c.fn === 'fromMatrix'
                ? G.rotationFromMatrix(t[0] as Tensor).asQuat(true)
                : c.fn === 'fromRotvec'
                  ? G.rotationFromRotvec(toFlat(t[0] as Tensor)).asQuat(true)
                  : c.fn === 'asEuler'
                    ? q(0).asEuler(p['seq'] as string)
                    : c.fn === 'fromEuler'
                      ? G.rotationFromEuler(p['seq'] as string, toFlat(t[0] as Tensor)).asQuat(true)
                      : c.fn === 'compose'
                        ? q(0).compose(q(1)).asQuat(true)
                        : c.fn === 'inverse'
                          ? q(0).inv().asQuat(true)
                          : c.fn === 'slerp'
                            ? G.slerp(q(0), q(1), p['t'] as number).asQuat(true)
                            : c.fn === 'orthogonalProcrustes'
                              ? G.orthogonalProcrustes(t[0] as Tensor, t[1] as Tensor).rotation
                              : c.fn === 'orthogonalProcrustesScale'
                                ? G.orthogonalProcrustes(t[0] as Tensor, t[1] as Tensor).scale
                                : c.fn === 'procrustesMtx2'
                                  ? G.procrustes(t[0] as Tensor, t[1] as Tensor).mtx2
                                  : c.fn === 'procrustesDisparity'
                                    ? G.procrustes(t[0] as Tensor, t[1] as Tensor).disparity
                                    : c.fn === 'kabsch'
                                      ? G.kabsch(t[0] as Tensor, t[1] as Tensor).rotation
                                      : c.fn === 'kabschRmsd'
                                        ? G.kabsch(t[0] as Tensor, t[1] as Tensor).rmsd
                                        : c.fn === 'homography'
                                          ? G.homography(t[0] as Tensor, t[1] as Tensor)
                                          : G.fundamentalMatrix(t[0] as Tensor, t[1] as Tensor)
      expectMatches(Array.isArray(actual) ? tensor(actual as number[]) : actual, c.output, c.rtol, c.atol, c.name)
    })
  }
})

describe('contours against skimage.measure.find_contours', () => {
  for (const c of loadFixture('numerics/geometry/contours').cases) {
    it(c.name, () => {
      const z = decode(c.inputs[0]) as Tensor
      const paths = G.contourLines(z, c.params['level'] as number, {
        fullyConnected: c.params['connected'] as 'low' | 'high',
      })
      const actual = c.fn === 'count' ? tensor(paths.length) : tensor(paths[c.params['index'] as number] ?? [])
      expectMatches(actual, c.output, c.rtol, c.atol, c.name)
    })
  }
})

describe('contour assembly', () => {
  it('joins every piece of a closed contour into one path', () => {
    // Bumps well inside the grid, so every iso-line closes on itself.
    const bump = (r: number, c: number, at: number): number => Math.exp(-((r - at) ** 2 + (c - at) ** 2) / 18)
    const field = (f: (r: number, c: number) => number): Tensor =>
      tensor(Array.from({ length: 31 }, (_, r) => Array.from({ length: 31 }, (_, c) => f(r, c))))
    const one = G.contourLines(
      field((r, c) => bump(r, c, 15)),
      0.5,
    )
    const two = G.contourLines(
      field((r, c) => bump(r, c, 9) + bump(r, c, 21)),
      0.5,
    )
    expect([one.length, two.length]).toEqual([1, 2])
    for (const path of [...one, ...two]) {
      expect(path.at(-1)).toEqual(path[0])
      // Neighbouring points lie in one grid cell, so no piece is missing.
      for (let i = 1; i < path.length; i++) {
        const [r0, c0] = path[i - 1] as [number, number]
        const [r1, c1] = path[i] as [number, number]
        expect(Math.hypot(r1 - r0, c1 - c0)).toBeLessThanOrEqual(Math.SQRT2)
      }
    }
  })
})

describe('geometry properties', () => {
  it('area and centroid are differentiable in the vertices', () => {
    const square = [
      [0, 0],
      [2, 0.1],
      [2.2, 1.9],
      [-0.1, 2],
    ]
    expect(checkPrimitive((v) => G.polygonArea(v), [square]).failures).toEqual([])
    expect(checkPrimitive((v) => G.polygonCentroid(v), [square]).failures).toEqual([])
    expect(
      checkPrimitive(
        (a, b) => G.cdist(a, b, 'euclidean'),
        [
          [
            [0, 1],
            [2, 3],
          ],
          [
            [1, 1],
            [0.5, 2],
          ],
        ],
      ).failures,
    ).toEqual([])
  })

  it('rotations round-trip through every representation', () => {
    const r = G.rotationFromEuler('ZYX', [0.3, -0.7, 1.2])
    for (const seq of ['xyz', 'ZYX', 'zxz', 'XZX']) {
      const back = G.rotationFromEuler(seq, r.asEuler(seq))
      for (const [i, v] of back.asQuat(true).entries()) expect(v).toBeCloseTo(r.asQuat(true)[i] ?? 0, 12)
    }
    const m = G.rotationFromMatrix(r.asMatrix())
    expect(m.compose(r.inv()).magnitude()).toBeCloseTo(0, 12)
    expect(G.rotationFromRotvec(r.asRotvec()).compose(r.inv()).magnitude()).toBeCloseTo(0, 12)
  })

  it('the rotation constructors and applyHomography take tensor-likes (migration, D-009)', () => {
    const quat: [string, (c: TensorLike) => number[]][] = [
      ['rotationFromQuat', (c) => G.rotationFromQuat(c).asQuat()],
      ['rotationFromRotvec', (c) => G.rotationFromRotvec(c).asQuat()],
      ['rotationFromEuler', (c) => G.rotationFromEuler('xyz', c).asQuat()],
    ]
    for (const [name, f] of quat) {
      const v = name === 'rotationFromQuat' ? [0.1, 0.2, 0.3, 0.9] : [0.1, 0.2, 0.3]
      const expected = f(v)
      expect(f(Float64Array.from(v)), name).toEqual(expected)
      expect(f(tensor(v)), name).toEqual(expected)
      expect(() => f(tensor([v, v])), name).toThrow(expect.objectContaining({ code: 'shape' }))
      expect(() => grad((c: Value) => sum(tensor(f(c as TensorLike))))(tensor(v)), name).toThrow(
        expect.objectContaining({ code: 'not-differentiable' }),
      )
    }
    expect(() => G.rotationFromQuat([1, 0, 0])).toThrow(expect.objectContaining({ code: 'shape' }))
    // Levels are a tensor-like; the winding number and the point classification are int32 tensors.
    const z = [
      [0, 1],
      [2, 3],
    ]
    expect(G.isolines(z, tensor([1.5]))[0]?.level).toBe(1.5)
    expect(() => G.isolines(z, tensor([[1.5]]))).toThrow(expect.objectContaining({ code: 'shape' }))
    const square = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ]
    expect(G.windingNumber([[0.5, 0.5]], square).dtype).toBe('int32')
    expect(
      toFlat(
        G.pointInPolygon(
          [
            [0.5, 0.5],
            [1, 0.5],
            [3, 3],
          ],
          square,
        ),
      ),
    ).toEqual([1, 0, -1])
    const h = tensor([
      [1, 0, 0],
      [0, 1, 0],
      [0, 1, 1],
    ])
    expect(toFlat(G.applyHomography(h, [[2, 1]]))).toEqual(toFlat(G.applyHomography(arr(h), [[2, 1]])))
    expect(() =>
      G.applyHomography(
        [
          [1, 0],
          [0, 1],
        ],
        [[2, 1]],
      ),
    ).toThrow(expect.objectContaining({ code: 'shape' }))
    // Differentiable in the matrix as well as in the points: d x' / d h02 = 1 / w at the identity.
    expect(
      toFlat(
        grad((m: Value) => sum(G.applyHomography(m, [[2, 1]])))(
          tensor([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
          ]),
        ) as Value,
      )[2],
    ).toBe(1)
  })

  it('homographies and affine maps invert; Kabsch recovers a rigid motion exactly', () => {
    const src = [
      [0, 0],
      [3, 0],
      [3, 2],
      [0, 2],
      [1, 1],
    ]
    const h = [
      [1.2, 0.1, 2],
      [0, 0.8, -1],
      [0.02, 0.01, 1],
    ]
    const estimate = G.homography(src, G.applyHomography(h, src))
    for (const [i, row] of arr(estimate).entries())
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo(h[i]?.[j] ?? 0, 10)
    // Exactly four points (an 8 x 9 system): the null vector is the ninth right singular vector, which the reduced
    // SVD leaves out unless the system is padded (regression: this returned three near-identical rows).
    const square = src.slice(0, 4).map(([x, y]) => [(x ?? 0) / 3, (y ?? 0) / 2])
    const scaled = G.homography(
      square,
      square.map(([x, y]) => [2 * (x ?? 0), 2 * (y ?? 0)]),
    )
    const diag = [
      [2, 0, 0],
      [0, 2, 0],
      [0, 0, 1],
    ]
    for (const [i, row] of arr(scaled).entries())
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo(diag[i]?.[j] ?? 0, 10)
    const map = G.affine(
      [
        [2, 1],
        [0, 1],
      ],
      [1, -1],
    )
    expect(toFlat(map.inverse().apply(map.apply([[0.5, 0.25]])))).toEqual([0.5, 0.25])
    const p = [
      [0, 0, 0],
      [1, 0, 0],
      [0, 2, 0],
      [0, 0, 3],
    ]
    const rot = G.rotationFromEuler('xyz', [0.4, 0.1, -0.3])
    const moved = G.affine(rot.asMatrix(), [1, 2, 3]).apply(p)
    const k = G.kabsch(p, moved)
    expect(item(k.rmsd)).toBeLessThan(1e-12)
    for (const [i, v] of toFlat(k.translation).entries()) expect(v).toBeCloseTo(i + 1, 12)
  })

  it('contour levels are nice and ellipses hold their probability', () => {
    expect(toFlat(G.contourLevels([[-1.3, 4.2]], 5))).toEqual([0, 2, 4])
    expect(toFlat(G.contourLevels([[-1.3, 4.2]], 6))).toEqual([-1, 0, 1, 2, 3, 4])
    const e = G.covarianceEllipse(
      [1, 2],
      [
        [2, 0.6],
        [0.6, 1],
      ],
      { confidence: 0.95, points: 64 },
    )
    // Every point satisfies (x - mu)^T Sigma^-1 (x - mu) = chi2(0.95, 2).
    // The inverse covariance [[a, b], [b, c]].
    const d = 2 - 0.36
    const [a, b, c] = [1 / d, -0.6 / d, 2 / d]
    const pts = toFlat(e.points)
    for (let i = 0; i < 64; i++) {
      const dx = (pts[2 * i] ?? 0) - 1
      const dy = (pts[2 * i + 1] ?? 0) - 2
      expect(a * dx * dx + 2 * b * dx * dy + c * dy * dy).toBeCloseTo(-2 * Math.log(0.05), 10)
    }
  })
})

/** Each value as text, -0 and NaN included, so that equal lists mean equal bits. */
const bits = (v: Value): string[] => toFlat(v).map((x) => (Object.is(x, -0) ? '-0' : String(x)))

/** The bits of a computation, or the message it throws. */
const outcome = (f: () => Value): string[] | string => {
  try {
    return bits(f())
  } catch (e) {
    return `throws: ${(e as Error).message}`
  }
}

describe('cdist by rows', () => {
  // The broadcast composition cdist used before the direct loop: the reference, bit for bit.
  const broadcast = (a: Value, b: Value, metric: G.DistanceMetric, options: G.MetricOptions): Value => {
    const d = a.shape[1] ?? 0
    const resolved = G.resolveMetricOptions(metric, concat([a, b], 0), options)
    return G.distanceBetween(reshape(a, [-1, 1, d]), reshape(b, [1, -1, d]), metric, resolved)
  }
  const w = [0.5, 1, 2]
  const cases: readonly (readonly [G.DistanceMetric, G.MetricOptions])[] = [
    ['euclidean', {}],
    ['euclidean', { w }],
    ['sqeuclidean', {}],
    ['sqeuclidean', { w }],
    ['cityblock', {}],
    ['cityblock', { w }],
    ['chebyshev', {}],
    ['chebyshev', { w }],
    ['minkowski', {}],
    ['minkowski', { p: 3 }],
    ['minkowski', { p: 1.5, w }],
    ['minkowski', { p: 0.5 }],
    ['seuclidean', {}],
    ['seuclidean', { v: [0.5, 1, 2] }],
    ['cosine', {}],
    ['correlation', {}],
    ['hamming', {}],
    ['jaccard', {}],
    ['mahalanobis', {}],
    ['canberra', {}],
    ['braycurtis', {}],
  ]
  // Rounded normals have zeros, ties and repeated rows; unrounded ones are generic; signs give binary rows.
  const datasets: readonly (readonly [string, Value, Value])[] = [
    ['rounded', round(mul(normal(key(1), [9, 3]), 1.5)), round(mul(normal(key(2), [7, 3]), 1.5))],
    ['continuous', normal(key(3), [8, 3]), normal(key(4), [11, 3])],
    [
      'binary',
      cast(greater(normal(key(5), [10, 3]), 0), 'float64'),
      cast(greater(normal(key(6), [6, 3]), 0), 'float64'),
    ],
  ]

  it('gives the broadcast values bit for bit, for every metric and its parameters', () => {
    for (const [name, a, b] of datasets)
      for (const [metric, options] of cases) {
        const label = `${name} ${metric} ${JSON.stringify(options)}`
        expect(
          outcome(() => G.cdist(a, b, metric, options)),
          label,
        ).toEqual(outcome(() => broadcast(a, b, metric, options)))
        expect(
          outcome(() => G.pdist(a, metric, options)),
          label,
        ).toEqual(outcome(() => G.squareform(broadcast(a, a, metric, G.resolveMetricOptions(metric, a, options)))))
      }
    const a = mul(normal(key(7), [9, 2]), 1.2)
    const b = mul(normal(key(8), [5, 2]), 1.2)
    expect(bits(G.cdist(a, b, 'haversine'))).toEqual(bits(broadcast(a, b, 'haversine', {})))
  })

  it('gives the broadcast values at zeros, signed zeros, overflow, infinities and NaN', () => {
    const special = tensor([
      [0, 0],
      [0, -0],
      [1e308, -1e308],
      [Number.POSITIVE_INFINITY, 1],
      [Number.NaN, 2],
      [-3, 4],
    ])
    const parameters: Partial<Record<G.DistanceMetric, G.MetricOptions>> = {
      seuclidean: { v: [1, 2] },
      mahalanobis: {
        vi: [
          [2, 0.5],
          [0.5, 1],
        ],
      },
    }
    for (const metric of [...new Set([...cases.map(([m]) => m), 'haversine' as const])]) {
      const options = parameters[metric] ?? {}
      expect(bits(G.cdist(special, special, metric, options)), metric).toEqual(
        bits(broadcast(special, special, metric, options)),
      )
    }
  })

  // The metrics and options the primitive for traced points does not cover (`pairwise.test.ts` checks the ones it does).
  it('keeps the broadcast for traced points of the other metrics, so their gradients are those of the operations', () => {
    const x = normal(key(9), [4, 3])
    const y = normal(key(10), [5, 3])
    for (const metric of ['minkowski', 'canberra', 'braycurtis', 'mahalanobis'] as const) {
      const options = metric === 'minkowski' ? { p: 0.5 } : {}
      const viaCdist = grad((p: Value) => sum(G.cdist(p, y, metric, options)))(x)
      const viaBroadcast = grad((p: Value) => sum(broadcast(p, y, metric, options)))(x)
      expect(bits(viaCdist), metric).toEqual(bits(viaBroadcast))
    }
  })
})
