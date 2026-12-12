import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  arange,
  concat,
  cos,
  einsum,
  item,
  matmul,
  mul,
  onesLike,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  sub,
  sum,
  swapaxes,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { gaussLegendre } from '../quadrature/index.ts'
import {
  clebschGordan,
  type Irreps,
  parseIrreps,
  rotateIrreps,
  sphericalHarmonics,
  tensorProduct,
  wignerD,
} from './spherical.ts'
import { rotationFromRotvec } from './transforms.ts'

const flat = (v: unknown): number[] => toFlat(v as Value)
const rotation = (seed: number): Value => rotationFromRotvec(flat(mul(normal(key(seed), [3]), 1.3))).asMatrix() as Value
const directions = (seed: number, n: number): Value => normal(key(seed), [n, 3])

/** Gauss-Legendre in z by uniform phi: exact for polynomials of degree up to 2 order + 1 on the sphere. */
function quadrature(order: number): { points: Value; weights: Value } {
  const rule = gaussLegendre(order + 1)
  const azimuths = 2 * order + 2
  const z = reshape(rule.nodes, [order + 1, 1])
  const s = sqrt(sub(1, mul(z, z)))
  const phi = reshape(mul(add(arange(azimuths), 0.5), (2 * Math.PI) / azimuths), [1, azimuths])
  const column = (v: Value): Value => reshape(v, [-1, 1])
  const points = concat([column(mul(s, cos(phi))), column(mul(s, sin(phi))), column(mul(z, onesLike(phi)))], -1)
  const weights = column(mul(mul(reshape(rule.weights, [order + 1, 1]), onesLike(phi)), (2 * Math.PI) / azimuths))
  return { points, weights }
}

const block = (y: Value, l: number): Value => sliceAxis(y, -1, l * l, (l + 1) * (l + 1))

describe('sphericalHarmonics', () => {
  it('is orthonormal on the sphere up to degree 5 (quadrature)', () => {
    const { points, weights } = quadrature(5)
    const y = sphericalHarmonics(5, points)
    const gram = flat(matmul(swapaxes(mul(y, weights), -1, -2), y))
    const n = 36
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) expect(gram[i * n + j]).toBeCloseTo(i === j ? 1 : 0, 10)
  })

  it('has the closed forms of degrees 0, 1 and 2', () => {
    const p = [0.3, -0.5, 0.8]
    const [x, y, z] = p.map((v) => v / Math.hypot(...p)) as [number, number, number]
    const got = flat(sphericalHarmonics(2, p))
    const c0 = 0.5 / Math.sqrt(Math.PI)
    const c1 = Math.sqrt(3 / (4 * Math.PI))
    const c2 = 0.5 * Math.sqrt(15 / Math.PI)
    const expected = [
      c0,
      c1 * y,
      c1 * z,
      c1 * x,
      c2 * x * y,
      c2 * y * z,
      0.25 * Math.sqrt(5 / Math.PI) * (3 * z * z - 1),
      c2 * x * z,
      0.25 * Math.sqrt(15 / Math.PI) * (x * x - y * y),
    ]
    for (const [i, v] of expected.entries()) expect(got[i]).toBeCloseTo(v, 12)
  })

  it('obeys the addition theorem: sum over m of Y(a) Y(b) = (2l + 1) / (4 pi) P_l(a . b)', () => {
    const legendre = [
      (_: number) => 1,
      (t: number) => t,
      (t: number) => (3 * t * t - 1) / 2,
      (t: number) => (5 * t ** 3 - 3 * t) / 2,
      (t: number) => (35 * t ** 4 - 30 * t * t + 3) / 8,
    ]
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 400 }), (seed) => {
        const d = directions(seed, 2)
        const [a, b] = [sliceAxis(d, 0, 0, 1), sliceAxis(d, 0, 1, 2)] as [Value, Value]
        const [ua, ub] = [flat(a), flat(b)].map((v) => v.map((q) => q / Math.hypot(...v))) as [number[], number[]]
        const t = ua.reduce((acc, q, i) => acc + q * (ub[i] as number), 0)
        const ya = sphericalHarmonics(4, a)
        const yb = sphericalHarmonics(4, b)
        for (let l = 0; l <= 4; l++) {
          const total = item(sum(mul(block(ya, l), block(yb, l))))
          expect(total).toBeCloseTo(((2 * l + 1) / (4 * Math.PI)) * (legendre[l] as (t: number) => number)(t), 10)
        }
      }),
    )
  })

  it('scales each degree as asked: component normalisation has squared block norm 2l + 1, norm has 1', () => {
    const d = directions(3, 4)
    for (const [normalization, target] of [
      ['component', (l: number) => 2 * l + 1],
      ['norm', () => 1],
    ] as const) {
      const y = sphericalHarmonics(4, d, { normalization })
      for (let l = 0; l <= 4; l++) {
        const sq = flat(sum(mul(block(y, l), block(y, l)), -1))
        for (const v of sq) expect(v).toBeCloseTo(target(l), 10)
      }
    }
  })

  it('ignores the length of a direction unless told not to, and is homogeneous of degree l then', () => {
    const d = directions(5, 3)
    const a = flat(sphericalHarmonics(3, d))
    const b = flat(sphericalHarmonics(3, mul(d, 7.5)))
    for (const [i, v] of a.entries()) expect(b[i]).toBeCloseTo(v, 12)
    const solid = sphericalHarmonics(3, mul(d, 2), { normalize: false })
    const base = sphericalHarmonics(3, d, { normalize: false })
    for (let l = 0; l <= 3; l++) {
      const ratio = flat(block(solid, l)).map((v, i) => v / (flat(block(base, l))[i] as number))
      for (const r of ratio) expect(r).toBeCloseTo(2 ** l, 9)
    }
  })

  it('differentiates: the gradient matches a central difference, also through the normalisation', () => {
    const w = normal(key(9), [9])
    const f = (v: Value): Value => sum(mul(sphericalHarmonics(2, v), w))
    const p = tensor([0.4, -0.7, 0.55])
    const g = flat(grad(f)(p) as Value)
    for (let i = 0; i < 3; i++) {
      const e = [0, 0, 0]
      e[i] = 1e-6
      const numeric = (item(f(add(p, tensor(e)))) - item(f(sub(p, tensor(e))))) / 2e-6
      expect(g[i]).toBeCloseTo(numeric, 6)
    }
  })

  it('keeps batch axes and rejects a bad shape or degree', () => {
    expect(sphericalHarmonics(3, normal(key(1), [2, 5, 3])).shape).toEqual([2, 5, 16])
    expect(sphericalHarmonics(0, [1, 2, 3]).shape).toEqual([1])
    expect(() => sphericalHarmonics(2, [1, 2])).toThrow(/length 3/)
    expect(() => sphericalHarmonics(-1, [1, 2, 3])).toThrow(/lMax/)
  })
})

describe('wignerD', () => {
  it('is 1 for degree 0, the rotation in the order (y, z, x) for degree 1, and the identity for the identity', () => {
    const r = rotation(4)
    expect(flat(wignerD(0, r))[0]).toBeCloseTo(1, 12)
    const rows = [1, 2, 0]
    const m = flat(r)
    const d1 = flat(wignerD(1, r))
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++)
        expect(d1[a * 3 + b]).toBeCloseTo(m[(rows[a] as number) * 3 + (rows[b] as number)] as number, 10)
    const id = flat(
      wignerD(
        3,
        tensor([
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ]),
      ),
    )
    for (let i = 0; i < 7; i++) for (let j = 0; j < 7; j++) expect(id[i * 7 + j]).toBeCloseTo(i === j ? 1 : 0, 10)
  })

  it('rotates the harmonics, Y(R r) = D(R) Y(r), is orthogonal and a homomorphism (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 300 }), fc.integer({ min: 301, max: 600 }), (s1, s2) => {
        const r1 = rotation(s1)
        const r2 = rotation(s2)
        const point = directions(s1 + s2, 1)
        for (const l of [1, 2, 3]) {
          const d1 = wignerD(l, r1)
          const turned = block(sphericalHarmonics(l, matmul(point, swapaxes(r1, -1, -2))), l)
          const predicted = matmul(block(sphericalHarmonics(l, point), l), swapaxes(d1, -1, -2))
          for (const [i, v] of flat(predicted).entries()) expect(flat(turned)[i]).toBeCloseTo(v, 9)
          const gram = flat(matmul(d1, swapaxes(d1, -1, -2)))
          const n = 2 * l + 1
          for (let i = 0; i < n; i++)
            for (let j = 0; j < n; j++) expect(gram[i * n + j]).toBeCloseTo(i === j ? 1 : 0, 9)
          const product = flat(wignerD(l, matmul(r1, r2)))
          const composed = flat(matmul(d1, wignerD(l, r2)))
          for (const [i, v] of composed.entries()) expect(product[i]).toBeCloseTo(v, 9)
        }
      }),
      { numRuns: 20 },
    )
  })

  it('batches over rotations and refuses a bad shape', () => {
    const rs = concat([reshape(rotation(1), [1, 3, 3]), reshape(rotation(2), [1, 3, 3])], 0)
    const batch = wignerD(2, rs)
    expect(batch.shape).toEqual([2, 5, 5])
    expect(flat(sliceAxis(batch, 0, 1, 2))[3]).toBeCloseTo(flat(wignerD(2, rotation(2)))[3] as number, 12)
    expect(() => wignerD(1, tensor([1, 2, 3]))).toThrow(/3, 3/)
  })
})

describe('clebschGordan', () => {
  it('couples two vectors to a scalar as the dot product, to a vector as the cross product, and a scalar to anything as the identity', () => {
    const dot = flat(clebschGordan(1, 1, 0))
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++)
        expect(Math.abs(dot[i * 3 + j] as number)).toBeCloseTo(i === j ? 1 / Math.sqrt(3) : 0, 10)
    const cross = flat(clebschGordan(1, 1, 1))
    const nonzero = cross.filter((v) => Math.abs(v) > 1e-9)
    expect(nonzero.length).toBe(6)
    for (const v of nonzero) expect(Math.abs(v)).toBeCloseTo(1 / Math.sqrt(6), 10)
    const scalar = flat(clebschGordan(0, 2, 2))
    for (let i = 0; i < 5; i++)
      for (let j = 0; j < 5; j++)
        expect(Math.abs(scalar[i * 5 + j] as number)).toBeCloseTo(i === j ? 1 / Math.sqrt(5) : 0, 10)
  })

  it('is invariant under rotation and has unit norm', () => {
    for (const [l1, l2, l3] of [
      [1, 1, 2],
      [1, 2, 3],
      [2, 2, 2],
      [1, 2, 1],
    ] as const) {
      const c = clebschGordan(l1, l2, l3)
      expect(item(sum(mul(c, c)))).toBeCloseTo(1, 10)
      const r = rotation(l1 * 100 + l2 * 10 + l3)
      const turned = einsum('ip,jq,ks,pqs->ijk', wignerD(l1, r), wignerD(l2, r), wignerD(l3, r), c)
      for (const [i, v] of flat(c).entries()) expect(flat(turned)[i]).toBeCloseTo(v, 9)
    }
  })

  it('agrees, up to sign, with the integral of three harmonics when the degrees sum to an even number', () => {
    const { points, weights } = quadrature(6)
    for (const [l1, l2, l3] of [
      [1, 1, 2],
      [2, 2, 2],
      [1, 2, 1],
      [2, 2, 0],
    ] as const) {
      const y = sphericalHarmonics(6, points)
      const w = weights
      const gaunt: number[] = []
      for (let i = 0; i < 2 * l1 + 1; i++)
        for (let j = 0; j < 2 * l2 + 1; j++)
          for (let k = 0; k < 2 * l3 + 1; k++)
            gaunt.push(
              item(
                sum(
                  mul(
                    mul(
                      mul(
                        sliceAxis(y, -1, l1 * l1 + i, l1 * l1 + i + 1),
                        sliceAxis(y, -1, l2 * l2 + j, l2 * l2 + j + 1),
                      ),
                      sliceAxis(y, -1, l3 * l3 + k, l3 * l3 + k + 1),
                    ),
                    w,
                  ),
                ),
              ),
            )
      const length = Math.hypot(...gaunt)
      const c = flat(clebschGordan(l1, l2, l3))
      const sign = Math.sign(gaunt.reduce((acc, v, i) => acc + v * (c[i] as number), 0))
      for (const [i, v] of gaunt.entries()) expect(sign * (c[i] as number)).toBeCloseTo(v / length, 8)
    }
  })

  it('is zero outside the triangle, cached, and refuses bad degrees', () => {
    expect(flat(clebschGordan(1, 1, 3)).every((v) => v === 0)).toBe(true)
    expect(clebschGordan(2, 1, 2)).toBe(clebschGordan(2, 1, 2))
    expect(() => clebschGordan(1.5, 1, 1)).toThrow(/integers/)
  })
})

describe('irreps and the tensor product', () => {
  it('parses blocks, the multiplicity defaults to 1 and the dimension adds up', () => {
    const irreps = parseIrreps('8x0e + 8x1o + 4x2e')
    expect(irreps.blocks).toEqual([
      { mul: 8, l: 0, parity: 1 },
      { mul: 8, l: 1, parity: -1 },
      { mul: 4, l: 2, parity: 1 },
    ])
    expect(irreps.dim).toBe(8 + 24 + 20)
    expect(parseIrreps('1o').blocks).toEqual([{ mul: 1, l: 1, parity: -1 }])
    expect(() => parseIrreps('3y1e')).toThrow(/cannot read/)
  })

  /** Rotate a feature tensor laid out by irreps with the Wigner matrices of a rotation. */
  function rotate(features: Value, irreps: Irreps, r: Value): Value {
    const pieces: Value[] = []
    let at = 0
    for (const b of irreps.blocks) {
      const size = b.mul * (2 * b.l + 1)
      const part = reshape(sliceAxis(features, -1, at, at + size), [b.mul, 2 * b.l + 1])
      pieces.push(reshape(matmul(part, swapaxes(wignerD(b.l, r), -1, -2)), [size]))
      at += size
    }
    return concat(pieces, -1)
  }

  it('is equivariant: rotating both inputs rotates the product by the Wigner matrices of the output irreps (property)', () => {
    const inX = parseIrreps('2x0e + 1x1o')
    const inY = parseIrreps('1x1o + 2x2e')
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 200 }), (seed) => {
        const x = normal(key(seed), [inX.dim])
        const y = normal(key(seed + 1000), [inY.dim])
        const r = rotation(seed + 7)
        const before = tensorProduct(x, y, inX, inY)
        const after = tensorProduct(rotate(x, inX, r), rotate(y, inY, r), inX, inY)
        const expected = flat(rotate(before.features, before.irreps, r))
        for (const [i, v] of flat(after.features).entries()) expect(v).toBeCloseTo(expected[i] as number, 8)
        expect(after.features.shape).toEqual([before.irreps.dim])
      }),
      { numRuns: 15 },
    )
  })

  it('multiplies parities and lists the degrees of two vectors as 0, 1 and 2', () => {
    const vectors = parseIrreps('1x1o')
    const { irreps, features } = tensorProduct(tensor([1, 0, 0]), tensor([0, 1, 0]), vectors, vectors)
    expect(irreps.blocks.map((b) => [b.l, b.parity])).toEqual([
      [0, 1],
      [1, 1],
      [2, 1],
    ])
    expect(features.shape).toEqual([9])
    // The scalar part of two orthogonal vectors vanishes.
    expect(flat(features)[0]).toBeCloseTo(0, 12)
  })

  it('carries batch axes and refuses a mismatch', () => {
    const v = parseIrreps('1x1o')
    expect(tensorProduct(normal(key(2), [4, 3]), normal(key(3), [4, 3]), v, v).features.shape).toEqual([4, 9])
    expect(() => tensorProduct(tensor([1, 2]), tensor([1, 2, 3]), v, v)).toThrow(/irreps/)
  })
})

describe('rotateIrreps', () => {
  const irreps = parseIrreps('2x0e + 1x0o + 2x1o + 1x2e')
  const f = normal(key(4), [3, irreps.dim])
  const r1 = rotationFromRotvec([0.3, -0.8, 0.5]).asMatrix()
  const r2 = rotationFromRotvec([-1.1, 0.2, 0.9]).asMatrix()

  it('is a representation: turning by R2 then R1 is turning by R1 R2, and the identity does nothing', () => {
    const both = rotateIrreps(rotateIrreps(f, irreps, r2), irreps, r1)
    const product = rotateIrreps(f, irreps, matmul(r1, r2))
    flat(sub(both, product)).forEach((v) => {
      expect(Math.abs(v)).toBeLessThan(1e-9)
    })
    flat(
      sub(
        rotateIrreps(f, irreps, [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ]),
        f,
      ),
    ).forEach((v) => {
      expect(Math.abs(v)).toBeLessThan(1e-9)
    })
  })

  it('turns the features of a spherical harmonic vector as the vector turns, and applies parity on an inversion', () => {
    const point = tensor([0.3, -0.5, 0.8])
    const y = sphericalHarmonics(2, point)
    const turned = sphericalHarmonics(2, matmul(r1, point))
    const layout = parseIrreps('1x0e + 1x1o + 1x2e')
    flat(sub(rotateIrreps(y, layout, r1), turned)).forEach((v) => {
      expect(Math.abs(v)).toBeLessThan(1e-9)
    })
    // The inversion maps the point to its negative, whose degree-l harmonics are (-1)^l times: the parities of the layout.
    const inverted = sphericalHarmonics(2, mul(point, -1))
    const identity = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]
    flat(sub(rotateIrreps(y, layout, identity, { improper: true }), inverted)).forEach((v) => {
      expect(Math.abs(v)).toBeLessThan(1e-9)
    })
    expect(() => rotateIrreps(tensor([1, 2]), layout, r1)).toThrow(/last axis/)
  })
})
