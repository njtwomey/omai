import { describe, expect, it } from 'vitest'
import { checkPrimitive } from '../../autodiff/index.ts'
import { parseIrreps, rotateIrreps, rotationFromRotvec } from '../../numerics/geometry/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  einsum,
  matmul,
  mul,
  reshape,
  sub,
  swapaxes,
  take,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import type { Params } from '../module/module.ts'
import { TensorFieldLayer } from './tensor-field.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const worst = (a: Value, b: Value): number => Math.max(...toFlat(sub(a, b)).map(Math.abs))
const EDGES = [
  [0, 1, 2, 3, 4, 1, 2, 0, 3, 4],
  [1, 2, 3, 4, 0, 0, 1, 2, 2, 3],
]

const IN = '2x0e + 2x1o + 1x2e'
const OUT = '3x0e + 2x1o + 1x1e + 1x2e + 1x2o'
const layer = new TensorFieldLayer(IN, OUT, { lMax: 2, radialHidden: 12, key: key(1) })
const params = layer.params
const inIrreps = parseIrreps(IN)
const outIrreps = parseIrreps(OUT)
const h = n(2, [5, inIrreps.dim])
const x = mul(n(3, [5, 3]), 1.2)
const run = (features: Value, coordinates: Value, edges: number[][] = EDGES): Value =>
  layer.apply(params, { h: features, x: coordinates, edgeIndex: edges })

describe('TensorFieldLayer', () => {
  it('has the shape of its output irreps, and lists them', () => {
    const out = run(h, x)
    expect(out.shape).toEqual([5, outIrreps.dim])
    expect(layer.extraRepr()).toContain('2x0e + 2x1o + 1x2e -> 3x0e + 2x1o')
  })

  it('is equivariant under rotations: turning the coordinates and the input turns the output', () => {
    const r = rotationFromRotvec([0.7, -0.4, 1.1]).asMatrix()
    const turned = run(rotateIrreps(h, inIrreps, r), matmul(x, swapaxes(r, -1, -2)))
    expect(worst(turned, rotateIrreps(run(h, x), outIrreps, r))).toBeLessThan(1e-7)
    // The output is not trivially invariant: it changes when only the coordinates turn.
    expect(worst(run(h, matmul(x, swapaxes(r, -1, -2))), run(h, x))).toBeGreaterThan(1e-3)
  })

  it('respects parity: under the inversion every block picks up its sign (odd blocks flip, even ones do not)', () => {
    const flipped = run(
      rotateIrreps(
        h,
        inIrreps,
        [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
        { improper: true },
      ),
      mul(x, -1),
    )
    const want = rotateIrreps(
      run(h, x),
      outIrreps,
      [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      { improper: true },
    )
    expect(worst(flipped, want)).toBeLessThan(1e-7)
  })

  it('does not depend on where the origin is, and is equivariant to relabelling the nodes', () => {
    expect(worst(run(h, add(x, [[1.5, -2, 0.3]])), run(h, x))).toBeLessThan(1e-9)
    const order = [3, 0, 4, 1, 2]
    const rank = [1, 3, 4, 0, 2]
    const edges = EDGES.map((row) => row.map((v) => rank[v] as number))
    const permuted = run(take(h, order, 0), take(x, order, 0), edges)
    expect(worst(permuted, take(run(h, x), order, 0))).toBeLessThan(1e-9)
  })

  it('has the closed form for scalars: the sum of the radial weight times the neighbour value', () => {
    const scalar = new TensorFieldLayer('1x0e', '1x0e', { lMax: 0, selfInteraction: false, gate: 'none', key: key(4) })
    const features = n(5, [4, 1])
    const coords = n(6, [4, 3])
    const edges = [
      [0, 1, 2, 3],
      [1, 1, 0, 2],
    ]
    const got = scalar.apply(scalar.params, { h: features, x: coords, edgeIndex: edges })
    const f = toFlat(features)
    const c = toFlat(coords)
    const dist = edges[0]?.map((s, e) => {
      const t = edges[1]?.[e] as number
      return Math.hypot(...[0, 1, 2].map((a) => (c[s * 3 + a] as number) - (c[t * 3 + a] as number)))
    }) as number[]
    const d = tensor(dist)
    const net = scalar.part('radial').apply((scalar.params['radial'] ?? {}) as Params, scalar.radial(d))
    const w = toFlat(mul(net, reshape(scalar.envelope(d), [-1, 1])))
    const want = [0, 0, 0, 0]
    edges[0]?.forEach((s, e) => {
      want[edges[1]?.[e] as number] = (want[edges[1]?.[e] as number] as number) + (w[e] as number) * (f[s] as number)
    })
    toFlat(got).forEach((v, i) => {
      expect(v).toBeCloseTo(want[i] as number, 10)
    })
    // The node with no incoming edge (node 3) gets nothing.
    expect(toFlat(got)[3]).toBe(0)
  })

  it('sends nothing from beyond the cutoff', () => {
    const far = new TensorFieldLayer('1x0e', '1x0e', {
      lMax: 0,
      selfInteraction: false,
      gate: 'none',
      cutoff: 2,
      key: key(4),
    })
    const out = far.apply(far.params, {
      h: n(5, [2, 1]),
      x: [
        [0, 0, 0],
        [3, 0, 0],
      ],
      edgeIndex: [[0], [1]],
    })
    expect(toFlat(out)).toEqual([0, 0])
  })

  it('passes the gradient check in the features, and the self-interaction alone is the linear map of a block', () => {
    const small = new TensorFieldLayer('1x0e + 1x1o', '2x0e + 1x1o', { lMax: 1, radialHidden: 6, key: key(7) })
    const coords = n(8, [3, 3])
    const edges = [
      [0, 1, 2],
      [1, 2, 0],
    ]
    expect(
      checkPrimitive((f) => small.apply(small.params, { h: f, x: coords, edgeIndex: edges }), [n(9, [3, 4])], {
        rtol: 1e-5,
      }).failures,
    ).toEqual([])
    const alone = new TensorFieldLayer('2x1o', '1x1o', { lMax: 1, gate: 'none', selfInteraction: true, key: key(10) })
    const features = n(11, [3, 6])
    const none = alone.apply(alone.params, { h: features, x: coords, edgeIndex: [[], []] })
    const weight = alone.params['self_0'] as Value
    // With no edges the output is W applied to the two vectors of each node.
    const want = reshape(einsum('ou,nuk->nok', weight, reshape(features, [3, 2, 3])), [3, 3])
    expect(worst(none, want)).toBeLessThan(1e-12)
  })

  it('refuses a block nothing can produce, bad shapes and bad options', () => {
    expect(() => new TensorFieldLayer('1x0e', '1x3e', { lMax: 1, selfInteraction: false })).toThrow(/nothing produces/)
    expect(() => new TensorFieldLayer('1x0e', '1x0e', { lMax: -1 })).toThrow(/lMax/)
    expect(() => new TensorFieldLayer('1x0e', '1x0e', { cutoff: 0 })).toThrow(/cutoff/)
    expect(() => run(n(1, [5, 3]), x)).toThrow(/features must be/)
    expect(() => run(h, n(1, [4, 3]))).toThrow(/coordinates must be/)
  })
})
