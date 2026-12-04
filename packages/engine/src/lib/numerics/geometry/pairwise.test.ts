// Traced pairwise distances go through one primitive (`_pairwise.ts`) for the euclidean, sqeuclidean, cityblock, chebyshev,
// minkowski, cosine and correlation metrics. Its values are the broadcast's bit for bit. Its derivatives are checked with
// the conformance check (finite differences, the adjoint test and `vmap`, to second order), against the derivatives of the
// broadcast composition to rounding (the sums over the other points are added in another order, so not bit for bit) at
// generic points and at zeros, ties, repeated rows and coincident points, and against closed forms.

import { describe, expect, it } from 'vitest'
import { expectConformant } from '../../../testing/check.ts'
import { grad, hessian, jvp, vjp, vmap } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  cast,
  concat,
  linspace,
  mul,
  reshape,
  sin,
  stack,
  sum,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import * as G from './distances.ts'

type Case = readonly [G.DistanceMetric, G.MetricOptions]

const w = [0.5, 1, 2]
const covered: readonly Case[] = [
  ['euclidean', {}],
  ['euclidean', { w }],
  ['sqeuclidean', {}],
  ['sqeuclidean', { w }],
  ['cityblock', {}],
  ['cityblock', { w }],
  ['chebyshev', {}],
  ['chebyshev', { w }],
  ['minkowski', { p: 1 }],
  ['minkowski', { p: 1.5, w }],
  ['minkowski', { p: 3 }],
  ['minkowski', {}],
  ['cosine', {}],
  ['correlation', {}],
]
const label = ([metric, options]: Case): string => `${metric} ${JSON.stringify(options)}`

/** The distance matrix by the broadcast composition: the reference. */
function broadcast(a: Value, b: Value, metric: G.DistanceMetric, options: G.MetricOptions): Value {
  const d = a.shape[1] ?? 0
  const resolved = G.resolveMetricOptions(metric, concat([a, b], 0), options)
  return G.distanceBetween(reshape(a, [-1, 1, d]), reshape(b, [1, -1, d]), metric, resolved)
}

const bits = (v: Value): string[] => toFlat(v).map((x) => (Object.is(x, -0) ? '-0' : String(x)))

/** The gradients of a function of two point sets with respect to both. */
const gradients = (f: (p: Value, q: Value) => Value, a: Value, b: Value): readonly Value[] =>
  grad((pq: readonly Value[]) => f(pq[0] as Value, pq[1] as Value))([a, b]) as readonly Value[]

/** The largest difference between two values relative to the largest entry of the second (at least 1), and whether their NaNs agree. */
function gap(got: Value, want: Value): { readonly relative: number; readonly nans: boolean } {
  const x = toFlat(got)
  const y = toFlat(want)
  const scale = Math.max(1, ...y.filter(Number.isFinite).map((v) => Math.abs(v)))
  let relative = 0
  let nans = true
  for (const [i, v] of y.entries()) {
    const g = x[i] as number
    if (Number.isNaN(v) || Number.isNaN(g)) nans = nans && Number.isNaN(v) === Number.isNaN(g)
    else if (g !== v) relative = Math.max(relative, Math.abs(g - v) / scale)
  }
  return { relative, nans }
}

// Generic points, and points with zeros, a signed zero, ties between coordinates, repeated rows, a constant row (no
// correlation, no direction) and rows that coincide across the two sets.
const generic: readonly [Value, Value] = [normal(key(21), [9, 3]), normal(key(22), [7, 3])]
const special: readonly [Value, Value] = [
  tensor([
    [0, 0, 0],
    [0, -0, 0],
    [1, 0, -1],
    [1, 0, -1],
    [2, 2, 2],
    [-1, 3, 0],
    [0.5, 0.5, 0.5],
  ]),
  tensor([
    [1, 0, -1],
    [0, 0, 0],
    [2, 1, 2],
    [3, 3, 3],
    [-1, 3, 0],
  ]),
]
// A NaN and an infinite coordinate: the derivatives are NaN, or zero, where the operations make them so.
const nonFinite: readonly [Value, Value] = [
  tensor([
    [0, 1, 2],
    [Number.NaN, 0, 1],
    [1, 1, 1],
    [Number.POSITIVE_INFINITY, 0, 0],
  ]),
  tensor([
    [1, 2, 3],
    [0, 0, 0],
    [1, 1, 1],
  ]),
]
const sets: readonly (readonly [string, readonly [Value, Value]])[] = [
  ['generic', generic],
  ['special', special],
  ['non-finite', nonFinite],
]

/** A fixed cotangent for a distance matrix, so that every entry weighs differently. */
function cotangent(a: Value, b: Value): Value {
  const m = a.shape[0] ?? 0
  const n = b.shape[0] ?? 0
  return reshape(sin(linspace(0.3, 7, m * n)), [m, n])
}

describe('traced pairwise distances through the primitive', () => {
  it('give the broadcast values bit for bit', () => {
    for (const [name, [a, b]] of sets)
      for (const c of covered) {
        const [metric, options] = c
        const want = bits(broadcast(a, b, metric, options))
        expect(bits(vjp((p: Value) => G.cdist(p, b, metric, options), a).out), `${name} ${label(c)}`).toEqual(want)
        expect(bits(vjp((q: Value) => G.cdist(a, q, metric, options), b).out), `${name} ${label(c)} second`).toEqual(
          want,
        )
      }
  })

  it('have the gradients of the broadcast composition to rounding', () => {
    for (const [name, [a, b]] of sets)
      for (const c of covered) {
        const [metric, options] = c
        const r = cotangent(a, b)
        const got = gradients((p, q) => sum(mul(G.cdist(p, q, metric, options), r)), a, b)
        const want = gradients((p, q) => sum(mul(broadcast(p, q, metric, options), r)), a, b)
        for (const [k, g] of got.entries()) {
          const { relative, nans } = gap(g, want[k] as Value)
          expect(nans, `${name} ${label(c)} input ${k}: NaNs`).toBe(true)
          expect(relative, `${name} ${label(c)} input ${k}`).toBeLessThan(1e-12)
        }
      }
  })

  it('have the tangents of the broadcast composition to rounding', () => {
    const [a, b] = generic
    const ta = reshape(mul(sin(linspace(0, 5, 27)), 0.3), [9, 3])
    for (const c of covered) {
      const [metric, options] = c
      const viaPrimitive = jvp((p: Value) => G.cdist(p, b, metric, options), a, ta).tangent
      const viaBroadcast = jvp((p: Value) => broadcast(p, b, metric, options), a, ta).tangent
      expect(gap(viaPrimitive, viaBroadcast).relative, label(c)).toBeLessThan(1e-12)
    }
  })

  it('pass the conformance check to second order, with vmap, in both operands and in each alone', () => {
    const a = tensor([
      [0.3, -0.4, 0.8],
      [1.1, 0.2, -0.5],
      [-0.7, 0.9, 0.1],
    ])
    const b = tensor([
      [0.6, 0.5, -0.2],
      [-0.4, -0.8, 0.7],
      [0.9, 0.1, 1.3],
      [-1.0, 0.4, 0.2],
    ])
    for (const c of covered) {
      const [metric, options] = c
      expectConformant((p: Value, q: Value) => G.cdist(p, q, metric, options), [a, b], { order: 2 })
      expectConformant((p: Value) => G.cdist(p, b, metric, options), [a], { order: 2 })
      expectConformant((q: Value) => G.cdist(a, q, metric, options), [b], { order: 2 })
    }
  })

  it('batch over either operand or both, on the first or the last axis, as a loop over the examples', () => {
    const [a, b] = generic
    // Four examples, so that the batch size is neither a number of points nor the coordinates' three.
    const scales = [1, -0.8, 1.7, 0.4]
    const stackOf = (v: Value, axis: number): Value =>
      stack(
        scales.map((k) => mul(v, k)),
        axis,
      )
    const [a0, a2, b0, b2] = [stackOf(a, 0), stackOf(a, 2), stackOf(b, 0), stackOf(b, 2)]
    for (const c of covered) {
      const [metric, options] = c
      const f = (p: Value, q: Value): Value => G.cdist(p, q, metric, options)
      const examples = (x: (k: number) => Value, y: (k: number) => Value): string[] =>
        bits(
          stack(
            scales.map((k) => f(x(k), y(k))),
            0,
          ),
        )
      const ofA = (k: number): Value => mul(a, k)
      const ofB = (k: number): Value => mul(b, k)
      const both = examples(ofA, ofB)
      const first = examples(ofA, () => b)
      const second = examples(() => a, ofB)
      expect(bits(vmap(f)(a0, b0)), `${label(c)} both`).toEqual(both)
      expect(bits(vmap(f, [2, 2])(a2, b2)), `${label(c)} both, last axis`).toEqual(both)
      expect(bits(vmap(f, [0, 2])(a0, b2)), `${label(c)} both, mixed axes`).toEqual(both)
      expect(bits(vmap(f, [0, null])(a0, b)), `${label(c)} first`).toEqual(first)
      expect(bits(vmap(f, [2, null])(a2, b)), `${label(c)} first, last axis`).toEqual(first)
      expect(bits(vmap(f, [null, 0])(a, b0)), `${label(c)} second`).toEqual(second)
      expect(bits(vmap(f, [null, 2])(a, b2)), `${label(c)} second, last axis`).toEqual(second)
    }
  })

  it('have the Hessian of the broadcast composition to rounding', () => {
    const a = tensor([
      [0.3, -0.4, 0.8],
      [1.1, 0.2, -0.5],
      [-0.7, 0.9, 0.1],
    ])
    const b = tensor([
      [0.2, 0.4, -0.3],
      [1.0, -0.6, 0.5],
    ])
    for (const c of [covered[0], covered[2], covered[10], covered[12]] as readonly Case[]) {
      const [metric, options] = c
      const viaPrimitive = hessian((p: Value) => sum(G.cdist(p, b, metric, options)))(a)
      const viaBroadcast = hessian((p: Value) => sum(broadcast(p, b, metric, options)))(a)
      expect(gap(viaPrimitive, viaBroadcast).relative, label(c)).toBeLessThan(1e-9)
    }
  })

  it('have the closed-form subgradients: the unit vector, the sign, equal shares among ties, zero at zero', () => {
    const at = (metric: G.DistanceMetric, a: number[][], b: number[][]): number[] =>
      toFlat(gradients((p, q) => sum(G.cdist(p, q, metric)), tensor(a), tensor(b))[0] as Value)
    // d |a - b| / da = (a - b) / |a - b|.
    expect(at('euclidean', [[0, 0]], [[3, 4]])).toEqual([-0.6, -0.8])
    // The sign of each difference, zero where they are equal.
    expect(at('cityblock', [[0, 5, 2]], [[3, 1, 2]])).toEqual([-1, 1, 0])
    // The largest coordinate difference alone, and shared equally between two that tie.
    expect(at('chebyshev', [[0, 0, 0]], [[1, -3, 2]])).toEqual([0, 1, 0])
    expect(at('chebyshev', [[0, 0, 0]], [[2, -2, 1]])).toEqual([-0.5, 0.5, 0])
    // No derivative at coincident points, for the root and the squared distance alike.
    expect(at('euclidean', [[1, 2]], [[1, 2]])).toEqual([0, 0])
    expect(at('sqeuclidean', [[1, 2]], [[1, 2]])).toEqual([0, 0])
    // Orthogonal unit vectors: the cosine distance 1 - a.b / (|a| |b|) moves along -b.
    expect(at('cosine', [[1, 0]], [[0, 1]])).toEqual([0, -1])
    // A zero vector has no direction, so no derivative.
    expect(at('cosine', [[0, 0]], [[0, 1]])).toEqual([0, 0])
  })

  it('leave traced weights, other metrics, orders below 1 and float32 points to the broadcast', () => {
    const [a, b] = generic
    const r = cotangent(a, b)
    const viaWeights = grad((v: Value) => sum(mul(G.cdist(a, b, 'minkowski', { p: 3, w: v }), r)))(tensor(w))
    const viaBroadcast = grad((v: Value) => sum(mul(broadcast(a, b, 'minkowski', { p: 3, w: v }), r)))(tensor(w))
    expect(bits(viaWeights as Value)).toEqual(bits(viaBroadcast as Value))
    const others: readonly Case[] = [
      ['mahalanobis', {}],
      ['canberra', {}],
      ['braycurtis', {}],
      ['minkowski', { p: 0.5 }],
    ]
    for (const [metric, options] of others) {
      const got = gradients((p, q) => sum(mul(G.cdist(p, q, metric, options), r)), a, b)
      const want = gradients((p, q) => sum(mul(broadcast(p, q, metric, options), r)), a, b)
      for (const [k, g] of got.entries()) expect(bits(g), `${metric} ${k}`).toEqual(bits(want[k] as Value))
    }
    const a32 = cast(a, 'float32')
    const b32 = cast(b, 'float32')
    const r32 = cast(r, 'float32')
    const got = gradients((p, q) => sum(mul(G.cdist(p, q, 'euclidean'), r32)), a32, b32)
    const want = gradients((p, q) => sum(mul(broadcast(p, q, 'euclidean', {}), r32)), a32, b32)
    for (const [k, g] of got.entries()) expect(bits(g), `float32 ${k}`).toEqual(bits(want[k] as Value))
  })

  it('serve pdist of traced points', () => {
    const [a] = generic
    const viaPdist = grad((p: Value) => sum(G.pdist(p, 'euclidean')))(a)
    const viaBroadcast = grad((p: Value) => sum(G.squareform(broadcast(p, p, 'euclidean', {}))))(a)
    expect(gap(viaPdist as Value, viaBroadcast as Value).relative).toBeLessThan(1e-12)
  })
})
