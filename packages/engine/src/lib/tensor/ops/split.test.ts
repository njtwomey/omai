/**
 * The split primitive behind `split`, `chunk` and `unstack`: one operation makes every piece, and its gradient is one
 * concatenation of the pieces' cotangents. Values and gradients are those of one slice per piece, bit for bit, except
 * that a `-0` in a piece's cotangent now stays `-0` (the scatters of the slices added it to `+0`; decided 2026-11-28).
 */

import { describe, expect, it } from 'vitest'
import {
  checkPrimitive,
  checkpoint,
  computationGraph,
  grad,
  hessian,
  jvp,
  taylorCoefficients,
  vmap,
} from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  arange,
  chunk,
  concat,
  cos,
  mul,
  reshape,
  sin,
  sliceAxis,
  split,
  square,
  stack,
  sum,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  unstack,
  type Value,
} from '../index.ts'

/** Whether two values hold the same bits (`Object.is` on every element, so `-0` and `+0` differ) in the same shape. */
const sameBits = (a: Value, b: Value): boolean => {
  const x = toFlat(a)
  const y = toFlat(b)
  return a.shape.join(',') === b.shape.join(',') && x.length === y.length && x.every((v, i) => Object.is(v, y[i]))
}

/** The same values with signed zeros aside (`-0` equal to `+0`), every other element bit for bit. */
const sameValues = (a: Value, b: Value): boolean => {
  const x = toFlat(a)
  const y = toFlat(b)
  return (
    a.shape.join(',') === b.shape.join(',') &&
    x.length === y.length &&
    x.every((v, i) => Object.is(v, y[i]) || (v === 0 && y[i] === 0))
  )
}

/** The pieces as one slice each, the form `split` had before the primitive (cuts in order). */
const bySlices = (x: Value, cuts: readonly number[], axis = 0): Value[] => {
  const n = x.shape[axis] ?? 0
  const bounds = [0, ...cuts, n]
  return bounds.slice(0, -1).map((start, i) => sliceAxis(x, axis, start, bounds[i + 1] ?? n))
}

/** A function of the pieces whose cotangents all differ: the i-th piece is weighted by i + 1 through a sine. */
const weighted = (pieces: readonly Value[]): Value =>
  pieces.reduce((acc: Value, p, i) => add(acc, sum(mul(sin(p), i + 1))), tensor(0))

const x = normal(key(7), [12]) as Tensor
const m = normal(key(8), [3, 7]) as Tensor

describe('split: the pieces', () => {
  it('are the slices numpy gives, for sections, indices, negative and out-of-range cuts', () => {
    const a = arange(0, 6)
    // np.split(np.arange(6), 3), np.split(np.arange(6), [-2, 10]), np.split(np.arange(6), [0, 2, 2])
    expect(split(a, 3).map(toArray)).toEqual([
      [0, 1],
      [2, 3],
      [4, 5],
    ])
    expect(split(a, [-2, 10]).map(toArray)).toEqual([[0, 1, 2, 3], [4, 5], []])
    expect(split(a, [0, 2, 2]).map(toArray)).toEqual([[], [0, 1], [], [2, 3, 4, 5]])
    // np.split(np.arange(5), [3, 1]): cuts out of order overlap, as numpy's slices do
    expect(split(arange(0, 5), [3, 1]).map(toArray)).toEqual([[0, 1, 2], [], [1, 2, 3, 4]])
  })

  it('hold the bits of one slice per piece, on any axis and dtype', () => {
    const cases: [Value, number[], number][] = [
      [x, [2, 5, 11], 0],
      [m, [1, 4], 1],
      [m, [2], 0],
      [tensor([[1, 2, 3]], { dtype: 'int32' }), [1], 1],
      [tensor([true, false, true]), [2], 0],
    ]
    for (const [v, cuts, axis] of cases) {
      const got = split(v, cuts, axis)
      const want = bySlices(v, cuts, axis)
      expect(got.length).toBe(want.length)
      got.forEach((piece, i) => {
        expect(piece.dtype).toBe((want[i] as Value).dtype)
        expect(sameBits(piece, want[i] as Value)).toBe(true)
      })
    }
  })

  it('unstack is the inverse of stack (numpy unstack), and chunk keeps torch.chunk sizes', () => {
    expect(unstack(m, 1).length).toBe(7)
    expect(sameBits(stack(unstack(m, 1), 1), m)).toBe(true)
    expect(sameBits(stack(unstack(m)), m)).toBe(true)
    expect(unstack(tensor([[1, 2]]), 0).map(toArray)).toEqual([[1, 2]])
    expect(unstack(reshape(arange(0, 0), [0, 2]))).toEqual([])
    expect(() => unstack(tensor(1))).toThrow(/out of range/)
    // torch.chunk(torch.arange(7), 3): sizes 3, 3, 1
    expect(chunk(arange(0, 7), 3).map((c) => c.shape[0])).toEqual([3, 3, 1])
  })

  it('are the outputs of one split operation, not one slice each', () => {
    const graph = computationGraph((v: Value) => weighted(split(v, 4)), x)
    const labels = graph.nodes.map((n) => n.label)
    expect(labels.filter((l) => l === 'split')).toHaveLength(1)
    expect(labels).not.toContain('slice')
  })
})

describe('split: derivatives', () => {
  it('the gradient has the bits of the slices, with and without another use of the input', () => {
    const cuts = [2, 5, 11]
    const pairs: [(v: Value) => Value, (v: Value) => Value][] = [
      [(v) => weighted(split(v, cuts)), (v) => weighted(bySlices(v, cuts))],
      [(v) => add(sum(square(v)), weighted(split(v, cuts))), (v) => add(sum(square(v)), weighted(bySlices(v, cuts)))],
      [(v) => sum(cos(split(v, cuts)[2] as Value)), (v) => sum(cos(bySlices(v, cuts)[2] as Value))],
    ]
    for (const [f, g] of pairs) expect(sameBits(grad(f)(x), grad(g)(x))).toBe(true)
    const onAxis1 = grad((v: Value) => weighted(split(v, [1, 4], 1)))(m)
    expect(sameBits(onAxis1, grad((v: Value) => weighted(bySlices(v, [1, 4], 1)))(m))).toBe(true)
  })

  it('forward mode and the Taylor series have the bits of the slices, the Hessian their values', () => {
    const f = (v: Value): Value => weighted(split(v, [2, 5]))
    const g = (v: Value): Value => weighted(bySlices(v, [2, 5]))
    const small = sliceAxis(x, 0, 0, 7)
    // Off the diagonal blocks the Hessian is now -0 where the slices gave +0 (the tangent of a cotangent, -w sin(x) 0).
    const h = hessian(f)(small)
    expect(sameValues(h, hessian(g)(small))).toBe(true)
    expect(Object.is(toFlat(h)[1], -0)).toBe(true)
    const t = normal(key(9), [7])
    expect(sameBits(jvp(f, small, t).tangent, jvp(g, small, t).tangent)).toBe(true)
    const series = taylorCoefficients(f, small, t, 3)
    const reference = taylorCoefficients(g, small, t, 3)
    for (const [k, c] of series.entries()) expect(sameBits(c, reference[k] as Value)).toBe(true)
  })

  it('a -0 in a piece cotangent stays -0; a piece nothing depends on gets +0', () => {
    const v = tensor([1, 2, 3, 4])
    const g = grad((u: Value) => sum(mul(split(u, 2)[0] as Value, -0)))(v)
    expect(toFlat(g).map((e) => (Object.is(e, -0) ? '-0' : String(e)))).toEqual(['-0', '-0', '0', '0'])
  })

  it('passes the conformance checks (finite differences, adjoint, vmap, second order)', () => {
    const cases: [string, (v: Value) => Value, Tensor][] = [
      [
        'every piece, axis 1',
        (v) =>
          concat(
            split(v, [1, 4], 1).map((p, i) => mul(sin(p), i + 1)),
            1,
          ),
        m,
      ],
      ['one piece of three', (v) => split(v, [3, 8])[1] as Value, x],
      ['unstack', (v) => stack(unstack(v, 1).map((p, i) => mul(cos(p), i + 2))), m],
      ['chunk', (v) => concat(chunk(v, 5).map((p, i) => mul(square(p), i + 1))), x],
    ]
    for (const [name, f, at] of cases) {
      const report = checkPrimitive(f, [at], { order: 2 })
      expect(report.failures, name).toEqual([])
    }
  })

  it('vmap batches the split (per-example gradients equal a loop over the rows)', () => {
    const perRow = vmap(grad((v: Value) => weighted(split(v, [2, 3]))))(m)
    const loop = stack(unstack(m).map((row) => grad((v: Value) => weighted(bySlices(v, [2, 3])))(row)))
    expect(sameBits(perRow, loop)).toBe(true)
  })

  it('a checkpoint that saves every output replays the pieces', () => {
    const f = (v: Value): Value => weighted(split(v, [4, 6]))
    const saved = checkpoint(f, { policy: 'everything' })
    expect(sameBits(grad(saved)(x), grad(f)(x))).toBe(true)
  })
})
