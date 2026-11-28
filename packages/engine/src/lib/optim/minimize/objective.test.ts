/**
 * Flat objectives of parameter trees: the flat vector is split into the leaves by one operation, so the gradient is one
 * concatenation of the leaves' gradients. These tests pin the values to the flattening by one slice per leaf (the form
 * before the split), bit for bit, and to closed forms.
 */

import { describe, expect, it } from 'vitest'
import { hvp, jacrev, valueAndGrad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  fromStorage,
  matmul,
  mul,
  reshape,
  sin,
  sizeOf,
  sliceAxis,
  square,
  sub,
  sum,
  type Tensor,
  tanh,
  toFlat,
  treeFlatten,
  treeUnflatten,
  type Value,
} from '../../tensor/index.ts'
import { flatObjective, flatResiduals } from './objective.ts'

interface Tree {
  readonly w: Value
  readonly b: Value
  readonly s: Value
  readonly more: readonly [Value, Value]
}

const x0: Tree = {
  w: normal(key(1), [3, 2]),
  b: normal(key(2), [2]),
  s: normal(key(3), []),
  more: [normal(key(4), [4]), normal(key(5), [2, 2])],
}
const data = normal(key(6), [5, 3])

/** A smooth objective that mixes every leaf, so each leaf's gradient is dense and non-zero. */
const objective = (p: unknown): Value => {
  const { w, b, s, more } = p as Tree
  const hidden = tanh(add(matmul(data, w), b))
  return add(add(mul(sum(square(hidden)), s), sum(sin(more[0]))), sum(mul(more[1], more[1])))
}

/** The flattening by one slice per leaf, as it was before the split. */
function bySlices(tree: unknown): (v: Value) => unknown {
  const { leaves, def } = treeFlatten(tree)
  const shapes = leaves.map((l) => l.shape)
  return (v) => {
    let offset = 0
    const parts = shapes.map((shape) => {
      const size = sizeOf(shape)
      const part = reshape(sliceAxis(v, 0, offset, offset + size), shape)
      offset += size
      return part
    })
    return treeUnflatten(def, parts)
  }
}

const sameBits = (a: ArrayLike<number>, b: ArrayLike<number>): boolean =>
  a.length === b.length && Array.from(a).every((v, i) => Object.is(v, b[i]))

/** The same bits, except that a zero may now be -0 where the slices gave +0 (decided 2026-11-28). */
const sameValues = (a: ArrayLike<number>, b: ArrayLike<number>): boolean =>
  a.length === b.length && Array.from(a).every((v, i) => Object.is(v, b[i]) || (v === 0 && b[i] === 0))

const vector = (xs: ArrayLike<number>): Value => fromStorage(Float64Array.from(xs), [xs.length], 'float64')

describe('flatObjective of a tree of several leaves', () => {
  const flat = flatObjective(objective, x0)
  const point = Float64Array.from(flat.x0, (v, i) => v + 0.01 * (i % 5))

  it('has the value and gradient of one slice per leaf, bit for bit', () => {
    const reference = valueAndGrad((v: Value) => objective(bySlices(x0)(v)))(vector(point))
    const got = flat.valueAndGrad(point)
    expect(flat.n).toBe(6 + 2 + 1 + 4 + 4)
    expect(Object.is(got.value, toFlat(reference.value)[0])).toBe(true)
    expect(sameBits(got.grad, toFlat(reference.grad))).toBe(true)
  })

  it('has the Hessian-vector product of one slice per leaf', () => {
    const v = Float64Array.from(toFlat(normal(key(9), [flat.n])))
    const reference = hvp((u: Value) => objective(bySlices(x0)(u)), vector(point), vector(v))
    const got = flat.hvp(point, v)
    expect(sameValues(got, toFlat(reference))).toBe(true)
  })

  it('gives the closed-form gradient of a sum of squares, 2x', () => {
    const squares = flatObjective(
      (p: unknown) =>
        (p as Value[]).reduce(
          (acc: Value, leaf) => add(acc, sum(square(leaf))),
          fromStorage(new Float64Array(1), [], 'float64'),
        ),
      [normal(key(10), [3]), normal(key(11), [2, 2]), normal(key(12), [])],
    )
    const { value, grad } = squares.valueAndGrad(squares.x0)
    expect(
      sameBits(
        grad,
        Float64Array.from(squares.x0, (v) => 2 * v),
      ),
    ).toBe(true)
    expect(value).toBeCloseTo(
      Array.from(squares.x0).reduce((a, v) => a + v * v, 0),
      14,
    )
  })

  it('unravels a flat vector into the tree', () => {
    const tree = flat.unravel(flat.x0) as Tree
    expect(tree.w.shape).toEqual([3, 2])
    expect(tree.s.shape).toEqual([])
    expect(sameBits(toFlat(tree.more[1]), toFlat(x0.more[1]))).toBe(true)
    expect(sameBits(toFlat(tree.b), toFlat(x0.b))).toBe(true)
  })
})

describe('flatResiduals of a tree of several leaves', () => {
  it('has the Jacobian of one slice per leaf', () => {
    const start = { a: normal(key(13), [2]), c: normal(key(14), [3]) }
    const residuals = (p: unknown): Value => {
      const { a, c } = p as { a: Value; c: Value }
      return sub(mul(c, sum(sin(a))), tanh(c))
    }
    const flat = flatResiduals(residuals, start)
    const point = vector(flat.x0)
    const reference = jacrev((v: Value) => reshape(residuals(bySlices(start)(v)), [-1]))(point) as Tensor
    expect(flat.m).toBe(3)
    const got = flat.jacobian(flat.x0)
    expect(sameValues(got, toFlat(reference))).toBe(true)
    // The entries off the diagonal of the block in c are zeros; the others are not, and keep their bits.
    expect(Array.from(got).filter((e) => e !== 0)).toHaveLength(3 * 2 + 3)
  })
})
