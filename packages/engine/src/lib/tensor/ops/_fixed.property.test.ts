// Each fixed-shape loop gives what its library operation gives, to the bit, on random shapes (broadcasting included) and
// values (signed zeros, infinities and NaN among them), and again on a second set of values through the same storage.
import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { cpu } from '../cpu.ts'
import { fromStorage, sizeOf, type Tensor, type Value } from '../index.ts'
import type { FixedKernel } from '../primitive.ts'
import {
  fixedBinary,
  fixedBroadcastTo,
  fixedCast,
  fixedCompare,
  fixedConcat,
  fixedCumsum,
  fixedPredicate,
  fixedReshape,
  fixedSlice,
  fixedSliceScatter,
  fixedSplit,
  fixedSum,
  fixedTake,
  fixedTakeScatter,
  fixedTranspose,
  fixedUnary,
  fixedWhere,
} from './_fixed.ts'
import { add, div, maximum, minimum, mul, neg, sub } from './arithmetic.ts'
import { equal, greater, greaterEqual, isfinite, isnan, less, notEqual, where } from './compare.ts'
import { slice, take } from './indexing.ts'
import { exp, log } from './math.ts'
import { sum } from './reduce.ts'
import { broadcastTo, concat, reshape, split, transpose } from './shape.ts'

const numbers = fc.oneof(
  { weight: 8, arbitrary: fc.double() },
  {
    weight: 1,
    arbitrary: fc.constantFrom(0, -0, 1, -1, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN),
  },
)

const doubles = (shape: readonly number[]): fc.Arbitrary<Tensor<'float64'>> =>
  fc
    .array(numbers, { minLength: sizeOf(shape), maxLength: sizeOf(shape) })
    .map((v) => fromStorage(Float64Array.from(v), [...shape], 'float64'))

const bools = (shape: readonly number[]): fc.Arbitrary<Tensor<'bool'>> =>
  fc
    .array(fc.boolean(), { minLength: sizeOf(shape), maxLength: sizeOf(shape) })
    .map((v) => fromStorage(Uint8Array.from(v, Number), [...shape], 'bool'))

// Integers, with ones near the ends of the range so that sums wrap.
const integers = (shape: readonly number[]): fc.Arbitrary<Tensor<'int32'>> =>
  fc
    .array(fc.oneof(fc.integer({ min: -3, max: 3 }), fc.integer({ min: -(2 ** 31), max: 2 ** 31 - 1 })), {
      minLength: sizeOf(shape),
      maxLength: sizeOf(shape),
    })
    .map((v) => fromStorage(Int32Array.from(v), [...shape], 'int32'))

const shapes = fc.array(fc.integer({ min: 1, max: 4 }), { maxLength: 3 })
// Up to twelve elements in one lane reaches both orders of addition of a sum.
const longShapes = fc.array(fc.integer({ min: 1, max: 12 }), { maxLength: 2 })

/** `n` shapes that broadcast together: leading axes dropped and axes set to one, from a common shape. */
const broadcastable = (n: number): fc.Arbitrary<number[][]> =>
  shapes.chain((shape) =>
    fc.tuple(
      ...Array.from({ length: n }, () =>
        fc
          .tuple(
            fc.nat({ max: shape.length }),
            fc.array(fc.boolean(), { minLength: shape.length, maxLength: shape.length }),
          )
          .map(([drop, ones]) => shape.map((d, i) => (ones[i] ? 1 : d)).slice(drop)),
      ),
    ),
  )

const same = (loop: FixedKernel | null, inputs: readonly Tensor[], want: Value): void => {
  const got = loop?.(inputs)[0] as Tensor
  const expected = want as Tensor
  expect([got.shape, got.dtype]).toEqual([expected.shape, expected.dtype])
  expect(Array.from(got.data)).toEqual(Array.from(expected.data))
}

// The loop built at the first inputs, checked there and at the second ones.
const agrees = (
  build: (inputs: readonly Tensor[]) => FixedKernel | null,
  first: readonly Tensor[],
  second: readonly Tensor[],
  op: (inputs: readonly Tensor[]) => Value,
): void => {
  const loop = build(first)
  same(loop, first, op(first))
  same(loop, second, op(second))
}

const twice = (shape: readonly number[][]): fc.Arbitrary<[Tensor[], Tensor[]]> =>
  fc.tuple(fc.tuple(...shape.map(doubles)), fc.tuple(...shape.map(doubles)))

describe('the fixed-shape loops', () => {
  const binary = { add, sub, mul, div, max: maximum, min: minimum } as const
  for (const [name, op] of Object.entries(binary)) {
    it(`${name} is the library's`, () => {
      const build = fixedBinary[name as keyof typeof binary]
      fc.assert(
        fc.property(broadcastable(2).chain(twice), ([first, second]) => {
          agrees(
            (xs) => build?.(xs, null, [false, false]) ?? null,
            first,
            second,
            ([a, b]) => op(a as Tensor, b as Tensor),
          )
        }),
      )
    })
  }

  it('maxShare is the backend kernel', () => {
    fc.assert(
      fc.property(broadcastable(2).chain(twice), ([first, second]) => {
        const build = (xs: readonly Tensor[]) => fixedBinary.maxShare?.(xs, null, [false, false]) ?? null
        agrees(build, first, second, ([a, b]) => cpu.binary('maxShare', a as Tensor, b as Tensor))
      }),
    )
  })

  it('neg, exp, log, isnan and isfinite are the library operations', () => {
    const cases = [
      [fixedUnary.neg, neg],
      [fixedUnary.exp, exp],
      [fixedUnary.log, log],
      [fixedPredicate.isnan, isnan],
      [fixedPredicate.isfinite, isfinite],
    ] as const
    fc.assert(
      fc.property(
        shapes.chain((s) => twice([s])),
        ([first, second]) => {
          for (const [build, op] of cases) {
            agrees(
              (xs) => build?.(xs, null, [false]) ?? null,
              first,
              second,
              ([x]) => op(x as Tensor),
            )
          }
        },
      ),
    )
  })

  it('log1p, tanh, sigmoid, softplus and the slope of the sigmoid are the backend kernels', () => {
    const kernels = ['log1p', 'tanh', 'sigmoid', 'softplus', 'sigmoidSlope'] as const
    fc.assert(
      fc.property(
        shapes.chain((s) => twice([s])),
        ([first, second]) => {
          for (const kernel of kernels) {
            const build = (xs: readonly Tensor[]) => fixedUnary[kernel]?.(xs, null, [false]) ?? null
            agrees(build, first, second, ([x]) => cpu.unary(kernel, x as Tensor))
          }
        },
      ),
    )
  })

  const comparisons = { eq: equal, ne: notEqual, lt: less, gt: greater, ge: greaterEqual } as const
  for (const [name, op] of Object.entries(comparisons)) {
    it(`${name} of doubles and of integers is the library one`, () => {
      const build = (xs: readonly Tensor[]) =>
        fixedCompare[name as keyof typeof comparisons]?.(xs, null, [false, false]) ?? null
      const pairs = broadcastable(2).chain(([a, b]) =>
        fc.tuple(fc.tuple(integers(a ?? []), integers(b ?? [])), fc.tuple(integers(a ?? []), integers(b ?? []))),
      )
      fc.assert(
        fc.property(fc.oneof(broadcastable(2).chain(twice), pairs), ([first, second]) => {
          agrees(build, first, second, ([a, b]) => op(a as Tensor, b as Tensor))
        }),
      )
    })
  }

  it('a sum of integers is the library one, wrapping modulo 2^32', () => {
    fc.assert(
      fc.property(
        broadcastable(2).chain(([a, b]) =>
          fc.tuple(fc.tuple(integers(a ?? []), integers(b ?? [])), fc.tuple(integers(a ?? []), integers(b ?? []))),
        ),
        ([first, second]) => {
          const build = (xs: readonly Tensor[]) => fixedBinary.add?.(xs, null, [false, false]) ?? null
          agrees(build, first, second, ([a, b]) => add(a as Tensor, b as Tensor))
        },
      ),
    )
  })

  it('cast between doubles, integers and bools is the library one', () => {
    const drawn = shapes.chain((s) =>
      fc.oneof(
        twice([s]),
        fc.tuple(fc.tuple(integers(s)), fc.tuple(integers(s))),
        fc.tuple(fc.tuple(bools(s)), fc.tuple(bools(s))),
      ),
    )
    fc.assert(
      fc.property(drawn, fc.constantFrom('float64', 'int32', 'bool'), ([first, second], dtype) => {
        const build = (xs: readonly Tensor[]) => fixedCast(xs, { dtype }, [false])
        agrees(build, first, second, ([x]) => cpu.cast(x as Tensor, dtype))
      }),
    )
  })

  it('cumsum, forward and reverse, is the backend kernel', () => {
    fc.assert(
      fc.property(
        longShapes.filter((s) => s.length > 0).chain((s) => fc.tuple(fc.nat({ max: s.length - 1 }), twice([s]))),
        fc.boolean(),
        ([axis, [first, second]], reverse) => {
          const build = (xs: readonly Tensor[]) => fixedCumsum(xs, { axis, reverse }, [false])
          agrees(build, first, second, ([x]) => cpu.scan('sum', x as Tensor, axis, reverse))
        },
      ),
    )
  })

  it('transpose and broadcastTo are the library ones', () => {
    fc.assert(
      fc.property(
        shapes.chain((s) =>
          fc.tuple(
            fc.shuffledSubarray(
              s.map((_, i) => i),
              { minLength: s.length },
            ),
            fc.integer({ min: 1, max: 3 }),
            twice([s]),
          ),
        ),
        ([perm, copies, [first, second]]) => {
          const turn = (xs: readonly Tensor[]) => fixedTranspose(xs, { perm }, [false])
          agrees(turn, first, second, ([x]) => transpose(x as Tensor, perm))
          const to = [copies, ...(first[0] as Tensor).shape]
          const widen = (xs: readonly Tensor[]) => fixedBroadcastTo(xs, { shape: to }, [false])
          agrees(widen, first, second, ([x]) => broadcastTo(x as Tensor, to))
        },
      ),
    )
  })

  // A shape, an axis of it and the lengths of the parts along that axis.
  const parted = shapes
    .filter((s) => s.length > 0)
    .chain((shape) =>
      fc.tuple(
        fc.constant(shape),
        fc.nat({ max: shape.length - 1 }),
        fc.array(fc.integer({ min: 1, max: 4 }), { minLength: 1, maxLength: 4 }),
      ),
    )
    .map(([shape, axis, sizes]) => ({
      axis,
      sizes,
      whole: shape.map((d, i) => (i === axis ? sizes.reduce((a, b) => a + b, 0) : d)),
      parts: sizes.map((size) => shape.map((d, i) => (i === axis ? size : d))),
    }))

  it('concat and split are the library ones', () => {
    fc.assert(
      fc.property(
        parted.chain((p) => fc.tuple(fc.constant(p), twice(p.parts), twice([p.whole]))),
        ([{ axis, sizes }, [first, second], [x1, x2]]) => {
          const join = (xs: readonly Tensor[]) => fixedConcat(xs, { axis }, [])
          agrees(join, first, second, (xs) => concat(xs as Tensor[], axis))
          const cut = fixedSplit(x1, { axis, sizes }, [false])
          for (const xs of [x1, x2]) {
            const got = cut?.(xs) ?? []
            // `split` takes the places to cut: the running totals of the sizes, without the last.
            const cuts = sizes.slice(0, -1).map((_, k) => sizes.slice(0, k + 1).reduce((a, b) => a + b, 0))
            const want = split(xs[0] as Tensor, cuts, axis) as Tensor[]
            expect(got.map((t) => t.shape)).toEqual(want.map((t) => t.shape))
            expect(got.map((t) => Array.from(t.data))).toEqual(want.map((t) => Array.from(t.data)))
          }
        },
      ),
    )
  })

  it('where is the library one', () => {
    const inputs = broadcastable(3).chain(([c, a, b]) =>
      fc.tuple(
        fc.tuple(bools(c ?? []), doubles(a ?? []), doubles(b ?? [])),
        fc.tuple(bools(c ?? []), doubles(a ?? []), doubles(b ?? [])),
      ),
    )
    fc.assert(
      fc.property(inputs, ([first, second]) => {
        const build = (xs: readonly Tensor[]) => fixedWhere(xs, null, [false, false, false])
        agrees(build, first, second, ([c, a, b]) => where(c as Tensor<'bool'>, a as Tensor, b as Tensor))
      }),
    )
  })

  it('a sum over adjacent axes, of doubles and of integers, is the library one', () => {
    const block = longShapes
      .filter((s) => s.length > 0)
      .chain((s) =>
        fc.tuple(
          fc.tuple(fc.nat({ max: s.length - 1 }), fc.nat({ max: s.length - 1 })),
          fc.oneof(twice([s]), fc.tuple(fc.tuple(integers(s)), fc.tuple(integers(s)))),
        ),
      )
    fc.assert(
      fc.property(block, fc.boolean(), ([[i, j], [first, second]], keepDims) => {
        const lo = Math.min(i, j)
        const axes = Array.from({ length: Math.abs(i - j) + 1 }, (_, k) => lo + k)
        const build = (xs: readonly Tensor[]) => fixedSum(xs, { axes, keepDims }, [false])
        agrees(build, first, second, ([x]) => sum(x as Tensor, axes, keepDims))
      }),
    )
  })

  // A shape with a start, a step and a length along each axis: a slice that lies inside it.
  const sliced = shapes
    .filter((s) => s.length > 0)
    .chain((shape) =>
      fc.tuple(
        fc.constant(shape),
        fc.tuple(
          ...shape.map((n) =>
            fc
              .tuple(fc.nat({ max: n - 1 }), fc.integer({ min: 1, max: 3 }), fc.integer({ min: 1, max: 4 }))
              .map(([start, step, length]) => {
                const count = Math.min(length, Math.floor((n - 1 - start) / step) + 1)
                return { start, step, stop: start + count * step, count }
              }),
          ),
        ),
      ),
    )

  it('slice and its adjoint are the library ones', () => {
    fc.assert(
      fc.property(
        sliced.chain(([shape, axes]) =>
          fc.tuple(fc.constant(axes), fc.constant(shape), twice([shape]), twice([axes.map((a) => a.count)])),
        ),
        ([axes, shape, [first, second], [g1, g2]]) => {
          const starts = axes.map((a) => a.start)
          const stops = axes.map((a) => a.stop)
          const steps = axes.map((a) => a.step)
          const build = (xs: readonly Tensor[]) => fixedSlice(xs, { starts, stops, steps }, [false])
          agrees(build, first, second, ([x]) => slice(x as Tensor, starts, stops, steps))
          const back = (xs: readonly Tensor[]) => fixedSliceScatter(xs, { shape, starts, steps }, [false])
          agrees(back, g1, g2, ([g]) => cpu.sliceScatter(g as Tensor, shape, starts, steps))
        },
      ),
    )
  })

  const indices = (length: number): fc.Arbitrary<Tensor<'int32'>> =>
    fc
      .array(fc.nat({ max: length - 1 }), { minLength: 1, maxLength: 20 })
      .map((v) => fromStorage(Int32Array.from(v), [v.length], 'int32'))

  it('take at fixed indices is the library one', () => {
    fc.assert(
      fc.property(
        shapes
          .filter((s) => s.length > 0)
          .chain((shape) =>
            fc
              .nat({ max: shape.length - 1 })
              .chain((axis) => fc.tuple(fc.constant(axis), indices(shape[axis] ?? 1), twice([shape]))),
          ),
        ([axis, index, [first, second]]) => {
          const build = (xs: readonly Tensor[]) => fixedTake([...xs, index], { axis }, [false, true])
          agrees(build, first, second, ([x]) => take(x as Tensor, index, axis))
          expect(fixedTake([...first, index], { axis }, [false, false])).toBeNull()
        },
      ),
    )
  })

  it('takeScatter of a vector at fixed indices is the backend kernel, repeated indices added in order', () => {
    fc.assert(
      fc.property(
        fc
          .integer({ min: 1, max: 6 })
          .chain((size) =>
            indices(size).chain((index) =>
              fc.tuple(fc.constant(size), fc.constant(index), twice([[index.data.length]])),
            ),
          ),
        ([size, index, [first, second]]) => {
          const build = (xs: readonly Tensor[]) => fixedTakeScatter([...xs, index], { axis: 0, size }, [false, true])
          agrees(build, first, second, ([g]) => cpu.takeScatter(g as Tensor, index.data as Int32Array, 0, size))
        },
      ),
    )
  })

  it('reshape is the library one, and other dtypes and backends have no loop', () => {
    fc.assert(
      fc.property(
        shapes.chain((s) => fc.tuple(fc.constant(s), twice([s]))),
        ([shape, [first, second]]) => {
          const to = [sizeOf(shape)]
          const build = (xs: readonly Tensor[]) => fixedReshape(xs, { shape: to }, [false])
          agrees(build, first, second, ([x]) => reshape(x as Tensor, to))
        },
      ),
    )
    const single = fromStorage(Float32Array.from([1, 2]), [2], 'float32')
    expect(fixedBinary.add?.([single, single], null, [false, false])).toBeNull()
    expect(fixedUnary.exp?.([single], null, [false])).toBeNull()
    expect(fixedSum([single], { axes: [0], keepDims: false }, [false])).toBeNull()
    expect(fixedSlice([single], { starts: [0], stops: [1], steps: [1] }, [false])).toBeNull()
  })
})
