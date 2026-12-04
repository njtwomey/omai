import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { cpu } from '../cpu.ts'
import { allocate, type DType } from '../dtype.ts'
import { type Shape, sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'

// The reductions of `reduce.ts` (plain loops over adjacent axes, four running values for a maximum or minimum) against a
// reference written here the way the strided walk is: every input element in row-major order folded into its output cell with
// the original combine functions. Compared with `Object.is`, so NaN, infinities and signed zeros count, over random shapes and
// random axis sets, adjacent or not (an axis set with a gap keeps the strided walk and must still agree).

const RUNS = 400
const SPECIAL = [0, -0, 1, -1, 0.5, -2.5, 3, Number.NaN, Infinity, -Infinity, 7, 1e-300, 1e300, 2]

const identity = { sum: 0, prod: 1, max: -Infinity, min: Infinity } as const
const combine = {
  sum: (acc: number, x: number) => acc + x,
  prod: (acc: number, x: number) => acc * x,
  max: (acc: number, x: number) => (Number.isNaN(acc) || Number.isNaN(x) ? Number.NaN : Math.max(x, acc)),
  min: (acc: number, x: number) => (Number.isNaN(acc) || Number.isNaN(x) ? Number.NaN : Math.min(x, acc)),
}

function make(dtype: DType, shape: Shape, seed: number, special: boolean): Tensor {
  const out = allocate(dtype, sizeOf(shape))
  for (let i = 0; i < out.length; i++) {
    const k = (i * 7 + seed * 13 + ((i * i) % 5)) % (SPECIAL.length + 6)
    const v = special ? (SPECIAL[k] ?? ((k * 37) % 11) - 4.5) : ((k * 37) % 11) - 4.5
    out[i] = dtype === 'bool' ? (k % 3 === 0 ? 1 : 0) : v
  }
  return cpu.wrap(dtype, shape, out)
}

function reference(op: keyof typeof identity, x: Tensor, axes: readonly number[], keepDims: boolean): Tensor {
  const reduced = new Set(axes)
  const kept = x.shape.map((n, a) => (reduced.has(a) ? 1 : n))
  const outShape = keepDims ? kept : x.shape.filter((_, a) => !reduced.has(a))
  const acc = new Float64Array(sizeOf(outShape)).fill(identity[op])
  const strides = stridesOf(kept)
  const rank = x.shape.length
  const index = new Array<number>(rank).fill(0)
  for (let i = 0; i < x.data.length; i++) {
    let cell = 0
    for (let a = 0; a < rank; a++) cell += reduced.has(a) ? 0 : (index[a] ?? 0) * (strides[a] ?? 0)
    // An int32 product wraps modulo 2^32 at every step, as numpy's int32 `prod` does (the double product this reference used loses
    // the low bits past 2^53: prod([2147483647, 2147483647]) is 1 in numpy, not 0); every other case folds as before.
    acc[cell] =
      op === 'prod' && x.dtype === 'int32'
        ? Math.imul(acc[cell] ?? 1, x.data[i] ?? 0)
        : combine[op](acc[cell] ?? 0, x.data[i] ?? 0)
    for (let a = rank - 1; a >= 0; a--) {
      index[a] = (index[a] ?? 0) + 1
      if ((index[a] ?? 0) < (x.shape[a] ?? 1)) break
      index[a] = 0
    }
  }
  const out = allocate(x.dtype, acc.length)
  for (let i = 0; i < acc.length; i++) out[i] = acc[i] ?? 0
  return cpu.wrap(x.dtype, outShape, out)
}

function same(got: ArrayLike<number>, want: ArrayLike<number>, what: string): void {
  expect(got.length).toBe(want.length)
  for (let i = 0; i < want.length; i++)
    if (!Object.is(got[i], want[i])) expect.fail(`${what}: element ${i} is ${got[i]}, the reference gives ${want[i]}`)
}

/** A shape and a non-empty set of its axes. */
const reduction = fc.array(fc.constantFrom(1, 2, 3, 4, 5, 8), { minLength: 1, maxLength: 4 }).chain((shape) =>
  fc
    .subarray(
      shape.map((_, a) => a),
      { minLength: 1 },
    )
    .map((axes) => ({ shape, axes })),
)

describe('reductions against the strided reference', () => {
  for (const dtype of ['float64', 'float32', 'int32'] as const) {
    for (const op of ['sum', 'prod', 'max', 'min'] as const) {
      it(`${op} in ${dtype}: bit-identical over random shapes and axis sets`, () => {
        fc.assert(
          fc.property(reduction, fc.nat(5), fc.boolean(), fc.boolean(), ({ shape, axes }, seed, keepDims, special) => {
            const x = make(dtype, shape, seed, special)
            const got = cpu.reduce(op, x, axes, keepDims)
            const want = reference(op, x, axes, keepDims)
            expect(got.shape).toEqual(want.shape)
            same(got.data, want.data, `${op} of ${JSON.stringify(shape)} over ${JSON.stringify(axes)}`)
          }),
          { numRuns: RUNS },
        )
      })
    }
  }

  for (const op of ['max', 'min'] as const) {
    it(`arg${op}: the first NaN, else the first extreme, over random shapes and axes`, () => {
      fc.assert(
        fc.property(reduction, fc.nat(5), fc.boolean(), fc.boolean(), ({ shape, axes }, seed, keepDims, special) => {
          const axis = axes[0] ?? 0
          const x = make('float64', shape, seed, special)
          const got = cpu.argReduce(op, x, axis, keepDims)
          const n = shape[axis] ?? 1
          const inner = sizeOf(shape.slice(axis + 1))
          const want = new Int32Array(got.data.length)
          for (let cell = 0; cell < want.length; cell++) {
            const o = Math.floor(cell / inner)
            const k = cell % inner
            let best = 0
            for (let i = 0; i < n; i++) {
              const v = x.data[(o * n + i) * inner + k] as number
              const b = x.data[(o * n + best) * inner + k] as number
              if (Number.isNaN(b)) break
              if (Number.isNaN(v) || (op === 'max' ? v > b : v < b)) best = i
            }
            want[cell] = best
          }
          same(got.data, want, `arg${op} of ${JSON.stringify(shape)} axis ${axis}`)
        }),
        { numRuns: RUNS },
      )
    })
  }

  it('a maximum with a NaN anywhere is NaN, and +0 beats -0, in every position of a row', () => {
    for (let n = 1; n <= 9; n++)
      for (let at = 0; at < n; at++) {
        const nan = new Float64Array(n).fill(1)
        nan[at] = Number.NaN
        expect(cpu.reduce('max', cpu.wrap('float64', [n], nan), [0], false).data[0]).toBeNaN()
        expect(cpu.reduce('min', cpu.wrap('float64', [n], nan), [0], false).data[0]).toBeNaN()
        const zeros = new Float64Array(n).fill(-0)
        zeros[at] = 0
        expect(Object.is(cpu.reduce('max', cpu.wrap('float64', [n], zeros), [0], false).data[0], 0)).toBe(true)
        const mins = new Float64Array(n).fill(0)
        mins[at] = -0
        expect(Object.is(cpu.reduce('min', cpu.wrap('float64', [n], mins), [0], false).data[0], -0)).toBe(true)
      }
  })
})

/** The scan as it was written before the row-ordered loops: one lane at a time, one element at a time, in scan order. */
function scanReference(op: 'sum' | 'prod', x: Tensor, axis: number, reverse: boolean): Tensor {
  const n = x.shape[axis] ?? 1
  const outer = sizeOf(x.shape.slice(0, axis))
  const inner = sizeOf(x.shape.slice(axis + 1))
  const out = allocate(x.dtype, x.data.length)
  for (let o = 0; o < outer; o++) {
    for (let k = 0; k < inner; k++) {
      let acc = op === 'sum' ? 0 : 1
      for (let step = 0; step < n; step++) {
        const i = reverse ? n - 1 - step : step
        const idx = (o * n + i) * inner + k
        const v = x.data[idx] ?? 0
        acc = op === 'sum' ? acc + v : x.dtype === 'int32' ? Math.imul(acc, v) : acc * v
        out[idx] = acc
      }
    }
  }
  return cpu.wrap(x.dtype, x.shape, out)
}

describe('cumulative sums and products against the lane-by-lane reference', () => {
  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    for (const op of ['sum', 'prod'] as const) {
      it(`${op} in ${dtype}: bit-identical over random shapes, axes and directions`, () => {
        fc.assert(
          fc.property(reduction, fc.nat(5), fc.boolean(), fc.boolean(), ({ shape, axes }, seed, reverse, special) => {
            const axis = axes[0] ?? 0
            const x = make(dtype, shape, seed, special)
            const got = cpu.scan(op, x, axis, reverse)
            const want = scanReference(op, x, axis, reverse)
            expect(got.shape).toEqual(want.shape)
            same(got.data, want.data, `${op} of ${JSON.stringify(shape)} along ${axis}${reverse ? ', reversed' : ''}`)
          }),
          { numRuns: RUNS },
        )
      })
    }
  }

  it('a float32 and an int32 scan keep the running value unrounded, and a sum starts from 0 + x', () => {
    const big = cpu.wrap('int32', [3], Int32Array.of(2147483647, 1, -1))
    expect([...cpu.scan('sum', big, 0, false).data]).toEqual([2147483647, -2147483648, 2147483647])
    const f32 = cpu.wrap('float32', [3], Float32Array.of(1, 1e-8, 1e-8))
    same(cpu.scan('sum', f32, 0, false).data, scanReference('sum', f32, 0, false).data, 'float32 sum')
    const zeros = cpu.wrap('float64', [2, 2], Float64Array.of(-0, -0, -0, -0))
    for (const axis of [0, 1])
      for (const reverse of [false, true]) {
        same(cpu.scan('sum', zeros, axis, reverse).data, [0, 0, 0, 0], 'sum of -0')
        same(
          cpu.scan('prod', zeros, axis, reverse).data,
          scanReference('prod', zeros, axis, reverse).data,
          'prod of -0',
        )
      }
  })

  it('an empty axis and an empty lane give empty results', () => {
    expect(cpu.scan('sum', cpu.wrap('float64', [2, 0, 3], new Float64Array(0)), 1, false).shape).toEqual([2, 0, 3])
    expect(cpu.scan('prod', cpu.wrap('float64', [2, 3, 0], new Float64Array(0)), 1, true).data.length).toBe(0)
  })
})

describe('strided reductions (a gap between the reduced axes, an int32 product, no axes)', () => {
  /** Extents that include 0 (an empty input: every output is the identity), and a rank of 0 to 5. */
  const withEmpty = fc.array(fc.constantFrom(0, 1, 2, 3, 5), { maxLength: 5 }).chain((shape) =>
    fc
      .subarray(
        shape.map((_, a) => a),
        { minLength: 0 },
      )
      .map((axes) => ({ shape, axes })),
  )

  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    for (const op of ['sum', 'prod'] as const) {
      it(`${op} in ${dtype}: empty inputs, 0-d tensors and any axis set, bit-identical`, () => {
        fc.assert(
          fc.property(withEmpty, fc.nat(5), fc.boolean(), fc.boolean(), ({ shape, axes }, seed, keepDims, special) => {
            const x = make(dtype, shape, seed, special)
            const got = cpu.reduce(op, x, axes, keepDims)
            const want = reference(op, x, axes, keepDims)
            expect(got.shape).toEqual(want.shape)
            same(got.data, want.data, `${op} of ${JSON.stringify(shape)} over ${JSON.stringify(axes)}`)
          }),
          { numRuns: RUNS },
        )
      })
    }
  }

  // Rows long enough to matter (a reduced run of 70, a kept run of 60), merged axes (the two kept axes of the last case
  // are adjacent in storage and in the output) and a gap on every side.
  const big: ReadonlyArray<readonly [Shape, readonly number[]]> = [
    [
      [4, 60, 3, 70],
      [0, 2],
    ],
    [
      [3, 50, 50],
      [0, 2],
    ],
    [
      [2, 3, 4, 70],
      [0, 3],
    ],
    [
      [5, 1, 7, 1, 6],
      [0, 2, 4],
    ],
    [
      [6, 5, 4, 3, 2],
      [1, 3],
    ],
    [
      [2, 3, 4, 5, 6],
      [0, 1, 3],
    ],
  ]
  for (const dtype of ['float64', 'float32', 'int32'] as const) {
    it(`${dtype}: long rows, merged axes and several gaps, every operation`, () => {
      for (const [shape, axes] of big)
        for (const op of ['sum', 'prod', 'max', 'min'] as const)
          for (const special of [false, true]) {
            const x = make(dtype, shape, 3, special)
            same(
              cpu.reduce(op, x, axes, false).data,
              reference(op, x, axes, false).data,
              `${op} of ${JSON.stringify(shape)} over ${JSON.stringify(axes)}`,
            )
          }
    })
  }

  it('an int32 product wraps at every step over every axis set, adjacent or not', () => {
    const x = cpu.wrap(
      'int32',
      [3, 4, 5],
      Int32Array.from({ length: 60 }, (_, i) => 2147483647 - 7 * i),
    )
    for (const axes of [[0], [1], [2], [0, 1], [1, 2], [0, 2], [0, 1, 2]])
      same(cpu.reduce('prod', x, axes, false).data, reference('prod', x, axes, false).data, `int32 prod over ${axes}`)
  })

  it('the input is not changed, and a widened copy is not the result', () => {
    const x = make('float32', [4, 5, 6], 2, false)
    const before = Float32Array.from(x.data as Float32Array)
    const got = cpu.reduce('sum', x, [0, 2], false)
    same(x.data, before, 'input')
    expect(got.data).toBeInstanceOf(Float32Array)
  })
})

describe('a reduction over no axes', () => {
  it('folds every element into the identity (0 + -0 is +0), as the strided reference does', () => {
    for (const dtype of ['float64', 'float32', 'int32'] as const)
      for (const op of ['sum', 'prod', 'max', 'min'] as const) {
        const x = make(dtype, [3, 5], 2, true)
        same(cpu.reduce(op, x, [], false).data, reference(op, x, [], false).data, `${op} in ${dtype} over no axes`)
      }
  })

  it('a float64 result is a fresh array of the output size', () => {
    const x = make('float64', [4, 6], 1, false)
    const got = cpu.reduce('sum', x, [0], true)
    expect(got.data).toBeInstanceOf(Float64Array)
    expect(got.data.length).toBe(6)
    expect(got.data.buffer).not.toBe(x.data.buffer)
  })
})
