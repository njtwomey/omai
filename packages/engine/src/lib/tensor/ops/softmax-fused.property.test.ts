import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { jvp } from '../../autodiff/index.ts'
import { cpu } from '../cpu.ts'
import { allocate } from '../dtype.ts'
import { type Shape, sizeOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import type { Value } from '../traced.ts'
import { div, sub } from './arithmetic.ts'
import { isfinite, where } from './compare.ts'
import { exp } from './math.ts'
import { max, softmax, sum } from './reduce.ts'

// The fused `softmax` kernel of the CPU backend (tensor review TB-13: a maximum pass, an exp pass that stores and sums, a
// division pass) against the composition of operations that `softmax` builds for traced values: `max`, `where(isfinite)`,
// `sub`, `exp`, `sum`, `div`. Bit for bit (`Object.is`), over random shapes and axes and rows of special values (all
// `-Infinity`, a `+Infinity`, a NaN, huge and tiny magnitudes), float64 where the kernel applies and float32 where it hands back.

const RUNS = 300
const SPECIAL = [0, -0, 1, -1, 0.5, -2.5, 3, Number.NaN, Infinity, -Infinity, 700, -800, 1e-300, 1e300, 2]

function make(dtype: 'float64' | 'float32', shape: Shape, seed: number, special: boolean): Tensor {
  const out = allocate(dtype, sizeOf(shape))
  for (let i = 0; i < out.length; i++) {
    const k = (i * 7 + seed * 13 + ((i * i) % 5)) % (SPECIAL.length + 8)
    out[i] = special ? (SPECIAL[k] ?? ((k * 37) % 11) - 4.5) : ((k * 37) % 11) - 4.5 + (i % 3) * 0.1
  }
  return cpu.wrap(dtype, shape, out)
}

/** `softmax` as the composition, whatever the backend offers. */
function composed(x: Tensor, axis: number): Tensor {
  const m = max(x, axis, true)
  const e = exp(sub(x, where(isfinite(m), m, 0)))
  return div(e, sum(e, axis, true)) as Tensor
}

function same(got: ArrayLike<number>, want: ArrayLike<number>, what: string): void {
  expect(got.length).toBe(want.length)
  for (let i = 0; i < want.length; i++)
    if (!Object.is(got[i], want[i])) expect.fail(`${what}: element ${i} is ${got[i]}, the composition gives ${want[i]}`)
}

const lanes = fc
  .array(fc.constantFrom(1, 2, 3, 4, 5, 9), { minLength: 1, maxLength: 4 })
  .chain((shape) => fc.nat(shape.length - 1).map((axis) => ({ shape, axis })))

describe('fused softmax against the composition of operations', () => {
  for (const dtype of ['float64', 'float32'] as const) {
    it(`${dtype}: bit-identical over random shapes and axes`, () => {
      fc.assert(
        fc.property(lanes, fc.nat(5), fc.boolean(), ({ shape, axis }, seed, special) => {
          const x = make(dtype, shape, seed, special)
          const got = softmax(x, axis) as Tensor
          const want = composed(x, axis)
          expect(got.shape).toEqual(want.shape)
          same(got.data, want.data, `${dtype} ${JSON.stringify(shape)} along ${axis}`)
        }),
        { numRuns: RUNS },
      )
    })
  }

  it('lanes longer than a block of the pairwise sum (8, 128 and the halving above it) are bit-identical too', () => {
    for (const n of [7, 8, 9, 100, 127, 128, 129, 200, 257, 1000, 3000]) {
      for (const special of [false, true]) {
        const rowsOf = make('float64', [3, n], n, special)
        same((softmax(rowsOf, 1) as Tensor).data, composed(rowsOf, 1).data, `rows of ${n}, special ${special}`)
        const columns = make('float64', [n, 3], n + 1, special)
        same((softmax(columns, 0) as Tensor).data, composed(columns, 0).data, `columns of ${n}, special ${special}`)
      }
    }
  })

  it('the traced path (under jvp) gives the same values as the kernel', () => {
    const x = make('float64', [4, 3, 5], 2, true)
    for (const axis of [0, 1, 2]) {
      const traced = jvp((v: Value) => softmax(v, axis), x, x).out as Tensor
      same((softmax(x, axis) as Tensor).data, traced.data, `along ${axis}`)
    }
  })

  it('the kernel is taken for float64 and declines float32 and an empty axis', () => {
    expect(cpu.softmax?.(make('float64', [3, 4], 1, false), 1)).toBeDefined()
    expect(cpu.softmax?.(make('float32', [3, 4], 1, false), 1)).toBeUndefined()
    expect(cpu.softmax?.(make('float64', [3, 0], 1, false), 1)).toBeUndefined()
    expect((softmax(make('float64', [3, 0], 1, false), 1) as Tensor).shape).toEqual([3, 0])
  })
})
