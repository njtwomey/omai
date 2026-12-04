import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { cpu } from '../cpu.ts'
import { allocate, type DType, type Storage } from '../dtype.ts'
import { broadcastShapes, type Shape, sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { broadcastIndex, walkStrided } from './_util.ts'

// The blocked kernels of `structure.ts` (the 4 x 4 register tiles of `matmul`, the closure-free strided copies of `transpose`,
// `slice`, `sliceScatter`, `pad` and `broadcastIndex`) against references written the way the kernels were before: the plain
// i-p-j product with a store per step (a float64 row buffer rounded once for float32, `Math.imul` wrapping at every step for
// int32), and the strided walk with a callback per element. Compared with `Object.is`, so NaN, infinities and signed zeros
// count, over random shapes, dtypes, transpose flags and broadcast batches.

const RUNS = 300
const SPECIAL = [0, -0, 1, -1, 0.5, -2.5, 3, Number.NaN, Infinity, -Infinity, 7, 1e-300, 1e300, 2, 0.1, -0.3]

// Values of mixed magnitude (so an order of summation shows in the last bits), with the special values when `special` is set.
function make(dtype: DType, shape: Shape, seed: number, special: boolean): Tensor {
  const out = allocate(dtype, sizeOf(shape))
  for (let i = 0; i < out.length; i++) {
    const k = (i * 7 + seed * 13 + ((i * i) % 5)) % (SPECIAL.length + 9)
    const v = special ? (SPECIAL[k] ?? ((k * 37) % 11) * 1.37 - 4.5) : (((i * 37 + seed) % 23) - 11) * 0.731 ** (i % 9)
    out[i] =
      dtype === 'bool' ? (k % 3 === 0 ? 0 : 1) : dtype === 'int32' ? Math.round(((i * 7919 + seed) % 4001) * 1e6) : v
  }
  return cpu.wrap(dtype, shape, out)
}

function same(got: ArrayLike<number>, want: ArrayLike<number>, what: string): void {
  expect(got.length).toBe(want.length)
  for (let i = 0; i < want.length; i++)
    if (!Object.is(got[i], want[i])) expect.fail(`${what}: element ${i} is ${got[i]}, the reference gives ${want[i]}`)
}

// The product as the kernel computed it before the tiles: op(A) read at i * sai + p * sap, op(B) at p * sbp + j * sbj.
function referenceProduct(a: Tensor, b: Tensor, transA: boolean, transB: boolean): Tensor {
  const ra = a.shape.length
  const rb = b.shape.length
  const m = (transA ? a.shape[ra - 1] : a.shape[ra - 2]) ?? 1
  const k = (transA ? a.shape[ra - 2] : a.shape[ra - 1]) ?? 1
  const n = (transB ? b.shape[rb - 2] : b.shape[rb - 1]) ?? 1
  const batchA = a.shape.slice(0, -2)
  const batchB = b.shape.slice(0, -2)
  const batch = broadcastShapes(batchA, batchB)
  const ia = broadcastIndex(batch, batchA)
  const ib = broadcastIndex(batch, batchB)
  const out = allocate(a.dtype, sizeOf(batch) * m * n)
  const sai = transA ? 1 : k
  const sap = transA ? m : 1
  const sbp = transB ? 1 : n
  const sbj = transB ? k : 1
  for (let t = 0; t < ia.length; t++) {
    const offA = (ia[t] ?? 0) * m * k
    const offB = (ib[t] ?? 0) * k * n
    const offC = t * m * n
    if (a.dtype === 'float32' || a.dtype === 'int32') {
      const rowSum = new Float64Array(n)
      for (let i = 0; i < m; i++) {
        rowSum.fill(0)
        for (let p = 0; p < k; p++) {
          const aip = a.data[offA + i * sai + p * sap] ?? 0
          for (let j = 0; j < n; j++) {
            const bpj = b.data[offB + p * sbp + j * sbj] ?? 0
            rowSum[j] =
              a.dtype === 'int32' ? ((rowSum[j] ?? 0) + Math.imul(aip, bpj)) | 0 : (rowSum[j] ?? 0) + aip * bpj
          }
        }
        for (let j = 0; j < n; j++) out[offC + i * n + j] = rowSum[j] ?? 0
      }
      continue
    }
    for (let i = 0; i < m; i++)
      for (let p = 0; p < k; p++) {
        const aip = a.data[offA + i * sai + p * sap] ?? 0
        for (let j = 0; j < n; j++)
          out[offC + i * n + j] = (out[offC + i * n + j] ?? 0) + aip * (b.data[offB + p * sbp + j * sbj] ?? 0)
      }
  }
  return cpu.wrap(a.dtype, [...batch, m, n], out)
}

const swap = (s: readonly number[]): number[] => [...s.slice(0, -2), s[s.length - 1] ?? 1, s[s.length - 2] ?? 1]

/** The shapes of op(A) and op(B) of a product: extents across the 4 x 4 block edges, batch axes that broadcast. */
const product = fc
  .record({
    m: fc.oneof(fc.integer({ min: 0, max: 9 }), fc.constantFrom(12, 13, 17)),
    k: fc.oneof(fc.integer({ min: 0, max: 9 }), fc.constantFrom(16, 31)),
    n: fc.oneof(fc.integer({ min: 0, max: 9 }), fc.constantFrom(12, 13, 17)),
    batch: fc.constantFrom<readonly [number[], number[]]>(
      [[], []],
      [[2], []],
      [[], [3]],
      [[2, 1], [3]],
      [
        [1, 2],
        [2, 2],
      ],
    ),
    transA: fc.boolean(),
    transB: fc.boolean(),
  })
  .map(({ m, k, n, batch, transA, transB }) => {
    const sa = [...batch[0], m, k]
    const sb = [...batch[1], k, n]
    return { sa: transA ? swap(sa) : sa, sb: transB ? swap(sb) : sb, transA, transB }
  })

describe('matmul in 4 x 4 blocks against the plain loop', () => {
  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    it(`${dtype}: bit-identical over shapes, transpose flags and broadcast batches`, () => {
      fc.assert(
        fc.property(product, fc.nat(5), fc.boolean(), ({ sa, sb, transA, transB }, seed, special) => {
          const a = make(dtype, sa, seed, special)
          const b = make(dtype, sb, seed + 1, special)
          const got = cpu.matmul(a, b, transA, transB)
          const want = referenceProduct(a, b, transA, transB)
          expect(got.shape).toEqual(want.shape)
          same(
            got.data,
            want.data,
            `${JSON.stringify(sa)}${transA ? '^T' : ''} @ ${JSON.stringify(sb)}${transB ? '^T' : ''}`,
          )
        }),
        { numRuns: RUNS },
      )
    })
  }

  it('float64: every small product (up to four rows, columns and terms), with and without transposed operands', () => {
    // The matrices below one block of four take their own loops: a matrix times a vector, and unit and general strides.
    for (let m = 0; m <= 4; m++)
      for (let k = 0; k <= 4; k++)
        for (let n = 0; n <= 4; n++)
          for (const [transA, transB] of [
            [false, false],
            [true, false],
            [false, true],
            [true, true],
          ] as const)
            for (const special of [false, true]) {
              const sa = transA ? [3, k, m] : [3, m, k]
              const sb = transB ? [1, n, k] : [1, k, n]
              const a = make('float64', sa, m + n, special)
              const b = make('float64', sb, k + 1, special)
              same(
                cpu.matmul(a, b, transA, transB).data,
                referenceProduct(a, b, transA, transB).data,
                `${m} x ${k} x ${n}${transA ? ', A^T' : ''}${transB ? ', B^T' : ''}`,
              )
            }
  })

  it('keeps the sign of a zero sum, an infinity and a NaN to their own entries', () => {
    // Every product is -0: the sum from +0 is +0, in the tiles and at the edges.
    const negZero = cpu.wrap('float64', [5, 3], new Float64Array(15).fill(-0))
    const ones = cpu.wrap('float64', [3, 6], new Float64Array(18).fill(1))
    same(cpu.matmul(negZero, ones).data, new Float64Array(30), '-0 products')
    // One NaN in A spoils its row only; one infinity in B makes its column infinite, except where it meets a 0 of A (0 *
    // Infinity is NaN, not skipped).
    const a = new Float64Array(20).fill(1)
    a[6] = Number.NaN
    a[10] = 0
    const b = new Float64Array(24).fill(2)
    b[13] = Infinity
    const got = cpu.matmul(cpu.wrap('float64', [5, 4], a), cpu.wrap('float64', [4, 6], b))
    const want = referenceProduct(cpu.wrap('float64', [5, 4], a), cpu.wrap('float64', [4, 6], b), false, false)
    same(got.data, want.data, 'NaN and infinity')
    expect(Array.from(got.data).filter(Number.isNaN).length).toBe(6 + 1)
    expect(Array.from(got.data).filter((v) => v === Infinity).length).toBe(3)
  })

  it('wraps int32 sums and keeps bool counts modulo 256, as the stores at every step did', () => {
    const big = cpu.wrap(
      'int32',
      [4, 3],
      Int32Array.from({ length: 12 }, (_, i) => 2147483647 - i),
    )
    const got = cpu.matmul(big, big, true, false)
    same(got.data, referenceProduct(big, big, true, false).data, 'int32 wrap')
    const trues = cpu.wrap('bool', [4, 300], new Uint8Array(1200).fill(1))
    const counts = cpu.matmul(trues, trues, false, true)
    same(counts.data, new Uint8Array(16).fill(300 % 256), 'bool counts')
  })
})

// The copies as they were: a callback per element of the strided walk.
function referenceGather(x: Tensor, shape: Shape, strides: readonly number[], base: number): Storage<DType> {
  const out = allocate(x.dtype, sizeOf(shape))
  walkStrided(
    shape,
    strides,
    (i, offset) => {
      out[i] = x.data[offset] ?? 0
    },
    base,
  )
  return out
}

/** A shape of rank 0 to 4 with extents from 0 to 5, or one with a run long enough to be copied with `set`. */
const shapeArb = fc.oneof(
  fc.array(fc.integer({ min: 0, max: 5 }), { maxLength: 4 }),
  fc.constantFrom([3, 60], [60, 2], [2, 3, 50], [50, 50], [1, 70, 1], [4, 1, 49]),
)

describe('strided copies against the walk with a callback', () => {
  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    it(`transpose in ${dtype}: every permutation of random shapes`, () => {
      fc.assert(
        fc.property(
          shapeArb.chain((shape) =>
            fc.tuple(
              fc.constant(shape),
              fc.shuffledSubarray(
                shape.map((_, a) => a),
                { minLength: shape.length, maxLength: shape.length },
              ),
            ),
          ),
          fc.nat(5),
          ([shape, perm], seed) => {
            const x = make(dtype, shape, seed, true)
            const got = cpu.transpose(x, perm)
            const strides = stridesOf(shape)
            const outShape = perm.map((p) => shape[p] ?? 1)
            expect(got.shape).toEqual(outShape)
            same(
              got.data,
              referenceGather(
                x,
                outShape,
                perm.map((p) => strides[p] ?? 0),
                0,
              ),
              `transpose ${JSON.stringify(shape)} by ${JSON.stringify(perm)}`,
            )
          },
        ),
        { numRuns: RUNS },
      )
    })
  }

  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    it(`transpose of a large matrix in ${dtype}: the tiled copy, ragged edges and a leading axis of 1`, () => {
      // 275,600 elements and over: past the size where a matrix is copied in tiles of 32 x 32, with edges that are not whole tiles.
      for (const shape of [
        [520, 530],
        [530, 520],
        [1, 600, 450],
        [1024, 260],
      ]) {
        const x = make(dtype, shape, 2, true)
        const perm = shape.length === 3 ? [0, 2, 1] : [1, 0]
        const outShape = perm.map((p) => shape[p] ?? 1)
        const strides = stridesOf(shape)
        same(
          cpu.transpose(x, perm).data,
          referenceGather(
            x,
            outShape,
            perm.map((p) => strides[p] ?? 0),
            0,
          ),
          `transpose ${JSON.stringify(shape)}`,
        )
      }
    })
  }

  /** A shape with a slice of it: a start, a stop and a step (negative steps walk backwards) per axis. */
  const sliced = shapeArb
    .filter((shape) => shape.every((n) => n > 0))
    .chain((shape) =>
      fc.tuple(
        fc.constant(shape),
        fc.tuple(
          ...shape.map((n) =>
            fc
              .record({
                a: fc.integer({ min: 0, max: n - 1 }),
                b: fc.integer({ min: 0, max: n }),
                step: fc.constantFrom(1, 1, 2, 3, -1, -2),
              })
              .map(({ a, b, step }) =>
                step > 0
                  ? { start: Math.min(a, b), stop: Math.max(a, b), step }
                  : { start: Math.max(a, b - 1), stop: Math.min(a, b - 1), step },
              ),
          ),
        ),
      ),
    )

  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    it(`slice, sliceScatter and pad in ${dtype}`, () => {
      fc.assert(
        fc.property(sliced, fc.nat(5), fc.nat(3), ([shape, axes], seed, w) => {
          const x = make(dtype, shape, seed, true)
          const starts = axes.map((s) => s.start)
          const stops = axes.map((s) => s.stop)
          const steps = axes.map((s) => s.step)
          const got = cpu.slice(x, starts, stops, steps)
          const strides = stridesOf(shape)
          const base = starts.reduce((acc, s, i) => acc + s * (strides[i] ?? 0), 0)
          const stepped = strides.map((s, i) => s * (steps[i] ?? 1))
          same(
            got.data,
            referenceGather(x, got.shape, stepped, base),
            `slice of ${JSON.stringify(shape)} by ${JSON.stringify(axes)}`,
          )
          // The vjp of the slice: its values added into zeros at the same offsets (a -0 becomes +0).
          const back = cpu.sliceScatter(got, shape, starts, steps)
          const wantBack = allocate(dtype, sizeOf(shape))
          walkStrided(
            got.shape,
            stepped,
            (i, offset) => {
              wantBack[offset] = (wantBack[offset] ?? 0) + (got.data[i] ?? 0)
            },
            base,
          )
          same(back.data, wantBack, `sliceScatter into ${JSON.stringify(shape)}`)
          // A pad of the input by widths from 0 to 3 on each side.
          const widths = shape.map((_, a) => [(w + a) % 4, (w * 3 + a) % 4] as const)
          const padded = cpu.pad(x, widths, 5)
          const pshape = shape.map((n, a) => n + (widths[a]?.[0] ?? 0) + (widths[a]?.[1] ?? 0))
          const pstr = stridesOf(pshape)
          const wantPad = allocate(dtype, sizeOf(pshape)).fill(dtype === 'bool' ? 1 : 5)
          walkStrided(
            shape,
            pstr,
            (i, offset) => {
              wantPad[offset] = x.data[i] ?? 0
            },
            widths.reduce((acc, [before], a) => acc + before * (pstr[a] ?? 0), 0),
          )
          same(padded.data, wantPad, `pad of ${JSON.stringify(shape)} by ${JSON.stringify(widths)}`)
        }),
        { numRuns: RUNS },
      )
    })
  }

  it('broadcastIndex: the source offset of every output element', () => {
    fc.assert(
      fc.property(shapeArb, fc.array(fc.boolean(), { minLength: 4, maxLength: 4 }), fc.nat(4), (shape, ones, drop) => {
        // The input keeps a trailing part of the output's axes, some of them set to 1.
        const inShape = shape.slice(Math.min(drop, shape.length)).map((n, a) => (ones[a] === true ? 1 : n))
        const got = broadcastIndex(shape, inShape)
        const inStrides = stridesOf(inShape)
        const strides = shape.map((_, a) => {
          const ia = a - (shape.length - inShape.length)
          return ia < 0 || (inShape[ia] ?? 1) === 1 ? 0 : (inStrides[ia] ?? 0)
        })
        const want = new Int32Array(sizeOf(shape))
        if (sizeOf(inShape) > 1)
          walkStrided(shape, strides, (i, offset) => {
            want[i] = offset
          })
        same(got, want, `broadcast ${JSON.stringify(inShape)} to ${JSON.stringify(shape)}`)
      }),
      { numRuns: RUNS },
    )
  })
})
