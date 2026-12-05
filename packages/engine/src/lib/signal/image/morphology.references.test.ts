// Grey-scale morphology against its definition: erosion is the minimum of the array over the footprint's cells, dilation the maximum over the
// reflected footprint, and opening, closing, the gradient and the top-hats are built from them as the textbook says. Each is written out here
// as a loop over the cells with the border read through the rule of the mode. The golden tests hold the library to scipy.ndimage.
import { describe, expect, it } from 'vitest'
import { borderSource } from '../../../testing/rasters.ts'
import { key, uniform } from '../../random/index.ts'
import { fromStorage, type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import * as I from './index.ts'

/** Values in steps of 1/8 from -1/2 to 1/2 (many ties, zeros) in the given shape. */
function noise(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 8) / 8 - 0.5),
    [...shape],
    'float64',
  )
}

type BorderMode = 'reflect' | 'mirror' | 'nearest' | 'wrap' | 'constant'

const MODES: readonly BorderMode[] = ['reflect', 'mirror', 'nearest', 'wrap', 'constant']
const RULE = {
  reflect: 'reflect',
  mirror: 'reflect101',
  nearest: 'replicate',
  wrap: 'wrap',
  constant: 'constant',
} as const
const IMG = noise(1, [15, 18])
const VOL = noise(2, [5, 6, 7])
const VEC = noise(3, [23])
const CROSS = tensor([
  [0, 1, 0],
  [1, 1, 1],
  [0, 1, 0],
])
const DIAGONAL = tensor([
  [1, 0, 0, 1],
  [0, 1, 1, 0],
])

interface Grid {
  readonly data: readonly number[]
  readonly shape: readonly number[]
}
interface Spec {
  /** Footprint cells as coordinates, in the footprint of shape `shape`. */
  readonly cells: readonly (readonly number[])[]
  readonly shape: readonly number[]
}

const coords = (flat: number, shape: readonly number[]): number[] => {
  const out = new Array<number>(shape.length)
  let rem = flat
  for (let d = shape.length - 1; d >= 0; d--) {
    out[d] = rem % (shape[d] as number)
    rem = Math.floor(rem / (shape[d] as number))
  }
  return out
}

/** A box of the given size, or the cells of a footprint where it is non-zero. */
function spec(rank: number, size: number | readonly number[] | undefined, footprint?: Tensor): Spec {
  if (footprint !== undefined) {
    const f = toFlat(footprint)
    return { shape: footprint.shape, cells: f.flatMap((v, i) => (v !== 0 ? [coords(i, footprint.shape)] : [])) }
  }
  const s = size ?? 3
  const shape = typeof s === 'number' ? new Array<number>(rank).fill(s) : [...s]
  const total = shape.reduce((a, b) => a * b, 1)
  return { shape, cells: Array.from({ length: total }, (_, i) => coords(i, shape)) }
}

/**
 * The extreme of the array over the cells: out[p] = reduce over cells j of x[p + j - k // 2 - origin]. Dilation uses the reflected footprint
 * (cell j -> k - 1 - j) and the mirrored origin, one more for an even side.
 */
function morph(x: Grid, s: Spec, mode: BorderMode, cval: number, origin: readonly number[], dilate: boolean): number[] {
  const rank = x.shape.length
  const k = s.shape
  const cells = dilate ? s.cells.map((c) => c.map((v, d) => (k[d] as number) - 1 - v)) : s.cells
  const orig = dilate ? origin.map((o, d) => -o - ((k[d] as number) % 2 === 0 ? 1 : 0)) : origin
  const pick = dilate ? Math.max : Math.min
  return Array.from({ length: x.data.length }, (_, i) => {
    const p = coords(i, x.shape)
    let acc = dilate ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY
    for (const c of cells) {
      let flat = 0
      let outside = false
      for (let d = 0; d < rank; d++) {
        const n = x.shape[d] as number
        const at = borderSource(
          (p[d] as number) + (c[d] as number) - Math.floor((k[d] as number) / 2) - (orig[d] as number),
          n,
          RULE[mode],
        )
        if (at < 0) outside = true
        flat = flat * n + at
      }
      acc = pick(acc, outside ? cval : (x.data[flat] as number))
    }
    return acc
  })
}

const grid = (t: Tensor): Grid => ({ data: toFlat(t), shape: t.shape })
const zeros = (rank: number): number[] => new Array<number>(rank).fill(0)
/** The same numbers, the two zeros alike. */
const plain = (xs: readonly number[]): number[] => xs.map((v) => v + 0)
function expectEqual(got: Tensor, want: readonly number[], label: string): void {
  expect(plain(toFlat(got)), label).toEqual(plain(want))
}

describe('grey morphology is the extreme over the footprint', () => {
  it.each(MODES)('erosion, dilation, opening and closing over every size under %s', (mode) => {
    const x = grid(IMG)
    for (const size of [1, 2, 3, [2, 4], 5] as const) {
      const s = spec(2, size)
      const options = { size, mode, cval: 0.375 }
      const eroded = morph(x, s, mode, 0.375, [0, 0], false)
      const dilated = morph(x, s, mode, 0.375, [0, 0], true)
      expectEqual(I.greyErosion(IMG, options), eroded, `erosion/${size}`)
      expectEqual(I.greyDilation(IMG, options), dilated, `dilation/${size}`)
      const g = (v: readonly number[]): Grid => ({ data: v, shape: x.shape })
      expectEqual(I.greyOpening(IMG, options), morph(g(eroded), s, mode, 0.375, [0, 0], true), `opening/${size}`)
      expectEqual(I.greyClosing(IMG, options), morph(g(dilated), s, mode, 0.375, [0, 0], false), `closing/${size}`)
    }
    const s3 = spec(2, 3)
    const e3 = morph(x, s3, mode, 0, [0, 0], false)
    const d3 = morph(x, s3, mode, 0, [0, 0], true)
    expectEqual(
      I.morphologicalGradient(IMG, { size: 3, mode }),
      d3.map((v, i) => v - (e3[i] as number)),
      'gradient',
    )
    const s4 = spec(2, 4)
    const opened = morph({ data: morph(x, s4, mode, 0, [0, 0], false), shape: x.shape }, s4, mode, 0, [0, 0], true)
    const closed = morph({ data: morph(x, s4, mode, 0, [0, 0], true), shape: x.shape }, s4, mode, 0, [0, 0], false)
    expectEqual(
      I.whiteTophat(IMG, { size: 4, mode }),
      x.data.map((v, i) => v - (opened[i] as number)),
      'white tophat',
    )
    expectEqual(
      I.blackTophat(IMG, { size: 4, mode }),
      closed.map((v, i) => v - (x.data[i] as number)),
      'black tophat',
    )
  })

  it.each(MODES)('footprints, origins, vectors and volumes under %s', (mode) => {
    for (const fp of [CROSS, DIAGONAL]) {
      const s = spec(2, undefined, fp)
      expectEqual(
        I.greyErosion(IMG, { footprint: fp, mode }),
        morph(grid(IMG), s, mode, 0, [0, 0], false),
        'footprint erosion',
      )
      expectEqual(
        I.greyDilation(IMG, { footprint: fp, mode }),
        morph(grid(IMG), s, mode, 0, [0, 0], true),
        'footprint dilation',
      )
    }
    expectEqual(
      I.greyErosion(IMG, { size: 4, origin: [1, -1], mode }),
      morph(grid(IMG), spec(2, 4), mode, 0, [1, -1], false),
      'origin erosion',
    )
    expectEqual(
      I.greyDilation(IMG, { size: 3, origin: -1, mode }),
      morph(grid(IMG), spec(2, 3), mode, 0, [-1, -1], true),
      'origin dilation',
    )
    expectEqual(I.greyErosion(VEC, { size: 4, mode }), morph(grid(VEC), spec(1, 4), mode, 0, [0], false), 'vec erosion')
    expectEqual(
      I.greyDilation(VEC, { size: 5, mode }),
      morph(grid(VEC), spec(1, 5), mode, 0, [0], true),
      'vec dilation',
    )
    expectEqual(
      I.greyDilation(VOL, { size: [3, 3, 1], mode }),
      morph(grid(VOL), spec(3, [3, 3, 1]), mode, 0, zeros(3), true),
      'vol dilation',
    )
    expectEqual(
      I.greyErosion(VOL, { size: 2, mode }),
      morph(grid(VOL), spec(3, 2), mode, 0, zeros(3), false),
      'vol erosion',
    )
  })

  it('erosion lies below the image and dilation above it, opening is idempotent, and opening <= image <= closing', () => {
    const lo = toFlat(I.greyErosion(IMG, { size: 3, mode: 'nearest' }))
    const hi = toFlat(I.greyDilation(IMG, { size: 3, mode: 'nearest' }))
    const open = I.greyOpening(IMG, { size: 3, mode: 'nearest' })
    const close = I.greyClosing(IMG, { size: 3, mode: 'nearest' })
    const x = toFlat(IMG)
    const o = toFlat(open)
    const c = toFlat(close)
    for (const [i, v] of x.entries()) {
      expect(lo[i] as number).toBeLessThanOrEqual(v)
      expect(hi[i] as number).toBeGreaterThanOrEqual(v)
      expect(o[i] as number).toBeLessThanOrEqual(v)
      expect(c[i] as number).toBeGreaterThanOrEqual(v)
    }
    expect(toFlat(I.greyOpening(open, { size: 3, mode: 'nearest' }))).toEqual(o)
    expect(toFlat(I.greyClosing(close, { size: 3, mode: 'nearest' }))).toEqual(c)
  })

  it('NaN, infinities and the two zeros', () => {
    const special = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) =>
        i % 29 === 7
          ? Number.NaN
          : i % 37 === 3
            ? Number.POSITIVE_INFINITY
            : i % 41 === 5
              ? Number.NEGATIVE_INFINITY
              : v,
      ),
      [15, 18],
      'float64',
    )
    const mixed = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) => (i % 3 === 0 ? -0 : i % 3 === 1 ? 0 : v * 0)),
      [15, 18],
      'float64',
    )
    for (const x of [special, mixed]) {
      const g = grid(x)
      expectEqual(I.greyErosion(x, { size: 3 }), morph(g, spec(2, 3), 'reflect', 0, [0, 0], false), 'erosion')
      expectEqual(
        I.greyDilation(x, { size: [3, 2], mode: 'wrap' }),
        morph(g, spec(2, [3, 2]), 'wrap', 0, [0, 0], true),
        'dilation',
      )
      const eroded = morph(g, spec(2, 3), 'nearest', 0, [0, 0], false)
      expectEqual(
        I.greyOpening(x, { size: 3, mode: 'nearest' }),
        morph({ data: eroded, shape: g.shape }, spec(2, 3), 'nearest', 0, [0, 0], true),
        'opening',
      )
    }
  })

  it('integer, single-precision, empty and one-element inputs', () => {
    const ints = tensor(
      [
        [1, 2, 3, 4],
        [5, 6, 7, 9],
      ],
      { dtype: 'int32' },
    )
    expectEqual(I.greyDilation(ints, { size: 3 }), morph(grid(ints), spec(2, 3), 'reflect', 0, [0, 0], true), 'int')
    const f32 = tensor(toFlat(IMG), { dtype: 'float32' })
    expectEqual(I.greyErosion(f32, { size: 3 }), morph(grid(f32), spec(2, 3), 'reflect', 0, [0, 0], false), 'f32')
    expect(I.greyErosion(tensor([[], []]), { size: 3 }).shape).toEqual([2, 0])
    expect(toFlat(I.greyDilation(tensor([[3]]), { size: 5, mode: 'reflect' }))).toEqual([3])
    expect(toFlat(I.greyErosion(tensor([[3]]), { size: 5, mode: 'mirror' }))).toEqual([3])
  })

  it('the known answers of the documentation', () => {
    expect(toFlat(I.greyErosion([3, 1, 4, 1, 5], { size: 3 }))).toEqual([1, 1, 1, 1, 1])
    expect(toFlat(I.greyDilation([3, 1, 4, 1, 5], { size: 3 }))).toEqual([3, 4, 4, 5, 5])
    expect(toFlat(I.greyOpening([1, 1, 9, 1, 1], { size: 3 }))).toEqual([1, 1, 1, 1, 1])
    expect(toFlat(I.whiteTophat([1, 1, 9, 1, 1], { size: 3 }))).toEqual([0, 0, 8, 0, 0])
    expect(toFlat(I.blackTophat([5, 5, 0, 5, 5], { size: 3 }))).toEqual([0, 0, 5, 0, 0])
  })
})
