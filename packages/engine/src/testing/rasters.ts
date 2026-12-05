// Plain references for image tests: the index a position outside an image reads from under each border rule, a picture of values in steps of
// 1/64 (so ties happen and sums are exact in binary), and a direct correlation of an image with a kernel, written as a double loop.

import { key, uniform } from '../lib/random/index.ts'
import { fromStorage, type Tensor, toFlat } from '../lib/tensor/index.ts'

/** The border rules of OpenCV's filters. */
export type Border = 'reflect101' | 'replicate' | 'reflect' | 'constant' | 'wrap'

/** Every border rule. */
export const BORDERS: readonly Border[] = ['reflect101', 'replicate', 'reflect', 'constant', 'wrap']

/** The index a position outside `[0, n)` reads from under a border rule, or -1 for the constant zero. */
export function borderSource(i: number, n: number, border: Border): number {
  if (i >= 0 && i < n) return i
  switch (border) {
    case 'constant':
      return -1
    case 'replicate':
      return Math.min(Math.max(i, 0), n - 1)
    case 'wrap':
      return ((i % n) + n) % n
    case 'reflect': {
      const period = 2 * n
      const m = ((i % period) + period) % period
      return m < n ? m : period - 1 - m
    }
    case 'reflect101': {
      if (n === 1) return 0
      const period = 2 * (n - 1)
      const m = ((i % period) + period) % period
      return m < n ? m : period - m
    }
  }
}

/** A picture in [0, 1] in steps of 1/64, `[h, w]` or `[h, w, c]`. */
export function picture(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 64) / 64),
    [...shape],
    'float64',
  )
}

/** out(y, x) = sum k(i, j) src(y + i - ay, x + j - ax) with the anchor at floor(k / 2), every channel alike, as a flat array. */
export function correlateImage(img: Tensor, kernel: readonly (readonly number[])[], border: Border): number[] {
  const [h, w] = img.shape as [number, number]
  const c = img.shape.length === 3 ? (img.shape[2] as number) : 1
  const data = toFlat(img)
  const kh = kernel.length
  const kw = (kernel[0] as readonly number[]).length
  const ay = Math.floor(kh / 2)
  const ax = Math.floor(kw / 2)
  const out: number[] = []
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let ch = 0; ch < c; ch++) {
        let total = 0
        for (let i = 0; i < kh; i++)
          for (let j = 0; j < kw; j++) {
            const sy = borderSource(y + i - ay, h, border)
            const sx = borderSource(x + j - ax, w, border)
            if (sy >= 0 && sx >= 0)
              total += ((kernel[i] as readonly number[])[j] as number) * (data[(sy * w + sx) * c + ch] as number)
          }
        out.push(total)
      }
  return out
}

/** Every entry of a tensor within an absolute tolerance of a flat array. */
export function closeToFlat(got: Tensor, want: readonly number[], tolerance = 1e-12): string | undefined {
  const g = toFlat(got)
  if (g.length !== want.length) return `length ${g.length}, wanted ${want.length}`
  for (const [i, v] of want.entries()) {
    const d = Math.abs((g[i] as number) - v)
    if (!(d <= tolerance)) return `entry ${i}: ${g[i]}, wanted ${v}`
  }
  return undefined
}
