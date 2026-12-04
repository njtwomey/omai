// The image quality metrics, pinned bit for bit: they combined their window statistics through Float64Array.from with a closure and are
// now plain loops. The pins were taken from the code before the change; each is the hash of a group of results, and a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { type TensorLike, tensor, toFlat } from '../tensor/index.ts'
import * as M from './index.ts'

const PINS: Record<string, string> = {
  quality: 'fce76fc0f35d57c4',
}

const unset: string[] = []

/** Compare the hash of a group of results with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pins(name: string, group: (add: (label: string, value: number) => void) => void): void {
  const parts: string[] = []
  group((label, value) => parts.push(`${label} ${Object.is(value, -0) ? '-0' : value}`))
  const actual = hashOf(parts.join('\n'))
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, `${name}\n${parts.join('\n')}`).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** An image in [0, 1] as nested rows, `[h, w]` or `[h, w, c]`. */
function picture(seed: number, h: number, w: number, c?: number): number[][] | number[][][] {
  const u = toFlat(uniform(key(seed), [h, w, c ?? 1]))
  const at = (i: number, j: number, k: number): number => Math.round((u[(i * w + j) * (c ?? 1) + k] ?? 0) * 255) / 255
  return Array.from({ length: h }, (_, i) =>
    Array.from({ length: w }, (_, j) =>
      c === undefined ? at(i, j, 0) : Array.from({ length: c }, (_, k) => at(i, j, k)),
    ),
  ) as number[][] | number[][][]
}

/** A degraded copy: the picture plus a little of another. */
function degraded(a: TensorLike, seed: number, h: number, w: number, c?: number): TensorLike {
  const b = toFlat(uniform(key(seed), [h * w * (c ?? 1)]))
  const flat = toFlat(tensor(a as never))
  const shape = c === undefined ? [h, w] : [h, w, c]
  const mixed = flat.map((v, i) => Math.min(1, Math.max(0, v + 0.1 * ((b[i] ?? 0) - 0.5))))
  const rows = (offset: number, n: number, m: number, k?: number): unknown =>
    Array.from({ length: n }, (_, i) =>
      Array.from({ length: m }, (_, j) =>
        k === undefined
          ? (mixed[offset + i * m + j] ?? 0)
          : Array.from({ length: k }, (_, q) => mixed[(i * m + j) * k + q] ?? 0),
      ),
    )
  return (
    c === undefined
      ? rows(0, shape[0] as number, shape[1] as number)
      : rows(0, shape[0] as number, shape[1] as number, c)
  ) as TensorLike
}

describe('the image quality metrics keep their bits', () => {
  const grey = picture(1, 40, 44) as number[][]
  const noisy = degraded(grey, 2, 40, 44)
  const rgb = picture(3, 24, 26, 3) as number[][][]
  const noisyRgb = degraded(rgb, 4, 24, 26, 3)

  it('errors, similarity and fidelity of grey and colour images', () => {
    pins('quality', (add) => {
      for (const [name, a, b] of [
        ['grey', grey, noisy],
        ['rgb', rgb, noisyRgb],
      ] as const) {
        add(`${name}/mse`, Number(M.imageMeanSquaredError(a, b).estimate.value))
        add(`${name}/psnr`, Number(M.peakSignalNoiseRatio(a, b).estimate.value))
        add(`${name}/ssim`, Number(M.structuralSimilarity(a, b).estimate.value))
        add(
          `${name}/ssim-gaussian`,
          Number(M.structuralSimilarity(a, b, { gaussianWeights: true, winSize: 11 }).estimate.value),
        )
        add(`${name}/uiqi`, Number(M.universalImageQualityIndex(a, b).estimate.value))
        add(`${name}/sam`, Number(M.spectralAngleMapper(a, b).estimate.value))
        add(`${name}/ergas`, Number(M.ergas(a, b).estimate.value))
        add(`${name}/rase`, Number(M.relativeAverageSpectralError(a, b).estimate.value))
      }
      const big = picture(5, 70, 72) as number[][]
      const bigNoisy = degraded(big, 6, 70, 72)
      add('msssim', Number(M.multiScaleSsim(big, bigNoisy).estimate.value))
      add('vif', Number(M.visualInformationFidelity(big, bigNoisy).estimate.value))
    })
  })
})
