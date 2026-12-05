// The point-wise image passes of the vision folder (pyramids, thresholds, histograms, colour balance, background models, SIFT), pinned bit for bit:
// they mapped typed arrays through Float64Array.from with a closure, and are now plain loops. The pins were taken from the code before the
// change; each is the hash of a group of results, and a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat, type Value } from '../tensor/index.ts'
import * as V from './index.ts'

const PINS: Record<string, string> = {
  pyramids: 'b51df61da3ac0aef',
  // Retaken: Sauvola's window of nine values takes its means by a running sum (`uniformFilter1d`), which moves them in the last bits (by 3e-16 at
  // most here); the other thresholds of the group are unchanged. The pin taken before was '3f8850d4e93b1468'.
  thresholds: 'e8a3815f259da705',
  histograms: '1de1978a9a607110',
  colour: '5bf9255142bc75d7',
  background: '9390114066ca3ab0',
  sift: 'c0f22ade91b266e2',
}

const unset: string[] = []

/** Compare the hash of a group of results with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pins(name: string, group: (add: (label: string, ...xs: Value[]) => void) => void): void {
  const parts: string[] = []
  group((label, ...xs) => parts.push(`${label} ${bitsPin(xs)}`))
  const actual = hashOf(parts.join('\n'))
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, `${name}\n${parts.join('\n')}`).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** A picture in [0, 1] in steps of 1/64, `[h, w]` or `[h, w, c]`. */
function picture(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 64) / 64),
    [...shape],
    'float64',
  )
}

describe('the point-wise passes keep their bits', () => {
  const grey = picture(1, [26, 31])
  const rgb = picture(2, [14, 17, 3])
  const other = picture(3, [26, 31])

  it('pyramids and blending', () => {
    pins('pyramids', (add) => {
      add('down', V.pyrDown(grey), V.pyrDown(rgb), V.pyrDown(grey, { border: 'replicate' }))
      add('up', V.pyrUp(grey), V.pyrUp(rgb, [29, 33]))
      add('laplacian', ...V.laplacianPyramid(grey, 3))
      add('reconstruct', V.reconstructLaplacian(V.laplacianPyramid(rgb, 2)))
      add(
        'blend',
        V.pyramidBlend(grey, other, picture(4, [26, 31]), 3),
        V.pyramidBlend(rgb, picture(5, [14, 17, 3]), picture(6, [14, 17]), 2),
      )
    })
  })

  it('thresholds', () => {
    pins('thresholds', (add) => {
      for (const type of ['binary', 'binary-inv', 'trunc', 'tozero', 'tozero-inv'] as const)
        add(type, V.threshold(grey, 0.4, { type, maxValue: 0.9 }).image)
      add('otsu', V.threshold(grey, 'otsu').image)
      add(
        'adaptive',
        V.adaptiveThreshold(grey, { blockSize: 5, C: 0.02 }),
        V.adaptiveThreshold(grey, { method: 'gaussian', type: 'binary-inv', blockSize: 7 }),
      )
      add(
        'niblack',
        V.thresholdNiblack(grey, { windowSize: 7 }),
        V.thresholdSauvola(grey, { windowSize: 9, k: 0.3, r: 0.5 }),
      )
    })
  })

  it('histograms and intensity rescaling', () => {
    pins('histograms', (add) => {
      add(
        'equalize',
        V.equalizeHist(grey),
        V.equalizeHist(fromStorage(new Float64Array(12).fill(0.5), [3, 4], 'float64')),
      )
      add('rescale', V.rescaleIntensity(grey), V.rescaleIntensity(grey, { inRange: [0.2, 0.8], outRange: [-1, 3] }))
      add(
        'normalize',
        V.normalize(grey),
        V.normalize(grey, { normType: 'l1', alpha: 2 }),
        V.normalize(grey, { normType: 'minmax', alpha: 5, beta: 9 }),
        V.normalize(grey, { normType: 'inf' }),
      )
      add('stretch', V.contrastStretch(grey, { low: 10, high: 90 }))
      add('match', V.matchHistograms(grey, other), V.matchHistograms(rgb, picture(7, [9, 11, 3])))
      add('clahe', V.clahe(grey, { tileGridSize: [2, 3] }))
    })
  })

  it('colour balance', () => {
    pins('colour', (add) => {
      add('srgb', V.srgbToLinear(rgb), V.linearToSrgb(rgb))
      add('gamma', V.adjustGamma(rgb, 2.2, 0.9))
      add('white-balance', V.whiteBalance(rgb), V.whiteBalance(rgb, { method: 'grey-world' }))
      add('split-merge', V.mergeChannels(V.splitChannels(rgb)), ...V.splitChannels(rgb))
    })
  })

  it('background models', () => {
    const frames = Array.from({ length: 6 }, (_, i) => picture(10 + (i % 2), [9, 11]))
    pins('background', (add) => {
      add('accumulate', V.accumulateWeighted(grey, other, 0.3))
      add('running', ...V.subtractBackground(frames, { method: 'running-average', alpha: 0.2, threshold: 0.2 }))
      add('mixture', ...V.subtractBackground(frames, { components: 2 }))
    })
  })

  it('SIFT keypoints', () => {
    const scene = picture(20, [48, 52])
    const keypoints = V.detectSift(scene, { contrastThreshold: 0.01 })
    pins('sift', (add) => {
      add('count', fromStorage(Float64Array.from([keypoints.length]), [1], 'float64'))
      add(
        'keypoints',
        fromStorage(
          Float64Array.from(keypoints.flatMap((k) => [k.x, k.y, k.size, k.angle, k.response, k.octave])),
          [keypoints.length * 6],
          'float64',
        ),
      )
    })
  })
})
