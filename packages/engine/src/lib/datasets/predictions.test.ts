import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { miscalibratedPredictions } from './predictions.ts'

const rows = (x: Parameters<typeof toArray>[0]): number[][] => toArray(x) as number[][]
const softmaxRow = (z: readonly number[]): number[] => {
  const top = Math.max(...z)
  const e = z.map((v) => Math.exp(v - top))
  const total = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / total)
}

describe('miscalibratedPredictions as logits', () => {
  const both = (
    distortion: string,
    strength = 2,
  ): { p: number[][]; z: number[][]; truth: ReturnType<typeof generate>['truth'] } => {
    const base = { n: 200, classes: 4, distortion, strength }
    const p = generate(miscalibratedPredictions, { knobs: { ...base, output: 'probabilities' }, key: key(1) })
    const z = generate(miscalibratedPredictions, { knobs: { ...base, output: 'logits' }, key: key(1) })
    return { p: rows(p.data.x), z: rows(z.data.x), truth: z.truth }
  }

  it('gives logits whose softmax is the reported probabilities, centred to sum to zero', () => {
    for (const distortion of ['calibrated', 'overconfident', 'underconfident', 'shifted']) {
      const { p, z } = both(distortion)
      for (const [i, row] of z.entries()) {
        expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 10)
        for (const [c, v] of softmaxRow(row).entries())
          expect(v, `${distortion} ${i}`).toBeCloseTo((p[i] as number[])[c] as number, 10)
      }
    }
  })

  it('has a temperature that, dividing the logits, recovers the true probabilities', () => {
    for (const [distortion, strength] of [
      ['overconfident', 2.5],
      ['underconfident', 3],
      ['calibrated', 1],
    ] as const) {
      const { z, truth } = both(distortion, strength)
      const temperature = (truth.extra as { temperature: number }).temperature
      const trueP = rows((truth.latents ?? {})['trueProbabilities'] as never)
      for (const [i, row] of z.entries()) {
        const back = softmaxRow(row.map((v) => v / temperature))
        for (const [c, v] of back.entries())
          expect(v, `${distortion} ${i}`).toBeCloseTo((trueP[i] as number[])[c] as number, 8)
      }
    }
    expect((both('shifted').truth.extra as { temperature?: number }).temperature).toBeUndefined()
  })

  it('keeps the probabilities as the default output, summing to one', () => {
    const g = generate(miscalibratedPredictions, { knobs: { n: 50, classes: 3 }, key: key(2) })
    expect(g.data.featureNames).toEqual(['p0', 'p1', 'p2'])
    for (const row of rows(g.data.x)) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    const logits = generate(miscalibratedPredictions, { knobs: { n: 5, classes: 3, output: 'logits' }, key: key(2) })
    expect(logits.data.featureNames).toEqual(['z0', 'z1', 'z2'])
    expect(toFlat(logits.data.y)).toHaveLength(5)
  })
})
