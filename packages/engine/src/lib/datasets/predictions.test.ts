import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { take, toArray, toFlat } from '../tensor/index.ts'
import { miscalibratedPredictions, survivalData } from './predictions.ts'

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

describe('survivalData with late entry', () => {
  const late = generate(survivalData, { knobs: { n: 400, features: 2, entry: 8, censoring: 0.05 }, key: key(2) })
  const column = (j: number): number[] => toFlat(take(late.data.y, j, 1))

  it('keeps n subjects, each seen after its entry, with the entry as a third target', () => {
    expect(late.data.y.shape).toEqual([400, 3])
    expect(late.data.targetNames).toEqual(['time', 'event', 'entry'])
    const time = column(0)
    const entry = column(2)
    expect(time.every((t, i) => t > (entry[i] ?? 0))).toBe(true)
    // the subjects whose event came before their entry were drawn and never seen
    expect(late.truth.extra?.drawn).toBeGreaterThan(400)
  })

  it('censors after entry, and its truth holds every time it was made from', () => {
    const entry = toFlat(late.truth.latents?.entryTimes ?? take(late.data.y, 2, 1))
    const censor = toFlat(late.truth.latents?.censoringTimes ?? take(late.data.y, 0, 1))
    const event = toFlat(late.truth.latents?.eventTimes ?? take(late.data.y, 0, 1))
    expect(censor.every((c, i) => c > (entry[i] ?? 0))).toBe(true)
    const time = column(0)
    const seen = column(1)
    for (const [i, t] of time.entries()) {
      expect(t).toBe(Math.min(event[i] ?? 0, censor[i] ?? 0))
      expect(seen[i]).toBe((event[i] ?? 0) <= (censor[i] ?? 0) ? 1 : 0)
    }
  })

  it('has the baseline cumulative hazard of its Weibull model, and the survival function it implies', () => {
    const extra = late.truth.extra
    expect(extra?.baselineCumulativeHazard?.(4)).toBeCloseTo(0.1 * 4 ** 1.5, 12)
    expect(extra?.survival(4, [0, 0])).toBeCloseTo(Math.exp(-0.1 * 4 ** 1.5), 12)
    expect(extra?.cumulativeHazard(4, [1, 0])).toBeCloseTo(0.1 * 4 ** 1.5 * Math.exp(0.5), 12)
  })

  it('draws the same subjects as before without late entry', () => {
    const plain = generate(survivalData, { knobs: { n: 50 }, key: key(3) })
    expect(plain.data.y.shape).toEqual([50, 2])
    expect(plain.truth.extra?.drawn).toBe(50)
    expect(toFlat(plain.truth.latents?.entryTimes ?? plain.data.y).every((a) => a === 0)).toBe(true)
  })

  it('refuses an entry so late that almost no one is seen', () => {
    expect(() => generate(survivalData, { knobs: { n: 20, scale: 1000, shape: 1, entry: 1000 }, key: key(4) })).toThrow(
      /enter before their event/,
    )
  })
})
