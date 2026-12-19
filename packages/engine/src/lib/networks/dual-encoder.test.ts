import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { twoViews } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { sliceAxis, type Tensor, toFlat } from '../tensor/index.ts'
import { dualEncoder } from './dual-encoder.ts'

/** Two views of six shared factors with four private ones each: 500 pairs to train on and 200 held out. */
function views() {
  const knobs = { n: 700, latent: 6, viewA: 20, viewB: 16, noise: 0.5, privateA: 4, privateB: 4 }
  const { data } = generate(twoViews, { knobs, key: key(1) })
  const x = data.x as Tensor
  const y = data.y as Tensor
  return {
    train: { x: sliceAxis(x, 0, 0, 500) as Tensor, y: sliceAxis(y, 0, 0, 500) as Tensor },
    test: { x: sliceAxis(x, 0, 500, 700) as Tensor, y: sliceAxis(y, 0, 500, 700) as Tensor },
  }
}

const series = (channel: unknown): number[] =>
  Array.from(toFlat((channel as { values: Tensor }).values), (v) => Number(v))

describe('dualEncoder', () => {
  const { train, test } = views()

  it.each(['clip', 'sigmoid'])('finds the partner of pairs it never saw: %s', (kind) => {
    const fitted = dualEncoder({ loss: { kind }, steps: 200 }).fit(train, { key: key(1) })
    // Chance is 0.005; canonical correlation analysis, told that six factors are shared, reaches about 0.9.
    expect(fitted.recall(test)).toBeGreaterThan(0.7)
    expect(fitted.recall(test, 10)).toBeGreaterThan(0.97)
  })

  it('shows the pairs drawing together while it trains', () => {
    const run = dualEncoder({ steps: 80 })
      .withObservables({
        fit: {
          'dual/loss': true,
          'dual/scale': true,
          'dual/recallForward': true,
          'dual/recallBackward': true,
          'dual/matched': true,
          'dual/unmatched': true,
        },
      })
      .fit(train, { key: key(1) })
    const seen = run.observed
    const loss = series(seen['dual/loss'])
    expect(loss).toHaveLength(80)
    expect(loss.at(-1)).toBeLessThan(0.3 * (loss[0] as number))
    for (const path of ['dual/recallForward', 'dual/recallBackward'] as const)
      expect(series(seen[path]).at(-1)).toBeGreaterThan(0.6)
    expect(series(seen['dual/matched']).at(-1)).toBeGreaterThan(0.6)
    expect(Math.abs(series(seen['dual/unmatched']).at(-1) as number)).toBeLessThan(0.15)
    expect(series(seen['dual/scale']).every((s) => s > 0 && s <= 100)).toBe(true)
  })

  it('gives unit codes, the cosines of all pairs and the nearest of a gallery', () => {
    const fitted = dualEncoder({ code: 5, steps: 20 }).fit(train, { key: key(2) })
    const cosines = fitted.similarity(sliceAxis(test.x, 0, 0, 3) as Tensor, test.y)
    expect(cosines.shape).toEqual([3, 200])
    expect(Array.from(toFlat(cosines), Number).every((c) => Math.abs(c) <= 1 + 1e-12)).toBe(true)
    const first = fitted.retrieve(test.x, test.y, 3)
    expect(first.shape).toEqual([200, 3])
    const row = Array.from(toFlat(cosines), Number).slice(0, 200)
    expect(Number(toFlat(first)[0])).toBe(row.indexOf(Math.max(...row)))
    expect(fitted.encodeRight(test.y).shape).toEqual([200, 5])
  })

  it('refuses views of different lengths', () => {
    expect(() => dualEncoder().fit({ x: [[1], [2], [3]], y: [[1], [2]] })).toThrow(/right row/)
  })
})
