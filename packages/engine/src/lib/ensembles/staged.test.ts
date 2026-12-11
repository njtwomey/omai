import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { friedman1 } from '../datasets/index.ts'
import { keyFromPath } from '../random/index.ts'
import { tensor, toFlat } from '../tensor/index.ts'
import { stumpTree } from '../trees/index.ts'
import { boostingVerbs, type GradientBoostingParams, rawOf } from './_boosting.ts'
import { gradientBoostingClassifier, gradientBoostingRegressor } from './gradient-boosting.ts'

/** The first rows and targets of a Friedman problem as plain rows. */
function friedman(n: number, seed: number): { x: number[][]; y: number[] } {
  const data = generate(friedman1, { knobs: { n, noise: 1 }, key: keyFromPath(seed, 0) }).data
  const d = data.x.shape[1] ?? 10
  const flat = toFlat(data.x)
  return {
    x: Array.from({ length: n }, (_, i) => Array.from(flat.slice(i * d, (i + 1) * d))),
    y: Array.from(toFlat(data.y)),
  }
}

describe('staged boosting predictions', () => {
  const train = friedman(120, 1)
  const query = friedman(25, 2).x

  it('gives each stage the raw predictions of the model cut at that stage, bit for bit', () => {
    const f = gradientBoostingRegressor({ nEstimators: 12, maxDepth: 2 }).fit(train, { key: keyFromPath(0, 1) })
    const staged = f.stagedDecisionFunction(query)
    expect(staged.length).toBe(12)
    staged.forEach((stage, s) => {
      expect(Array.from(stage)).toEqual(Array.from(rawOf(f.params, query, s + 1).f))
    })
    expect(Array.from(staged.at(-1) ?? [])).toEqual(Array.from(toFlat(f.decisionFunction(query))))
  })

  it('does so for a binary and a multiclass classifier, with predictions and probabilities per stage', () => {
    const binary = { x: train.x, y: train.y.map((v) => (v > 14 ? 1 : 0)) }
    const multi = { x: train.x, y: train.y.map((v) => (v > 18 ? 2 : v > 12 ? 1 : 0)) }
    for (const data of [binary, multi]) {
      const f = gradientBoostingClassifier({ nEstimators: 8, maxDepth: 2 }).fit(data, { key: keyFromPath(0, 2) })
      const classes = f.classes?.length ?? 0
      const raw = f.stagedDecisionFunction(query)
      const labels = f.stagedPredict(query).map((t) => Array.from(toFlat(t)))
      const probabilities = f.stagedPredictProba?.(query) ?? []
      expect(raw.length).toBe(8)
      expect(labels.length).toBe(8)
      expect(probabilities.length).toBe(8)
      raw.forEach((stage, s) => {
        expect(Array.from(stage)).toEqual(Array.from(rawOf(f.params, query, s + 1).f))
        const p = toFlat(probabilities[s] ?? tensor([]))
        // Rows of probabilities add to one, and the label is the class of the largest.
        for (let i = 0; i < query.length; i++) {
          const row = Array.from(p.slice(i * classes, (i + 1) * classes))
          expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
          expect(labels[s]?.[i]).toBe(f.classes?.[row.indexOf(Math.max(...row))])
        }
      })
      expect(labels.at(-1)).toEqual(Array.from(toFlat(f.predict(query))))
      expect(Array.from(toFlat(probabilities.at(-1) ?? tensor([])))).toEqual(
        Array.from(toFlat(f.predictProba?.(query) ?? tensor([]))),
      )
    }
  })

  it('gives the regression prediction per stage, through the exponential for the Poisson loss', () => {
    const counts = { x: train.x, y: train.y.map((v) => Math.max(0, Math.round(v / 4))) }
    const f = gradientBoostingRegressor({ nEstimators: 5, loss: 'poisson' }).fit(counts, { key: keyFromPath(0, 3) })
    const staged = f.stagedPredict(query).map((t) => Array.from(toFlat(t)))
    staged.forEach((stage, s) => {
      expect(stage).toEqual(Array.from(rawOf(f.params, query, s + 1).f, Math.exp))
    })
    expect(staged.at(-1)).toEqual(Array.from(toFlat(f.predict(query))))
  })

  it('takes time linear in the stages: 400 stages cost a few passes over the stages, not 400', () => {
    // 400 one-split trees written out, no fit: the time is the staged pass alone.
    const params: GradientBoostingParams = {
      init: [0],
      stages: Array.from({ length: 400 }, (_, s) => [
        stumpTree({ feature: 0, threshold: (s % 7) / 7, left: -1, right: 1 }),
      ]),
      learningRate: 0.05,
      loss: 'squared_error',
      classes: [],
      nFeatures: 1,
    }
    const verbs = boostingVerbs(params)
    const rows = Array.from({ length: 100 }, (_, i) => [i / 100])
    const time = (run: () => void): number => {
      let best = Number.POSITIVE_INFINITY
      for (let repeat = 0; repeat < 3; repeat++) {
        const start = performance.now()
        run()
        best = Math.min(best, performance.now() - start)
      }
      return best
    }
    const once = time(() => verbs.decisionFunction(rows))
    const staged = time(() => verbs.stagedDecisionFunction(rows))
    // Quadratic would be about 200 times one pass (400 / 2); linear is a small multiple (the copies of the sums).
    expect(staged).toBeLessThan(25 * Math.max(once, 0.05))
    expect(verbs.stagedDecisionFunction(rows).length).toBe(400)
  })
})
