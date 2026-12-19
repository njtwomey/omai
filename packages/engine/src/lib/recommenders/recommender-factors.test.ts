import { describe, expect, it } from 'vitest'
import { blocks, meanRecall, missing } from '../../testing/recommenders.ts'
import { generate } from '../data/index.ts'
import { lowRankRatings } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { arange, toFlat } from '../tensor/index.ts'
import { interactionRows, popularityRecommender } from './recommender.ts'
import { svdppRecommender } from './recommender-factors.ts'

describe('the SVD++ recommender', () => {
  it('predicts ratings from the values of the rows: close on the ones it was fitted to, and better than the mean', () => {
    const { data } = generate(lowRankRatings, {
      knobs: { users: 30, items: 20, rank: 2, density: 0.5, noise: 0.1, discrete: false },
      key: key(2),
    })
    const rows = interactionRows(data)
    const ratings = toFlat(rows.y)
    const mean = ratings.reduce((t, r) => t + r, 0) / ratings.length
    const spread = Math.sqrt(ratings.reduce((t, r) => t + (r - mean) ** 2, 0) / ratings.length)
    const fitted = svdppRecommender({ rank: 4, negatives: 0, useValues: true, epochs: 150, lambda: 0.02 }).fit(rows)
    const users = toFlat(rows.x).filter((_, k) => k % 2 === 0)
    const items = toFlat(rows.x).filter((_, k) => k % 2 === 1)
    const predicted = users.map((user, k) => toFlat(fitted.scoresFor(user))[items[k] ?? 0] ?? 0)
    const error = Math.sqrt(predicted.reduce((t, p, k) => t + (p - (ratings[k] ?? 0)) ** 2, 0) / predicted.length)
    expect(fitted.params.mean).toBeCloseTo(mean, 12)
    expect(error).toBeLessThan(spread / 2)
  })

  it('finds the item of the group that a user is missing, from who took what alone', () => {
    const fitted = svdppRecommender({ rank: 4, epochs: 150, learningRate: 0.03 }).fit(blocks)
    const found = Array.from(toFlat(arange(0, 12))).filter((user) =>
      fitted.recommend(user, 2).items.includes(missing(user)),
    )
    expect(found.length).toBeGreaterThanOrEqual(10)
  })

  it('steps by epochs with its channels, is one fit when stepped and comes back from its parameters', () => {
    const model = svdppRecommender({ rank: 3, epochs: 8 })
    const fitted = model
      .withObservables({ fit: { objective: true, implicitFactors: true, itemBias: true } })
      .fit(blocks)
    const objective = toFlat(fitted.observed.objective.values)
    expect(objective.length).toBeGreaterThanOrEqual(8)
    expect(objective.at(-1)).toBeLessThan(objective[0] ?? 0)
    expect(fitted.observed.implicitFactors.values[0]?.shape).toEqual([12, 3])
    expect(fitted.observed.itemBias.values[0]?.shape).toEqual([12])
    const session = model.session(blocks)
    for (let t = 0; t < 8; t++) session.advance()
    expect(session.fittedAt(8).params).toEqual(fitted.params)
    const revived = model.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(revived.recommend(7, 3)).toEqual(fitted.recommend(7, 3))
    expect(toFlat(revived.scoresFor(7))).toEqual(toFlat(fitted.scoresFor(7)))
  })

  it('offers a user nothing they have, and refuses rows that are not a user and an item', () => {
    const fitted = svdppRecommender({ rank: 2, epochs: 2 }).fit(blocks)
    const own = blocks.x.filter(([user]) => user === 0).map(([, item]) => item)
    expect(fitted.recommend(0, 12).items.some((item) => own.includes(item))).toBe(false)
    expect(() => svdppRecommender().fit({ x: [[0.5, 1]] })).toThrow('not a user and an item index')
  })

  it('beats popularity on average over datasets held out at random', () => {
    const seeds = [11, 12, 13, 14]
    expect(meanRecall(svdppRecommender(), seeds, 80, 50)).toBeGreaterThan(
      meanRecall(popularityRecommender(), seeds, 80, 50),
    )
  })
})
