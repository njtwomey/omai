import { describe, expect, it } from 'vitest'
import { blocks, meanRecall, missing } from '../../testing/recommenders.ts'
import { generate, interactions } from '../data/index.ts'
import { implicitFeedback } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  evaluateRecommenders,
  implicitAlsRecommender,
  interactionRows,
  itemKnnRecommender,
  leaveLastOut,
  popularityRecommender,
  userKnnRecommender,
} from './recommender.ts'

describe('recommenders', () => {
  it('offer the items a user does not have, popularity by their counts', () => {
    const fitted = popularityRecommender().fit({
      x: [
        [0, 2],
        [1, 2],
        [2, 2],
        [1, 1],
        [2, 1],
        [2, 0],
      ],
    })
    expect(fitted.params.counts).toEqual([1, 2, 3])
    expect(fitted.recommend(0, 2)).toEqual({ items: [1, 0], scores: [2, 1] })
    // Only what is left: the user has two of the three items.
    expect(fitted.recommend(1, 5).items).toEqual([0])
    expect(toFlat(fitted.scoresFor(0))).toEqual([1, 2, 3])
    expect(() => fitted.recommend(7)).toThrow('user 7 is not one of the 3 users')
    expect(() => popularityRecommender().fit({ x: [[0.5, 1]] })).toThrow('not a user and an item index')
    expect(() => popularityRecommender().fit({ x: [1, 2] })).toThrow('rows of [user, item]')
  })

  it('score a neighbour by the cosine of the users two items share, shrunk when they are few', () => {
    // Items 0 and 1 share two of the three users of item 0 and both of item 1.
    const x = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
      [2, 0],
    ]
    const plain = itemKnnRecommender({ shrinkage: 0 }).fit({ x })
    expect(toFlat(plain.scoresFor(2))[1]).toBeCloseTo(2 / Math.sqrt(3 * 2), 12)
    const shrunk = itemKnnRecommender({ shrinkage: 2 }).fit({ x })
    expect(toFlat(shrunk.scoresFor(2))[1]).toBeCloseTo((2 / Math.sqrt(3 * 2)) * 0.5, 12)
  })

  it('score a neighbour user by the cosine of their items, and offer what the neighbours took', () => {
    // Users 0 and 1 took items 0 and 1, user 2 took items 0 and 2: the cosines are 1 and 1/2.
    const x = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
      [2, 0],
      [2, 2],
    ]
    const nearest = userKnnRecommender({ neighbours: 1, shrinkage: 0 }).fit({ x })
    // The two neighbours of user 2 tie, and the lower index wins.
    expect(nearest.params.indices).toEqual([1, 0, 0])
    expect(nearest.params.similarities).toEqual([1, 1, 0.5])
    expect(Array.from(toFlat(nearest.scoresFor(2)))).toEqual([0.5, 0.5, 0])
    expect(nearest.recommend(2, 5)).toEqual({ items: [1], scores: [0.5] })
    // Two items shared out of two: the shrinkage factor is 2 / (2 + 2).
    const shrunk = userKnnRecommender({ neighbours: 2, shrinkage: 2 }).fit({ x })
    expect(shrunk.params.similarities[0]).toBeCloseTo(0.5, 12)
    expect(() => userKnnRecommender({ neighbours: 0 }).fit({ x })).toThrow()
  })

  it('by neighbours and by factors find the item of the group that a user is missing', () => {
    for (const recommender of [
      itemKnnRecommender(),
      userKnnRecommender({ neighbours: 5 }),
      implicitAlsRecommender({ rank: 2, lambda: 0.1 }),
    ]) {
      const fitted = recommender.fit(blocks)
      for (let user = 0; user < 12; user++) expect(fitted.recommend(user, 1).items).toEqual([missing(user)])
    }
  })

  it('come back from their parameters alone', () => {
    for (const recommender of [
      popularityRecommender(),
      itemKnnRecommender(),
      userKnnRecommender(),
      implicitAlsRecommender({ rank: 2 }),
    ]) {
      const fitted = recommender.fit(blocks)
      const revived = recommender.revive(JSON.parse(JSON.stringify(fitted.params)))
      expect(revived.recommend(3, 4)).toEqual(fitted.recommend(3, 4))
    }
  })

  it('step through the half sweeps of ALS, the objective never rising', () => {
    const model = implicitAlsRecommender({ rank: 2, sweeps: 3 })
    const fitted = model.withObservables({ fit: { objective: true, userFactors: true } }).fit(blocks)
    const objective = toFlat(fitted.observed.objective.values)
    expect(objective.length).toBeGreaterThanOrEqual(6)
    for (let t = 1; t < objective.length; t++) expect(objective[t]).toBeLessThanOrEqual((objective[t - 1] ?? 0) + 1e-9)
    expect(fitted.observed.userFactors.values).toHaveLength(objective.length)
    expect(fitted.observed.userFactors.values[0]?.shape).toEqual([12, 2])
    // The session is the same fit, a half sweep at a time.
    const session = model.session(blocks)
    for (let t = 0; t < 6; t++) session.advance()
    expect(session.fittedAt(6).params).toEqual(fitted.params)
  })

  it('hold out the last interaction of each user in time', () => {
    const log = interactions({
      users: [0, 1, 0, 0, 2, 1],
      items: [0, 1, 2, 3, 4, 5],
      values: [1, 1, 1, 1, 1, 1],
      times: [9, 1, 4, 9, 2, 1],
    })
    const { train, test } = leaveLastOut(log)
    // User 0 has two rows at time 9, the later one is held; user 1 the later of a tie; user 2 has only one.
    expect(toFlat(test.users)).toEqual([0, 1])
    expect(toFlat(test.items)).toEqual([3, 5])
    expect(toFlat(train.items)).toEqual([0, 1, 2, 4])
    expect(train.nItems).toBe(6)
    expect(interactionRows(train).x.shape).toEqual([4, 2])
  })

  it('beat popularity by the neighbours of users, held out at random, on average over datasets', () => {
    const seeds = [11, 12, 13, 14]
    expect(meanRecall(userKnnRecommender(), seeds, 80, 50)).toBeGreaterThan(
      meanRecall(popularityRecommender(), seeds, 80, 50),
    )
  })

  it('beat popularity on data made from factors', () => {
    const { data } = generate(implicitFeedback, { knobs: { users: 150, items: 80, rank: 3 }, key: key(1) })
    const report = evaluateRecommenders(
      { popular: popularityRecommender(), neighbours: itemKnnRecommender(), als: implicitAlsRecommender() },
      data,
    )
    const [popular, , als] = report.scores
    expect(report.users).toBeGreaterThan(140)
    expect(als?.recall).toBeGreaterThan((popular?.recall ?? 1) * 1.2)
    // What one popularity list shows is a small part of the catalogue; personal lists show more of it.
    expect(als?.coverage).toBeGreaterThan(popular?.coverage ?? 1)
    expect(() => evaluateRecommenders({}, interactions({ users: [0], items: [0], values: [1] }))).toThrow('two')
  })
})
