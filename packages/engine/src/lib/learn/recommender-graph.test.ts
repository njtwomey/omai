import { describe, expect, it } from 'vitest'
import { blocks, meanRecall, missing } from '../../testing/recommenders.ts'
import { valueAndGrad } from '../autodiff/index.ts'
import { arange, asTensor, item, reshape, type Tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { popularityRecommender } from './recommender.ts'
import { lightGcnLoss, lightGcnPropagate, lightGcnRecommender } from './recommender-graph.ts'

/** Two users and two items: user 0 took both items, user 1 took item 1 (degrees 2, 1, 1 and 2). */
const small = { users: 2, items: 2, rows: [0, 0, 1], cols: [0, 1, 1] }

describe('LightGCN propagation', () => {
  it('weighs each edge by one over the root of the two degrees and keeps layer 0 as given', () => {
    const out = toArray(lightGcnPropagate([[1], [2], [3], [4]], small, 2)) as number[][][]
    expect(out).toHaveLength(3)
    expect(out[0]).toEqual([[1], [2], [3], [4]])
    // Weights: (u0, i0) 1/sqrt(2), (u0, i1) 1/2, (u1, i1) 1/sqrt(2).
    const r = Math.SQRT1_2
    const smooth = ([u0, u1, i0, i1]: readonly number[]): number[] => [
      r * (i0 ?? 0) + 0.5 * (i1 ?? 0),
      r * (i1 ?? 0),
      r * (u0 ?? 0),
      0.5 * (u0 ?? 0) + r * (u1 ?? 0),
    ]
    const first = smooth([1, 2, 3, 4])
    for (const [node, value] of first.entries()) expect(out[1]?.[node]?.[0]).toBeCloseTo(value, 12)
    // The second layer is the same smoothing of the first.
    for (const [node, value] of smooth(first).entries()) expect(out[2]?.[node]?.[0]).toBeCloseTo(value, 12)
  })

  it('has no layers beyond the first when asked for none, and leaves a node without pairs at zero', () => {
    const lone = { users: 2, items: 2, rows: [0], cols: [0] }
    expect(lightGcnPropagate([[1], [2], [3], [4]], lone, 0).shape).toEqual([1, 4, 1])
    const out = toArray(lightGcnPropagate([[1], [2], [3], [4]], lone, 1)) as number[][][]
    expect(out[1]).toEqual([[3], [0], [1], [0]])
    expect(() => lightGcnPropagate([[1], [2]], small, 1)).toThrow('embeddings must be [4, rank]')
  })

  it('is differentiable: the gradient of the ranking loss matches finite differences', () => {
    const triples = { users: [0, 0, 1], positive: [0, 1, 1], negative: [1, 0, 0] }
    const options = { layers: 2, lambda: 0.1 }
    const e0 = asTensor(
      [
        [0.3, -0.2],
        [0.1, 0.4],
        [-0.5, 0.2],
        [0.25, 0.35],
      ],
      'float64',
    ) as Tensor
    const f = (e: Value): Value => lightGcnLoss(e, small, triples, options).loss
    const grad = toFlat(valueAndGrad(f)(e0).grad as Tensor)
    const flat = toFlat(e0)
    const h = 1e-6
    for (let k = 0; k < flat.length; k++) {
      const bump = (by: number): number =>
        item(
          f(
            reshape(
              asTensor(
                flat.map((v, i) => (i === k ? v + by : v)),
                'float64',
              ),
              [4, 2],
            ),
          ) as Tensor,
        )
      expect(grad[k]).toBeCloseTo((bump(h) - bump(-h)) / (2 * h), 6)
    }
  })
})

describe('the LightGCN recommender', () => {
  it('learns to rank what users took, the share ranked rightly rising and the loss falling', () => {
    const model = lightGcnRecommender({ rank: 8, epochs: 60 })
    const fitted = model.withObservables({ fit: { objective: true, auc: true, layers: true } }).fit(blocks)
    const objective = toFlat(fitted.observed.objective.values)
    const auc = toFlat(fitted.observed.auc.values)
    // The loss of the start and then one per step.
    expect(objective).toHaveLength(61)
    expect(objective.at(-1)).toBeLessThan((objective[0] ?? 0) * 0.7)
    expect(auc.at(-1)).toBeGreaterThan(0.8)
    expect(fitted.observed.layers.values[0]?.shape).toEqual([4, 24, 8])
  })

  it('finds the item of the group that a user is missing on average over users', () => {
    const fitted = lightGcnRecommender({ rank: 8, epochs: 150 }).fit(blocks)
    const found = Array.from(toFlat(arange(0, 12))).filter((user) =>
      fitted.recommend(user, 2).items.includes(missing(user)),
    )
    expect(found.length).toBeGreaterThanOrEqual(10)
  })

  it('is one fit when stepped, is the same for the same key and comes back from its parameters', () => {
    const model = lightGcnRecommender({ rank: 4, epochs: 5 })
    const fitted = model.fit(blocks)
    const session = model.session(blocks)
    for (let t = 0; t < 5; t++) session.advance()
    expect(session.fittedAt(5).params).toEqual(fitted.params)
    expect(model.fit(blocks).params).toEqual(fitted.params)
    const revived = model.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(revived.recommend(3, 4)).toEqual(fitted.recommend(3, 4))
    expect(toFlat(revived.scoresFor(3))).toEqual(toFlat(fitted.scoresFor(3)))
  })

  it('refuses users who took every item and data with nothing to rank', () => {
    expect(() =>
      lightGcnRecommender().fit({
        x: [
          [0, 0],
          [0, 1],
        ],
      }),
    ).toThrow('no user has an item they did not take')
  })

  it('beats popularity on average over datasets held out at random', () => {
    const seeds = [11, 12]
    expect(meanRecall(lightGcnRecommender(), seeds, 80, 50)).toBeGreaterThan(
      meanRecall(popularityRecommender(), seeds, 80, 50),
    )
  })
})
