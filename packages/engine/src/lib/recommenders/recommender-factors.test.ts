import { describe, expect, it } from 'vitest'
import { blocks, meanRecall, missing } from '../../testing/recommenders.ts'
import { generate } from '../data/index.ts'
import { lowRankRatings } from '../datasets/index.ts'
import { svdppAlgorithm } from '../numerics/linalg/index.ts'
import { key } from '../random/index.ts'
import { arange, item, tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { interactionRows, popularityRecommender } from './recommender.ts'
import { svdppProblem, svdppRecommender, svdppSolvers } from './recommender-factors.ts'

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

describe('SVD++ as an objective with a solver slot', () => {
  const observed = { shape: [3, 3] as const, rows: [0, 0, 1, 2, 2], cols: [0, 1, 1, 0, 2], values: [5, 3, 4, 1, 2] }

  it('states the objective svdppAlgorithm reports, as a mean over the entries', () => {
    const run = runAlgorithm(svdppAlgorithm(observed, { rank: 2, lambda: 0.1 }), { maxSteps: 3, key: key(4) })
    const s = run.state
    const p = svdppProblem(observed, { rank: 2, lambda: 0.1, epochs: 3 }, key(0))
    const x = tensor([...s.u, ...s.v, ...s.y, ...s.rowBias, ...s.colBias])
    expect(p.mean).toBeCloseTo(s.mean, 14)
    expect(item(p.objective(x) as never) * p.size).toBeCloseTo(s.objective, 10)
  })

  it('fits through L-BFGS and the stochastic gradient mode as through its own SGD', () => {
    const rows = interactionRows(
      generate(lowRankRatings, {
        knobs: { users: 20, items: 12, rank: 2, density: 0.6, noise: 0.05, discrete: false },
        key: key(5),
      }).data,
    )
    const settings = { rank: 2, negatives: 0, useValues: true, lambda: 0.02 }
    const own = svdppRecommender({ ...settings, epochs: 200 }).fit(rows)
    const lbfgs = svdppRecommender({ ...settings, epochs: 300, solver: { kind: 'lbfgs' } })
      .withObservables({ fit: { objective: true, gradNorm: true } })
      .fit(rows)
    const objective = toFlat(lbfgs.observed.objective.values)
    expect(objective.at(-1)).toBeLessThan(0.2 * (objective[0] ?? 0))
    // The minimum L-BFGS finds is at least as low as the end of the stochastic passes.
    const ownEnd =
      toFlat(
        svdppRecommender({ ...settings, epochs: 200 })
          .withObservables({ fit: { objective: true } })
          .fit(rows).observed.objective.values,
      ).at(-1) ?? 0
    expect(objective.at(-1)).toBeLessThanOrEqual(ownEnd * (1 + 1e-6))
    expect(lbfgs.run.events.at(-1)).toMatchObject({ type: 'end', status: 'converged' })
    const scores = (f: typeof own) => toFlat(f.scoresFor(3))
    const near = scores(lbfgs).map((v, j) => Math.abs(v - (scores(own)[j] ?? 0)))
    expect(Math.max(...near)).toBeLessThan(0.5)
    const sgd = svdppRecommender({
      ...settings,
      epochs: 50,
      solver: { kind: 'gradient', batch: 16, learningRate: 0.05 },
    }).fit(rows)
    expect(toFlat(sgd.scoresFor(3)).every(Number.isFinite)).toBe(true)
    expect(svdppSolvers.names).toContain('newton')
  })
})
