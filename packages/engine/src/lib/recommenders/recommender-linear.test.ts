import { describe, expect, it } from 'vitest'
import { blocks, meanRecall, missing, shuffledFeedback } from '../../testing/recommenders.ts'
import { add, asTensor, eye, matmul, mul, reshape, sub, take, toFlat, transpose } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { logOf, takenMatrix } from './_recommender.ts'
import { interactionRows, popularityRecommender } from './recommender.ts'
import { easeRecommender, slimAlgorithm, slimRecommender } from './recommender-linear.ts'

/** The user by item matrix of the blocks log. */
const taken = takenMatrix(logOf(blocks, 'test'))

/** A flat list as a column `[n, 1]`. */
const columnOf = (values: ArrayLike<number>) => reshape(asTensor(Array.from(values), 'float64'), [-1, 1])

describe('EASE', () => {
  it('solves the ridge normal equations for every item but the item itself, and keeps its diagonal at zero', () => {
    const lambda = 3
    const fitted = easeRecommender({ lambda }).fit(blocks)
    const n = fitted.params.nItems
    const weights = fitted.params.weights
    const gram = matmul(transpose(taken), taken)
    // Column j of B regresses item j on the others: (G + lambda I) B_j - G_j is zero except in row j.
    const residual = toFlat(
      sub(matmul(add(gram, mul(lambda, eye(n))), reshape(asTensor(weights, 'float64'), [n, n])), gram),
    )
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        expect(weights[i * n + j] === 0 || i !== j).toBe(true)
        if (i !== j) expect(residual[i * n + j]).toBeCloseTo(0, 9)
      }
  })

  it('shrinks its weights as the penalty grows and scores a user by the row of what they took', () => {
    const small = easeRecommender({ lambda: 0.5 }).fit(blocks)
    const large = easeRecommender({ lambda: 50 }).fit(blocks)
    const size = (w: readonly number[]): number => w.reduce((t, x) => t + x * x, 0)
    expect(size(large.params.weights)).toBeLessThan(size(small.params.weights))
    const scores = toFlat(small.scoresFor(2))
    const weights = small.params.weights
    const n = small.params.nItems
    const own = blocks.x.filter(([u]) => u === 2).map(([, item]) => item as number)
    for (let j = 0; j < n; j++)
      expect(scores[j]).toBeCloseTo(
        own.reduce((t, i) => t + (weights[i * n + j] ?? 0), 0),
        12,
      )
  })

  it('finds the item of the group that a user is missing, and comes back from its parameters', () => {
    const model = easeRecommender({ lambda: 1 })
    const fitted = model.fit(blocks)
    for (let user = 0; user < 12; user++) expect(fitted.recommend(user, 1).items).toEqual([missing(user)])
    const revived = model.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(revived.recommend(4, 3)).toEqual(fitted.recommend(4, 3))
  })

  it('refuses a penalty that is not positive', () => {
    expect(() => easeRecommender({ lambda: 0 }).fit(blocks)).toThrow()
  })

  it('beats popularity on average over datasets held out at random', () => {
    const seeds = [11, 12, 13, 14]
    expect(meanRecall(easeRecommender(), seeds, 80, 50)).toBeGreaterThan(
      meanRecall(popularityRecommender(), seeds, 80, 50),
    )
  })
})

describe('SLIM', () => {
  it('solves one non-negative elastic net per item: the weights of a small matrix by hand', () => {
    // Items 0 and 1 are taken by three and two of three users: X'X = [[3, 2], [2, 2]]. With no L1 penalty and l2 = 1
    // the weight of item 1 for item 0 is 2 / (2 + 1) and of item 0 for item 1 is 2 / (3 + 1).
    const { state } = runAlgorithm(
      slimAlgorithm(
        [
          [1, 1],
          [1, 1],
          [1, 0],
        ],
        { l1: 0, l2: 1 },
      ),
      { maxSteps: 100 },
    )
    expect(Array.from(state.columns[0]?.x ?? [])[1]).toBeCloseTo(2 / 3, 10)
    expect(Array.from(state.columns[1]?.x ?? [])[0]).toBeCloseTo(0.5, 10)
    expect(Array.from(state.columns[0]?.x ?? [])[0]).toBe(0)
    expect(Array.from(state.columns[1]?.x ?? [])[1]).toBe(0)
  })

  it('reaches the optimality conditions of every item, with no weight on the item itself or below zero', () => {
    const l1 = 0.3
    const l2 = 2
    const { state } = runAlgorithm(slimAlgorithm(taken, { l1, l2, tol: 1e-10 }), { maxSteps: 500 })
    const n = taken.shape[1] ?? 0
    expect(state.solved.every(Boolean)).toBe(true)
    for (let j = 0; j < n; j++) {
      const w = Array.from(state.columns[j]?.x ?? [])
      // The design has column j removed: the gradient of the squared error and the ridge term, then the L1 slope.
      const design = mul(taken, sub(1, take(eye(n), [j], 0)))
      const target = take(taken, [j], 1)
      const gradient = toFlat(
        add(matmul(transpose(design), sub(matmul(design, columnOf(w)), target)), mul(l2, columnOf(w))),
      )
      expect(w[j]).toBe(0)
      for (let i = 0; i < n; i++) {
        if (i === j) continue
        expect(w[i]).toBeGreaterThanOrEqual(0)
        if ((w[i] ?? 0) > 0) expect((gradient[i] ?? 0) + l1).toBeCloseTo(0, 6)
        else expect((gradient[i] ?? 0) + l1).toBeGreaterThanOrEqual(-1e-6)
      }
    }
  })

  it('keeps fewer weights as the L1 penalty grows, and lowers its objective at every sweep', () => {
    const feedback = takenMatrix(logOf(interactionRows(shuffledFeedback(3, 40, 20)), 'test'))
    const count = (l1: number): number =>
      runAlgorithm(slimAlgorithm(feedback, { l1, l2: 1 }), { maxSteps: 200 }).state.columns.reduce(
        (t, c) => t + Array.from(c.x).filter((x) => x !== 0).length,
        0,
      )
    expect(count(0.05)).toBeGreaterThan(count(1))
    expect(count(1)).toBeGreaterThan(count(3))
    expect(count(100)).toBe(0)
    const alg = slimAlgorithm(feedback, { l1: 0.2, l2: 1 })
    let state = alg.init(undefined as never)
    let previous = Number.POSITIVE_INFINITY
    for (let t = 0; t < 6; t++) {
      state = alg.step(state, undefined as never)
      expect(state.objective).toBeLessThanOrEqual(previous + 1e-9)
      previous = state.objective
    }
  })

  it('refuses a negative entry, which would let an item weigh on itself', () => {
    expect(() => slimAlgorithm([[1, -1]])).toThrow()
    expect(() => slimAlgorithm([[1, 0]], { l1: -1 })).toThrow()
  })

  it('recommends the missing item of the group, steps by sweeps to the same fit, and revives', () => {
    const model = slimRecommender({ l1: 0.1, l2: 1, maxSweeps: 200 })
    const fitted = model.withObservables({ fit: { objective: true, nonZeros: true, weights: true } }).fit(blocks)
    for (let user = 0; user < 12; user++) expect(fitted.recommend(user, 1).items).toEqual([missing(user)])
    const objective = toFlat(fitted.observed.objective.values)
    for (let t = 1; t < objective.length; t++) expect(objective[t]).toBeLessThanOrEqual((objective[t - 1] ?? 0) + 1e-9)
    expect(fitted.observed.weights.values[0]?.shape).toEqual([12, 12])
    const session = model.session(blocks)
    for (let t = 0; t < 3; t++) session.advance()
    expect(session.fittedAt(3).params.weights.length).toBe(144)
    const revived = model.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(revived.recommend(5, 3)).toEqual(fitted.recommend(5, 3))
  })

  it('beats popularity on average over datasets held out at random', () => {
    const seeds = [11, 12, 13, 14]
    expect(meanRecall(slimRecommender(), seeds, 80, 50)).toBeGreaterThan(
      meanRecall(popularityRecommender(), seeds, 80, 50),
    )
  })
})
