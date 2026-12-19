import { expect } from 'vitest'
import { learnGolden, num } from '../../testing/learn.ts'
import { svdppAlgorithm } from '../numerics/linalg/index.ts'
import { asTensor, item, reshape, stack, type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { userKnnRecommender } from './recommender.ts'
import { lightGcnLoss } from './recommender-graph.ts'
import { easeRecommender, slimRecommender } from './recommender-linear.ts'

/** The scores of every user of a fit, `[users, items]`. */
const scoresOf = (fitted: {
  readonly params: { readonly history: readonly unknown[] }
  scoresFor(user: number): Tensor
}): Tensor =>
  stack(
    Array.from({ length: fitted.params.history.length }, (_, user) => fitted.scoresFor(user)),
    0,
  ) as Tensor

learnGolden('recommenders against closed forms, scikit-learn and numpy', 'recommenders/recommender', {
  ease: ([rows], p) => {
    const fitted = easeRecommender({ lambda: num(p, 'lam') }).fit({ x: rows as Tensor })
    const n = fitted.params.nItems
    return { weights: reshape(asTensor(fitted.params.weights), [n, n]), scores: scoresOf(fitted) }
  },
  slim: ([rows], p) => {
    const fitted = slimRecommender({ l1: num(p, 'l1'), l2: num(p, 'l2'), maxSweeps: 5000, tol: 1e-13 }).fit({
      x: rows as Tensor,
    })
    const n = fitted.params.nItems
    expect(fitted.run.events.at(-1)?.type).toBe('end')
    return { weights: reshape(asTensor(fitted.params.weights), [n, n]), scores: scoresOf(fitted) }
  },
  userKnn: ([rows], p) => {
    const fitted = userKnnRecommender({ neighbours: num(p, 'k'), shrinkage: num(p, 'shrinkage') }).fit({
      x: rows as Tensor,
    })
    const similarities = reshape(asTensor(fitted.params.similarities), [fitted.params.history.length, num(p, 'k')])
    return { similarities, scores: scoresOf(fitted) }
  },
  svdpp: ([users, items, values, u0, v0, y0], p) => {
    const algorithm = svdppAlgorithm(
      {
        shape: [u0?.shape[0] ?? 0, v0?.shape[0] ?? 0],
        rows: toFlat(users as Tensor),
        cols: toFlat(items as Tensor),
        values: toFlat(values as Tensor),
      },
      {
        rank: u0?.shape[1] ?? 0,
        lambda: num(p, 'reg'),
        learningRate: num(p, 'lr'),
        order: 'sequential',
        init: { u: u0 as Tensor, v: v0 as Tensor },
        initImplicit: y0 as Tensor,
      },
    )
    const { state } = runAlgorithm(algorithm, { maxSteps: num(p, 'epochs') })
    const rank = u0?.shape[1] ?? 0
    expect(state.mean).toBeCloseTo(num(p, 'mean'), 12)
    return {
      userFactors: reshape(asTensor([...state.u]), [u0?.shape[0] ?? 0, rank]),
      itemFactors: reshape(asTensor([...state.v]), [v0?.shape[0] ?? 0, rank]),
      implicitFactors: reshape(asTensor([...state.y]), [v0?.shape[0] ?? 0, rank]),
      userBias: asTensor([...state.rowBias]),
      itemBias: asTensor([...state.colBias]),
    }
  },
  lightGcn: ([rows, e0, users, positive, negative], p) => {
    const flat = toFlat(rows as Tensor)
    const pairs = {
      users: num(p, 'users'),
      items: num(p, 'items'),
      rows: Array.from(flat.filter((_, k) => k % 2 === 0)),
      cols: Array.from(flat.filter((_, k) => k % 2 === 1)),
    }
    const out = lightGcnLoss(
      e0 as Tensor,
      pairs,
      { users: users as Tensor, positive: positive as Tensor, negative: negative as Tensor },
      { layers: num(p, 'layers'), lambda: num(p, 'lam') },
    )
    return { layers: out.layers, positive: out.positive, negative: out.negative, loss: item(out.loss as Tensor) }
  },
})
