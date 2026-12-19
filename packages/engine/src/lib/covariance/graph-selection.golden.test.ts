import { describe, expect, it } from 'vitest'
import { decode, loadFixture } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { kFold } from '../learn/model-selection/index.ts'
import { tensor, toFlat } from '../tensor/index.ts'
import {
  graphicalLassoSelectionEstimator,
  type PenaltySelectionOptions,
  selectGraphicalLassoPenalty,
} from './graph-selection.ts'

const fit = (x: Parameters<typeof selectGraphicalLassoPenalty>[0], o: Readonly<Record<string, unknown>>) => {
  const alphas = o['alphas']
  const options: PenaltySelectionOptions = {
    method: 'cv',
    alphas: typeof alphas === 'number' ? alphas : (alphas as number[]),
    nRefinements: o['nRefinements'] as number,
    cv: kFold(o['folds'] as number),
    tol: 1e-10,
    enetTol: 1e-12,
    maxIterations: 1000,
  }
  return selectGraphicalLassoPenalty(x, options)
}

goldenSuite('GraphicalLassoCV against scikit-learn on a fixed k-fold split', 'covariance/graph_selection', {
  alpha: ([x], o) => tensor([fit(x, o).alpha]),
  alphas: ([x], o) => tensor(fit(x, o).alphas),
  scores: ([x], o) => {
    const r = fit(x, o)
    return tensor([...r.scores, r.unpenalisedScores])
  },
  precision: ([x], o) => tensor(fit(x, o).precision),
})

// The estimator on the same fixture: the selected penalty, the path, the refitted precision, and the held-out score of
// every penalty on average over the folds (the mean of a row of the fixture's fold scores).
describe('the penalty-selection estimator against scikit-learn GraphicalLassoCV', () => {
  for (const c of loadFixture('covariance/graph_selection').cases) {
    it(c.name, () => {
      const x = decode(c.inputs[0]) as Parameters<typeof selectGraphicalLassoPenalty>[0]
      const p = c.params
      const f = graphicalLassoSelectionEstimator({
        method: 'cv',
        alphas: p['alphas'] as number | number[],
        nRefinements: p['nRefinements'] as number,
        folds: p['folds'] as number,
        tol: 1e-10,
        enetTol: 1e-12,
        maxIterations: 1000,
      }).fit({ x })
      const want = toFlat(decode(c.output) as ReturnType<typeof tensor>)
      const close = (got: readonly number[], expected: readonly number[]): void => {
        expect(got.length).toBe(expected.length)
        got.forEach((g, i) => {
          expect(Math.abs(g - (expected[i] ?? 0))).toBeLessThanOrEqual(c.atol + c.rtol * Math.abs(expected[i] ?? 0))
        })
      }
      if (c.fn === 'alpha') close([f.params.alpha], want)
      else if (c.fn === 'alphas') close(f.params.alphas, want)
      else if (c.fn === 'precision') close(f.params.precision.flat(), want)
      else {
        const folds = p['folds'] as number
        const rows = want.length / folds
        const means = Array.from(
          { length: rows },
          (_, r) => want.slice(r * folds, (r + 1) * folds).reduce((a, v) => a + v, 0) / folds,
        )
        close(f.params.criterion, means.slice(0, f.params.criterion.length))
      }
    })
  }
})
