import { describe, expect, it } from 'vitest'
import { diabetes } from '../datasets/index.ts'
import { selfTraining } from '../learn/index.ts'
import { standardScaler } from '../learn/preprocessing/index.ts'
import { type DictSpace, defaults } from '../space/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { linearModel } from './model.ts'

describe('linearModel', () => {
  it('fits least squares, poisson and logistic with every solver agreeing', () => {
    const raw = diabetes()
    const data = { ...raw, x: standardScaler().fit(raw).transform(raw.x) }
    const ls = linearModel().fit(data)
    expect(ls.score?.(data)).toBeGreaterThan(0.5)
    expect(ls.exposition[0]?.kind).toBe('coefficientTable')
    const ridge = ['cholesky', 'qr', 'svd', 'irls', 'lbfgs'] as const
    const coefs = ridge.map((solver) => linearModel({ alpha: 0.01, solver, tol: 1e-12 }).fit(data).params.coef)
    for (const c of coefs) for (const [j, v] of c.entries()) expect(v).toBeCloseTo(coefs[0]?.[j] ?? 0, 3)
    const lasso = ['coordinate-descent', 'irls', 'owlqn'] as const
    const l = lasso.map((solver) => linearModel({ alpha: 0.5, l1Ratio: 1, solver, tol: 1e-12 }).fit(data).params.coef)
    for (const c of l) for (const [j, v] of c.entries()) expect(v).toBeCloseTo(l[0]?.[j] ?? 0, 2)
    const y = toFlat(data.y).map((v) => Math.round(v / 50))
    const pois = ['irls', 'lbfgs'] as const
    const p = pois.map(
      (solver) => linearModel({ family: 'poisson', alpha: 0.01, solver }).fit({ x: data.x, y }).params.coef,
    )
    for (const [j, v] of (p[0] ?? []).entries()) expect(v).toBeCloseTo(p[1]?.[j] ?? 0, 4)
  })

  it('takes the solver as a hyperparameter: IRLS, Newton, L-BFGS and Adam fit one logistic model', () => {
    const raw = diabetes()
    const data = { x: standardScaler().fit(raw).transform(raw.x), y: toFlat(raw.y).map((v) => (v > 140 ? 1 : 0)) }
    const base = { family: 'binomial', alpha: 0.02 } as const
    const reference = linearModel({ ...base, solver: 'irls' }).fit(data).params
    expect(reference.solver).toBe('irls')
    const solvers = [
      { kind: 'irls' },
      { kind: 'newton', gradTol: 1e-10 },
      { kind: 'lbfgs', gradTol: 1e-10 },
      { kind: 'gradient', optimiser: { kind: 'adam' }, learningRate: 0.05, gradTol: 1e-7 },
    ]
    for (const solver of solvers) {
      const fit = linearModel({ ...base, solver, maxIterations: 6000 }).fit(data).params
      expect(fit.solver).toBe(solver.kind)
      for (const [j, v] of fit.coef.entries()) expect(v, `${solver.kind} ${j}`).toBeCloseTo(reference.coef[j] ?? 0, 3)
      expect(fit.intercept, solver.kind).toBeCloseTo(reference.intercept, 3)
    }
  })

  it('refuses a glmSolvers configuration for an L1 penalty, which is not smooth', () => {
    const data = { x: [[0], [1], [2], [3]], y: [0, 1, 0, 1] }
    expect(() =>
      linearModel({ family: 'binomial', alpha: 0.1, l1Ratio: 1, solver: { kind: 'newton' } }).fit(data),
    ).toThrow(/non-smooth/)
  })

  it('refuses a smooth solver, by name or kind, for an elastic net, and the message names the ones that run it', () => {
    const data = { x: [[0], [1], [2], [3], [4], [5]], y: [0, 0, 1, 0, 1, 1] }
    const base = { family: 'binomial', alpha: 0.05, l1Ratio: 0.5 } as const
    for (const solver of ['newton', 'bfgs', 'conjugateGradient', 'gradientDescent', { kind: 'bfgs' }])
      expect(() => linearModel({ ...base, solver }).fit(data), JSON.stringify(solver)).toThrow(
        /non-smooth.*use solver 'lbfgs' \(OWL-QN\) or 'coordinateDescent'/,
      )
    // The two it names fit the same elastic net.
    const owlqn = linearModel({ ...base, solver: 'lbfgs' }).fit(data).params
    const descent = linearModel({ ...base, solver: 'coordinateDescent' }).fit(data).params
    expect(owlqn.solver).toBe('owlqn')
    expect(descent.coef[0]).toBeCloseTo(owlqn.coef[0] ?? 0, 3)
    expect(descent.intercept).toBeCloseTo(owlqn.intercept, 3)
  })
})

describe('the binomial family as a classifier', () => {
  it('predictProba matches scikit-learn LogisticRegression(penalty=None)', () => {
    const x = [[0], [0.5], [1], [1.5], [2], [2.5], [3], [3.5]]
    const f = linearModel({ family: 'binomial', tol: 1e-12 }).fit({ x, y: [0, 0, 1, 0, 1, 0, 1, 1] })
    // predict_proba at 0.25, 1.75 and 3.25 (sklearn 1.x, lbfgs to tol 1e-12).
    const sklearn = [
      [0.8559748527309761, 0.14402514726902393],
      [0.4999999989082058, 0.5000000010917942],
      [0.14402514619223616, 0.8559748538077638],
    ]
    const p = f.predictProba?.([[0.25], [1.75], [3.25]])
    expect(p?.shape).toEqual([3, 2])
    expect(toFlat(p as Tensor)).toEqual(sklearn.flat().map((v) => expect.closeTo(v, 6)))
    expect(f.classes).toEqual([0, 1])
    expect(linearModel().fit({ x, y: [0, 0, 1, 0, 1, 0, 1, 1] }).predictProba).toBeUndefined()
  })

  it('is a base of self-training', () => {
    const x = [[0], [0.2], [0.4], [3], [3.2], [3.4]]
    const f = selfTraining({ estimator: linearModel({ family: 'binomial', alpha: 0.1 }) }).fit({
      x,
      y: [0, -1, -1, 1, -1, -1],
    })
    expect(f.transduction).toEqual([0, 0, 0, 1, 1, 1])
  })

  it('declares a space whose defaults keep the model: no solver knob for auto, no L1 share for a configuration', () => {
    const data = {
      x: [
        [0, 1],
        [1, 0],
        [2, 1],
        [3, 0],
        [4, 1],
        [5, 0],
      ],
      y: [1, 3, 5.2, 7, 9.1, 11],
    }
    const lasso = linearModel({ alpha: 0.1, l1Ratio: 1 })
    const at = lasso.with(defaults(lasso.hyperSpace as DictSpace) as Record<string, unknown>)
    expect(at.hyper.solver).toBe('auto')
    expect(at.fit(data).params).toEqual(lasso.fit(data).params)

    const configured = linearModel({ alpha: 0.1, solver: { kind: 'lbfgs' } })
    const space = configured.hyperSpace as DictSpace
    expect(Object.keys(space.spaces)).not.toContain('l1Ratio')
    const again = configured.with(defaults(space) as Record<string, unknown>)
    expect(again.fit(data).params.solver).toBe('lbfgs')
  })
})
