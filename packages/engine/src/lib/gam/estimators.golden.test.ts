import { learnGolden, num, str } from '../../testing/learn.ts'
import { binomial, gamma, gaussian, log, poisson } from '../dists/families/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { toFlat } from '../tensor/index.ts'
import { gam, gamClassifier, s } from './index.ts'

const FAMILIES = {
  gaussian: gaussian(),
  binomial: binomial(),
  poisson: poisson(),
  gamma: gamma(log()),
} as const

// A smooth with a knot at every distinct covariate value is the natural cubic smoothing spline, so the fit does not
// depend on the basis: scipy's smoothing spline for the Gaussian family, penalised IRLS written out in numpy for the rest.
learnGolden('gam and gamClassifier against a smoothing spline', 'gam/estimators', {
  regressor: ([x, y], p) => {
    const rows = x as Tensor
    const k = rows.shape[0] ?? 0
    const fixed = str(p, 'method') === 'fixed'
    const fit = gam
      .with({
        family: FAMILIES[str(p, 'family') as keyof typeof FAMILIES],
        terms: [s(0, { k })],
        method: fixed ? 'fixed' : 'gcv',
        sp: fixed ? [num(p, 'lam')] : undefined,
        tol: 1e-13,
        maxIter: 300,
      })
      .fit({ x: rows, y: y as Tensor })
    return {
      eta: toFlat(fit.linearPredictor(rows)),
      mean: toFlat(fit.predict(rows)),
      edf: [fit.edf],
      deviance: [fit.deviance],
      lambda: [fit.smoothingParameters[0] ?? Number.NaN],
    }
  },
  classifier: ([x, y], p) => {
    const rows = x as Tensor
    const fit = gamClassifier
      .with({
        terms: [s(0, { k: rows.shape[0] ?? 0 })],
        method: 'fixed',
        sp: [num(p, 'lam')],
        tol: 1e-13,
        maxIter: 300,
      })
      .fit({ x: rows, y: y as Tensor })
    return {
      proba: fit.predictProba?.(rows) as Tensor,
      decision: toFlat(fit.decisionFunction?.(rows) as Tensor),
      predicted: toFlat(fit.predict(rows)),
    }
  },
})
