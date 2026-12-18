import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { tensor } from '../tensor/index.ts'
import { nuSvc, type SvcHyper } from './classifier.ts'

// The nu cases of the svc fixture (scikit-learn's NuSVC, libsvm), fitted through the named preset `nuSvc`.
// libsvm divides by the margin in the nu form, so the fixture's tolerances are looser than the C form's.
describe('nuSvc against scikit-learn NuSVC (libsvm)', () => {
  for (const c of loadFixture('svm/classifier').cases.filter((k) => k.params['form'] === 'nu')) {
    it(c.name, () => {
      const out = c.output as Readonly<Record<string, unknown>>
      const x = decode(c.inputs[0]) as never
      const y = decode(c.inputs[1]) as never
      const xt = decode(c.inputs[2]) as never
      const p = c.params as Record<string, unknown>
      const hyper: Partial<SvcHyper> = {
        tol: 1e-8,
        nu: p['nu'] as number,
        kernel: p['kernel'] as 'rbf',
        gamma: p['gamma'] as number,
      }
      const fitted = nuSvc.with(hyper).fit({ x, y }, { explain: false })
      const params = fitted.params
      expectMatches(tensor(params.supportIndex), out['support'], 0, 0, `${c.name} support_`)
      expectMatches(tensor(params.nSupport), out['nSupport'], 0, 0, `${c.name} n_support_`)
      expectMatches(
        tensor(params.pairs.map((pair) => pair.intercept)),
        out['intercept'],
        c.rtol,
        c.atol,
        `${c.name} intercept_`,
      )
      expectMatches(fitted.predict(xt), out['predict'], 0, 0, `${c.name} predict`)
      if (params.classes.length === 2) {
        // Every support vector of the nu form has a nonzero coefficient, so the one pair is the whole dual_coef_ row.
        expectMatches(tensor([params.pairs[0]?.coef ?? []]), out['dualCoef'], c.rtol, c.atol, `${c.name} dual_coef_`)
        expectMatches(fitted.decisionFunction(xt), out['ovo'], c.rtol, c.atol, `${c.name} decision_function`)
      } else {
        expectMatches(fitted.decisionFunction(xt), out['ovr'], c.rtol, c.atol, `${c.name} decision_function (ovr)`)
        const ovo = nuSvc
          .with({ ...hyper, decisionShape: 'ovo' })
          .revive(params)
          .decisionFunction(xt)
        expectMatches(ovo, out['ovo'], c.rtol, c.atol, `${c.name} decision_function (ovo)`)
      }
    })
  }
})
