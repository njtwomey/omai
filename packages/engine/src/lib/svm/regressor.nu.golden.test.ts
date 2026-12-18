import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { tensor } from '../tensor/index.ts'
import { nuSvr, type SvrHyper } from './regressor.ts'

// The nu cases of the svr fixture (scikit-learn's NuSVR, libsvm), fitted through the named preset `nuSvr`.
describe('nuSvr against scikit-learn NuSVR (libsvm)', () => {
  for (const c of loadFixture('svm/regressor').cases.filter((k) => k.params['form'] === 'nu')) {
    it(c.name, () => {
      const out = c.output as Readonly<Record<string, unknown>>
      const x = decode(c.inputs[0]) as never
      const y = decode(c.inputs[1]) as never
      const xt = decode(c.inputs[2]) as never
      const p = c.params as Record<string, unknown>
      const hyper: Partial<SvrHyper> = {
        tol: 1e-8,
        C: p['C'] as number,
        nu: p['nu'] as number,
        kernel: p['kernel'] as 'rbf',
        gamma: p['gamma'] as number,
      }
      const fitted = nuSvr.with(hyper).fit({ x, y }, { explain: false })
      expectMatches(tensor(fitted.params.supportIndex), out['support'], 0, 0, `${c.name} support_`)
      expectMatches(tensor([fitted.params.coef]), out['dualCoef'], c.rtol, c.atol, `${c.name} dual_coef_`)
      expectMatches(tensor([fitted.params.intercept]), out['intercept'], c.rtol, c.atol, `${c.name} intercept_`)
      expectMatches(fitted.predict(xt), out['predict'], c.rtol, c.atol, `${c.name} predict`)
    })
  }
})
