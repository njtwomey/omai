import { goldenSuite, type Params } from '../../testing/suite.ts'
import { asTensor, type Tensor } from '../tensor/index.ts'
import { coxRegression } from './cox-regression.ts'
import type { CoxTies } from './index.ts'

const vec = (...parts: readonly (readonly number[])[]): Tensor => asTensor(parts.flat()) as Tensor
const ties = (p: Params): CoxTies => (p['ties'] as CoxTies | undefined) ?? 'efron'

// The estimator on the Cox cases of the statsmodels fixture that survival.golden.test.ts checks through coxPh.
goldenSuite(
  "coxRegression against statsmodels' PHReg",
  'survival/estimators',
  {
    cox: ([time, event, x], p) => {
      const fit = coxRegression({ ties: ties(p) }).fit({ x: x ?? time, time, event })
      return vec(fit.params.coef, fit.params.standardError, [fit.params.logLikelihood])
    },
    coxStrata: ([time, event, x, strata]) => {
      const fit = coxRegression().fit({ x: x ?? time, time, event, ...(strata === undefined ? {} : { strata }) })
      return vec(fit.params.coef, fit.params.standardError, [fit.params.logLikelihood])
    },
  },
  ['cox', 'coxStrata'],
)
