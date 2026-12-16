import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-covariance-cases.ts'
import { exemptions } from '../../testing/observables-covariance-exemptions.ts'
import * as covariance from './index.ts'

observableSuite({
  domain: 'covariance',
  exports: covariance,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-covariance-exemptions.ts', import.meta.url),
})
