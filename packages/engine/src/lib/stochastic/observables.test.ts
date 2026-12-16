import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-stochastic-cases.ts'
import { exemptions } from '../../testing/observables-stochastic-exemptions.ts'
import * as stochastic from './index.ts'

observableSuite({
  domain: 'stochastic',
  exports: stochastic,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-stochastic-exemptions.ts', import.meta.url),
})
