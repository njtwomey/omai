import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-ensembles-cases.ts'
import { exemptions } from '../../testing/observables-ensembles-exemptions.ts'
import * as ensembles from './index.ts'

observableSuite({
  domain: 'ensembles',
  exports: ensembles,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-ensembles-exemptions.ts', import.meta.url),
})
