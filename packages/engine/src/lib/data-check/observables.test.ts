import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-data-check-cases.ts'
import { exemptions } from '../../testing/observables-data-check-exemptions.ts'
import * as dataCheck from './index.ts'

observableSuite({
  domain: 'data-check',
  exports: dataCheck,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-data-check-exemptions.ts', import.meta.url),
})
