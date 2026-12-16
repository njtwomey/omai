import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-mixture-cases.ts'
import { exemptions } from '../../testing/observables-mixture-exemptions.ts'
import * as mixture from './index.ts'

observableSuite({
  domain: 'mixture',
  exports: mixture,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-mixture-exemptions.ts', import.meta.url),
})
