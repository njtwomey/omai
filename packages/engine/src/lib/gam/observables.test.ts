import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-gam-cases.ts'
import { exemptions } from '../../testing/observables-gam-exemptions.ts'
import * as gam from './index.ts'

observableSuite({
  domain: 'gam',
  exports: gam,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-gam-exemptions.ts', import.meta.url),
})
