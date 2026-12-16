import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-gp-cases.ts'
import { exemptions } from '../../testing/observables-gp-exemptions.ts'
import * as gp from './index.ts'

observableSuite({
  domain: 'gp',
  exports: gp,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-gp-exemptions.ts', import.meta.url),
})
