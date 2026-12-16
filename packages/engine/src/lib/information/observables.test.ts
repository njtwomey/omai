import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-information-cases.ts'
import { exemptions } from '../../testing/observables-information-exemptions.ts'
import * as information from './index.ts'

observableSuite({
  domain: 'information',
  exports: information,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-information-exemptions.ts', import.meta.url),
})
