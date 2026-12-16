import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-tune-cases.ts'
import { exemptions } from '../../testing/observables-tune-exemptions.ts'
import * as tune from './index.ts'

observableSuite({
  domain: 'tune',
  exports: tune,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-tune-exemptions.ts', import.meta.url),
})
