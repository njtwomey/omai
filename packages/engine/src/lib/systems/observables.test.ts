import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-systems-cases.ts'
import { exemptions } from '../../testing/observables-systems-exemptions.ts'
import * as systems from './index.ts'

observableSuite({
  domain: 'systems',
  exports: systems,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-systems-exemptions.ts', import.meta.url),
})
