import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-data-cases.ts'
import { exemptions } from '../../testing/observables-data-exemptions.ts'
import * as data from './index.ts'

observableSuite({
  domain: 'data',
  exports: data,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-data-exemptions.ts', import.meta.url),
})
