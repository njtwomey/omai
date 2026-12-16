import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-timeseries-cases.ts'
import { exemptions } from '../../testing/observables-timeseries-exemptions.ts'
import * as timeseries from './index.ts'

observableSuite({
  domain: 'timeseries',
  exports: timeseries,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-timeseries-exemptions.ts', import.meta.url),
})
