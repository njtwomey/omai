import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-anomaly-cases.ts'
import { exemptions } from '../../testing/observables-anomaly-exemptions.ts'
import * as anomaly from './index.ts'

observableSuite({
  domain: 'anomaly',
  exports: anomaly,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-anomaly-exemptions.ts', import.meta.url),
})
