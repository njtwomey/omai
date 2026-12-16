import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-sampling-cases.ts'
import { exemptions } from '../../testing/observables-sampling-exemptions.ts'
import * as sampling from './index.ts'

observableSuite({
  domain: 'sampling',
  exports: sampling,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-sampling-exemptions.ts', import.meta.url),
})
