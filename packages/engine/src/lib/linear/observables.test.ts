import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-linear-cases.ts'
import { exemptions } from '../../testing/observables-linear-exemptions.ts'
import * as linear from './index.ts'

observableSuite({
  domain: 'linear',
  exports: linear,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-linear-exemptions.ts', import.meta.url),
})
