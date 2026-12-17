import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-fairness-cases.ts'
import { exemptions } from '../../testing/observables-fairness-exemptions.ts'
import * as fairness from './index.ts'

observableSuite({
  domain: 'fairness',
  exports: fairness,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-fairness-exemptions.ts', import.meta.url),
})
