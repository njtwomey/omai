import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from './_observable-cases.ts'
import { exemptions } from './_observable-exemptions.ts'
import * as linear from './index.ts'

observableSuite({
  domain: 'linear',
  exports: linear,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('./_observable-exemptions.ts', import.meta.url),
})
