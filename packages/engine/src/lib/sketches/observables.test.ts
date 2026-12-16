import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-sketches-cases.ts'
import { exemptions } from '../../testing/observables-sketches-exemptions.ts'
import * as sketches from './index.ts'

observableSuite({
  domain: 'sketches',
  exports: sketches,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-sketches-exemptions.ts', import.meta.url),
})
