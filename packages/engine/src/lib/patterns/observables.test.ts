import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-patterns-cases.ts'
import { exemptions } from '../../testing/observables-patterns-exemptions.ts'
import * as patterns from './index.ts'

observableSuite({
  domain: 'patterns',
  exports: patterns,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-patterns-exemptions.ts', import.meta.url),
})
