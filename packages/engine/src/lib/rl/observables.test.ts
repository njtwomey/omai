import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-rl-cases.ts'
import { exemptions } from '../../testing/observables-rl-exemptions.ts'
import * as rl from './index.ts'

observableSuite({
  domain: 'rl',
  exports: rl,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-rl-exemptions.ts', import.meta.url),
})
