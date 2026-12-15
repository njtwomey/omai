import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-optim-cases.ts'
import { exemptions } from '../../testing/observables-optim-exemptions.ts'
import * as optim from './index.ts'

observableSuite({
  domain: 'optim',
  exports: optim,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-optim-exemptions.ts', import.meta.url),
})
