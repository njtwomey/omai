import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-agents-cases.ts'
import { exemptions } from '../../testing/observables-agents-exemptions.ts'
import * as agents from './index.ts'

observableSuite({
  domain: 'agents',
  exports: agents,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-agents-exemptions.ts', import.meta.url),
})
