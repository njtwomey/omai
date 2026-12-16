import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-message-passing-cases.ts'
import { exemptions } from '../../testing/observables-message-passing-exemptions.ts'
import * as messagePassing from './index.ts'

observableSuite({
  domain: 'message-passing',
  exports: messagePassing,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-message-passing-exemptions.ts', import.meta.url),
})
