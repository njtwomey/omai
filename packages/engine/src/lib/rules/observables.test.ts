import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-rules-cases.ts'
import { exemptions } from '../../testing/observables-rules-exemptions.ts'
import * as rules from './index.ts'

observableSuite({
  domain: 'rules',
  exports: rules,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-rules-exemptions.ts', import.meta.url),
})
