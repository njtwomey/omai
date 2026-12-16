import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-logic-cases.ts'
import { exemptions } from '../../testing/observables-logic-exemptions.ts'
import * as logic from './index.ts'

observableSuite({
  domain: 'logic',
  exports: { ...logic, ...logic.ilp },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-logic-exemptions.ts', import.meta.url),
})
