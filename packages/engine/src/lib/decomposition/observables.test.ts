import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-decomposition-cases.ts'
import { exemptions } from '../../testing/observables-decomposition-exemptions.ts'
import * as decomposition from './index.ts'

observableSuite({
  domain: 'decomposition',
  exports: decomposition,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-decomposition-exemptions.ts', import.meta.url),
})
