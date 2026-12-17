import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-survival-cases.ts'
import { exemptions } from '../../testing/observables-survival-exemptions.ts'
import * as survival from './index.ts'

observableSuite({
  domain: 'survival',
  exports: survival,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-survival-exemptions.ts', import.meta.url),
})
