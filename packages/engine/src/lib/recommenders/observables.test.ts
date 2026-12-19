import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-recommenders-cases.ts'
import { exemptions } from '../../testing/observables-recommenders-exemptions.ts'
import * as recommenders from './index.ts'

observableSuite({
  domain: 'recommenders',
  exports: recommenders,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-recommenders-exemptions.ts', import.meta.url),
})
