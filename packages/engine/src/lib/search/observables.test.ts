import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-search-cases.ts'
import { exemptions } from '../../testing/observables-search-exemptions.ts'
import * as search from './index.ts'

observableSuite({
  domain: 'search',
  exports: search,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-search-exemptions.ts', import.meta.url),
})
