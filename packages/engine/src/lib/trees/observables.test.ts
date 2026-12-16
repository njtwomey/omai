import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-trees-cases.ts'
import { exemptions } from '../../testing/observables-trees-exemptions.ts'
import * as trees from './index.ts'

observableSuite({
  domain: 'trees',
  exports: trees,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-trees-exemptions.ts', import.meta.url),
})
