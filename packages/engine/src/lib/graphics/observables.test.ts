import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-graphics-cases.ts'
import { exemptions } from '../../testing/observables-graphics-exemptions.ts'
import * as graphics from './index.ts'

observableSuite({
  domain: 'graphics',
  exports: graphics,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-graphics-exemptions.ts', import.meta.url),
})
