import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-vision-cases.ts'
import { exemptions } from '../../testing/observables-vision-exemptions.ts'
import * as vision from './index.ts'

observableSuite({
  domain: 'vision',
  exports: vision,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-vision-exemptions.ts', import.meta.url),
})
