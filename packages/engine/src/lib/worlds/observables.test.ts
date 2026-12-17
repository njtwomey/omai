import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-worlds-cases.ts'
import { exemptions } from '../../testing/observables-worlds-exemptions.ts'
import * as worlds from './index.ts'

observableSuite({
  domain: 'worlds',
  exports: worlds,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-worlds-exemptions.ts', import.meta.url),
})
