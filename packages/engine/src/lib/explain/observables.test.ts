import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-explain-cases.ts'
import { exemptions } from '../../testing/observables-explain-exemptions.ts'
import * as explain from './index.ts'

observableSuite({
  domain: 'explain',
  exports: explain,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-explain-exemptions.ts', import.meta.url),
})
