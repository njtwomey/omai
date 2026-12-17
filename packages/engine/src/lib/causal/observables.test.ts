import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-causal-cases.ts'
import { exemptions } from '../../testing/observables-causal-exemptions.ts'
import * as causal from './index.ts'

observableSuite({
  domain: 'causal',
  exports: causal,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-causal-exemptions.ts', import.meta.url),
})
