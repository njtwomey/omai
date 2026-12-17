import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-embedding-cases.ts'
import { exemptions } from '../../testing/observables-embedding-exemptions.ts'
import * as embedding from './index.ts'

observableSuite({
  domain: 'embedding',
  exports: embedding,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-embedding-exemptions.ts', import.meta.url),
})
