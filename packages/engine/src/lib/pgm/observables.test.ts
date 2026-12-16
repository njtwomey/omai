import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-pgm-cases.ts'
import { exemptions } from '../../testing/observables-pgm-exemptions.ts'
import * as pgm from './index.ts'

observableSuite({
  domain: 'pgm',
  exports: { ...pgm, ...pgm.learning, ...pgm.causal },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-pgm-exemptions.ts', import.meta.url),
})
