import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-networks-cases.ts'
import { exemptions } from '../../testing/observables-networks-exemptions.ts'
import * as networks from './index.ts'

observableSuite({
  domain: 'networks',
  exports: networks,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-networks-exemptions.ts', import.meta.url),
})
