import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-fields-cases.ts'
import { exemptions } from '../../testing/observables-fields-exemptions.ts'
import * as fields from './index.ts'

observableSuite({
  domain: 'fields',
  exports: fields,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-fields-exemptions.ts', import.meta.url),
})
