import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-text-cases.ts'
import { exemptions } from '../../testing/observables-text-exemptions.ts'
import * as text from './index.ts'
import * as subword from './subword/index.ts'

observableSuite({
  domain: 'text',
  exports: { ...text, ...subword },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-text-exemptions.ts', import.meta.url),
})
