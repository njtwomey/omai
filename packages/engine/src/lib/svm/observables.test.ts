import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-svm-cases.ts'
import { exemptions } from '../../testing/observables-svm-exemptions.ts'
import * as svm from './index.ts'

observableSuite({
  domain: 'svm',
  exports: svm,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-svm-exemptions.ts', import.meta.url),
})
