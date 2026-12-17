import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-probprog-cases.ts'
import { exemptions } from '../../testing/observables-probprog-exemptions.ts'
import * as probprog from './index.ts'

observableSuite({
  domain: 'probprog',
  // The folders that the barrel keeps as namespaces hold indexed methods too.
  exports: {
    ...probprog,
    ...probprog.inference,
    ...probprog.models,
    ...probprog.validation,
    ...probprog.methods,
    ...probprog.sbi,
  },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-probprog-exemptions.ts', import.meta.url),
})
