import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-kernels-cases.ts'
import { exemptions } from '../../testing/observables-kernels-exemptions.ts'
import * as kernels from './index.ts'

observableSuite({
  domain: 'kernels',
  exports: kernels,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-kernels-exemptions.ts', import.meta.url),
})
