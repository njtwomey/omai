import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-kernel-methods-cases.ts'
import { exemptions } from '../../testing/observables-kernel-methods-exemptions.ts'
import * as kernelMethods from './index.ts'

observableSuite({
  domain: 'kernel-methods',
  exports: kernelMethods,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-kernel-methods-exemptions.ts', import.meta.url),
})
