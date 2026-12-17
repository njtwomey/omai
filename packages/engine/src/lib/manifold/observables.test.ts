import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-manifold-cases.ts'
import { exemptions } from '../../testing/observables-manifold-exemptions.ts'
import * as manifold from './index.ts'

observableSuite({
  domain: 'manifold',
  exports: manifold,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-manifold-exemptions.ts', import.meta.url),
})
