import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-cluster-cases.ts'
import { exemptions } from '../../testing/observables-cluster-exemptions.ts'
import * as cluster from './index.ts'

observableSuite({
  domain: 'cluster',
  exports: cluster,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-cluster-exemptions.ts', import.meta.url),
})
