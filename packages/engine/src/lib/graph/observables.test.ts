import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-graph-cases.ts'
import { exemptions } from '../../testing/observables-graph-exemptions.ts'
import * as graph from './index.ts'

observableSuite({
  domain: 'graph',
  exports: graph,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-graph-exemptions.ts', import.meta.url),
})
