import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-nn-cases.ts'
import { exemptions } from '../../testing/observables-nn-exemptions.ts'
import * as nn from './index.ts'

// The blocks are a namespace of the barrel, and four of the indexed algorithms are in it.
observableSuite({
  domain: 'nn',
  exports: { ...nn, ...nn.blocks },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-nn-exemptions.ts', import.meta.url),
})
