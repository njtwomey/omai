import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-dynamics-cases.ts'
import { exemptions } from '../../testing/observables-dynamics-exemptions.ts'
import * as dynamics from './index.ts'

// The sub-folders are namespaces of the barrel, and the indexed algorithms are in them.
observableSuite({
  domain: 'dynamics',
  exports: {
    ...dynamics,
    ...dynamics.automata,
    ...dynamics.celestial,
    ...dynamics.control,
    ...dynamics.filtering,
    ...dynamics.fractals,
    ...dynamics.ode,
    ...dynamics.pde,
  },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-dynamics-exemptions.ts', import.meta.url),
})
