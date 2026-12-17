import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-numerics-cases.ts'
import { exemptions } from '../../testing/observables-numerics-exemptions.ts'
import * as numerics from './index.ts'

observableSuite({
  domain: 'numerics',
  exports: {
    ...numerics.approximation,
    ...numerics.interpolate,
    ...numerics.inverse,
    ...numerics.linalg,
    ...numerics.quadrature,
    ...numerics.roots,
    ...numerics.sparse,
    ...numerics.spatial,
    ...numerics.differentiate,
  },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-numerics-exemptions.ts', import.meta.url),
})
