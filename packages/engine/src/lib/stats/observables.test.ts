import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-stats-cases.ts'
import { exemptions } from '../../testing/observables-stats-exemptions.ts'
import * as stats from './index.ts'

observableSuite({
  domain: 'stats',
  // The hypothesis tests and the smoothers are namespaces of the domain; the index names them without it.
  exports: { ...stats, ...stats.tests, ...stats.smoothing },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-stats-exemptions.ts', import.meta.url),
})
