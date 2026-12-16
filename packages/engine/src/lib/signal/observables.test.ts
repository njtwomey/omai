import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-signal-cases.ts'
import { exemptions } from '../../testing/observables-signal-exemptions.ts'
import * as signal from './index.ts'

observableSuite({
  domain: 'signal',
  // The image operations are a namespace of the domain; the index names them without it.
  exports: { ...signal, ...signal.image },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-signal-exemptions.ts', import.meta.url),
})
