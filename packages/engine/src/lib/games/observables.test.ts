import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-games-cases.ts'
import { exemptions } from '../../testing/observables-games-exemptions.ts'
import * as games from './index.ts'

observableSuite({
  domain: 'games',
  exports: games,
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-games-exemptions.ts', import.meta.url),
})
