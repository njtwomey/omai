import { observableSuite } from '../../testing/observables.ts'
import { cases, notCovered } from '../../testing/observables-learn-cases.ts'
import { exemptions } from '../../testing/observables-learn-exemptions.ts'
import * as learn from './index.ts'

// The estimators of the preprocessing and model-selection namespaces are indexed under learn too.
observableSuite({
  domain: 'learn',
  exports: { ...learn, ...learn.preprocessing, ...learn.modelSelection },
  cases,
  notCovered,
  exemptions,
  exemptionsFile: new URL('../../testing/observables-learn-exemptions.ts', import.meta.url),
})
