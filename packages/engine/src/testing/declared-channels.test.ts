// An algorithm run on its own, outside a session, lists in its run event every path it writes. The observability
// suites check the methods through their contracts; this checks the algorithms under them.

import { describe, expect, it } from 'vitest'
import { key } from '../lib/random/index.ts'
import { defaults } from '../lib/space/index.ts'
import {
  channels,
  observablePolicy,
  type Run,
  recorder,
  runAlgorithm,
  type TraceSchema,
  validateAgainstSchema,
} from '../lib/trace/index.ts'
import { cases as data } from './observables-data-cases.ts'
import { cases as dynamics } from './observables-dynamics-cases.ts'
import { cases as ensembles } from './observables-ensembles-cases.ts'
import { cases as learn } from './observables-learn-cases.ts'
import { cases as linear } from './observables-linear-cases.ts'
import { cases as networks } from './observables-networks-cases.ts'
import { cases as optim } from './observables-optim-cases.ts'
import { cases as sampling } from './observables-sampling-cases.ts'

/** The cases whose algorithms wrote paths that their run events did not list. */
const listed: ReadonlyArray<readonly [typeof data, readonly string[]]> = [
  [data, ['streamAlgorithm']],
  [
    dynamics,
    [
      'solveBvpAlgorithm',
      'keplerAlgorithm',
      'lightRayAlgorithm',
      'nBodyAlgorithm',
      'restrictedThreeBodyAlgorithm',
      'kuramotoAlgorithm',
      'rlsAlgorithm',
      'hinfBisectionAlgorithm',
      'mracAlgorithm',
      'placeAlgorithm',
      'pontryaginAlgorithm',
      'bocpdAlgorithm',
      'peltAlgorithm',
      'binarySegmentationAlgorithm',
    ],
  ],
  [ensembles, ['explainableBoosting']],
  [learn, ['sequentialFeatureSelector', 'evaluateCandidatesAlgorithm', 'sweep']],
  [linear, ['bayesianOnlineAlgorithm']],
  [networks, ['domainAdaptationAlgorithm', 'dpSgdAlgorithm', 'modelInversionAlgorithm', 'gradientLeakageAlgorithm']],
  [optim, ['bracketAlgorithm', 'backtrackingAlgorithm', 'hagerZhangAlgorithm']],
  [
    sampling,
    [
      'rejectionAlgorithm',
      'adaptiveRejectionAlgorithm',
      'ratioOfUniformsAlgorithm',
      'aisAlgorithm',
      'nestedAlgorithm',
      'findReasonableStepSizeAlgorithm',
    ],
  ],
]

const chosen = listed.flatMap(([cases, ids]) =>
  ids.map((id) => {
    const found = cases.find((c) => c.id === id)
    if (found === undefined) throw new Error(`no case ${id}`)
    return found
  }),
)

describe('the run event of an algorithm lists what the run writes', () => {
  it.each(chosen.map((c) => [c.id, c] as const))('%s', (_id, c) => {
    const tape = recorder()
    const subject = c.subject
    const steps = { maxSteps: Math.min(c.steps, 40), seed: 0, tracer: tape, policy: observablePolicy }
    if (subject.type === 'algorithm') runAlgorithm(subject.make(), steps)
    else if (subject.type === 'call') subject.call(tape, observablePolicy)
    else if (subject.type === 'estimator') {
      // An estimator's fit writes to its own tape, which holds its inner runs too.
      const fitted = subject.make().fit(subject.data, { logs: 'all', inner: observablePolicy, key: key(0) })
      for (const e of (fitted as { readonly run?: Run }).run?.events ?? []) tape.emit(e)
    } else {
      const method = subject.make()
      runAlgorithm(
        method.make((subject.config ?? defaults(method.config)) as Parameters<typeof method.make>[0], key(0)),
        steps,
      )
    }
    const { events } = tape.run()
    const runs = events.flatMap((e) => (e.type === 'run' ? [e] : []))
    expect(runs.length).toBeGreaterThan(0)
    const unlisted = runs.flatMap((run) =>
      validateAgainstSchema(
        events.filter((e) => e.runId === run.runId),
        channels((run.channels ?? {}) as Partial<TraceSchema>),
      ).filter((problem) => problem.startsWith('undeclared ')),
    )
    expect(unlisted).toEqual([])
  })
})
