/**
 * The composites of the library held to their members' observables (`composite-members.ts`): a small network as the
 * member, given `withObservables({ fit: { 'train/loss': true } })` or nothing.
 */

import { baggingClassifier, stackingClassifier, votingClassifier } from '../lib/ensembles/index.ts'
import { calibratedClassifierCV, deepEnsemble, pipeline } from '../lib/learn/index.ts'
import {
  crossValidate,
  gridSearchCV,
  learningCurve,
  nestedCrossValidation,
  randomizedSearchCV,
} from '../lib/learn/model-selection/index.ts'
import { standardScaler } from '../lib/learn/preprocessing/index.ts'
import { mlpClassifier } from '../lib/networks/index.ts'
import { key } from '../lib/random/index.ts'
import { recorder, type TraceEvent } from '../lib/trace/index.ts'
import { type CompositeMembersRow, describeCompositeMembers } from './composite-members.ts'

const data = {
  x: [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [0.1, 0.2],
    [0.9, 0.8],
    [0.2, 0.9],
    [0.8, 0.1],
    [0.5, 0.5],
    [0.3, 0.3],
    [0.7, 0.7],
    [0.4, 0.6],
  ],
  y: [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
}
const plain = mlpClassifier({ hidden: [4], epochs: 2, batchSize: 6 })
const members = { plain, watched: plain.withObservables({ fit: { 'train/loss': true } }) }

/** A call composite, run with a recorder as its tracer: the recorder's events. */
const traced =
  (
    call: (
      member: typeof plain,
      options: { readonly tracer: ReturnType<typeof recorder>; readonly members?: 'off' },
    ) => unknown,
  ) =>
  (member: 'watched' | 'plain', options: { readonly members?: 'off' }): readonly TraceEvent[] => {
    const rec = recorder()
    call(members[member], { tracer: rec, ...options })
    return rec.events
  }

/** An estimator composite: its fit's own run. */
const fitted =
  (make: (member: typeof plain) => { fit: (d: typeof data, o: object) => unknown }) =>
  (member: 'watched' | 'plain', options: { readonly members?: 'off' }): readonly TraceEvent[] =>
    (
      make(members[member]).fit(data, { key: key(0), ...options }) as {
        readonly run: { readonly events: TraceEvent[] }
      }
    ).run.events

const row = (name: string, run: CompositeMembersRow['run']): CompositeMembersRow => ({
  name,
  run,
  member: 'mlp-classifier',
  channel: 'train/loss',
})

describeCompositeMembers([
  row(
    'crossValidate',
    traced((m, o) => crossValidate(m, data, { cv: 2, key: key(0), ...o })),
  ),
  row(
    'gridSearchCV',
    traced((m, o) => gridSearchCV(m, { learningRate: [0.01, 0.1] }, data, { cv: 2, key: key(0), refit: false, ...o })),
  ),
  row(
    'randomizedSearchCV',
    traced((m, o) =>
      randomizedSearchCV(m, { learningRate: [0.01, 0.1] }, data, { cv: 2, nIter: 2, key: key(0), refit: false, ...o }),
    ),
  ),
  row(
    'nestedCrossValidation',
    traced((m, o) =>
      nestedCrossValidation(m, { learningRate: [0.01, 0.1] }, data, { outerCv: 2, innerCv: 2, key: key(0), ...o }),
    ),
  ),
  row(
    'learningCurve',
    traced((m, o) => learningCurve(m, data, { cv: 2, trainSizes: [0.5, 1], key: key(0), ...o })),
  ),
  {
    ...row(
      'deepEnsemble',
      traced((m, o) => deepEnsemble(m, data, { key: key(0), members: 2, tracer: o.tracer })),
    ),
    noMembersOff: "deepEnsemble's members is its number of members",
  },
  row(
    'pipeline',
    fitted((m) =>
      pipeline([
        ['scale', standardScaler()],
        ['net', m],
      ]),
    ),
  ),
  row(
    'baggingClassifier',
    fitted((m) => baggingClassifier({ estimator: m, nEstimators: 2 })),
  ),
  row(
    'stackingClassifier',
    fitted((m) => stackingClassifier({ estimators: [['net', m]], cv: 2 })),
  ),
  row(
    'votingClassifier',
    fitted((m) => votingClassifier({ estimators: [['net', m]] })),
  ),
  row(
    'calibratedClassifierCV',
    fitted((m) => calibratedClassifierCV({ estimator: m, cv: 2 })),
  ),
])
