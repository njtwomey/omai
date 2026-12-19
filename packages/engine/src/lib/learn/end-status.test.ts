import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { svc } from '../svm/index.ts'
import { oneVsRest } from './multiclass.ts'
import { gaussianNaiveBayes, naiveBayes } from './naive-bayes.ts'
import { kNeighboursClassifier } from './neighbours.ts'
import { selfPacedLearning } from './self-paced.ts'
import { coTraining, entropyMinimisation, s3vm, selfTraining, triTraining } from './semi-supervised.ts'

// The end status says what happened (review P2-D3): a count ends completed with a reason, and a composite ends as the
// worst of its members, whose runs nest under its own.
const x = [
  [0, 1],
  [1, 0],
  [0.5, 0.2],
  [5, 6],
  [6, 5],
  [5.5, 5.1],
  [2, 3],
  [3, 2],
  [2.5, 2.6],
]
const y = [0, 0, 0, 1, 1, 1, 2, 2, 2]
type Events = readonly { readonly type: string; readonly runId: string; readonly parent?: string }[]
const tapeOf = (fitted: unknown): Events => (fitted as { run: { events: Events } }).run.events
const rootEnd = (events: Events): unknown => {
  const root = events.find((e) => e.type === 'run')?.runId
  return events.find((e) => e.type === 'end' && e.runId === root)
}

describe('the end status follows what happened', () => {
  it('a fit that reads every row ends completed and says so', () => {
    expect(rootEnd(tapeOf(kNeighboursClassifier().fit({ x, y })))).toMatchObject({
      status: 'completed',
      reason: 'every row is read (9)',
    })
    expect(rootEnd(tapeOf(naiveBayes().fit({ x, y })))).toMatchObject({
      status: 'completed',
      reason: 'every row is counted (9)',
    })
  })

  it('one-vs-rest nests its members and ends as the worst of them', () => {
    const base = entropyMinimisation({ maxIterations: 1 })
    const events = tapeOf(oneVsRest({ estimator: base }).fit({ x, y }, { key: key(0) }))
    const root = events.find((e) => e.type === 'run')?.runId
    expect(events.filter((e) => e.type === 'run' && e.parent === root).length).toBe(3)
    const end = rootEnd(events) as { status: string; reason: string }
    expect(end.status).toBe('completed')
    expect(end.reason).toMatch(/^3 of 3 members ended completed: /)
  })

  // The member fits of the pseudo-labelling wrappers (fix 2 of the December 2026 review) nest under the wrapper's run.
  const near = [[0], [0.1], [0.2], [0.3], [5], [5.1], [5.2], [5.3]]
  const partial = [0, 0, -1, -1, 1, 1, -1, -1]
  const membersOf = (fitted: unknown): number => {
    const events = tapeOf(fitted)
    const root = events.find((e) => e.type === 'run')?.runId
    return events.filter((e) => e.type === 'run' && e.parent === root).length
  }
  it.each([
    ['selfTraining', () => selfTraining({ estimator: gaussianNaiveBayes() }).fit({ x: near, y: partial })],
    [
      'coTraining',
      () =>
        coTraining({ estimator: gaussianNaiveBayes(), growth: 2 }).fit({
          x: near.map(([v = 0]) => [v, v + 0.05]),
          y: partial,
        }),
    ],
    ['triTraining', () => triTraining({ estimator: gaussianNaiveBayes() }).fit({ x: near, y: partial })],
    [
      'selfPacedLearning',
      () =>
        selfPacedLearning({ estimator: gaussianNaiveBayes(), lambda0: 1, rounds: 3 }).fit({
          x: near,
          y: [0, 0, 0, 0, 1, 1, 1, 0],
        }),
    ],
    [
      's3vm',
      () =>
        s3vm({ estimator: svc({ kernel: 'linear', C: 10 }) }).fit({
          x: [[0], [0.5], [1], [5], [5.5], [6]],
          y: [0, -1, -1, -1, -1, 1],
        }),
    ],
  ])('%s fits its members under its own run', (_name, fit) => {
    expect(membersOf(fit())).toBeGreaterThan(0)
  })
})
