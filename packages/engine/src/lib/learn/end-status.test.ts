import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { oneVsRest } from './multiclass.ts'
import { naiveBayes } from './naive-bayes.ts'
import { kNeighboursClassifier } from './neighbours.ts'
import { entropyMinimisation } from './semi-supervised.ts'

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
})
