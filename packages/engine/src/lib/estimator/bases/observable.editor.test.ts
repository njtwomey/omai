// What an editor offers on the channels of a model: the names inside `withObservables`, the keys of `observed` and of the
// channel listing, and a variable of type `FitKey`. The compile tests cannot see any of it (a changed signature can
// still refuse a wrong name and list nothing), so the language server is asked.

import { beforeAll, describe, expect, it } from 'vitest'
import { completionsAt } from '../../../testing/editor.ts'

const SNIPPET = `import { type FitKey, type PredictKey } from 'omai-engine/estimator'
import { kNeighboursClassifier } from 'omai-engine/learn'
import { decisionTreeClassifier } from 'omai-engine/trees'

const data = { x: [[0], [1]], y: [0, 1] }
const knn = kNeighboursClassifier()

knn.withObservables({ fit: { §fitFirst§ } })
knn.withObservables({ fit: { '§fitQuoted§' } })
knn.withObservables({ predict: { §predictFirst§ } })
knn.withObservables({ predict: { '§predictQuoted§' } })
knn.withObservables({ predict: { 'query/neighbours': true, §predictSecond§ } })
knn.withObservables({ predict: { 'query/neighbours': true, '§predictSecondQuoted§' } })
knn.withObservables({ fit: '§fitAll§' })
knn.withObservables({ predict: '§predictAll§' })
knn.withObservables({ fit: { timing: { §timingKnobs§ } } })
decisionTreeClassifier().withObservables({ fit: { 'tree/split': true, '§treeSecond§' } })

const fitted = knn.withObservables({ fit: 'all', predict: 'all' }).fit(data)
fitted.observed['§observedFit§']
fitted.query([[1]]).observed['§observedQuery§']
fitted.withObservables({ predict: { §afterFit§ } })
fitted.withObservables({ predict: { '§afterFitQuoted§' } })

knn.channels.fit['§listedFit§']
knn.channels.predict['§listedPredict§']
const fitKey: FitKey<typeof knn> = '§fitKey§'
const predictKey: PredictKey<typeof knn> = '§predictKey§'
decisionTreeClassifier().fit(data, { logs: { '§logs§' } })
`

// Every phase has `timing` beside the model's own channels.
const FIT = ['solver/rows', 'timing']
const PREDICT = ['query/neighbours', 'query/votes', 'timing']

describe('an editor on the channels of a model', () => {
  let offered: Readonly<Record<string, readonly string[]>> = {}
  const at = (mark: string): readonly string[] => [...(offered[mark] ?? [])].sort()
  beforeAll(async () => {
    offered = await completionsAt(SNIPPET)
  })

  it('lists the channels of each phase inside withObservables, quoted and not', () => {
    expect(at('fitFirst')).toEqual(FIT)
    expect(at('fitQuoted')).toEqual(FIT)
    expect(at('predictFirst')).toEqual(PREDICT)
    expect(at('predictQuoted')).toEqual(PREDICT)
  })

  it('lists the others once one is written', () => {
    expect(at('predictSecond')).toEqual(['query/votes', 'timing'])
    // Inside quotes an editor lists every name, the written one too (writing it twice does not compile).
    expect(at('predictSecondQuoted')).toContain('query/votes')
    expect(at('treeSecond')).toContain('tree/search')
  })

  it("offers 'all' for a whole phase", () => {
    expect(at('fitAll')).toEqual(['all'])
    expect(at('predictAll')).toEqual(['all'])
  })

  it('lists the keys of observed, on a fit and on a query', () => {
    // `'all'` has no clock, so there is no `timing` to read.
    expect(at('observedFit')).toEqual(['solver/rows'])
    expect(at('observedQuery')).toEqual(['query/neighbours', 'query/votes'])
  })

  it('lists what the timing switch takes, the clock first of all', () => {
    expect(at('timingKnobs')).toEqual(expect.arrayContaining(['clock', 'every', 'keep', 'budget']))
  })

  it('lists the query channels inside withObservables of a fitted model', () => {
    expect(at('afterFit')).toEqual(PREDICT)
    expect(at('afterFitQuoted')).toEqual(PREDICT)
  })

  it('lists the names of the channel listing, of a key variable and of logs', () => {
    expect(at('listedFit')).toEqual(FIT)
    expect(at('listedPredict')).toEqual(PREDICT)
    expect(at('fitKey')).toEqual(FIT)
    expect(at('predictKey')).toEqual(PREDICT)
    expect(at('logs')).toEqual(expect.arrayContaining(['tree/split', 'tree/search', 'model/params']))
  })
})
