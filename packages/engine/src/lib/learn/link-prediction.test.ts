import { describe, expect, it } from 'vitest'
import { adjacencyMatrix, karateClubGraph, linkExamples, linkPredictionScores, splitEdges } from '../graph/index.ts'
import { rocAucScore } from '../metrics/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { neighbourhoodLinkPredictor } from './link-prediction.ts'

const split = splitEdges(key(0), karateClubGraph(), 0.2)
const x = adjacencyMatrix(split.train, { weighted: false })
const test = linkExamples(split.testPositive, split.testNegative)
const pairs = toArray(test.x) as [number, number][]

describe('neighbourhoodLinkPredictor', () => {
  it('gives the scores of the graph function, and terms that add up to them', () => {
    const kinds = [
      'common-neighbours',
      'jaccard',
      'adamic-adar',
      'resource-allocation',
      'preferential-attachment',
    ] as const
    for (const kind of kinds) {
      const fitted = neighbourhoodLinkPredictor({ kind }).withObservables({ predict: 'all' }).fit({ x })
      const wanted = linkPredictionScores(split.train, pairs, { kind }).scores
      const q = fitted.query(test.x)
      for (const [i, v] of toFlat(q.predicted).entries()) expect(v).toBeCloseTo(wanted[i] as number, 12)
      const terms = toArray(q.observed['query/contributions']) as number[][]
      for (const [i, row] of terms.entries())
        expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(
          kind === 'preferential-attachment' ? 0 : (wanted[i] as number),
          12,
        )
      expect(fitted.score(test)).toBeCloseTo(rocAucScore(test.y, wanted).estimate.value, 12)
    }
  })

  it('reports the degrees, revives, and refuses what is not a pair of its nodes', () => {
    const fitted = neighbourhoodLinkPredictor().withObservables({ fit: 'all', predict: 'all' }).fit({ x })
    const degrees = toFlat(fitted.observed['links/degrees'])
    expect(degrees.reduce((a, d) => a + d, 0)).toBe(2 * split.train.edges.length)
    const [u, v] = pairs[0] as [number, number]
    expect(toArray(fitted.query([[u, v]]).observed['query/degrees'])).toEqual([[degrees[u], degrees[v]]])
    const again = neighbourhoodLinkPredictor().revive(fitted.params)
    expect(toFlat(again.predict(test.x))).toEqual(toFlat(fitted.predict(test.x)))
    expect(() => fitted.predict([[0, 34]])).toThrow(/outside/)
    expect(() => fitted.predict([0, 1])).toThrow(/pairs/)
    expect(() => neighbourhoodLinkPredictor({ kind: 'nothing' as 'jaccard' })).toThrow(/option 'kind' takes one of/)
  })
})
