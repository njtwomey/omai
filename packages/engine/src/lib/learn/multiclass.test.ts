import { describe, expect, it } from 'vitest'
import { revive, serialiseFitted } from '../estimator/estimator.ts'
import { linearModel } from '../linear/index.ts'
import { key } from '../random/index.ts'
import { linearSvc } from '../svm/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { metricSeries } from '../trace/index.ts'
import { pairwiseCoupling } from './coupling.ts'
import { linearDiscriminant } from './discriminant.ts'
import { nestedDichotomies, oneVsOne, oneVsRest, outputCode } from './multiclass.ts'
import { naiveBayes } from './naive-bayes.ts'

const x = [
  [0, 0],
  [1, 0.5],
  [0.4, 1],
  [6, 0],
  [7, 0.4],
  [6.5, 1],
  [0, 6],
  [1, 7],
  [0.5, 6.5],
  [6, 6],
  [7, 6.5],
  [6.4, 7],
]
const y = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
const queries = [
  [0.5, 0.5],
  [6.5, 0.5],
  [0.5, 6.5],
  [6.5, 6.5],
]

describe('multiclass reductions', () => {
  it.each([
    ['one-vs-rest', () => oneVsRest({ estimator: linearDiscriminant() })],
    ['one-vs-one', () => oneVsOne({ estimator: linearDiscriminant() })],
    ['output code', () => outputCode({ estimator: linearDiscriminant(), codeSize: 2 })],
    ['nested dichotomies', () => nestedDichotomies({ estimator: naiveBayes(), trees: 3 })],
  ])('%s fits, predicts, scores and survives serialisation', (_name, make) => {
    const est = make()
    const f = est.fit({ x, y })
    expect(toFlat(f.predict(queries))).toEqual([0, 1, 2, 3])
    expect(f.score({ x, y })).toBeGreaterThan(0.9)
    const back = revive(est as never, JSON.parse(JSON.stringify(serialiseFitted(f))))
    expect(toFlat((back as typeof f).predict(queries))).toEqual([0, 1, 2, 3])
  })

  it('counts the votes of a base whose predict is a probability rather than a label', () => {
    const f = oneVsOne({ estimator: linearModel({ family: 'binomial', alpha: 0.01 }) }).fit({ x, y })
    expect(toFlat(f.predict(queries))).toEqual([0, 1, 2, 3])
    expect(f.score({ x, y })).toBe(1)
  })

  it('takes ternary code words: one-versus-one decoded by Hamming distance is majority voting', () => {
    // A column per pair of four classes, the second of the pair coded 1, the first -1, the others left out.
    const pairs = [
      [0, 1],
      [0, 2],
      [0, 3],
      [1, 2],
      [1, 3],
      [2, 3],
    ] as const
    const book = [0, 1, 2, 3].map((c) => pairs.map(([a, b]) => (c === a ? -1 : c === b ? 1 : 0)))
    const grid = [
      [3, 3],
      [2, 5],
      [5, 2],
      [0.5, 0.5],
      [6.5, 6.5],
    ]
    const code = outputCode({ estimator: linearDiscriminant(), codeBook: book, decoding: 'hamming' }).fit({ x, y })
    const votes = oneVsOne({ estimator: linearDiscriminant(), ties: 'none' }).fit({ x, y })
    expect(toFlat(code.predict(grid))).toEqual(toFlat(votes.predict(grid)))
    expect(() => outputCode({ estimator: linearDiscriminant(), codeBook: book }).fit({ x, y })).toThrow(/ternary/)
  })

  it.each(['hinge', 'exponential', 'logistic', 'squared'] as const)('decodes by the %s loss', (loss) => {
    const f = outputCode({ estimator: linearDiscriminant(), codeSize: 3, decoding: 'loss', loss }).fit(
      { x, y },
      { key: key(2) },
    )
    expect(toFlat(f.predict(queries))).toEqual([0, 1, 2, 3])
  })

  it('walks a decision DAG: one pair per class dropped, and the class left never lost a pair it was asked', () => {
    const f = oneVsOne({ estimator: linearDiscriminant(), combine: 'dag', order: [2, 0, 3, 1] }).fit({ x, y })
    const q = f.withObservables({ predict: 'all' }).query(queries)
    expect(toFlat(q.predicted)).toEqual([0, 1, 2, 3])
    const path = toArray(q.observed['query/path'] as never) as number[][]
    expect(path.map((row) => row.length)).toEqual([3, 3, 3, 3])
    // Pairs in plan order; the first asked is the first candidate against the last, classes 2 and 1.
    const pairs = [
      [0, 1],
      [0, 2],
      [0, 3],
      [1, 2],
      [1, 3],
      [2, 3],
    ]
    expect(path[0]?.[0]).toBe(3)
    const proba = toArray(
      (f.pairwiseProbabilities as NonNullable<typeof f.pairwiseProbabilities>)(queries),
    ) as number[][][]
    for (const [r, row] of path.entries()) {
      const winner = toFlat(q.predicted)[r] as number
      for (const m of row) {
        const [a, b] = pairs[m] as [number, number]
        if (a === winner) expect(proba[r]?.[a]?.[b]).toBeGreaterThan(0.5)
        if (b === winner) expect(proba[r]?.[b]?.[a]).toBeGreaterThan(0.5)
      }
    }
  })

  it('couples the pairwise probabilities into class probabilities', () => {
    const f = oneVsOne({ estimator: linearDiscriminant(), combine: 'coupling' }).fit({ x, y })
    const near = [
      [3, 3],
      [0.5, 0.5],
    ]
    const r = toArray((f.pairwiseProbabilities as NonNullable<typeof f.pairwiseProbabilities>)(near)) as number[][][]
    const p = toArray((f.predictProba as NonNullable<typeof f.predictProba>)(near)) as number[][]
    for (const [q, row] of p.entries()) {
      expect(row).toEqual(pairwiseCoupling(r[q] as number[][]))
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 8)
    }
    expect(toFlat(f.predict(near))).toEqual(p.map((row) => row.indexOf(Math.max(...row))))
    expect(() => oneVsOne({ estimator: linearSvc(), combine: 'coupling' }).fit({ x, y }).predict(near)).toThrow(
      /predictProba/,
    )
  })

  it('leaves a tie to the first class when asked', () => {
    // Three classes that beat each other in a cycle get one vote each.
    const f = oneVsOne({ estimator: linearDiscriminant(), ties: 'none' }).fit({ x, y })
    expect(toFlat(f.predict(queries))).toEqual([0, 1, 2, 3])
  })

  it('gives probabilities that sum to one where the base does', () => {
    for (const f of [
      oneVsRest({ estimator: naiveBayes() }).fit({ x, y }),
      nestedDichotomies({ estimator: naiveBayes(), trees: 4 }).fit({ x, y }),
    ]) {
      const p = toArray((f.predictProba as NonNullable<typeof f.predictProba>)(queries)) as number[][]
      for (const row of p) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    }
    expect(oneVsOne({ estimator: linearDiscriminant() }).fit({ x, y }).predictProba).toBeUndefined()
  })

  it('solves one binary problem per step, each visible in a session', () => {
    const s = oneVsRest({ estimator: linearDiscriminant() }).session({ x, y }, { key: key(0), logs: 'all' })
    s.advance()
    expect(metricSeries(s.run(), 'solver/problems').values).toEqual([1, 2, 3, 4])
    // After one problem only class 0 has been separated: every query is class 0.
    expect(toFlat(s.fittedAt(0).predict(queries))).toEqual([0, 0, 0, 0])
    expect(s.fittedAt(0).nProblems).toBe(1)
    expect(toFlat(s.fittedAt(3).predict(queries))).toEqual([0, 1, 2, 3])
    expect(Object.keys(s.contract)).toContain('solver/problems')
    expect(s.probe(1, 'model/params')).toMatchObject({ classes: [0, 1, 2, 3] })
  })

  it('refuses a base without probabilities for nested dichotomies, and one class', () => {
    expect(() =>
      nestedDichotomies({ estimator: outputCode({ estimator: linearDiscriminant() }) }).fit({ x, y }),
    ).toThrow(/probabilities/)
    expect(() => oneVsRest({ estimator: linearDiscriminant() }).fit({ x: [[0], [1]], y: [3, 3] })).toThrow(
      /two classes/,
    )
  })

  it('has the same random code book for the same key', () => {
    const a = outputCode({ estimator: linearDiscriminant() }).fit({ x, y }, { key: key(5) }).params.plan
    const b = outputCode({ estimator: linearDiscriminant() }).fit({ x, y }, { key: key(5) }).params.plan
    expect(a).toEqual(b)
    expect(a.codeBook).toHaveLength(4)
    expect(a.codeBook[0]).toHaveLength(6)
  })
})
