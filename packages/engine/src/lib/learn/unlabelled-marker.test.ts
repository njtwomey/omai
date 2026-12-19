// The unlabelled marker (code review P2-D7, P2-10): -1 stays the default mark of an unlabelled row, an `unlabelled`
// option changes it (NaN when -1 is a class), and the silent case, -1 beside a single other class, throws.
import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { naiveBayes } from './naive-bayes.ts'
import { labelSpreading, laplacianRlsRegressor, selfTraining } from './semi-supervised.ts'

const x = [[0], [0.2], [0.4], [5], [5.2], [5.4]]
const signs = [-1, -1, -1, 1, 1, 1]

describe('the unlabelled marker', () => {
  it('throws when -1 and one other class would leave a single class', () => {
    expect(() => labelSpreading().fit({ x, y: signs })).toThrow(/-1 marks an unlabelled row.*unlabelled: NaN/)
    expect(() => selfTraining({ estimator: naiveBayes() }).fit({ x, y: signs })).toThrow(/unlabelled: NaN/)
  })

  it('reads -1 as a class with unlabelled: NaN', () => {
    const f = labelSpreading({ unlabelled: Number.NaN }).fit({ x, y: signs })
    expect(f.classes).toEqual([-1, 1])
    expect(toFlat(f.predict([[0.1], [5.1]]))).toEqual([-1, 1])
    const s = selfTraining({ estimator: naiveBayes(), unlabelled: Number.NaN }).fit({
      x,
      y: [-1, Number.NaN, -1, 1, Number.NaN, 1],
    })
    expect(toFlat(s.predict([[0.1], [5.1]]))).toEqual([-1, 1])
  })

  it('takes another marker, and keeps -1 as the default', () => {
    const f = labelSpreading({ unlabelled: 9 }).fit({ x, y: [0, 9, 9, 1, 9, 9] })
    expect(f.classes).toEqual([0, 1])
    const g = labelSpreading().fit({ x, y: [0, -1, -1, 1, -1, -1] })
    expect(g.classes).toEqual([0, 1])
  })

  it('reads a regression target of -1 as a value, not a mark', () => {
    const y = [-1, -1, -1, 1, 1, Number.NaN]
    const f = laplacianRlsRegressor({ gammaI: 0 }).fit({ x, y })
    expect(toFlat(f.predict([[0.2]]))[0]).toBeLessThan(0)
  })
})
