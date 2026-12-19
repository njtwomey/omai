import { describe, expect, it } from 'vitest'
import { leastSquares, nearestCentroid, rows } from '../../testing/learn.ts'
import { revive, serialiseFitted } from '../estimator/estimator.ts'
import { key } from '../random/index.ts'
import { contains, type Space } from '../space/index.ts'
import { toFlat } from '../tensor/index.ts'
import { fRegression, selectByPValue, selectFromModel, selectKBest, selectPercentile } from './feature-selection.ts'
import { rfe, stabilitySelection } from './feature-selection-wrappers.ts'

const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i), Math.cos(3 * i), ((i * 7) % 11) / 11, Math.sin(5 * i)])
const y = x.map(([a = 0, b = 0]) => 3 * a - 2 * b)

describe('feature selection', () => {
  it('stability selection keeps the features a sparse selector picks consistently', () => {
    const f = stabilitySelection({ estimator: selectKBest({ scoreFunc: fRegression, k: 2 }), nSubsamples: 30 }).fit(
      { x, y },
      { key: key(5) },
    )
    expect(f.support).toEqual([true, true, false, false])
    expect(f.params.frequencies[0]).toBe(1)
  })

  it('wrappers predict with the final estimator on the kept features and revive', () => {
    const est = rfe({ estimator: leastSquares(), nFeaturesToSelect: 2 })
    const f = est.fit({ x, y })
    expect(f.support).toEqual([true, true, false, false])
    const pred = toFlat(f.predict?.(x) ?? f.transform(x))
    pred.forEach((v, i) => {
      expect(v).toBeCloseTo(y[i] ?? 0, 9)
    })
    const again = revive(est, JSON.parse(JSON.stringify(serialiseFitted(f))))
    expect(rows(again.transform(x))).toEqual(rows(f.transform(x)))
    expect(rows(f.inverseTransform(f.transform(x)))[0]?.slice(2)).toEqual([0, 0])
  })

  it('declares knobs that hold its defaults and change what it keeps', () => {
    const kept = (e: { fit: (d: { x: number[][]; y: number[] }) => { readonly support: readonly boolean[] } }) =>
      e.fit({ x, y }).support.filter(Boolean).length
    const best = selectKBest({ scoreFunc: fRegression })
    const share = selectPercentile({ scoreFunc: fRegression, percentile: 50 })
    const level = selectByPValue({ control: 'fpr', scoreFunc: fRegression })
    for (const e of [best, share, level]) expect(contains(e.hyperSpace as Space, e.hyper)).toBe(true)
    expect([kept(best), kept(best.with({ k: 1 }))]).toEqual([4, 1])
    expect([kept(share), kept(share.with({ percentile: 25 }))]).toEqual([2, 1])
    expect([kept(level), kept(level.with({ alpha: 1e-4 }))]).toEqual([2, 1])
    expect(() => share.with({ percentile: 200 }).fit({ x, y })).toThrow(/percentile/)
  })

  it('selection from a model needs importances', () => {
    expect(() =>
      selectFromModel({ estimator: nearestCentroid() }).fit({ x, y: y.map((v) => (v > 0 ? 1 : 0)) }),
    ).toThrow(/featureImportances/)
    expect(() => selectFromModel({ estimator: leastSquares(), threshold: 'twice' }).fit({ x, y })).toThrow(/threshold/)
  })
})
