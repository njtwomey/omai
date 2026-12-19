import { describe, expect, it } from 'vitest'
import { fittedEnd } from '../estimator/members.ts'
import { key } from '../random/index.ts'
import { decisionTreeClassifier } from '../trees/decision-tree.ts'
import { adaBoostClassifier } from './adaboost.ts'
import { baggingClassifier } from './bagging.ts'
import { gradientBoostingRegressor } from './gradient-boosting.ts'
import { stackingClassifier, votingClassifier } from './stacking.ts'

const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i * 1.3), Math.cos(i * 0.7)])
const separable = x.map(([a]) => ((a ?? 0) > 0 ? 1 : 0))
const noisy = x.map(([a, b], i) => (a ?? 0) + 0.5 * (b ?? 0) + 0.3 * Math.sin(i * 7.1))

describe('the end-status rule in ensembles', () => {
  it("early stopping is gradient boosting's own test: converged, with the reason", () => {
    const f = gradientBoostingRegressor({ nEstimators: 200, nIterNoChange: 2, validationFraction: 0.25 }).fit(
      { x, y: noisy },
      { key: key(0) },
    )
    expect(f.params.stages.length).toBeLessThan(200)
    expect(fittedEnd(f)).toEqual({ status: 'converged', reason: 'the held-out loss did not improve in 2 rounds' })
  })

  it('a perfect member converges AdaBoost; running out of rounds completes it', () => {
    const perfect = adaBoostClassifier({ nEstimators: 5 }).fit({ x, y: separable })
    expect(fittedEnd(perfect)).toEqual({ status: 'converged', reason: 'a perfect member' })
    const labels = x.map(([a, b]) => ((a ?? 0) * (b ?? 0) > 0 ? 1 : 0))
    const counted = adaBoostClassifier({ nEstimators: 3 }).fit({ x, y: labels })
    expect(fittedEnd(counted)?.status).toBe('completed')
  })

  it('the parallel composites end as the worst of their members, and nest them', () => {
    const vote = votingClassifier({
      estimators: [
        ['a', decisionTreeClassifier({ maxDepth: 1 })],
        ['b', decisionTreeClassifier({ maxDepth: 2 })],
      ],
    }).fit({ x, y: separable })
    const end = fittedEnd(vote)
    expect(end?.status).toBe('completed')
    expect(end?.reason).toMatch(/^2 of 2 members ended completed/)
    const runs = (vote.run?.events ?? []).filter((e) => e.type === 'run')
    expect(runs.length).toBe(3)
    const stack = stackingClassifier({
      estimators: [['a', decisionTreeClassifier({ maxDepth: 1 })]],
      cv: 2,
    }).fit({ x, y: separable })
    expect(fittedEnd(stack)?.reason).toMatch(/^2 of 2 members ended completed/)
    const bag = baggingClassifier({ nEstimators: 3 }).fit({ x, y: separable }, { key: key(1) })
    expect(fittedEnd(bag)?.reason).toMatch(/^3 of 3 members ended completed/)
  })
})
